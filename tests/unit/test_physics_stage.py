"""Tests for the offline fit of learned rates to a truth's own physics stage (pretrain_nn, target: truth).

- Which substeps enclose the physics, the projection matrices and the spec: pure Python and NumPy.
- The fit itself on synthetic states: JAX only (the dimswe package imports Firedrake, so skipped without it).

That the fit is exact for the truth's own physics in a model is in tests/unit/test_neural_physics.py, and a whole run of
pretrain_nn in tests/integration/test_learned_workflow_end_to_end.py.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from workflows.common import PROJECT_ROOT, dump_yaml, load_yaml
from workflows.physics_stage import cell_projectors, physics_stage_substeps
from workflows.pretrain_nn import (
    check_block,
    fit,
    join_physics_stage_points,
    load_pretrain_spec,
    physics_stage_loss,
    stage_parameters,
    truth_outputs,
)

EXAMPLE = PROJECT_ROOT / "workflows" / "examples" / "pretrain_nn_physics.cfg"


def stepping(termlist, subcycles, method="LieSplit"):
    """A cfg with only what physics_stage_substeps reads."""
    return {"timestepping": {"method": method, "termlist": termlist, "subcycle_list": subcycles}}


@pytest.mark.parametrize("name, expected", [("cfg/mtswe-h1-threewaymetric.cfg", (6, 8)), ("cfg/mtswe-h1-physics.cfg", (6, 7))])
def test_substeps_around_the_physics_of_shipped_cfgs(name, expected):
    """RK4 x 2, hyperviscosity, tracer transport x 2 and the limiter come first; the bracket has 2 substeps."""
    assert physics_stage_substeps(load_yaml(PROJECT_ROOT / name)) == expected


@pytest.mark.parametrize("parameters, match", [
    (stepping([["model"], ["dg1limiter"]], [2, 1]), "exactly one stage"),
    (stepping([["model", "threewayphysics"]], [2]), "exactly one stage"),
    (stepping([["model"], ["threewayphysics"], ["threewaymetric"]], [1, 1, 1]), "exactly one stage"),
    (stepping(["model", "threewayphysics"], [1, 1], method="RK4"), "LieSplit"),
])
def test_physics_that_cannot_be_separated(parameters, match):
    """No physics, physics mixed with other terms, two physics stages, or no splitting."""
    with pytest.raises(ValueError, match=match):
        physics_stage_substeps(parameters)


def test_physics_need_not_be_the_last_stage():
    """Stages after the physics are not part of its effect; a stage may be a plain name."""
    assert physics_stage_substeps(stepping(["model", "threewayphysics", "positivitylimiter"], [2, 3, 1])) == (2, 5)


def test_cell_projectors():
    """On two cells of different size: exact for the space's functions, idempotent, and it keeps integrals."""
    nodes, weights = np.polynomial.legendre.leggauss(4)
    weights = np.stack([0.5 * weights, 2.0 * weights])
    # linear functions, by three members that are not independent
    samples = np.stack([np.stack([1 + nodes, 2 - nodes, 3 * nodes], axis=-1)] * 2)
    projectors = cell_projectors(samples, weights)
    assert projectors.shape == (2, 4, 4)
    assert np.allclose(np.trace(projectors, axis1=1, axis2=2), 2)  # the dimension of the space
    assert np.allclose(projectors @ samples, samples)
    values = np.stack([np.exp(nodes), nodes ** 2])
    projected = (projectors @ values[..., None])[..., 0]
    assert np.allclose((projectors @ projected[..., None])[..., 0], projected)
    assert np.allclose(np.sum(weights * projected, axis=1), np.sum(weights * values, axis=1))
    # the best linear approximation of x^2 on [-1, 1] is 1/3
    assert np.allclose(projected[1], 1 / 3)


def test_cell_projectors_need_one_dimension_everywhere():
    """A space with fewer functions on one cell cannot be the space of a density."""
    samples = np.ones((2, 3, 2))
    samples[0, :, 1] = [0, 1, 2]
    with pytest.raises(ValueError, match="same dimension"):
        cell_projectors(samples, np.ones((2, 3)))


def test_joining_parts_keeps_each_cells_projection():
    """The projections of two runs (or ranks) are renumbered when their arrays are joined."""
    def part(cells, projections, value):
        """Arrays with a recognizable projection."""
        return {"points": np.full((cells, 2, 7), value), "changes": np.zeros((cells, 2, 2)), "weights": np.ones((cells, 2)),
                "projectors": value * np.arange(1, projections + 1)[:, None, None] * np.ones((projections, 2, 2)),
                "projector_of": np.arange(cells) % projections}

    joined = join_physics_stage_points([part(3, 1, 1.0), part(4, 2, 10.0)])
    assert joined["points"].shape == (7, 2, 7)
    assert joined["projectors"][joined["projector_of"]][:, 0, 0].tolist() == [1, 1, 1, 10, 20, 10, 20]


def test_spec(tmp_path):
    """The example loads and passes its checks; target: truth is for the moist physics and takes no reference rates."""
    from workflows.learned import apply_model_changes

    spec = load_pretrain_spec(EXAMPLE)
    assert spec["target"] == "truth"
    truth = load_yaml(PROJECT_ROOT / "cfg" / "mtswe-h1-physics.cfg")
    parameters = apply_model_changes(truth, spec["model_changes"])
    check_block(spec, parameters)  # needs no k_r and q_p, unlike the analytic target
    with pytest.raises(ValueError, match="need k_r"):
        check_block({**spec, "target": "analytic"}, parameters)
    parameters["model"]["thermo_variable"] = "entropy"
    with pytest.raises(ValueError, match="buoyancy-form"):
        check_block(spec, parameters)

    path = tmp_path / "spec.cfg"
    for text, match in (("block: neuralthreewayphysics\ntarget: saved\n", "target must be one of"),
                        ("block: neural_hamiltonian\ntarget: truth\n", "target: truth fits the moist physics"),
                        ("block: neuralthreewayphysics\ntarget: truth\nreference_rates: {k_r: 1.0}\n", "reference_rates")):
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            load_pretrain_spec(path)
    path.write_text("block: neuralthreewayphysics\n", encoding="utf-8")
    assert load_pretrain_spec(path)["target"] == "analytic"


def test_target_changes(tmp_path):
    """target_changes turn the truth cfg into the model whose physics stage is fitted; the truth itself is untouched."""
    truth = load_yaml(PROJECT_ROOT / "cfg" / "mtswe-h1-threewaymetric.cfg")
    run = {"run_name": "run", "parameters": truth}
    fast = load_yaml(PROJECT_ROOT / "cfg" / "mtswe-h1-physics.cfg")
    changes = {"overrides": {"model.metric_bracket": "none", "model.forcing_terms": fast["model"]["forcing_terms"],
                             **{f"timestepping.{key}": fast["timestepping"][key]
                                for key in ("termlist", "timestepper_list", "subcycle_list")}},
               "blocks": {"threewayphysics": fast["threewayphysics"]}}
    path = tmp_path / "spec.cfg"
    dump_yaml({"block": "neuralthreewayphysics", "target": "truth", "target_changes": changes}, path)
    parameters = stage_parameters(load_pretrain_spec(path), run)
    assert physics_stage_substeps(parameters) == (6, 7) and physics_stage_substeps(truth) == (6, 8)
    assert parameters["threewayphysics"] == fast["threewayphysics"] and "threewayphysics" not in truth
    # without changes it is the truth's cfg
    dump_yaml({"block": "neuralthreewayphysics", "target": "truth"}, path)
    assert stage_parameters(load_pretrain_spec(path), run) == truth

    dump_yaml({"block": "neuralthreewayphysics", "target_changes": changes}, path)
    with pytest.raises(ValueError, match="need target: truth"):
        load_pretrain_spec(path)
    other = {"target_changes": {"overrides": {"model.type": "metriplectic", "model.poisson_bracket": "lp"}}}
    with pytest.raises(ValueError, match="target_changes on run"):
        stage_parameters(other, run)


def test_truth_outputs():
    """All saved outputs by default, and only those that exist."""
    run = {"run_name": "run", "parameters": {"timestepping": {"num_steps": 6}, "output": {"output_freq": 2}}}
    assert truth_outputs({"outputs": None}, run) == [0, 1, 2, 3]
    assert truth_outputs({"outputs": [3]}, run) == [3]
    with pytest.raises(ValueError, match=r"\[0, 3\] for run"):
        truth_outputs({"outputs": [4]}, run)


# ---------------------------------------------------------------------------------------------
# The fit (JAX)
# ---------------------------------------------------------------------------------------------

DT, GAMMA = 0.0137, 1 / 1.4


def synthetic_stage(cells=250, points=4, cloudy=0.3, seed=0):
    """(owner, data, rates) for states with cloudy air near saturation and clear air that is mostly much drier.

    As in the double vortex, the clear air is up to about 0.1 below saturation. The rates are those of one Newton step with
    rain above 0.005; the projection is the identity.
    """
    pytest.importorskip("firedrake")
    pytest.importorskip("jax")
    from dimswe.ml.rates import PhysicsRate, capped_changes, physics_network

    rng, shape = np.random.default_rng(seed), (cells, points)
    h = 1.03 - 0.14 * rng.uniform(size=shape) ** 2
    s = 1.0 + 0.05 * rng.uniform(size=shape) ** 2
    q_sat = np.exp(20 * (1 - s)) / h
    cloud = rng.uniform(size=shape) < cloudy
    qc = np.where(cloud, rng.uniform(0, 0.015, shape), 0.0)
    clear_excess = np.where(rng.uniform(size=shape) < 0.2, np.abs(rng.normal(0, 1e-3, shape)), -rng.exponential(0.03, shape))
    excess = np.where(cloud, rng.normal(0, 5e-4, shape), clear_excess)
    z = np.stack([q_sat + excess, qc, 0 * qc, s, h, q_sat, 0 * h], axis=-1)
    rates = (np.maximum(0, GAMMA * excess / DT), np.maximum(0, -GAMMA * excess / DT), 5.0 * np.maximum(0, qc - 0.005))
    changes = np.stack([h * np.asarray(change) for change in capped_changes(*rates, z[..., 0], qc, DT)], axis=-1)
    network = physics_network("rates", hidden=(16, 16), features="scaled")
    functions = [PhysicsRate(network, k, "rates", 0.1, 1.0, 1.0, 1.0, feature_set="scaled") for k in range(3)]
    owner = SimpleNamespace(network=network, dt=DT, rate_scale=0.1, rate_functions=lambda: functions)
    data = {"points": z, "changes": changes, "weights": np.ones(shape), "projectors": np.eye(points)[None],
            "projector_of": np.zeros(cells, dtype=int)}
    return owner, data, rates


@pytest.mark.jax
def test_loss_of_a_model_that_does_nothing_is_one_per_process():
    """With all rates (almost) zero each relative misfit is 1; a process the truth lacks counts in units of rate_scale."""
    owner, data, _ = synthetic_stage(cells=20)
    theta = np.zeros(owner.network.n_params)
    theta[-3:] = -60.0  # the biases of the last layer: softplus(-60) is about 1e-26
    _, terms = physics_stage_loss(owner, data)
    assert {name: pytest.approx(1.0) for name in ("phase_change", "autoconversion")} == {k: float(v) for k, v in terms(theta).items()}
    data["changes"][..., 1] = 0.0
    assert float(physics_stage_loss(owner, data)[1](theta)["autoconversion"]) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.jax
def test_per_cell_projections_equal_a_shared_one():
    """One projection for all cells is stored once; the loss is the same as with one per cell."""
    owner, data, _ = synthetic_stage(cells=20)
    projector = cell_projectors(np.random.default_rng(1).standard_normal((1, 4, 2)), np.ones((1, 4)))
    theta = owner.network.init_params(0)
    shared = physics_stage_loss(owner, {**data, "projectors": projector})[0](theta)
    # a second, unused projection keeps the loss from sharing the first
    several = physics_stage_loss(owner, {**data, "projectors": np.concatenate([projector, np.eye(4)[None]])})[0](theta)
    assert float(shared) == pytest.approx(float(several), rel=1e-12)
    assert float(shared) != pytest.approx(float(physics_stage_loss(owner, data)[0](theta)), rel=1e-3)


@pytest.mark.jax
def test_fit_does_not_depend_on_the_seed():
    """Every seed learns both processes, where fitting condensation and evaporation separately fails.

    In dry clear air the separate fit has large evaporation rates to match that change nothing.
    """
    import jax
    import jax.numpy as jnp

    owner, data, rates = synthetic_stage()
    loss, terms = physics_stage_loss(owner, data)
    optimizer = {"maxiter": 500, "gtol": 1e-10, "ftol": 1e-12}

    def separate(theta):
        """The misfit of the analytic target: each rate by itself, before the caps."""
        z = jnp.asarray(data["points"])
        models = [jax.vmap(jax.vmap(rate, in_axes=(0, None)), in_axes=(0, None))(z, theta) for rate in owner.rate_functions()]
        return sum(jnp.mean(((model - rate) / owner.rate_scale) ** 2) for model, rate in zip(models, rates))

    errors = {}
    for name, function in (("truth", loss), ("separate", separate)):
        errors[name] = []
        for seed in range(3):
            theta = fit(function, terms, owner.network.init_params(seed), optimizer)["theta"]
            errors[name].append(max(float(value) ** 0.5 for value in terms(theta).values()))
    print(errors)
    assert max(errors["truth"]) < 0.05
    assert min(errors["separate"]) > 0.3


@pytest.mark.jax
def test_fit_without_cloud_is_rejected():
    """With no cloud anywhere and E > C at the start nothing depends on the weights: say so instead of returning them."""
    owner, data, _ = synthetic_stage(cells=20, cloudy=0.0)
    theta = owner.network.init_params(0).copy()
    theta[-3:] = [-5.0, 5.0, 0.0]  # little condensation, much evaporation
    with pytest.raises(ValueError, match="use truth outputs with cloud"):
        fit(*physics_stage_loss(owner, data), theta, {"maxiter": 5, "gtol": 1e-10, "ftol": 1e-12})
