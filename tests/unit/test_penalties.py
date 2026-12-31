"""Tests for the black box's network, its offline fit and its penalties, without a model.

- The penalties section and its checks against a spec and a truth cfg; the defects: pure Python and NumPy.
- The network of free sources, the fit's loss and the penalties on synthetic states: JAX only.

In a model: tests/unit/test_black_box_physics.py, and a whole workflow in tests/integration/test_black_box_workflow.py.
"""

import copy
from types import SimpleNamespace

import numpy as np
import pytest

from workflows.common import PROJECT_ROOT, dump_yaml, load_yaml
from workflows.learned import active_learned_blocks, add_weights_term, apply_model_changes, coefficient_sections
from workflows.optimize_params import check_spec_against_truth, load_spec
from workflows.penalties import PENALTIES, check_penalties, normalize_penalties, source_defects
from workflows.physics_stage import cell_projectors
from workflows.pretrain_nn import check_block, load_pretrain_spec

EXAMPLES = PROJECT_ROOT / "workflows" / "examples"
L, G = 0.01, 1.0


def truth_cfg():
    """The truth cfg of the examples (cfg/mtswe-h1-physics.cfg)."""
    return load_yaml(PROJECT_ROOT / "cfg" / "mtswe-h1-physics.cfg")


# ---------------------------------------------------------------------------------------------
# Specs (pure Python)
# ---------------------------------------------------------------------------------------------

def test_penalties_section():
    """Defaults, and None without a section, which is different from a section with all strengths at 0."""
    assert normalize_penalties(None) is None
    assert normalize_penalties({}) == {"sampling": "truth", "water": 0.0, "energy": 0.0, "entropy": 0.0, "outputs": None}
    penalties = normalize_penalties({"water": 1, "energy": 1.0e2, "outputs": [4, 0, 4]})
    assert (penalties["water"], penalties["energy"], penalties["outputs"]) == (1.0, 100.0, [0, 4])


@pytest.mark.parametrize("penalties, match", [
    ([1.0], "must be a mapping"),
    ({"mass": 1.0}, "unknown keys"),
    ({"water": -1.0}, "penalties.water must be a nonnegative"),
    ({"energy": True}, "penalties.energy must be a nonnegative"),
    ({"entropy": float("inf")}, "penalties.entropy must be a nonnegative"),
    ({"sampling": "everywhere"}, "penalties.sampling must be one of"),
    ({"outputs": []}, "penalties.outputs must be a list"),
    ({"outputs": [-1]}, "penalties.outputs must be a list"),
])
def test_penalties_section_errors(penalties, match):
    """Typing errors are found when the spec is loaded."""
    with pytest.raises(ValueError, match=match):
        normalize_penalties(penalties)


def test_example_specs():
    """The examples pass every check against their truth cfg, and the black box is an active learned component."""
    spec = load_spec(EXAMPLES / "optimize_black_box.cfg")
    check_spec_against_truth(spec, truth_cfg())
    model = apply_model_changes(truth_cfg(), spec["model_changes"])
    assert active_learned_blocks(model) == ["blackboxphysics"]
    assert "blackboxphysics" in coefficient_sections(model)
    pretrain = load_pretrain_spec(EXAMPLES / "pretrain_black_box.cfg")
    check_block(pretrain, apply_model_changes(truth_cfg(), pretrain["model_changes"]))
    # the weights of the fit are for the network that is trained
    fitted, trained = (changes["model_changes"]["blocks"]["blackboxphysics"] for changes in (pretrain, spec))
    assert {**fitted, "weights_file": None} == {**trained, "weights_file": None}


def test_penalties_need_a_trained_black_box():
    """Penalties without a black box, with a fixed one, or with free thermodynamics are refused, as are missing outputs."""
    spec, truth = load_spec(EXAMPLES / "optimize_black_box.cfg"), truth_cfg()

    def changed(**changes):
        """The example spec with some entries replaced."""
        return {**copy.deepcopy(spec), **changes}

    with pytest.raises(ValueError, match="penalties are for blackboxphysics"):
        check_spec_against_truth({**load_spec(EXAMPLES / "optimize_nn_physics.cfg"), "penalties": spec["penalties"]}, truth)
    with pytest.raises(ValueError, match="need a trained blackboxphysics"):
        check_spec_against_truth(changed(networks={"blackboxphysics": {"fixed": True, "scale": 1.0}}), truth)
    free = {"thermodynamics.L": {"initial": 0.01, "bounds": None, "scale": None, "fixed": False}}
    with pytest.raises(ValueError, match="cannot be optimized"):
        check_spec_against_truth(changed(parameters=free), truth)
    outputs = {**spec["penalties"], "outputs": [0, 10**6]}
    with pytest.raises(ValueError, match="penalties.outputs must lie in"):
        check_spec_against_truth(changed(penalties=outputs), truth)


def test_trajectory_penalties_need_a_first_order_method():
    """Along the trajectory there are no Hessian-vector products; inactive penalties do not mind."""
    spec, truth = load_spec(EXAMPLES / "optimize_black_box.cfg"), truth_cfg()
    along = {**spec["penalties"], "sampling": "trajectory"}

    def with_optimizer(penalties=along, **optimizer):
        """The example with other penalties and optimizer entries."""
        return {**copy.deepcopy(spec), "penalties": penalties, "optimizer": {**spec["optimizer"], **optimizer}}

    check_spec_against_truth(with_optimizer(), truth)
    for optimizer in ({"method": "trust-ncg"}, {"method": "Newton-CG", "use_hessp": True},
                      {"stages": [{"method": "L-BFGS-B"}, {"method": "trust-ncg"}]}):
        with pytest.raises(ValueError, match="no Hessian-vector products"):
            check_penalties(with_optimizer(**optimizer), truth, apply_model_changes(truth, spec["model_changes"]))
    for penalties in (spec["penalties"], {**along, **dict.fromkeys(PENALTIES, 0.0)}):
        check_penalties(with_optimizer(penalties, method="trust-ncg"), truth, apply_model_changes(truth, spec["model_changes"]))


def test_pretraining_a_black_box_needs_a_physics_stage(tmp_path):
    """There is no analytic target for free sources, and no entropy form."""
    path = tmp_path / "spec.cfg"
    path.write_text("block: blackboxphysics\n", encoding="utf-8")
    with pytest.raises(ValueError, match="fitted with target: truth"):
        load_pretrain_spec(path)
    dump_yaml({"block": "blackboxphysics", "target": "truth"}, path)
    model = truth_cfg()
    model["model"].update(forcing_terms=["blackboxphysics"], thermo_variable="entropy")
    model["blackboxphysics"] = {}
    with pytest.raises(ValueError, match="buoyancy form"):
        check_block(load_pretrain_spec(path), model)


def test_source_defects():
    """Sources of a phase change with rain have no defect; the wrong sign of the buoyancy source has one in energy."""
    varpi, condensed, rain = 0.5, 2.0, 0.3
    sources = [-L / varpi * condensed, -condensed, condensed - rain, rain]
    water, energy, sigma = source_defects(sources, varpi, L, eta_theta=1.0, eta_q=-0.025)
    assert water == pytest.approx(0.0) and energy == pytest.approx(0.0)
    assert sigma == pytest.approx(-0.04 + 0.05)
    sources[0] *= -1
    assert source_defects(sources, varpi, L, 1.0, -0.025)[1] == pytest.approx(2 * L * condensed)
    sources[2] += 0.1
    assert source_defects(sources, varpi, L, 1.0, -0.025)[0] == pytest.approx(0.1)


def test_weights_term():
    """A term in part of the vector adds to value, gradient and Hessian; terms can be stacked."""
    problem = SimpleNamespace(full_fun=lambda x: float(x @ x), full_jac=lambda x: 2 * x, full_hessp=lambda x, v: 2 * v)
    for mask in ([False, True, True], [True, False, False]):
        add_weights_term(problem, mask, lambda t: float(np.sum(t ** 3)), lambda t: 3 * t ** 2, lambda t, v: 6 * t * v)
    x, v = np.array([1.0, 2.0, 3.0]), np.array([1.0, -1.0, 0.5])
    assert problem.full_fun(x) == pytest.approx(14.0 + 36.0)
    assert np.allclose(problem.full_jac(x), 2 * x + 3 * x ** 2)
    assert np.allclose(problem.full_hessp(x, v), 2 * v + 6 * x * v)


# ---------------------------------------------------------------------------------------------
# Network, fit and penalties (JAX)
# ---------------------------------------------------------------------------------------------

class SerialComm:
    """A communicator of one rank."""

    def allreduce(self, value):
        """The value itself."""
        return value


def synthetic(cells=40, points=4, seed=0):
    """(owner, data): a black box, and states with the sources of a finite-rate phase change with rain.

    The projection of the water variables is the identity.
    """
    pytest.importorskip("firedrake")
    pytest.importorskip("jax")
    from dimswe.ml.sources import SOURCE_NAMES, PhysicsSource, source_network
    from dimswe.thermodynamics import DimsweEntropy

    rng, shape = np.random.default_rng(seed), (cells, points)
    h, s = 1.0 + 0.05 * rng.standard_normal(shape), 1.0 + 0.02 * rng.standard_normal(shape)
    q_sat = np.exp(20 * (1 - s)) / h
    excess, qc = 1.0e-3 * rng.standard_normal(shape), rng.uniform(0.0, 0.015, shape)
    z = np.stack([q_sat + excess, qc, 0.1 * qc, s, h, q_sat, 0 * h], axis=-1)
    condensed, rain = 5.0 * excess, 5.0 * np.maximum(0.0, qc - 0.005)
    changes = h[..., None] * np.stack([-L / (h / 2) * condensed, -condensed, condensed - rain, rain], axis=-1)
    network = source_network(hidden=(8,))
    functions = {name: PhysicsSource(network, k, 0.002 if name == "S" else 0.1, 1.0, 1.0, G) for k, name in enumerate(SOURCE_NAMES)}
    owner = SimpleNamespace(network=network, output_functions=lambda: functions,
                            thermodynamics=SimpleNamespace(entropy=DimsweEntropy(g=G, q0=1.0, H0=1.0, L=L)))
    return owner, {"points": z, "changes": changes, "weights": rng.uniform(0.5, 1.5, shape), "projectors": np.eye(points)[None],
                   "projector_of": np.zeros(cells, dtype=int)}


@pytest.mark.jax
def test_untrained_black_box_does_nothing():
    """All sources are zero at first, but not their gradient, so training can start."""
    import jax

    from workflows.pretrain_nn import black_box_loss

    owner, data = synthetic()
    theta = owner.network.init_params(0)
    assert all(float(source(data["points"][0, 0], theta)) == 0.0 for source in owner.output_functions().values())
    loss, terms = black_box_loss(owner, data)
    assert {name: float(value) for name, value in terms(theta).items()} == {name: pytest.approx(1.0) for name in ("S", "Qv", "Qc", "Qr")}
    assert float(np.linalg.norm(jax.grad(loss)(theta))) > 0


@pytest.mark.jax
def test_source_checks_its_network():
    """A network of the rates (three outputs), or of other features, is refused."""
    synthetic()
    from dimswe.ml.rates import physics_network
    from dimswe.ml.sources import PhysicsSource, source_network

    with pytest.raises(ValueError, match="4 outputs"):
        PhysicsSource(physics_network("rates", features="scaled"), 0, 0.1, 1.0, 1.0, 1.0)
    with pytest.raises(ValueError, match="input scaling"):
        PhysicsSource(source_network(features="plain"), 0, 0.1, 1.0, 1.0, 1.0)
    with pytest.raises(ValueError, match="component"):
        PhysicsSource(source_network(), 4, 0.1, 1.0, 1.0, 1.0)


@pytest.mark.jax
def test_buoyancy_source_is_averaged_at_shared_nodes():
    """The fit compares the average over the cells of a node, weighted by volume; the numbers of the nodes do not matter."""
    from workflows.pretrain_nn import thermo_projection

    synthetic()
    # three cells of two points in a row, each sharing a point with the next
    data = {"thermo_nodes": np.array([[7, 100], [100, 3], [3, 50]]), "weights": np.array([[1.0, 1.0], [3.0, 1.0], [1.0, 2.0]])}
    values = np.array([[1.0, 4.0], [8.0, 2.0], [6.0, 5.0]])
    assert np.allclose(thermo_projection(data)(values), [[1.0, 7.0], [7.0, 4.0], [4.0, 5.0]])
    # without shared nodes S is projected like the water variables
    projector = cell_projectors(np.random.default_rng(1).standard_normal((1, 2, 1)), np.ones((1, 2)))
    cellwise = {"projectors": projector, "projector_of": np.zeros(3, dtype=int)}
    assert np.allclose(thermo_projection(cellwise)(values), (projector @ values[..., None])[..., 0])


@pytest.mark.jax
def test_penalties_vanish_for_conserving_sources(monkeypatch):
    """The truth's own sources have no defect in water and energy, and none in entropy (they relax to saturation)."""
    from workflows.penalties import SourcePenalties

    owner, data = synthetic()
    per_mass = data["changes"] / data["points"][..., 4:5]
    table = {name: per_mass[..., k].reshape(-1) for k, name in enumerate(owner.output_functions())}

    def exact(name):
        """The truth's source at a point, found by the point's own values."""
        import jax.numpy as jnp

        points, values = jnp.asarray(data["points"].reshape(-1, 7)), jnp.asarray(table[name])
        return lambda z, theta: values[jnp.argmin(jnp.sum((points - z) ** 2, axis=1))]

    owner.output_functions = lambda: {name: exact(name) for name in table}
    penalties = SourcePenalties(owner, data, dict.fromkeys(PENALTIES, 1.0), SerialComm())
    report = penalties.report(np.zeros(1))
    assert report["value"] < 1e-24 and max(report["relative_defects"].values()) < 1e-12
    assert report["negative_entropy_fraction"] == 0.0
    volume = np.sum(data["weights"])
    assert penalties.sizes["water"] == pytest.approx(np.sqrt(np.sum(data["weights"] * data["changes"][..., 1] ** 2) / volume))
    assert penalties.sizes["energy"] == pytest.approx(L * penalties.sizes["water"])


@pytest.mark.jax
def test_a_defect_of_one_hundred_per_cent_counts_one_half():
    """A black box whose only source is one of vapour, as large as the truth's, has 100 % defects in water and energy."""
    from workflows.penalties import SourcePenalties

    owner, data = synthetic()
    size = np.sqrt(np.sum(data["weights"] * data["changes"][..., 1] ** 2) / np.sum(data["weights"]))
    owner.output_functions = lambda: {name: (lambda z, theta, on=(name == "Qv"): on * size / z[4]) for name in ("S", "Qv", "Qc", "Qr")}
    for name in ("water", "energy"):
        penalties = SourcePenalties(owner, data, {**dict.fromkeys(PENALTIES, 0.0), name: 1.0}, SerialComm())
        assert penalties.value(np.zeros(1)) == pytest.approx(0.5)
    # vapour from nothing has negative η_q: the entropy falls everywhere
    assert penalties.report(np.zeros(1))["negative_entropy_fraction"] == pytest.approx(1.0)


@pytest.mark.jax
def test_derivatives_of_the_penalties():
    """Gradient and Hessian products agree with central differences; without strengths the penalty is not active."""
    from workflows.penalties import SourcePenalties

    owner, data = synthetic()
    penalties = SourcePenalties(owner, data, {"water": 1.0, "energy": 0.3, "entropy": 0.1}, SerialComm())
    rng = np.random.default_rng(3)
    theta = owner.network.init_params(0) + 0.1 * rng.standard_normal(owner.network.n_params)
    direction, eps = rng.standard_normal(theta.size), 1.0e-5
    assert penalties.active and penalties.value(theta) > 0
    slope = (penalties.value(theta + eps * direction) - penalties.value(theta - eps * direction)) / (2 * eps)
    assert penalties.gradient(theta) @ direction == pytest.approx(slope, rel=1e-6)
    # without the entropy penalty, whose second derivative jumps at σ = 0
    smooth = SourcePenalties(owner, data, {"water": 1.0, "energy": 0.3, "entropy": 0.0}, SerialComm())
    curvature = (smooth.gradient(theta + eps * direction) - smooth.gradient(theta - eps * direction)) / (2 * eps)
    assert np.allclose(smooth.hessp(theta, direction), curvature, rtol=1e-5, atol=1e-6 * np.max(np.abs(curvature)))
    assert not SourcePenalties(owner, data, dict.fromkeys(PENALTIES, 0.0), SerialComm()).active


@pytest.mark.jax
def test_penalties_need_a_truth_with_phase_change():
    """Without any change of vapour the defects have no size to be compared with."""
    from workflows.penalties import SourcePenalties

    owner, data = synthetic()
    with pytest.raises(ValueError, match="does not change the vapour"):
        SourcePenalties(owner, {**data, "changes": 0 * data["changes"]}, dict.fromkeys(PENALTIES, 1.0), SerialComm())


@pytest.mark.jax
def test_penalties_reduce_the_defects_of_a_fit():
    """Fitted to noisy sources, the black box conserves better with a penalty, at a moderately larger misfit."""
    import scipy.optimize

    from workflows.penalties import SourcePenalties
    from workflows.pretrain_nn import black_box_loss

    import jax

    owner, data = synthetic(cells=60)
    noise = np.random.default_rng(4).standard_normal(data["changes"].shape)
    data["changes"] = data["changes"] + 0.3 * np.sqrt(np.mean(data["changes"] ** 2, axis=(0, 1))) * noise
    loss, _ = black_box_loss(owner, data)
    misfit = jax.jit(jax.value_and_grad(loss))
    defects, misfits = [], []
    for strength in (0.0, 1.0e2):
        penalties = SourcePenalties(owner, data, {"water": strength, "energy": strength, "entropy": 0.0}, SerialComm())

        def total(theta):
            """Misfit plus penalty, with the gradient."""
            value, gradient = misfit(theta)
            return float(value) + penalties.value(theta), np.asarray(gradient, dtype=float) + penalties.gradient(theta)

        theta = scipy.optimize.minimize(total, owner.network.init_params(0), jac=True, method="L-BFGS-B",
                                        options={"maxiter": 200}).x
        defects.append(penalties.report(theta)["relative_defects"])
        misfits.append(float(loss(theta)))
    print(defects, misfits)
    assert max(defects[1][name] / defects[0][name] for name in ("water", "energy")) < 0.5
    assert misfits[1] < 1.5 * misfits[0]
