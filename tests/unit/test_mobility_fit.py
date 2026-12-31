"""The offline fit of the learned mobility of ``threewaymetric`` (pretrain_nn, block threewaymetric, target: truth).

- The spec and its checks: pure Python.
- The phase-change stage on arrays (dimswe.ml.metric_stage) and the fit, on synthetic states: JAX only (the dimswe package
  imports Firedrake, so skipped without it).

That the stage equals the model's own is in tests/unit/test_threewaymetric_learned.py, and a whole run of pretrain_nn in
tests/integration/test_learned_workflow_end_to_end.py.
"""

import copy
from types import SimpleNamespace

import numpy as np
import pytest

from workflows.common import PROJECT_ROOT, dump_yaml, load_yaml
from workflows.learned import apply_model_changes
from workflows.physics_stage import physics_stage_method
from workflows.pretrain_nn import check_block, check_pretrain_runs, fit, load_pretrain_spec, mobility_loss, mobility_report

EXAMPLE = PROJECT_ROOT / "workflows" / "examples" / "pretrain_nn_mobility.cfg"
DT = 0.0137


# ---------------------------------------------------------------------------------------------
# The spec (pure Python)
# ---------------------------------------------------------------------------------------------

def truth_run(name="run", **changes):
    """A truth run of the H1 fast limit, with changes {block: {key: value}}."""
    parameters = load_yaml(PROJECT_ROOT / "cfg" / "mtswe-h1-physics.cfg")
    for block, values in changes.items():
        parameters[block].update(values)
    return {"run_name": name, "parameters": parameters}


def test_spec(tmp_path):
    """The example passes its checks; a mobility has no analytic target, no entropy form and no learned energy."""
    spec = load_pretrain_spec(EXAMPLE)
    run = truth_run(output={"output_freq": 1})
    check_pretrain_runs(spec, [run])
    parameters = apply_model_changes(run["parameters"], spec["model_changes"])
    assert physics_stage_method(parameters) == ("SSPRK33", 3)

    entropy = copy.deepcopy(parameters)
    entropy["model"]["thermo_variable"] = "entropy"
    with pytest.raises(ValueError, match="fitted in buoyancy form"):
        check_block(spec, entropy)
    learned = copy.deepcopy(parameters)
    learned["model"]["hamiltonian"] = "mtswe-nn"
    learned["neural_hamiltonian"] = {"architecture": "residual"}
    with pytest.raises(ValueError, match="with the analytic energy"):
        check_block(spec, learned)
    analytic = copy.deepcopy(parameters)
    del analytic["threewaymetric"]["networks"]
    with pytest.raises(ValueError, match="not active"):
        check_block(spec, analytic)

    dump_yaml({"block": "threewaymetric"}, tmp_path / "spec.cfg")
    with pytest.raises(ValueError, match="threewaymetric is fitted with target: truth"):
        load_pretrain_spec(tmp_path / "spec.cfg")


def test_runs_must_share_the_coefficients_and_the_time_step():
    """The stage runs with one set of coefficients, so runs whose models differ in them are refused."""
    spec = load_pretrain_spec(EXAMPLE)
    output = {"output_freq": 1}
    check_pretrain_runs(spec, [truth_run("a", output=output), truth_run("b", output=output)])
    for changes, match in (({"thermodynamics": {"L": 0.02}}, "'a' and 'b' differ in thermodynamics"),
                           ({"timestepping": {"dt": 1.0e-3}}, "differ in timestepping")):
        with pytest.raises(ValueError, match=match):
            check_pretrain_runs(spec, [truth_run("a", output=output), truth_run("b", output=output, **changes)])


# ---------------------------------------------------------------------------------------------
# The stage on arrays, and the fit (JAX)
# ---------------------------------------------------------------------------------------------

def synthetic_bracket(mode="rates", **block):
    """The bracket with a mobility network, without a mesh."""
    pytest.importorskip("firedrake")
    pytest.importorskip("jax")
    from dimswe.metric_brackets import ThreeWayMetricBracket
    from dimswe.ml.mobilities import REACTION_NAMES, MobilityFactor, mobility_network
    from dimswe.thermodynamics import DimsweEntropy

    entropy = DimsweEntropy(g=1.0, q0=1.0, H0=1.0, L=0.01)
    thermodynamics = SimpleNamespace(moist=True, entropy=entropy, q0=1.0, entropy_for=lambda coeff=None: entropy,
                                     latent_energy=lambda coeff=None: entropy.L)
    settings = {"k_cv": 97.2, "k_r": 5.0, "q_p": 0.005, **block}
    bracket = ThreeWayMetricBracket({"threewaymetric": settings}, None, SimpleNamespace(entropy_name="S"), None, thermodynamics,
                                    None)
    bracket.network = mobility_network(mode, hidden=(16, 16))
    bracket.mobility_factors = {name: MobilityFactor(bracket.network, k, mode, 1.0, 1.0, 1.0)
                                for k, name in enumerate(REACTION_NAMES)}
    bracket.hamiltonian_aux_names = lambda: []
    return bracket


def synthetic_states(cells=200, points=4, seed=0):
    """Features (cells, points, 7) of cloudy air near saturation and of clear, mostly drier air, with some rain."""
    rng, shape = np.random.default_rng(seed), (cells, points)
    h = 1.03 - 0.14 * rng.uniform(size=shape) ** 2
    s = 1.0 + 0.05 * rng.uniform(size=shape) ** 2
    b = 0.05 * rng.uniform(size=shape)
    q_sat = np.exp(20 * (1 - s)) / (h + 2 * b)
    cloud = rng.uniform(size=shape) < 0.4
    qc = np.where(cloud, rng.uniform(0, 0.015, shape), 0.0)
    excess = np.where(cloud, rng.normal(0, 2e-3, shape), -rng.exponential(0.03, shape))
    return np.stack([q_sat + excess, qc, np.where(cloud, 0.004, 0.0), s, h, q_sat, b], axis=-1)


def model_parameters(substeps=3):
    """What the fit reads from the model's cfg."""
    return {"timestepping": {"method": "LieSplit", "dt": DT, "termlist": [["model"], ["threewaymetric"]],
                             "timestepper_list": ["RK4", "SSPRK33"], "subcycle_list": [2, substeps]}}


def fit_data(bracket, z, theta):
    """The data of a fit whose truth is the bracket with the weights theta; every point is a cell's own value."""
    from dimswe.ml.metric_stage import MetricStage
    from dimswe.rk_tableaux import EXPLICIT_TABLEAUX

    h, b = z[..., 4], z[..., 6]
    start = {"S": h * z[..., 3], "Qv": h * z[..., 0], "Qc": h * z[..., 1], "Qr": h * z[..., 2]}
    stage = MetricStage(bracket, EXPLICIT_TABLEAUX["SSPRK33"], 3, DT, lambda f: f, lambda f: f, projected_B_S=False)
    end = {name: np.asarray(values) for name, values in stage.run(start, h, b, theta).items()}
    points = z.shape[1]
    changes = np.stack([(start["Qv"] - end["Qv"]) / DT, (end["Qr"] - start["Qr"]) / DT], axis=-1)
    return {"points": z, "changes": changes, "weights": np.ones(h.shape), "projectors": np.eye(points)[None],
            "projector_of": np.zeros(len(z), dtype=int)}, start, end


def constant_factors(network, value):
    """Weights that make both factors of a residual network the constant value."""
    theta = np.zeros(network.n_params)
    theta[-2:] = np.log(value)  # the biases of the last layer
    return theta


@pytest.mark.jax
def test_thermodynamics_on_jax_arrays_equals_numpy():
    """The elementary functions of the thermodynamics give the same on both kinds of arrays."""
    pytest.importorskip("firedrake")
    from dimswe.ml.jax_setup import import_jax

    jax = import_jax()  # double precision
    import jax.numpy as jnp

    from dimswe.thermodynamics import DimsweEntropy, IdealGasEntropy, math_for, mobility_switch

    qv, qc, _, s, h, q_sat, b = np.moveaxis(synthetic_states(cells=20), -1, 0)
    for entropy in (DimsweEntropy(g=1.0, q0=1.0, H0=1.0, L=0.01), IdealGasEntropy(c=1.0, L=0.01, R_v=0.001, q_star=1.0)):
        for function, values in ((entropy.qsat, (s, h / 2 + b)), (entropy.eta_theta, (s,)), (entropy.eta, (s, qv))):
            np.testing.assert_allclose(function(*map(jnp.asarray, values)), function(*values), rtol=1e-13)
    for kind in ("rational", "tanh"):
        np.testing.assert_allclose(mobility_switch(*map(jnp.asarray, (qv, q_sat, qc)), 5e-5, kind),
                                   mobility_switch(qv, q_sat, qc, 5e-5, kind), rtol=1e-12)
    jax_math = math_for(jnp.ones(2))
    assert jax_math.where_lt(jnp.array([0.0, 2.0]), 1.0, 3.0, 4.0).tolist() == [3.0, 4.0]
    # traced values are recognized too
    assert jax.grad(lambda x: math_for(x).exp(x))(0.0) == 1.0


@pytest.mark.jax
def test_stage_keeps_water_and_energy_and_produces_entropy():
    """For random weights, with rain evaporation: at fixed depth the energy of the stage is B_S S - L Qv."""
    bracket = synthetic_bracket(k_rv=20.0)
    z = synthetic_states()
    theta = bracket.network.init_params(1)
    _, start, end = fit_data(bracket, z, theta)
    change = {name: end[name] - start[name] for name in start}
    assert np.max(np.abs(change["Qv"])) > 1e-4 and np.max(change["Qr"]) > 1e-5 and np.min(change["Qr"]) < -1e-6
    np.testing.assert_allclose(change["Qv"] + change["Qc"] + change["Qr"], 0.0, atol=1e-15)
    h, b = z[..., 4], z[..., 6]
    np.testing.assert_allclose((h / 2 + b) * change["S"] - 0.01 * change["Qv"], 0.0, atol=1e-15)
    entropy = bracket.thermodynamics.entropy
    produced = h * (entropy.eta(end["S"] / h, end["Qv"] / h) - entropy.eta(start["S"] / h, start["Qv"] / h))
    assert np.min(produced) > -1e-15 and np.max(produced) > 0


@pytest.mark.jax
def test_same_physics_has_no_misfit_and_no_physics_has_one():
    """The terms are relative: 0 for the truth's weights, 1 for a mobility close to zero."""
    bracket = synthetic_bracket("residual")
    theta = constant_factors(bracket.network, 0.6)
    data, _, _ = fit_data(bracket, synthetic_states(cells=50), theta)
    loss, terms = mobility_loss(bracket, data, model_parameters())
    assert float(loss(theta)) < 1e-24  # round-off, squared
    nothing = terms(constant_factors(bracket.network, 1e-12))
    assert float(nothing["phase_change"]) == pytest.approx(1.0)
    # two substeps instead of three are another model
    assert float(mobility_loss(bracket, data, model_parameters(substeps=2))[0](theta)) > 1e-10
    with pytest.raises(ValueError, match="changes no vapour"):
        mobility_loss(bracket, {**data, "changes": 0 * data["changes"]}, model_parameters())


@pytest.mark.jax
@pytest.mark.parametrize("k_rv", [0.0, 20.0])
def test_rain_counts_only_if_it_evaporates(k_rv):
    """Without rain evaporation the network cannot make rain, so a truth with other rain does not change the loss."""
    bracket = synthetic_bracket("residual", k_rv=k_rv)
    theta = constant_factors(bracket.network, 1.0)
    data, _, _ = fit_data(bracket, synthetic_states(cells=50), theta)
    data["changes"][..., 1] *= 2.0
    loss, terms = mobility_loss(bracket, data, model_parameters())
    assert float(terms(theta)["rain"]) == pytest.approx(0.25)
    assert float(loss(theta)) == pytest.approx(0.25 if k_rv else 0.0, abs=1e-12)


@pytest.mark.jax
def test_report_of_the_factors():
    """The range of the factors where the reactions act, and the time-step rule at the largest one."""
    bracket = synthetic_bracket("residual", k_rv=20.0)
    bracket.time_step_ratio = 0.5
    theta = constant_factors(bracket.network, 3.0)
    data = {"points": synthetic_states(cells=20)}
    report = mobility_report(bracket, data, theta)
    assert report["cv"] == report["rv"] == {"min": pytest.approx(3.0), "max": pytest.approx(3.0)}
    assert report["time_step_ratio"] == pytest.approx(1.5)
    bracket.time_step_ratio = None
    assert mobility_report(bracket, data, theta)["time_step_ratio"] is None


@pytest.mark.jax
def test_unstable_fit_is_an_error():
    """A loss that is not finite in the end stops the fit instead of returning weights."""
    pytest.importorskip("firedrake")
    pytest.importorskip("jax")
    import jax.numpy as jnp

    with pytest.raises(ValueError, match="stage became unstable"):
        fit(lambda theta: jnp.sum(theta) + jnp.nan, lambda theta: {}, np.ones(2), {"maxiter": 2, "gtol": 1e-8, "ftol": 1e-8})


@pytest.mark.jax
def test_fit_recovers_the_truths_mobility():
    """From random weights, with a wrong rate: the truth has 60 % of the model's k_cv. Every seed finds its physics."""
    truth = synthetic_bracket("residual")
    data, _, _ = fit_data(truth, synthetic_states(), constant_factors(truth.network, 0.6))
    bracket = synthetic_bracket("rates")
    loss, terms = mobility_loss(bracket, data, model_parameters())
    errors = []
    for seed in range(2):
        report = fit(loss, terms, bracket.network.init_params(seed), {"maxiter": 300, "gtol": 1e-10, "ftol": 1e-12})
        errors.append((report["initial_terms"]["phase_change"] ** 0.5, report["final_terms"]["phase_change"] ** 0.5, report["nit"]))
    print(errors)
    assert all(after < 0.02 and after < 0.1 * before for before, after, _ in errors)
