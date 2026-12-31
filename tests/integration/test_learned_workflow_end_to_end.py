"""End-to-end workflow with a learned Hamiltonian (plans/jax-nn-plan.md section 6), on Firedrake main.

A small twin experiment: the truth is tswe-nn (metriplectic CF, tests/mtswe-cf.cfg) with "teacher"
weights (make_teacher_weights: the residual network with a random last layer). Then:

1. optimize_params trains the network from the analytic start (the zero last layer) with
   weight decay and a gradient check: the loss decreases, the weights files and result.yaml
   network entries are written, and optimal.cfg points at the optimal weights;
2. validate reruns the trained model from optimal.cfg's weights;
3. pretrain_nn fits an mlp energy to the analytic hS/2 on the truth states, and learned rates to the
   analytic ones, and to what the truth's own physics did, on the states of moist runs, and a learned
   mobility to the latter;
4. a job whose only parameters are the weights, and a Newton-CG job, which uses
   Hessian-vector products in the weights (plans/jax-nn-plan.md section 8).

Serial, and skipped where learned components are unsupported.
"""

import copy

import numpy as np
import pytest
import yaml

pytest.importorskip("firedrake")

from dimswe.ml.compat import incompatibility_message, learned_components_problems  # noqa: E402

_PROBLEMS = learned_components_problems()
pytestmark = [
    pytest.mark.integration,
    pytest.mark.jax,
    pytest.mark.skipif(bool(_PROBLEMS), reason="learned components unsupported here: "
                       + (incompatibility_message(_PROBLEMS) if _PROBLEMS else "")),
]

NUM_STEPS = 4


@pytest.fixture(scope="module")
def truth_run(tmp_path_factory):
    """A tswe-nn truth run directory (run.cfg + sim.h5) with teacher weights; returns (dir, parameters)."""
    from tests.workflow_runs import make_learned_truth_run

    return make_learned_truth_run(tmp_path_factory.mktemp("learned-workflow"), NUM_STEPS)


def run_main(monkeypatch, module, *argv):
    """Run a workflow module's main with command-line arguments."""
    from tests.workflow_runs import run_workflow_main

    run_workflow_main(monkeypatch, module, *argv)


def test_twin_optimization_and_validation(truth_run, tmp_path, monkeypatch):
    """Train the energy network towards the teacher, then validate the trained model."""
    from workflows import optimize_params, validate
    from workflows.common import dump_yaml, read_csv

    run_dir, _ = truth_run
    spec = {
        "optimization_name": "twin",
        "truth": {"runs": [str(run_dir)]},
        "target": "coeffs",
        "model_changes": {"overrides": {"neural_hamiltonian.weights_file": None}},
        "networks": {"neural_hamiltonian": {}},
        "parameters": {"neural_hamiltonian.residual_scale": {"fixed": True}},
        "window": {"start_index": 0, "num_steps": NUM_STEPS},
        "losses": [{"type": "trajectory", "obs_every": 1}],
        "optimizer": {"maxiter": 5, "gtol": 1.0e-12, "ftol": 1.0e-15, "check_gradient": True,
                      "weight_decay": 1.0e-6},
        "output_root": str(tmp_path / "opt"),
    }
    spec_path = tmp_path / "optimize.cfg"
    dump_yaml(spec, spec_path)
    run_main(monkeypatch, optimize_params, spec_path)

    job_dir = tmp_path / "opt" / "twin" / "truth__trajectory-1"
    result = yaml.safe_load((job_dir / "result.yaml").read_text())
    assert 0 < result["final_loss"] < result["initial_loss"]
    network = result["networks"]["neural_hamiltonian"]
    assert network["free"] and network["change_norm"] > 0
    for key in ("initial_weights_file", "optimal_weights_file"):
        assert str(job_dir / "weights") in network[key]
        assert np.load(network[key])["theta"].size == network["n_params"]
    assert result["parameters"]["neural_hamiltonian.residual_scale"]["true"] == 1.0e-3
    assert result["model_changes"]["overrides"] == {"neural_hamiltonian.weights_file": None}
    assert "network_gradient_norm" in result["initial_gradient"]
    rates = yaml.safe_load((job_dir / "taylor-test.yaml").read_text())["rates"]
    assert abs(rates[-1] - 2.0) < 0.2, rates
    columns = read_csv(job_dir / "history.csv")[0]
    assert "neural_hamiltonian.weights_change" in columns
    optimal = yaml.safe_load((job_dir / "optimal.cfg").read_text())
    assert optimal["neural_hamiltonian"]["weights_file"] == network["optimal_weights_file"]

    run_main(monkeypatch, validate, job_dir, "--no-initial-guess")
    case_dir = job_dir / "validation" / "optimal"
    assert (case_dir / "errors-summary.yaml").exists()
    validation_cfg = yaml.safe_load((case_dir / "run.cfg").read_text())
    assert validation_cfg["neural_hamiltonian"]["weights_file"] == network["optimal_weights_file"]


def test_pretraining_fits_an_mlp_energy(truth_run, tmp_path, monkeypatch):
    """pretrain_nn fits an mlp internal energy to hS/2 and its derivatives on the truth states."""
    from dimswe.ml.networks import load_params
    from workflows import pretrain_nn
    from workflows.common import dump_yaml
    from workflows.learned import apply_model_changes, block_network

    run_dir, parameters = truth_run
    spec = {
        "pretrain_name": "mlp",
        "truth": {"runs": [str(run_dir)]},
        "outputs": [0, 2, NUM_STEPS],
        "model_changes": {"overrides": {"neural_hamiltonian.architecture": "mlp",
                                        "neural_hamiltonian.weights_file": None}},
        "block": "neural_hamiltonian",
        "optimizer": {"maxiter": 50},
        "output_root": str(tmp_path / "pretrain"),
    }
    spec_path = tmp_path / "pretrain.cfg"
    dump_yaml(spec, spec_path)
    run_main(monkeypatch, pretrain_nn, spec_path)

    output = tmp_path / "pretrain" / "mlp"
    report = yaml.safe_load((output / "pretrain.yaml").read_text())
    assert report["n_points"] > 0 and report["final_loss"] < report["initial_loss"]
    network, _ = block_network(apply_model_changes(parameters, spec["model_changes"]), "neural_hamiltonian")
    assert load_params(str(output / "weights.npz"), network).size == network.n_params


def test_pretraining_fits_the_moist_physics_rates(tmp_path, monkeypatch):
    """pretrain_nn fits learned rates with scaled features on all outputs of a moist run (outputs left out).

    The weights then load into the model they were fitted for, but not into one with the plain features.
    """
    from dimswe.ml.networks import load_params
    from tests.workflow_runs import make_tswe_truth_run
    from workflows import pretrain_nn
    from workflows.common import dump_yaml
    from workflows.learned import apply_model_changes, block_network

    run_dir = tmp_path / "moist"
    parameters = make_tswe_truth_run(run_dir, 2, base="tests/mtswe-cf-physics.cfg")
    learned = {"mode": "rates", "features": "scaled", "hidden": [8], "rate_scale": 0.1, "k_r": 5.0, "q_p": 0.005}
    changes = {"overrides": {"model.forcing_terms": ["neuralthreewayphysics"],
                             "timestepping.termlist": [["model"], ["neuralthreewayphysics"]]},
               "blocks": {"neuralthreewayphysics": learned}}
    spec_path = tmp_path / "pretrain.cfg"
    dump_yaml({"pretrain_name": "rates", "truth": {"runs": [str(run_dir)]}, "model_changes": changes,
               "block": "neuralthreewayphysics", "optimizer": {"maxiter": 100},
               "output_root": str(tmp_path / "pretrain")}, spec_path)
    run_main(monkeypatch, pretrain_nn, spec_path)

    output = tmp_path / "pretrain" / "rates"
    report = yaml.safe_load((output / "pretrain.yaml").read_text())
    print(report["initial_loss"], report["final_loss"], report["message"])
    assert report["final_loss"] < 0.5 * report["initial_loss"]
    network, _ = block_network(apply_model_changes(parameters, changes), "neuralthreewayphysics")
    assert load_params(str(output / "weights.npz"), network).size == network.n_params
    learned["features"] = "plain"
    plain, _ = block_network(apply_model_changes(parameters, changes), "neuralthreewayphysics")
    with pytest.raises(ValueError, match="different network"):
        load_params(str(output / "weights.npz"), plain)


def test_pretraining_fits_the_truths_physics_stage(tmp_path, monkeypatch):
    """target: truth fits learned rates to the finite-rate phase change of an H1 run, which has substeps.

    The air starts saturated and without cloud. The run is long enough for the flow to make cloud above the
    low rain threshold set here. With target_changes the same call fits the physics stage of another model, here the fast limit.
    """
    from tests.workflow_runs import make_tswe_truth_run
    from workflows import pretrain_nn
    from workflows.common import dump_yaml, load_yaml

    base = load_yaml("cfg/mtswe-h1-threewaymetric.cfg")
    base["mesh"].update({"nx": 10, "ny": 10})
    # the bracket's time-step rule allows this step with 3 substeps
    base["timestepping"].update({"dt": 1.37e-2, "subcycle_list": [2, 1, 2, 1, 3]})
    base["threewaymetric"].update({"k_r": 5.0, "q_p": 0.001})
    dump_yaml(base, tmp_path / "base.cfg")
    run_dir = tmp_path / "moist"
    make_tswe_truth_run(run_dir, 8, base=str(tmp_path / "base.cfg"))

    spec = {"pretrain_name": "rates", "truth": {"runs": [str(run_dir)]}, "block": "neuralthreewayphysics", "target": "truth",
            "model_changes": {
                "overrides": {"model.metric_bracket": "none",
                              "model.forcing_terms": ["hyperviscosity", "dg1limiter", "positivitylimiter",
                                                      "neuralthreewayphysics"],
                              "timestepping.termlist": [["model"], ["hyperviscosity"], ["dg1limiter"], ["positivitylimiter"],
                                                        ["neuralthreewayphysics"]],
                              "timestepping.timestepper_list": ["RK4", "Euler", "SSPRK43", "Euler", "Euler"],
                              "timestepping.subcycle_list": [2, 1, 2, 1, 1]},
                "blocks": {"neuralthreewayphysics": {"mode": "rates", "features": "scaled", "hidden": [16, 16],
                                                     "rate_scale": 0.1}}},
            "optimizer": {"maxiter": 400, "ftol": 1.0e-12}, "output_root": str(tmp_path / "pretrain")}
    dump_yaml(spec, tmp_path / "pretrain.cfg")
    run_main(monkeypatch, pretrain_nn, tmp_path / "pretrain.cfg")

    report = yaml.safe_load((tmp_path / "pretrain" / "rates" / "pretrain.yaml").read_text())
    print(report["initial_terms"], report["relative_errors"], report["nit"], report["message"])
    assert report["target"] == "truth"
    # 9 saved states of 100 cells with 16 points each
    assert report["n_points"] == 9 * 100 * 16
    assert report["relative_errors"]["phase_change"] < 0.3
    assert report["relative_errors"]["autoconversion"] < 0.3

    # the same fit to the fast limit's formula, from the observed states alone (every fourth step)
    fast = copy.deepcopy(spec["model_changes"])
    fast["overrides"] = {path: [["threewayphysics"] if entry == ["neuralthreewayphysics"] else
                                "threewayphysics" if entry == "neuralthreewayphysics" else entry for entry in value]
                         if isinstance(value, list) else value for path, value in fast["overrides"].items()}
    fast["blocks"] = {"threewayphysics": {"newton_iterations": 3, "k_r": 5.0, "q_p": 0.001}}
    dump_yaml({**spec, "pretrain_name": "formula", "outputs": [0, 4, 8], "target_changes": fast}, tmp_path / "formula.cfg")
    run_main(monkeypatch, pretrain_nn, tmp_path / "formula.cfg")
    formula = yaml.safe_load((tmp_path / "pretrain" / "formula" / "pretrain.yaml").read_text())
    print(formula["relative_errors"])
    assert formula["n_points"] == 3 * 100 * 16
    assert formula["target_changes"]["blocks"] == fast["blocks"]
    assert max(formula["relative_errors"].values()) < 0.3


def test_pretraining_fits_a_learned_mobility(tmp_path, monkeypatch):
    """target: truth fits the mobility of threewaymetric to an H1 run with another rate, and training starts from the fit.

    The truth condenses at 60 % of the model's rate, so the fitted factor is about 0.6. Rain has the truth's coefficients.
    """
    from tests.workflow_runs import make_tswe_truth_run, run_optimization
    from workflows import pretrain_nn
    from workflows.common import dump_yaml, load_yaml

    base = load_yaml("cfg/mtswe-h1-threewaymetric.cfg")
    base["mesh"].update({"nx": 8, "ny": 8})
    base["timestepping"].update({"dt": 1.37e-2, "subcycle_list": [2, 1, 2, 1, 3]})
    base["threewaymetric"].update({"k_cv": 58.3, "k_r": 5.0, "q_p": 0.001})
    dump_yaml(base, tmp_path / "base.cfg")
    run_dir = tmp_path / "moist"
    make_tswe_truth_run(run_dir, 6, base=str(tmp_path / "base.cfg"))

    network = {"mode": "rates", "hidden": [8, 8], "seed": 0}

    def changes(weights_file):
        """The model: a faster phase change with a mobility network."""
        block = {**base["threewaymetric"], "k_cv": 97.2, "networks": {"mobility": {**network, "weights_file": weights_file}}}
        return {"blocks": {"threewaymetric": block}}

    dump_yaml({"pretrain_name": "mobility", "truth": {"runs": [str(run_dir)]}, "block": "threewaymetric", "target": "truth",
               "model_changes": changes(None), "optimizer": {"maxiter": 300, "ftol": 1.0e-12},
               "output_root": str(tmp_path / "pretrain")}, tmp_path / "pretrain.cfg")
    run_main(monkeypatch, pretrain_nn, tmp_path / "pretrain.cfg")
    report = yaml.safe_load((tmp_path / "pretrain" / "mobility" / "pretrain.yaml").read_text())
    print(report["initial_terms"], report["relative_errors"], report["nit"], report["mobility_factors"])
    assert report["relative_errors"]["phase_change"] < 0.05
    assert report["relative_errors"]["rain"] < 0.05
    assert report["mobility_factors"]["time_step_ratio"] < 1.0

    losses = {}
    for name, weights_file in (("random", None), ("fitted", str(tmp_path / "pretrain" / "mobility" / "weights.npz"))):
        (result,) = run_optimization(monkeypatch, tmp_path, {
            "optimization_name": name, "truth": {"runs": [str(run_dir)]}, "target": "coeffs",
            "model_changes": changes(weights_file), "window": {"num_steps": 6}, "losses": [{"type": "trajectory", "obs_every": 1}],
            "optimizer": {"maxiter": 0}}).values()
        losses[name] = result["initial_loss"]
    print(losses)
    assert losses["fitted"] < 0.05 * losses["random"]


def test_weights_only_job(truth_run, tmp_path, monkeypatch):
    """A job with no coefficients at all: the network weights are the whole parameter vector."""
    from workflows import optimize_params
    from workflows.common import dump_yaml

    run_dir, _ = truth_run
    spec = {
        "optimization_name": "weights-only",
        "truth": {"runs": [str(run_dir)]},
        "target": "coeffs",
        "model_changes": {"overrides": {"neural_hamiltonian.weights_file": None}},
        "window": {"start_index": 0, "num_steps": NUM_STEPS},
        "losses": [{"type": "final"}],
        "optimizer": {"maxiter": 2},
        "output_root": str(tmp_path / "opt"),
    }
    spec_path = tmp_path / "optimize.cfg"
    dump_yaml(spec, spec_path)
    run_main(monkeypatch, optimize_params, spec_path)

    result = yaml.safe_load((tmp_path / "opt" / "weights-only" / "truth__final" / "result.yaml").read_text())
    assert result["parameters"] == {}
    assert result["networks"]["neural_hamiltonian"]["free"]
    assert result["final_loss"] <= result["initial_loss"]


def test_second_order_job_with_network_weights(truth_run, tmp_path, monkeypatch):
    """A Newton-CG job on the twin: Hessian-vector products in the network weights are used."""
    from workflows import optimize_params
    from workflows.common import dump_yaml

    run_dir, _ = truth_run
    spec = {
        "optimization_name": "newton",
        "truth": {"runs": [str(run_dir)]},
        "target": "coeffs",
        "model_changes": {"overrides": {"neural_hamiltonian.weights_file": None}},
        "window": {"start_index": 0, "num_steps": NUM_STEPS},
        "losses": [{"type": "final"}],
        "optimizer": {"method": "Newton-CG", "use_bounds": False, "maxiter": 2},
        "output_root": str(tmp_path / "opt"),
    }
    spec_path = tmp_path / "optimize.cfg"
    dump_yaml(spec, spec_path)
    run_main(monkeypatch, optimize_params, spec_path)

    result = yaml.safe_load((tmp_path / "opt" / "newton" / "truth__final" / "result.yaml").read_text())
    assert result["optimizer"]["method"] == "Newton-CG"
    assert result["optimizer"]["hessp_used"] and result["optimizer"]["nhvp"] > 0
    assert result["final_loss"] <= result["initial_loss"]
    assert result["networks"]["neural_hamiltonian"]["change_norm"] > 0
