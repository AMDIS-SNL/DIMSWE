"""Fit the fast limit's relaxation factor to a run with finite-rate condensation, and compare it with theory.

The truth is the H1 model with the metriplectic phase change (threewaymetric) from a supersaturated start, so the whole
domain condenses. The trained model has threewayphysics in its place. A finite rate with relaxation time 1/k_cv makes
1 - exp(-dt k_cv/gamma) of the saturation adjustment in a step (dimswe.thermodynamics.relaxation_factor), and the fit must
find that value from the states alone.
"""

import numpy as np
import pytest

pytest.importorskip("firedrake")

from dimswe.thermodynamics import relaxation_factor  # noqa: E402
from tests.workflow_runs import make_tswe_truth_run, run_optimization  # noqa: E402
from workflows.common import dump_yaml, load_yaml  # noqa: E402

pytestmark = pytest.mark.integration

NUM_STEPS = 3


@pytest.mark.filterwarnings("ignore:initial-conditions.subsaturation")
def test_fitted_factor_is_the_predicted_one(tmp_path, monkeypatch):
    """r_c from 0.6 to its theoretical value, 0.845 for dt k_cv = 1.33."""
    truth_cfg = load_yaml("cfg/mtswe-h1-threewaymetric.cfg")
    fast = load_yaml("cfg/mtswe-h1-physics.cfg")
    truth_cfg["mesh"].update({"nx": 8, "ny": 8})
    truth_cfg["initial-conditions"]["subsaturation"] = -0.03
    dt, k_cv = 1.37e-2, truth_cfg["threewaymetric"]["k_cv"]
    # the bracket's time-step rule allows this step with 3 substeps
    truth_cfg["timestepping"].update({"dt": dt, "subcycle_list": [2, 1, 2, 1, 3]})
    dump_yaml(truth_cfg, tmp_path / "base.cfg")
    truth = tmp_path / "truth"
    make_tswe_truth_run(truth, NUM_STEPS, base=str(tmp_path / "base.cfg"))

    block = {"newton_iterations": 3, "k_r": truth_cfg["threewaymetric"]["k_r"], "q_p": truth_cfg["threewaymetric"]["q_p"],
             "r_c": 1.0, "r_e": 1.0, "treat_as_coeffs": True, "coeffs": ["r_c"]}
    result, = run_optimization(monkeypatch, tmp_path, {
        "optimization_name": "relaxation", "truth": {"runs": [str(truth)]}, "target": "coeffs",
        "model_changes": {
            "overrides": {"model.metric_bracket": "none", "model.forcing_terms": fast["model"]["forcing_terms"],
                          **{f"timestepping.{key}": fast["timestepping"][key]
                             for key in ("termlist", "timestepper_list", "subcycle_list")}},
            "blocks": {"threewayphysics": block}},
        "parameters": {"threewayphysics.r_c": {"initial": 0.6, "bounds": [0.0, 1.0]}},
        "window": {"start_index": 0, "num_steps": NUM_STEPS}, "losses": [{"type": "trajectory", "obs_every": 1}],
        "optimizer": {"method": "L-BFGS-B", "maxiter": 8, "gtol": 1.0e-10, "ftol": 1.0e-14}}).values()

    # the moist-adiabatic factor of the layer at rest: 1/(1 + alpha L q_sat/(g varpi)) with q_sat = 1, varpi = 1/2
    thermodynamics = truth_cfg["thermodynamics"]
    gamma = 1.0 / (1.0 + 2.0 * thermodynamics["alpha"] * thermodynamics["L"])
    predicted = relaxation_factor(dt, 1.0 / k_cv, gamma)
    fitted = result["parameters"]["threewayphysics.r_c"]["optimal"]
    print("fitted", fitted, "predicted", predicted, "loss", result["initial_loss"], result["final_loss"])
    assert np.isclose(predicted, 0.845, atol=1e-3)
    assert fitted == pytest.approx(predicted, abs=0.02)
    # one factor cannot match the finite rate exactly: gamma varies with the state, and evaporation follows its own rate
    assert result["final_loss"] < 0.05 * result["initial_loss"]
