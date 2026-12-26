"""Optimizations whose losses choose what is compared: the energy norm, given weights, some variables.

A double-vortex run (the H1 model of tests/tswe_small.cfg) is fitted by its vortex offsets from every second step,
with one job per loss. Each must recover the offsets, and record the quadratic form it used in result.yaml.
"""

import pytest

pytest.importorskip("firedrake")

from tests.workflow_runs import make_tswe_truth_run, run_optimization  # noqa: E402

pytestmark = pytest.mark.integration

NUM_STEPS = 4
SPARSE = {"type": "trajectory", "obs_every": 2}


def test_losses_that_choose_what_is_compared(tmp_path, monkeypatch):
    """Every loss is reduced to nearly nothing at the true offsets."""
    truth = tmp_path / "truth"
    make_tswe_truth_run(truth, NUM_STEPS)
    losses = [{**SPARSE, "norm": "energy", "casimir": 0.5}, {**SPARSE, "variables": ["h"]},
              {**SPARSE, "weights": {"v": 2.0, "h": 3.0, "S": 0.0}}]
    results = run_optimization(monkeypatch, tmp_path, {
        "optimization_name": "losses", "truth": {"runs": [str(truth)]}, "target": "ic-params",
        "parameters": {"initial-conditions.ox": {"initial": 0.115}, "initial-conditions.oy": {"initial": 0.09}},
        "window": {"start_index": 0, "num_steps": NUM_STEPS}, "losses": losses,
        "optimizer": {"method": "L-BFGS-B", "maxiter": 30, "gtol": 1.0e-12, "ftol": 1.0e-15}})
    assert set(results) == {"truth__trajectory-2-energy", "truth__trajectory-2-h", "truth__trajectory-2-weights"}
    for name, result in results.items():
        print(name, result["initial_loss"], result["final_loss"], result["loss_weighting"])
        assert result["final_loss"] < 1.0e-6 * result["initial_loss"], name
        assert max(entry["rel_error"] for entry in result["parameters"].values()) < 1.0e-2, name

    energy = results["truth__trajectory-2-energy"]["loss_weighting"]
    # c = 1/2 makes the norm diagonal: |δv|² + (δh² + δS²)/2, scaled as a whole
    assert energy["weights"]["h"] == energy["weights"]["S"] == pytest.approx(0.5 * energy["weights"]["v"])
    assert energy["couplings"] == {"h,S": 0.0} and energy["weights"]["v"] > 0
    assert results["truth__trajectory-2-h"]["loss_weighting"]["weights"]["v"] == 0.0
    assert results["truth__trajectory-2-weights"]["loss_weighting"]["weights"] == {"v": 2.0, "h": 3.0, "S": 0.0}
