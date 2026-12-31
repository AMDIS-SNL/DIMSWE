"""Black-box moist physics through the workflow: offline fit, then training with and without penalties (Firedrake main).

The truth is a short H1 run with the fast limit (threewayphysics) and a low rain threshold. Three jobs train the same black box
from the same fit: one with all penalties at 0, and two with strong ones, at the truth's states and along the model's own
trajectory. All must report the defects at both kinds of states, and those that a job penalizes must be smaller than without
penalties, water and energy taken together.
"""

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

NUM_STEPS = 8


def test_fit_then_training_with_penalties(tmp_path, monkeypatch):
    """The fit learns the four sources; penalties lower the defects that the training leaves."""
    from tests.workflow_runs import make_tswe_truth_run, run_optimization, run_workflow_main
    from workflows import pretrain_nn
    from workflows.common import dump_yaml, load_yaml

    base = load_yaml("cfg/mtswe-h1-physics.cfg")
    base["mesh"].update({"nx": 8, "ny": 8})
    base["timestepping"].update({"dt": 1.37e-2})
    base["threewayphysics"].update({"k_r": 5.0, "q_p": 0.001})
    dump_yaml(base, tmp_path / "base.cfg")
    truth = tmp_path / "truth"
    make_tswe_truth_run(truth, NUM_STEPS, base=str(tmp_path / "base.cfg"))

    def black_box(names):
        """names with blackboxphysics in the place of threewayphysics."""
        return ["blackboxphysics" if name == "threewayphysics" else name for name in names]

    changes = {"overrides": {"model.forcing_terms": black_box(base["model"]["forcing_terms"]),
                             "timestepping.termlist": [black_box(terms) for terms in base["timestepping"]["termlist"]]},
               "blocks": {"blackboxphysics": {"hidden": [12], "weights_file": None}}}
    dump_yaml({"pretrain_name": "fit", "truth": {"runs": [str(truth)]}, "block": "blackboxphysics", "target": "truth",
               "model_changes": changes, "optimizer": {"maxiter": 300}, "output_root": str(tmp_path / "pretrain")},
              tmp_path / "pretrain.cfg")
    run_workflow_main(monkeypatch, pretrain_nn, tmp_path / "pretrain.cfg")
    fit = yaml.safe_load((tmp_path / "pretrain" / "fit" / "pretrain.yaml").read_text())
    print(fit["initial_terms"], fit["relative_errors"], fit["nit"])
    assert fit["initial_terms"] == {name: pytest.approx(1.0) for name in ("S", "Qv", "Qc", "Qr")}
    assert max(fit["relative_errors"].values()) < 0.5

    changes["blocks"]["blackboxphysics"]["weights_file"] = fit["weights_file"]
    results = {}
    for sampling, strength in (("truth", 0.0), ("truth", 1.0e2), ("trajectory", 1.0e2)):
        name = f"{sampling}-{strength:g}"
        results[sampling, strength] = run_optimization(monkeypatch, tmp_path, {
            "optimization_name": name, "truth": {"runs": [str(truth)]}, "target": "coeffs", "model_changes": changes,
            "penalties": {"sampling": sampling, "water": strength, "energy": strength}, "window": {"start_index": 0, "num_steps": NUM_STEPS},
            "losses": [{"type": "trajectory", "obs_every": 2}], "optimizer": {"maxiter": 12}})
    reports = {}
    for case, jobs in results.items():
        (result,) = jobs.values()
        report = result["penalties"]
        other = report["other_sampling"]
        assert {case[0], other["sampling"]} == {"truth", "trajectory"}
        # {sampling: {initial, optimal}}
        reports[case] = {case[0]: report, other["sampling"]: other}
        print(case, result["initial_loss"], result["final_loss"], report)
        assert result["final_loss"] < result["initial_loss"]
        assert report["outputs"] == [0, 2, 4, 6, 8] and report["sizes"]["water"] > 0
        assert result["final_loss_without_penalties"] == pytest.approx(result["final_loss"] - report["optimal"]["value"])
    free = reports["truth", 0.0]
    assert free["truth"]["optimal"]["value"] == free["trajectory"]["optimal"]["value"] == 0.0
    # the same start
    for report in reports.values():
        for sampling in ("truth", "trajectory"):
            assert report[sampling]["initial"]["relative_defects"] == pytest.approx(free[sampling]["initial"]["relative_defects"])

    def combined(report):
        """Root of the sum of the squared defects in water and energy, which penalties of equal strength reduce."""
        return sum(report["relative_defects"][name] ** 2 for name in ("water", "energy")) ** 0.5

    # the few iterations go into the larger defect, that of energy; that of water alone need not fall
    for sampling in ("truth", "trajectory"):
        assert combined(reports[sampling, 1.0e2][sampling]["optimal"]) < 0.6 * combined(free[sampling]["optimal"])
