"""One physics network trained on two flows with different models, and validated on both (Firedrake main).

The truths are short moist runs with the same physics: two vortices over a flat bottom, and a vortex next to a seamount
with another Coriolis parameter. truth.mode: joint-models gives each its own model and one set of weights. On H1, whose
adjoint compiles much faster than that of the curl form (the example is in curl form; test_truth_checks.py plans it).
"""

import pytest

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


def test_one_network_for_two_flows(tmp_path, monkeypatch):
    """The mean loss falls, one weights file is written, and validation runs each flow with it."""
    from tests.workflow_runs import make_tswe_truth_run, run_optimization, run_workflow_main
    from workflows import validate
    from workflows.common import dump_yaml, load_yaml

    truths = []
    for name, flow in (("vortices", "cfg/mtswe-h1-physics.cfg"), ("seamount", "cfg/mtswe-vortexovertopography-physics.cfg")):
        base = load_yaml("cfg/mtswe-h1-physics.cfg")
        base["initial-conditions"] = load_yaml(flow)["initial-conditions"]
        base["mesh"].update({"nx": 8, "ny": 8})
        base["timestepping"].update({"dt_type": "direct", "dt": 1.37e-2})
        base["initial-conditions"]["subsaturation"] = 0.0
        base["threewayphysics"].update({"k_r": 5.0, "q_p": 0.0005})
        dump_yaml(base, tmp_path / f"{name}.cfg")
        make_tswe_truth_run(tmp_path / name, NUM_STEPS, base=str(tmp_path / f"{name}.cfg"))
        truths.append(str(tmp_path / name))

    spec = load_yaml("workflows/examples/optimize_nn_physics_flows.cfg")
    spec["model_changes"]["overrides"] = load_yaml("workflows/examples/optimize_nn_physics.cfg")["model_changes"]["overrides"]
    spec["model_changes"]["blocks"]["neuralthreewayphysics"].update({"hidden": [6], "k_r": 2.0, "q_p": 0.0005})
    results = run_optimization(monkeypatch, tmp_path, {
        **spec, "output_root": str(tmp_path / "opt"), "truth": {"runs": truths, "mode": "joint-models"},
        "window": {"start_index": 0, "num_steps": NUM_STEPS}, "optimizer": {"maxiter": 4}})
    (job, result), = results.items()
    print(result["initial_loss"], result["final_loss"], result["run_losses"], result["networks"])
    assert result["models"] == 2 and set(result["run_losses"]) == {"vortices", "seamount"}
    assert result["final_loss"] < 0.9 * result["initial_loss"]
    assert result["networks"]["neuralthreewayphysics"]["change_norm"] > 0.0

    job_dir = tmp_path / "opt" / "nn-physics-flows" / job
    run_workflow_main(monkeypatch, validate, job_dir, "--no-initial-guess", "--fields", "h", "Qr")
    for name in ("vortices", "seamount"):
        summary = load_yaml(job_dir / "validation" / f"optimal__{name}" / "errors-summary.yaml")
        assert summary["errors"]
