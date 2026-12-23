"""End-to-end joint optimization over several truth runs (truth.mode: joint)."""

import pytest
import yaml

pytest.importorskip("firedrake")

from tests.workflow_runs import make_tswe_truth_run, run_optimization

NUM_STEPS = 2


def wave_truth(directory, **initial_conditions):
    """A short plane-wave truth run on the small H1 cfg; returns its run directory."""
    with open("tests/tswe_small.cfg") as handle:
        parameters = yaml.safe_load(handle)
    parameters["initial-conditions"] = {"name": "gravitywave", "mode": "plane-wave", "tracer_init_conds": [],
                                        "dg_tracer_init_conds": [], "amplitude": 1.0e-3, **initial_conditions}
    directory.mkdir()
    base = directory / "base.cfg"
    base.write_text(yaml.safe_dump(parameters), encoding="utf-8")
    make_tswe_truth_run(directory, NUM_STEPS, base=str(base))
    return directory


def test_joint_runs_must_share_the_rotation(tmp_path, monkeypatch):
    """Two amplitudes are fitted together; two Coriolis parameters stop the job, which used to use the first's."""
    first = wave_truth(tmp_path / "first")
    larger = wave_truth(tmp_path / "larger", amplitude=2.0e-3)
    faster = wave_truth(tmp_path / "faster", f0=1.0e-4)
    spec = {"target": "coeffs", "parameters": {"hyperviscosity.c0": {"initial": 0.0127}}, "window": {"num_steps": NUM_STEPS},
            "losses": [{"type": "final"}], "optimizer": {"maxiter": 1}}

    results = run_optimization(monkeypatch, tmp_path, {
        **spec, "optimization_name": "same-model", "truth": {"runs": [str(first), str(larger)], "mode": "joint"}})
    assert list(results) == ["joint__final"]

    with pytest.raises(RuntimeError, match="'first' and 'faster' give it different coriolis"):
        run_optimization(monkeypatch, tmp_path, {
            **spec, "optimization_name": "two-models", "truth": {"runs": [str(first), str(faster)], "mode": "joint"}})
