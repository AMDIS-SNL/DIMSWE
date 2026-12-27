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
    faster = wave_truth(tmp_path / "faster", Bu=2.0)
    spec = {"target": "coeffs", "parameters": {"hyperviscosity.c0": {"initial": 0.0127}}, "window": {"num_steps": NUM_STEPS},
            "losses": [{"type": "final"}], "optimizer": {"maxiter": 1}}

    results = run_optimization(monkeypatch, tmp_path, {
        **spec, "optimization_name": "same-model", "truth": {"runs": [str(first), str(larger)], "mode": "joint"}})
    assert list(results) == ["joint__final"]

    with pytest.raises(RuntimeError, match="'first' and 'faster' give it different coriolis"):
        run_optimization(monkeypatch, tmp_path, {
            **spec, "optimization_name": "two-models", "truth": {"runs": [str(first), str(faster)], "mode": "joint"}})


def test_joint_models_is_the_mean_over_models(tmp_path, monkeypatch):
    """Two rotations are fitted with a model each: the mean of the two single jobs, with a second-order gradient test.

    On runs that can share a model, and without normalization, truth.mode joint gives the sum of the same two losses.
    """
    first = wave_truth(tmp_path / "first")
    larger = wave_truth(tmp_path / "larger", amplitude=2.0e-3)
    faster = wave_truth(tmp_path / "faster", Bu=2.0)
    spec = {"target": "coeffs", "parameters": {"hyperviscosity.c0": {"initial": 0.0127}}, "window": {"num_steps": NUM_STEPS},
            "losses": [{"type": "final"}], "optimizer": {"maxiter": 2}}

    def optimize(name, runs, mode, **changes):
        """Run one optimization; returns its result.yaml entries by job."""
        return run_optimization(monkeypatch, tmp_path, {
            **spec, "optimization_name": name, "truth": {"runs": [str(run) for run in runs], "mode": mode}, **changes})

    (result,) = optimize("two-models", [first, faster], "joint-models",
                         optimizer={"maxiter": 2, "check_gradient": True}).values()
    taylor = yaml.safe_load((tmp_path / "opt/two-models/joint-models__final/taylor-test.yaml").read_text())
    print(result["run_losses"], result["parameters"], taylor["rates"])
    assert max(taylor["rates"]) > 1.9
    assert result["models"] == 2 and list(result["loss_weighting"]) == ["first", "faster"]
    assert result["final_loss"] < result["initial_loss"]
    for when in ("initial", "optimal"):
        mean = sum(losses[when] for losses in result["run_losses"].values()) / 2
        assert mean == pytest.approx(result["initial_loss" if when == "initial" else "final_loss"], rel=1e-10)
    singles = optimize("one-each", [first, faster], "per-run", optimizer={"maxiter": 0})
    for name, losses in result["run_losses"].items():
        assert losses["initial"] == pytest.approx(singles[f"{name}__final"]["initial_loss"], rel=1e-10)

    results = {mode: next(iter(optimize(f"same-model-{mode}", [first, larger], mode, normalize=False).values()))
               for mode in ("joint", "joint-models")}
    one, two = results["joint"], results["joint-models"]
    assert one["initial_loss"] == pytest.approx(2.0 * two["initial_loss"], rel=1e-10)
    assert one["initial_gradient"]["grad_norm"] == pytest.approx(2.0 * two["initial_gradient"]["grad_norm"], rel=1e-8)
