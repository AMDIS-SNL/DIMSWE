"""Measuring trained models (workflows/measure.py) on a short moist run."""

import pytest

pytest.importorskip("firedrake")

from tests.workflow_runs import make_tswe_truth_run, run_workflow_main  # noqa: E402
from workflows import measure  # noqa: E402
from workflows.common import dump_yaml, load_yaml  # noqa: E402

pytestmark = pytest.mark.integration


def test_physics_losses_and_maps(tmp_path, monkeypatch):
    """The truth's own model has no errors; twice its rain rate shows in rain only; both conserve water and energy.

    A third model has no Newton iterations but one, which changes the condensation.
    """
    import numpy as np

    base = load_yaml("cfg/mtswe-h1-physics.cfg")
    base["mesh"].update({"nx": 8, "ny": 8})
    base["timestepping"].update({"dt": 1.37e-2})
    base["threewayphysics"].update({"newton_iterations": 3, "k_r": 5.0, "q_p": 0.0005, "treat_as_coeffs": False})
    dump_yaml(base, tmp_path / "base.cfg")
    truth = tmp_path / "moist"
    make_tswe_truth_run(truth, 6, base=str(tmp_path / "base.cfg"))

    def step(name, rate, **block):
        """The truth's model with another rain rate, as a coefficient."""
        changes = {"overrides": {f"threewayphysics.{key}": value for key, value in {"treat_as_coeffs": True, **block}.items()}}
        return {"name": name, "model_changes": changes, "parameters": {"threewayphysics.k_r": rate}}

    dump_yaml(
        {
            "truth": {"runs": [str(truth)]},
            "steps": [step("same", 5.0), step("rainy", 10.0), step("one-newton", 5.0, newton_iterations=1)],
            "physics": {"training": [2, 3], "forecast": [4, 5]},
            "losses": {"all": {"type": "trajectory", "obs_every": 2}},
            "window": {"start_index": 0, "num_steps": 4},
            "maps": {"outputs": [0, 6], "runs": {"truth": str(truth)}},
            "output": str(tmp_path / "out"),
        },
        tmp_path / "measure.cfg",
    )
    run_workflow_main(monkeypatch, measure, tmp_path / "measure.cfg")

    steps = {row["name"]: row for row in load_yaml(tmp_path / "out" / "measures.yaml")["steps"]}
    print(steps)
    for group in ("training", "forecast"):
        same, rainy, newton = (steps[name]["physics"]["moist"][group] for name in ("same", "rainy", "one-newton"))
        assert max(same["phase_change"], same["rain"]) < 1e-10 and same["entropy_ratio"] == pytest.approx(1.0)
        assert rainy["phase_change"] < 1e-10 and rainy["rain"] == pytest.approx(1.0, rel=0.05)
        assert newton["phase_change"] > 1e-6
        for values in (same, rainy, newton):
            assert max(values["water_defect"], values["energy_defect"]) < 1e-9
    assert steps["same"]["losses"]["all"] < 1e-20 < steps["rainy"]["losses"]["all"]

    rates = dict(np.load(tmp_path / "out" / "rates.npz"))
    assert rates["moist/truth"].shape == (4, 2, 64) and rates["outputs"].tolist() == [2, 3, 4, 5]
    assert np.allclose(rates["moist/rainy"][:, 1], 2 * rates["moist/truth"][:, 1], rtol=0.1, atol=1e-6)
    maps = dict(np.load(tmp_path / "out" / "maps.npz"))
    assert maps["truth"].shape == (2, 3, 17, 17) and np.allclose(np.diff(maps["x"]), np.ptp(maps["x"]) / 16)
    assert np.all(maps["truth"][0, 0] > 0.3) and np.allclose(maps["truth"][0, 1:], 0.0) and np.max(maps["truth"][1, 1]) > 1e-4
