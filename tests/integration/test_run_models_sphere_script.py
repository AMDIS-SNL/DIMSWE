"""spikes/embedded_surfaces/run_models_sphere.py and compare_models_sphere.py from start to end, on the coarsest useful meshes."""

import json
import sys

import pytest

pytest.importorskip("firedrake")

from spikes.embedded_surfaces import compare_models_sphere, run_models_sphere  # noqa: E402

pytestmark = pytest.mark.integration


def test_runs_and_comparison(tmp_path, monkeypatch):
    """A run of H1 and one of LP on 24 cells have their outputs at the same times, keep the mass and nearly agree on the free surface."""
    def run_script(script, *arguments):
        """Run the main function of a script with command-line arguments."""
        monkeypatch.setattr(sys, "argv", [script.__name__, *map(str, arguments)])
        script.main()

    for model, options in (("h1", ["--smoothing", "v", "--split"]), ("lp", [])):
        run_script(run_models_sphere, "--model", model, *options, "--case", "tc2", "--refinement", 1, "--days", 0.25, "--dt", 0.03, "--maps", "--output", tmp_path)
    series = [json.loads((tmp_path / f"{name}.json").read_text()) for name in ("h1_tc2_1_v_split", "lp_tc2_1_upwind")]
    assert series[0]["days"] == pytest.approx(series[1]["days"]) and series[0]["days"][-1] == pytest.approx(0.25)
    for run in series:
        assert run["blew up on day"] is None and len(run["days"]) == 41
        assert run["mass"][-1] == pytest.approx(run["mass"][0], rel=1e-12)
    run_script(compare_models_sphere, tmp_path, "--case", "tc2", "--output", tmp_path / "comparison")
    comparison = json.loads((tmp_path / "comparison.json").read_text())
    assert set(comparison) == {"surface, day 0.12", "surface, day 0.25", "zeta, day 0.12", "zeta, day 0.25"}
    assert 0 < comparison["surface, day 0.25"]["h1_tc2_1_v_split"]["lp_tc2_1_upwind"] < 0.05
