"""From a campaign's files to figures, tables and numbers (workflows/report), with made-up results. No Firedrake."""

import numpy as np
import pytest

from workflows.common import PROJECT_ROOT, dump_yaml, load_yaml, read_csv
from workflows.measure import load_measure_spec, regular_grid
from workflows.report.collect import MissingResults, collect, identity
from workflows.report.figures import FIGURES, Data, make_figures
from workflows.report.placeholder import write_placeholder
from workflows.report.tables import TABLES, make_tables, number, seeds_cell

CAMPAIGN = PROJECT_ROOT / "workflows" / "campaigns" / "learned-microphysics" / "campaign.cfg"
EXPERIMENTS = ["references", "e1", "e2", "e3", "e4", "e5", "measures", "e2-flows", "tests"]


@pytest.fixture(scope="module")
def made_up(tmp_path_factory):
    """(campaign directory, data directory, tables) of made-up results with two seeds."""
    directory = tmp_path_factory.mktemp("report")
    root = write_placeholder(CAMPAIGN, str(directory), [0, 1], EXPERIMENTS)
    return root, directory / "data", collect(CAMPAIGN, directory / "data", EXPERIMENTS, [0, 1], output_root=str(directory))


def test_identity():
    """The seed is split off; a job without one has none."""
    assert identity("e1/final-s2") == {"task": "e1/final-s2", "experiment": "e1", "job": "final", "seed": 2}
    assert identity("e3/plain-tau600")["seed"] == "" and identity("truth/t-fast")["job"] == "t-fast"


def test_collected_tables(made_up):
    """Every kind of result arrives, under the name of the job that it belongs to."""
    root, out, tables = made_up
    assert not tables["missing"] and (out / "PLACEHOLDER").exists()
    jobs = {row["task"]: row for row in tables["jobs"]}
    trained = load_yaml(root / "e1" / "final-s0" / "01-train" / "t-full__final" / "result.yaml")
    assert jobs["e1/final-s0"]["final_loss"] == trained["final_loss"] and jobs["e1/final-s0"]["evaluations"] == trained["optimizer"]["njev"]
    # the failed random start is a result, and what would have started from it is not missing
    assert jobs["e4/s1-random-s1"]["state"] == "accepted" and "measures/e4-s1-random-s1" not in jobs
    # three flows at once cost three times as much; the cost goes on over the steps of a sequence
    assert jobs["e4/s7-three-flows-s0"]["evaluations"] == 3 * 100
    horizons = [row for row in tables["history"] if row["task"] == "e4/s3-horizons-s0"]
    assert [row["evaluations"] for row in horizons if row["iteration"] == 0] == [0, 100, 200]
    assert {row["step"] for row in tables["losses"] if row["task"] == "e4/s3-horizons-s0"} == {"h5", "h10", "h20"}
    assert {row["truth"] for row in tables["errors"] if row["task"] == "tests/e1-every-5-s0"} >= {"t-test-tc5", "t-full-wave"}
    assert {(row["sampling"], row["case"]) for row in tables["defects"] if row["task"] == "e5/blackbox-truth-1-s0"} == {
        (sampling, case) for sampling in ("truth", "trajectory") for case in ("initial", "optimal")}
    water = [row for row in tables["statistics"] if row["task"] == "e5/blackbox-free-s0" and row["statistic"] == "total_water"]
    assert water[0]["truth_value"] == pytest.approx(1.0) and water[-1]["value"] > water[-1]["truth_value"]
    assert (out / "maps" / "e5__mobility-s0.npz").exists() and (out / "rates" / "e1__final-s1.npz").exists()


def test_data(made_up):
    """Errors at the end of training and of the run, one per seed."""
    _, out, tables = made_up
    data = Data(out)
    rows = [row for row in tables["errors"] if row["task"] == "e1/final-s1" and row["field"] == "Qc"]
    assert data.errors("e1/final", "Qc", "run")[1] == pytest.approx(rows[60]["rel_l2"])
    assert data.errors("e1/final", "Qc", "training")[1] == pytest.approx(rows[20]["rel_l2"])
    # E2 saves every second step, so its training ends at the same output
    fine = [row for row in tables["errors"] if row["task"] == "e2/floor-lp" and row["field"] == "Qc" and row["training"]]
    assert fine[-1]["output"] == 20
    assert data.seeds("e4/s1-random") == [0.0] and data.warning() == "PLACEHOLDER"


def test_all_figures_and_tables(made_up, tmp_path):
    """Everything can be made from complete data, for the report and for slides."""
    _, out, _ = made_up
    assert make_figures(out, tmp_path / "report") == list(FIGURES)
    assert make_figures(out, tmp_path / "slides", only=["f3", "f9"], context="slides", suffix="png") == [
        "f3-losses",
        "f3-cross",
        "f9-tradeoff",
    ]
    assert (tmp_path / "report" / "f8-strategies.pdf").stat().st_size > 1000
    with pytest.raises(ValueError, match="the figures are"):
        make_figures(out, tmp_path, only=["f99"])
    assert make_tables(out, tmp_path / "tables") == list(TABLES)
    table = (tmp_path / "tables" / "e4-strategies.tex").read_text()
    assert "PLACEHOLDER" in table and "S1 random start & 1 of 2" in table
    numbers = (tmp_path / "tables" / "numbers.tex").read_text()
    for key in ("e1/every-5/cloud/run", "e1/every-5/cloud/run/min", "e5/mobility/drift/water", "e3/factors-tau600/parameter/r-c",
                "e2-flows/residual@t-fast-as-lp-wave/cloud/run",
                "references/fast-limit@t-test-tc5/rain/run", "e1/dry/rate/condensation/forecast", "count/trainings"):
        assert f"{{{key}}}{{" in numbers, key
    # every row has as many cells as the header
    for name in TABLES:
        lines = [line for line in (tmp_path / "tables" / f"{name}.tex").read_text().splitlines() if "&" in line]
        assert len({line.count("&") for line in lines}) == 1, name


def test_missing_results(made_up, tmp_path):
    """An unfinished campaign stops the collection, or is marked as incomplete everywhere."""
    root, _, _ = made_up
    status = root / "status" / "e1" / "dry-s1.yaml"
    before = status.read_text()
    try:
        dump_yaml({"state": "failed"}, status)
        with pytest.raises(MissingResults, match="1 of .* tasks have no results: e1/dry-s1"):
            collect(CAMPAIGN, tmp_path / "data", ["e1"], [0, 1], output_root=str(root.parent))
        tables = collect(CAMPAIGN, tmp_path / "data", ["e1"], [0, 1], True, str(root.parent))
    finally:
        status.write_text(before)
    assert [row["task"] for row in tables["missing"]] == ["e1/dry-s1"]
    assert read_csv(tmp_path / "data" / "missing.csv")[0]["state"] == "failed"
    (tmp_path / "data" / "PLACEHOLDER").unlink()
    assert Data(tmp_path / "data").warning() == "INCOMPLETE"
    # what is not there is left out
    assert make_figures(tmp_path / "data", tmp_path / "figures") == ["f3-losses"]
    assert make_tables(tmp_path / "data", tmp_path / "tables") == ["e1-losses", "cost"]
    assert "INCOMPLETE" in (tmp_path / "tables" / "e1-losses.tex").read_text()


def test_made_up_results_never_mix_with_real_ones(tmp_path):
    """A campaign's directory without the marker is left alone."""
    (tmp_path / "learned-microphysics").mkdir()
    with pytest.raises(ValueError, match="must not be mixed"):
        write_placeholder(CAMPAIGN, str(tmp_path), [0], ["e3"])


def test_numbers():
    """Significant digits, powers of ten, dashes; the range only for several seeds."""
    assert [number(value) for value in (0.0123, 1.26, 43.2, 312.0, 0, None, -0.5)] == ["0.012", "1.3", "43", "312", "0", "--", "$-$0.50"]
    assert number(8.9e-16) == "$8.9\\times10^{-16}$" and number(0.8449, 3) == "0.845"
    assert seeds_cell([0.01]) == "1.0" and seeds_cell([0.02, 0.01, 0.05]) == "2.0 \\seedrange{1.0}{5.0}"


def test_measure_spec(tmp_path):
    """Unknown keys, and losses without a window, are refused."""
    for entries, match in (({"stepz": []}, "unknown keys"), ({"steps": []}, "steps must list"),
                           ({"steps": [{"name": "a"}], "losses": {"x": {"type": "final"}}}, "need a window")):
        dump_yaml({"truth": {"runs": ["t"]}, **entries}, tmp_path / "measure.cfg")
        with pytest.raises(ValueError, match=match):
            load_measure_spec(tmp_path / "measure.cfg")


def test_regular_grid():
    """Scattered points of a grid, some of them twice, in any order."""
    x, y = np.meshgrid([0.0, 0.5, 1.0], [0.0, 0.25, 0.5, 0.75])
    x, y = np.append(x.ravel(), 0.5), np.append(y.ravel(), 0.25)
    order = np.random.default_rng(0).permutation(x.size)
    xs, ys, (values,) = regular_grid(x[order], y[order], (x + 10 * y)[None, order])
    assert xs.tolist() == [0.0, 0.5, 1.0] and ys.tolist() == [0.0, 0.25, 0.5, 0.75]
    np.testing.assert_allclose(values, xs[None, :] + 10 * ys[:, None])
    with pytest.raises(ValueError, match="regular grid"):
        regular_grid(x[:-3], y[:-3], x[None, :-3])
