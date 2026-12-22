"""An optimization on a truth run with ``dt_type: cfl``, whose cfg has another, unused ``dt``.

The optimizer used to step with the unused ``dt``, so its states were at other times than the truth outputs it
compared them with.
"""

import h5py
import pytest
import yaml

pytest.importorskip("firedrake")

from dimswe.output_units import read_time_step
from tests.workflow_runs import make_tswe_truth_run, run_optimization, run_workflow_main
from workflows.common import dump_yaml, load_yaml, read_csv

pytestmark = pytest.mark.integration

NUM_STEPS = 2
UNUSED_DT = 1000.0


def test_optimization_and_validation_take_the_truth_step(tmp_path, monkeypatch):
    """The truth's coefficient is recovered, and the validation outputs are at the truth's times."""
    from workflows import plot_validation, validate

    with open("tests/tswe_small.cfg") as handle:
        parameters = yaml.safe_load(handle)
    parameters["mesh"].update(nx=4, ny=4)
    parameters["timestepping"].update(dt_type="cfl", cfl_const=0.1, dt=UNUSED_DT)
    dump_yaml(parameters, tmp_path / "base.cfg")
    truth_dir = tmp_path / "truth"
    make_tswe_truth_run(truth_dir, NUM_STEPS, base=str(tmp_path / "base.cfg"))
    assert load_yaml(truth_dir / "run.cfg")["timestepping"]["dt"] == UNUSED_DT
    with h5py.File(truth_dir / "sim.h5", "r") as handle:
        dt = read_time_step(handle)
    assert 0 < dt < 0.6 * UNUSED_DT

    c0 = parameters["hyperviscosity"]["c0"]
    spec = {"optimization_name": "cfl", "truth": {"runs": [str(truth_dir)]}, "target": "coeffs",
            "parameters": {"hyperviscosity.c0": 1.4 * c0, "hyperviscosity.s": {"fixed": True}},
            "window": {"start_index": 0, "num_steps": NUM_STEPS}, "losses": [{"type": "trajectory", "obs_every": 1}],
            "optimizer": {"maxiter": 5, "gtol": 1.0e-10, "ftol": 1.0e-14}}
    name, result = next(iter(run_optimization(monkeypatch, tmp_path, spec).items()))
    assert result["final_loss"] < 1e-2 * result["initial_loss"]
    assert result["parameters"]["hyperviscosity.c0"]["optimal"] == pytest.approx(c0, rel=0.05)

    job_dir = tmp_path / "opt" / "cfl" / name
    run_workflow_main(monkeypatch, validate, job_dir, "--no-initial-guess", "--fields", "h")
    case_dir = job_dir / "validation" / "optimal"
    stepping = load_yaml(case_dir / "run.cfg")["timestepping"]
    assert (stepping["dt_type"], stepping["dt"]) == ("direct", dt)
    rows = read_csv(case_dir / "errors.csv")
    assert [row["time"] for row in rows] == pytest.approx([0.0, dt, 2 * dt], rel=1e-12)
    assert max(row["h__rel_l2"] for row in rows) < 1e-4
    window = load_yaml(case_dir / "errors-summary.yaml")["training_window_time"]
    assert window == pytest.approx([0.0, NUM_STEPS * dt], rel=1e-12)

    # the plots place the statistics at the truth's times too
    drawn = []
    monkeypatch.setattr(plot_validation, "label_line_end", lambda axis, times, *args: drawn.append(times))
    run_workflow_main(monkeypatch, plot_validation, job_dir, "--fields", "h", "--frames", "1", "--statistics", "total_h")
    assert drawn[-1][-1] == pytest.approx(NUM_STEPS * dt, rel=1e-12)
