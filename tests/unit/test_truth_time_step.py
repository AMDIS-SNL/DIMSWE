"""Truth runs with ``dt_type: cfl`` are reused with the time step they took (workflows.common.with_time_step_taken).

run_model computes the step of such a run, and the cfg's own ``dt`` is not used. The workflows used to read that
unused value. Pure Python; the whole workflow is tested in tests/integration/test_cfl_truth_workflow.py.
"""

from copy import deepcopy

import pytest

from tests.unit.test_truth_checks import moist_truth, truth_runs, write_spec
from workflows.common import TIME_STEP_GROUP, dump_yaml, load_run_directory, with_time_step_taken
from workflows.optimize_params import plan_jobs

h5py = pytest.importorskip("h5py")

CFL = {"dt_type": "cfl", "dt": 400.0, "cfl_const": 0.5}


def checkpoint(directory, dt=None):
    """An otherwise empty checkpoint, with the time step dt if one is given; returns its path."""
    path = directory / "sim.h5"
    with h5py.File(path, "w") as handle:
        if dt is not None:
            handle.create_group(TIME_STEP_GROUP).attrs["dt"] = dt
    return path


def test_the_step_is_read_where_the_model_writes_it(tmp_path):
    """The workflows read the checkpoint without importing dimswe, which needs Firedrake."""
    pytest.importorskip("firedrake")
    from dimswe.output_units import write_time_step

    path = tmp_path / "sim.h5"
    with h5py.File(path, "w") as handle:
        write_time_step(handle, 161.8)
    assert with_time_step_taken(moist_truth(timestepping=CFL), path)["timestepping"]["dt"] == 161.8


def test_a_cfl_run_is_loaded_with_the_step_it_took(tmp_path):
    """The loaded cfg takes the stored step directly; the cfg on disk is not changed."""
    parameters = moist_truth(timestepping=CFL)
    dump_yaml(parameters, tmp_path / "run.cfg")
    checkpoint(tmp_path, dt=161.8)
    before = (tmp_path / "run.cfg").read_text()
    stepping = load_run_directory(tmp_path)["parameters"]["timestepping"]
    assert (stepping["dt_type"], stepping["dt"]) == ("direct", 161.8)
    assert "cfl_const" not in stepping
    assert stepping["termlist"] == parameters["timestepping"]["termlist"]
    assert (tmp_path / "run.cfg").read_text() == before


def test_other_cfgs_are_unchanged(tmp_path):
    """dt_type: direct needs no stored step, and steady runs have no time stepping."""
    for parameters in (moist_truth(), {"model": {"type": "elliptic"}}):
        original = deepcopy(parameters)
        assert with_time_step_taken(parameters, tmp_path / "not-read.h5") == original


def test_a_cfl_checkpoint_without_its_step_is_rejected(tmp_path):
    """Checkpoints written before the step was stored: the message says what to do."""
    with pytest.raises(ValueError, match="Run it again, or set dt_type: direct"):
        with_time_step_taken(moist_truth(timestepping=CFL), checkpoint(tmp_path))


def test_learned_rates_need_an_explicit_scale(tmp_path):
    """The default rate scale q0/dt uses the cfg's dt, so changing dt would change what the weights mean."""
    parameters = moist_truth(timestepping=CFL)
    parameters["model"]["forcing_terms"] = ["neuralthreewayphysics"]
    parameters["neuralthreewayphysics"] = {"mode": "rates"}
    path = checkpoint(tmp_path, dt=161.8)
    with pytest.raises(ValueError, match="rate_scale"):
        with_time_step_taken(parameters, path)
    parameters["neuralthreewayphysics"]["rate_scale"] = 5.0e-6
    assert with_time_step_taken(parameters, path)["timestepping"]["dt"] == 161.8


@pytest.mark.parametrize("where", ["model_changes", "overrides"])
def test_the_trained_model_cannot_compute_its_own_step(tmp_path, where):
    """dt_type: cfl in the spec would be ignored by the optimizer and used by the validation run."""
    changes = {"timestepping.dt_type": "cfl"}
    spec = write_spec(tmp_path, mode="per-run", **{where: {"overrides": changes} if where == "model_changes" else changes})
    with pytest.raises(ValueError, match="takes the truth run's time step"):
        plan_jobs(spec, truth_runs(moist_truth(timestepping={"cfl_const": 0.5})), tmp_path)


def test_joint_runs_with_different_steps_are_rejected(tmp_path):
    """Two cfl runs with the same cfg settings, whose initial conditions gave different steps."""
    runs = []
    for name, dt in (("first", 161.8), ("second", 158.3)):
        (tmp_path / name).mkdir()
        dump_yaml(moist_truth(timestepping=CFL), tmp_path / name / "run.cfg")
        checkpoint(tmp_path / name, dt)
        runs.append(load_run_directory(tmp_path / name))
    with pytest.raises(ValueError, match="dt is 161.8 and 158.3"):
        plan_jobs(write_spec(tmp_path), runs, tmp_path)
