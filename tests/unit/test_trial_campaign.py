"""Trying a campaign on a machine (workflows/trial_campaign.py, workflows/job_memory.py). No Firedrake."""

import dataclasses
import os
import subprocess
import sys

import pytest

from workflows import run_campaign as rc
from workflows import trial_campaign as trial
from workflows.campaign import Campaign, Results, Task, fingerprints
from workflows.common import PROJECT_ROOT, dump_yaml, load_yaml
from workflows.job_memory import GB, PeakMemory, available_gb, memory_gb, total_gb, with_descendants

TRIAL = PROJECT_ROOT / "workflows" / "campaigns" / "learned-microphysics" / "trial.cfg"
needs_proc = pytest.mark.skipif(not os.path.exists("/proc/meminfo"), reason="needs /proc")

#: a training: fills memory, takes some time for each evaluation, and writes its history
PROGRAM = """
import csv, os, sys, time
directory, megabytes, seconds = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
data = bytearray(os.urandom(1000)) * (1000 * megabytes)
os.makedirs(directory, exist_ok=True)
with open(directory + "/history.csv", "w") as handle:
    rows = csv.writer(handle)
    rows.writerow(["njev", "nhvp", "seconds"])
    begin = time.perf_counter()
    for k in range(4):
        rows.writerow([k + 1, 0, time.perf_counter() - begin])
        time.sleep(seconds)
"""


@needs_proc
def test_memory_of_processes():
    """A process counts with those that it has started, and memory that they share counts once."""
    size = 200_000_000
    code = (f"import mmap, os, time; m = mmap.mmap(-1, {size}); m.write(b'x' * {size}); os.fork(); m[:]; "
            "print('ready', flush=True); time.sleep(60)")
    process = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True, start_new_session=True)
    try:
        assert [process.stdout.readline() for _ in range(2)] == ["ready\n"] * 2
        assert len(with_descendants(process.pid)) == 2
        assert size / GB < memory_gb(process.pid) < 1.6 * size / GB
    finally:
        os.killpg(process.pid, 9)
        process.wait()
    assert memory_gb(process.pid) == 0.0
    assert 0.0 < available_gb() <= total_gb()


@needs_proc
def test_peak_over_programs():
    """The largest of several programs counts, and an ended one leaves no error."""
    peak = PeakMemory(interval=0.05)
    assert peak.gb is None
    for megabytes in (10, 150, 10):
        process = subprocess.Popen([sys.executable, "-c", f"import time; x = b'x' * {megabytes}_000_000; time.sleep(0.5)"])
        with peak.watching(process.pid):
            process.wait()
    assert 0.14 < peak.gb < 0.3


def test_the_reports_trial(tmp_path):
    """The tests are trainings of the campaign with few evaluations and everything else unchanged."""
    campaign, tests, _ = trial.load_trial(TRIAL, output_root=str(tmp_path))
    from workflows.campaign import load_campaign

    full = load_campaign(TRIAL.parent / "campaign.cfg", [0]).tasks
    assert campaign.root == tmp_path / "learned-microphysics-trial"
    assert {test.name for test in tests} >= {"e2/residual-trajectory-s0", "e3/factors-tau600-dt400"}
    planned = {test.name: test.planned for test in tests}
    assert planned["e2/residual-trajectory-s0"] == 300 and planned["e4/s5-adam-newton-s0"] is None
    for test in tests:
        for names in test.copies.values():
            for name in names:
                task, original = campaign.tasks[name], full[test.name]
                assert set(task.needs) <= set(campaign.tasks) and task.ranks == original.ranks
                section = task.spec["base"]["optimizer"]
                limits = [stage["maxiter"] for stage in section.get("stages") or [section]]
                assert max(limits) <= 5
                short, long = ({**entry.spec["base"], "optimizer": 0} for entry in (task, original))
                assert short == long and task.spec["steps"] == original.spec["steps"]
    # what the tests need is as in the campaign
    assert campaign.tasks["e1/fit-s0"].spec == full["e1/fit-s0"].spec
    assert trial.run_trial(TRIAL, ["e1/*"], dry_run=True, output_root=str(tmp_path)) == []


def test_steps_are_shortened_too():
    """Every step through the model stops early; offline fits stay as they are."""
    spec = {"base": {"optimizer": {"maxiter": 300}},
            "steps": [{"name": "fit", "pretrain": {"optimizer": {"maxiter": 3000}}}, {"name": "a", "optimizer": {"maxiter": 60}},
                      {"name": "b"}, {"name": "c", "optimizer": {"gtol": 1.0}}]}
    task, planned = trial.trial_task(Task("e/x", "train", spec, (), 1, 0.0), 5)
    assert planned == 60 + 300 + 300 and task.spec["base"]["optimizer"]["maxiter"] == 5
    assert task.spec["steps"][0] == spec["steps"][0] and task.spec["steps"][1]["optimizer"]["maxiter"] == 5
    assert spec["steps"][1]["optimizer"]["maxiter"] == 60
    with pytest.raises(ValueError, match="no training through the model"):
        trial.trial_task(Task("e/x", "train", {"base": {}, "steps": spec["steps"][:1]}, (), 1, 0.0), 5)


def test_errors_in_the_file(tmp_path):
    """Unknown keys and tasks, too few evaluations, and patterns without a match."""
    good = {**load_yaml(TRIAL), "campaign": str(TRIAL.parent / "campaign.cfg")}
    for change, match in (({"test": []}, "unknown keys"), ({"evaluations": 2}, "at least 3"), ({"tests": [{"task": "e1/none"}]}, "no task"),
                          ({"tests": [{"task": "e1/fit-s0"}]}, "no training"),
                          ({"tests": [{"task": "e1/dry-s0", "copies": 2}]}, "unknown keys")):
        dump_yaml({**good, **change}, tmp_path / "trial.cfg")
        with pytest.raises(ValueError, match=match):
            trial.load_trial(tmp_path / "trial.cfg")
    with pytest.raises(ValueError, match="matches no test"):
        trial.load_trial(TRIAL, ["e9/*"])


def test_seconds_per_evaluation():
    """The first evaluation does not count, nor anything after the first Hessian-vector product."""
    rows = [{"njev": 1, "nhvp": 0, "seconds": 100.0}, {"njev": 3, "nhvp": 0, "seconds": 104.0}, {"njev": 5, "nhvp": 0, "seconds": 108.0}]
    assert trial.seconds_per_evaluation(rows) == 2.0
    assert trial.seconds_per_evaluation([*rows, {"njev": 6, "nhvp": 9, "seconds": 500.0}]) == 2.0
    assert trial.seconds_per_evaluation(rows[:1]) is None and trial.seconds_per_evaluation([rows[0], rows[0]]) is None


def small_trial(directory, monkeypatch, numbers=(2, 9), megabytes=100):
    """A campaign of one test whose programs are fakes, and that test."""
    copies = {1: ("a/x/alone",), **{n: tuple(f"a/x/{n}-at-once/{k}" for k in range(n)) for n in numbers}}
    task = Task("a/x", "train", {"of": "x"}, (), 1, 1.0, results=Results("job", "train", True, {}, ()))
    tasks = {name: dataclasses.replace(task, name=name) for names in copies.values() for name in names}
    root = directory / "root"
    monkeypatch.setattr(rc.Runner, "prepare", lambda runner, entry, redo: [
        [sys.executable, "-c", PROGRAM, str(root / entry.name / "job"), str(megabytes), "0.1"]])
    monkeypatch.setattr(rc, "PeakMemory", lambda: PeakMemory(0.05))
    return Campaign("small-trial", root, 4, 1.0, tasks), trial.Test("a/x", copies, 300, 1.0)


@needs_proc
def test_one_test(tmp_path, monkeypatch):
    """Alone, twice at once, and nine that do not fit; a second call runs nothing."""
    campaign, test = small_trial(tmp_path, monkeypatch)
    digests = fingerprints(campaign.tasks)
    row = trial.run_test(campaign, digests, test, "mpiexec", 0.1)
    assert row["state"] == "finished" and 0.09 < row["peak_memory_gb"] < 0.2 and row["suggested_gb"] == 1 and row["fit_at_once"] == 1
    # each evaluation sleeps 0.1 s; a busy machine may add to it
    assert 0.099 < row["seconds_per_evaluation"] < 1.0
    assert row["hours_planned"] == pytest.approx(300 * row["seconds_per_evaluation"] / 3600, abs=0.006)
    two, nine = row["at_once"]
    assert two["copies"] == 2 and two["throughput"] == pytest.approx(2 / two["slowdown"], abs=0.01) and nine["state"] == "does not fit"
    printed = trial.table([row])
    assert "a/x" in printed and "does not fit" in printed and "->" not in printed
    monkeypatch.setattr(rc.Runner, "prepare", None)
    assert trial.run_test(campaign, digests, test, "mpiexec", 0.1) == row


@needs_proc
def test_stopped_before_the_memory_is_full(tmp_path, monkeypatch):
    """A test that would leave less than the reserve is stopped, is no failure of the trial, and runs again the next time."""
    campaign, test = small_trial(tmp_path, monkeypatch)
    digests = fingerprints(campaign.tasks)
    left = iter([10.0, 5.0])
    monkeypatch.setattr(trial, "available_gb", lambda: next(left, 1.0))
    monkeypatch.setattr(trial.Guard.__init__, "__defaults__", (0.02,))
    row = trial.run_test(campaign, digests, test, "mpiexec", 2.0)
    assert row["state"] == "out of memory" and row["lowest_available_gb"] == 1.0 and "at_once" not in row
    assert "out of memory" in trial.table([row])
    monkeypatch.setattr(trial, "available_gb", lambda: 10.0)
    assert trial.run_test(campaign, digests, test, "mpiexec", 2.0)["state"] == "finished"


def test_suggestions():
    """Only values that differ from the campaign's are listed."""
    row = {"task": "e2/x", "ranks": 4, "given_gb": 29.0, "planned_evaluations": 300, "state": "finished", "peak_memory_gb": 20.0,
           "suggested_gb": 22, "seconds_per_evaluation": 60.0, "at_once": [{"copies": 2, "state": "failed"}]}
    printed = trial.table([row, {**row, "task": "e2/y", "given_gb": 22.0}])
    assert "e2/x: memory_gb 29 -> 22" in printed and "e2/y: memory_gb" not in printed and "failed" in printed
