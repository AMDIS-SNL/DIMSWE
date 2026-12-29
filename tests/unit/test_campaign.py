"""Campaigns (workflows/campaign.py, workflows/run_campaign.py): expanding, checking and scheduling tasks. Pure Python.

The programs of the tasks are replaced by small Python commands. A campaign with the real ones is in
tests/integration/test_campaign_workflow.py, which also builds every model of the report's campaign.
"""

import copy
import json
import sys
import threading
import time
from pathlib import Path

import pytest

from workflows import run_campaign as rc
from workflows.campaign import Task, check_tasks, expand_job, fill, fingerprints, grid_points, in_order, load_campaign, select_tasks
from workflows.common import PROJECT_ROOT, dump_yaml, load_yaml
from workflows.job_memory import PeakMemory

REPORT = PROJECT_ROOT / "workflows" / "campaigns" / "learned-microphysics" / "campaign.cfg"


# ---------------------------------------------------------------------------------------------
# Expanding
# ---------------------------------------------------------------------------------------------

def test_placeholders():
    """A string that is only a placeholder becomes the value; within a string the label is used."""
    values, labels = {"loss": {"type": "final"}, "seed": 3}, {"loss": "last", "seed": "3"}
    spec = {"losses": ["{loss}"], "seed": "{seed}", "file": "fit-{loss}-s{seed}.npz", "maxiter": 5}
    assert fill(spec, values, labels) == {"losses": [{"type": "final"}], "seed": 3, "file": "fit-last-s3.npz", "maxiter": 5}
    with pytest.raises(ValueError, match="unknown placeholder {sede}"):
        fill("s{sede}", values, labels)


def test_grid_with_labels():
    """Lists are labelled by their values, mappings by their keys."""
    points = grid_points({"strength": [0.01, 100], "sampling": {"t": "truth"}})
    assert points == [({"strength": 0.01, "sampling": "truth"}, {"strength": "0p01", "sampling": "t"}),
                      ({"strength": 100, "sampling": "truth"}, {"strength": "100", "sampling": "t"})]
    assert grid_points({}) == [({}, {})]


def test_jobs_expand_over_grid_and_seeds(tmp_path):
    """Seeds multiply only the jobs that have them in their names; files are found by placeholders and filled too."""
    dump_yaml({"model_changes": {"blocks": {"net": {"seed": "{seed}"}}}}, tmp_path / "a.cfg")
    dump_yaml({"window": {"num_steps": 4}}, tmp_path / "base.cfg")
    experiment = {"experiment": "e", "defaults": {"memory_gb": 2, "base": ["base.cfg"]}}
    job = {"name": "{model}-s{seed}", "grid": {"model": ["a"]}, "base": ["base.cfg", "{model}.cfg"], "starts_from": "e/fit-s{seed}",
           "changes": {"truth": {"runs": ["t"]}, "window": {"start_index": 1}}}
    first, second = expand_job(job, experiment, tmp_path, [0, 2], 4)
    assert (first.name, second.name) == ("e/a-s0", "e/a-s2")
    assert second.spec["base"] == {"window": {"num_steps": 4, "start_index": 1}, "model_changes": {"blocks": {"net": {"seed": 2}}},
                                   "truth": {"runs": ["t"]}}
    assert second.spec["steps"] == [{"name": "train"}]
    assert second.needs == ("truth/t", "e/fit-s2") and second.ranks == 4 and second.memory_gb == 2
    assert [task.name for task in expand_job({"name": "once"}, experiment, tmp_path, [0, 2], 1)] == ["e/once"]
    assert [task.name for task in expand_job({**job, "seeds": [2]}, experiment, tmp_path, [0, 2], 1)] == ["e/a-s2"]
    with pytest.raises(ValueError, match="unknown keys \\['sedes'\\]"):
        expand_job({"name": "x", "sedes": 1}, experiment, tmp_path, [0], 1)
    # an evaluation keeps only what it uses, so that other changes of the shared files do not repeat it
    evaluation = {"name": "x", "evaluate": True, "changes": {"losses": [1], "truth": {"runs": ["t"]}}}
    (task,) = expand_job(evaluation, experiment, tmp_path, [0], 1)
    assert task.kind == "evaluate" and task.spec == {"base": {"window": {"num_steps": 4}, "truth": {"runs": ["t"]}}}


def task(name, *needs, **options):
    """A task without content."""
    return Task(name, "train", {"of": name}, tuple(needs), options.pop("ranks", 1), options.pop("memory_gb", 1.0), **options)


def named(*tasks):
    """{name: task}."""
    return {entry.name: entry for entry in tasks}


def test_order_and_selection():
    """Needs come first; a selection brings what it needs, and experiments on request must be named."""
    tasks = in_order(named(task("b/x", "a/fit"), task("a/fit", "truth/t"), task("c/late", "b/x", on_request=True), task("truth/t"),
                           task("truth/unused")))
    assert list(tasks) == ["truth/t", "a/fit", "b/x", "c/late", "truth/unused"]
    assert list(select_tasks(tasks, None)) == ["truth/t", "a/fit", "b/x"]
    assert list(select_tasks(tasks, ["c"])) == ["truth/t", "a/fit", "b/x", "c/late"]
    assert list(select_tasks(tasks, ["a/f*", "truth/unused"])) == ["truth/t", "a/fit", "truth/unused"]
    with pytest.raises(ValueError, match="matches no task"):
        select_tasks(tasks, ["e9"])
    with pytest.raises(ValueError, match="b/x needs a/fit, which is not a task"):
        in_order(named(task("b/x", "a/fit")))
    with pytest.raises(ValueError, match="a/1 -> a/2 -> a/1"):
        in_order(named(task("a/1", "a/2"), task("a/2", "a/1")))


def test_fingerprints_follow_what_a_task_needs():
    """A change of a truth run changes the digest of everything that depends on it, and of nothing else."""
    tasks = in_order(named(task("truth/t"), task("truth/u"), task("a/fit", "truth/t"), task("a/x", "a/fit"), task("a/y", "truth/u")))
    before = fingerprints(tasks)
    tasks["truth/t"].spec = {"of": "something else"}
    after = fingerprints(tasks)
    assert {name for name in tasks if before[name] != after[name]} == {"truth/t", "a/fit", "a/x"}


# ---------------------------------------------------------------------------------------------
# The report's campaign
# ---------------------------------------------------------------------------------------------

def test_the_reports_campaign_passes_its_checks(tmp_path, capsys):
    """Every task of the campaign, those on request too, is accepted by the checks of its own program."""
    names = {entry.experiment for entry in load_campaign(REPORT).tasks.values()}
    assert rc.run_campaign(REPORT, only=sorted(names), dry_run=True, output_root=str(tmp_path)) == {}
    printed = capsys.readouterr().out
    print(printed[-300:])
    assert not (tmp_path / "learned-microphysics").exists()  # a dry run writes nothing

    tasks = load_campaign(REPORT).tasks
    counts = {name: sum(entry.experiment == name and entry.kind == "train" for entry in tasks.values()) for name in names}
    assert counts == {"truth": 0, "references": 0, "e1": 33, "e2": 23, "e3": 17, "e4": 18, "e5": 30, "e5-best": 7, "e5-rainevap": 5,
                      "measures": 0, "e2-flows": 0, "tests": 0}
    assert not any(entry.name.endswith(("-s1", "-s2")) for entry in load_campaign(REPORT, seeds=[0]).tasks.values())


def test_the_reports_trainings():
    """Some settings of the plan that no check would miss: data, starts and seeds."""
    tasks = load_campaign(REPORT).tasks
    trained = tasks["e1/every-5-s2"]
    assert trained.starts_from == "e1/fit-s2"
    assert trained.spec["base"]["losses"] == [{"type": "trajectory", "obs_every": 5}]
    assert trained.spec["base"]["model_changes"]["blocks"]["neuralthreewayphysics"]["seed"] == 2
    fit = tasks["e1/fit-s0"].spec["steps"][0]["pretrain"]
    assert fit["outputs"] == [0, 5, 10, 15, 20] and "threewayphysics" in fit["target_changes"]["blocks"]
    # the trained models use nothing of the truth's own physics
    for name in ("e1/every-5-s0", "e5/blackbox-free-s0"):
        changes = tasks[name].spec["base"]["model_changes"]
        assert changes["overrides"]["model.metric_bracket"] == "none" and "threewaymetric" not in changes["blocks"]
    assert tasks["e4/s7-three-flows-s0"].spec["base"]["truth"] == {"mode": "joint-models", "runs": ["t-full", "t-full-wave", "t-full-topo"]}
    # E2 on other flows: the models as they were trained, on conversions of three more flows
    origins = {"residual": "residual-trajectory", "residual-control": "residual-control", "mobility": "mobility-trajectory"}
    for name, origin in origins.items():
        flows, trained = tasks[f"e2-flows/{name}-s1"], tasks[f"e2/{origin}-s1"]
        assert flows.starts_from == trained.name and flows.on_request and flows.kind == "evaluate"
        assert flows.spec["base"]["model_changes"] == trained.spec["base"]["model_changes"]
        assert flows.spec["base"]["truth"]["runs"] == tasks["e2/floor-lp-flows"].spec["base"]["truth"]["runs"]
    fine = tasks["truth/t-fast-50"].spec
    for name in ("offset", "cyclones", "wave"):
        spec = tasks[f"truth/t-fast-50-{name}"].spec
        assert spec["initial-conditions"] != fine["initial-conditions"]
        assert {**spec, "initial-conditions": 0} == {**fine, "initial-conditions": 0}
        assert f"truth/t-fast-50-{name}" in tasks[f"truth/t-fast-as-lp-{name}"].needs
    # E2: the same output times on both meshes
    coarse, fine = tasks["truth/t-fast"].spec, tasks["truth/t-fast-50"].spec
    times = [[cfg["timestepping"]["dt"] * cfg["output"]["output_freq"], cfg["timestepping"]["dt"] * cfg["timestepping"]["num_steps"]]
             for cfg in (coarse, fine)]
    assert times[0] == pytest.approx(times[1])


def test_a_mistake_is_found_before_anything_runs(tmp_path):
    """The message names the task and what its program would refuse."""
    campaign = load_campaign(REPORT, seeds=[0])
    tasks = copy.deepcopy(select_tasks(campaign.tasks, ["e1/final-s0"]))
    tasks["e1/final-s0"].spec["base"]["model_changes"]["blocks"]["neuralthreewayphysics"]["hidden"] = [8]
    with pytest.raises(ValueError, match=r"e1/final-s0: .*changes \['hidden'\] of neuralthreewayphysics"):
        check_tasks(tasks, tmp_path / "a")
    tasks = copy.deepcopy(select_tasks(campaign.tasks, ["e1/final-s0"]))
    tasks["e1/fit-s0"].spec["base"]["window"]["num_steps"] = 200
    tasks["e1/fit-s0"].spec["steps"].append({"name": "more"})
    with pytest.raises(ValueError, match="e1/fit-s0: step 'more'"):
        check_tasks(tasks, tmp_path / "b")


# ---------------------------------------------------------------------------------------------
# Scheduling
# ---------------------------------------------------------------------------------------------

class FakePrograms:
    """Replaces the programs of tasks: each appends its start and end to a file, and fails if told to."""

    def __init__(self, monkeypatch, directory, seconds=0.05):
        """Install the replacement."""
        self.log, self.failing, self.seconds, self.redone = directory / "events.txt", set(), seconds, set()
        monkeypatch.setattr(rc.Runner, "prepare", lambda runner, entry, redo: self.commands(entry, redo))

    def commands(self, entry, redo):
        """One Python command per task."""
        if redo:
            self.redone.add(entry.name)
        code = ("import json, sys, time\n"
                "log, name, seconds, code = sys.argv[1:]\n"
                "def note(what):\n"
                "    with open(log, 'a') as f: f.write(json.dumps([name, what, time.time()]) + '\\n')\n"
                "note('start'); time.sleep(float(seconds)); note('end'); sys.exit(int(code))")
        return [[sys.executable, "-c", code, str(self.log), entry.name, str(self.seconds), "1" if entry.name in self.failing else "0"]]

    def events(self):
        """[(name, 'start' or 'end', time)] in order of time, and forget them."""
        if not self.log.exists():
            return []
        rows = sorted((json.loads(line) for line in self.log.read_text().splitlines()), key=lambda row: row[2])
        self.log.unlink()
        return rows


def runner_for(directory, tasks, cores=4, memory_gb=10.0):
    """A runner for tasks that need no checks."""
    from workflows.campaign import Campaign

    tasks = in_order(tasks)
    return rc.Runner(Campaign("test", directory / "root", cores, memory_gb, tasks), fingerprints(tasks), "mpiexec")


def test_tasks_run_after_their_needs_and_within_the_resources(tmp_path, monkeypatch):
    """Never more cores or memory than given, yet several tasks at once."""
    programs = FakePrograms(monkeypatch, tmp_path, seconds=0.3)
    tasks = named(task("truth/t", ranks=2), *(task(f"a/{k}", "truth/t", ranks=2, memory_gb=4.0) for k in range(4)),
                  task("b/big", memory_gb=9.0))
    runner = runner_for(tmp_path, tasks)
    states = rc.run_tasks(runner, runner.campaign.tasks, set())
    assert set(states.values()) == {"finished"} and len(states) == 6
    events = programs.events()
    ends = {name: when for name, what, when in events if what == "end"}
    running, most = {}, 0
    for name, what, when in events:
        if what == "end":
            del running[name]
            continue
        running[name] = tasks[name]
        most = max(most, len(running))
        assert sum(entry.ranks for entry in running.values()) <= 4 and sum(entry.memory_gb for entry in running.values()) <= 10.0
        assert all(ends[need] <= when for need in tasks[name].needs)
    assert most == 2
    status = load_yaml(tmp_path / "root" / "status" / "a" / "1.yaml")
    assert status["state"] == "finished" and status["digest"] == runner.digests["a/1"] and status["commit"]
    assert "a/1" in (tmp_path / "root" / "logs" / "a" / "1.log").read_text()


def test_memory_of_a_task(tmp_path, monkeypatch, capsys):
    """The status has the largest memory of all of a task's programs and what they start; more than expected gives a warning."""
    if not Path("/proc/meminfo").exists():
        pytest.skip("needs /proc")
    fill = "import time; data = b'x' * {}_000_000; time.sleep(1.0)"
    nested = f"import subprocess, sys; subprocess.run([sys.executable, '-c', {fill.format(300)!r}])"
    monkeypatch.setattr(rc.Runner, "prepare", lambda runner, entry, redo: [[sys.executable, "-c", code] for code in (nested, "pass")])
    monkeypatch.setattr(rc, "PeakMemory", lambda: PeakMemory(0.1))
    runner = runner_for(tmp_path, named(task("a/x", memory_gb=0.1)))
    assert rc.run_tasks(runner, runner.campaign.tasks, set()) == {"a/x": "finished"}
    assert 0.28 < runner.status(runner.campaign.tasks["a/x"])["peak_memory_gb"] < 0.5
    assert "a/x used 0.3 GB, more than memory_gb: 0.1" in capsys.readouterr().out


def test_failures_block_only_what_needs_them(tmp_path, monkeypatch, capsys):
    """Other tasks go on. The next run repeats the failed one, but not one whose failure is a result."""
    programs = FakePrograms(monkeypatch, tmp_path)
    programs.failing = {"a/bad", "a/random"}
    tasks = named(task("a/bad"), task("a/after", "a/bad"), task("a/last", "a/after"), task("a/good"), task("a/random", may_fail=True),
                  task("a/of-random", "a/random"))
    runner = runner_for(tmp_path, tasks)
    tasks = runner.campaign.tasks
    states = rc.run_tasks(runner, tasks, set())
    assert states == {"a/bad": "failed", "a/after": "blocked", "a/last": "blocked", "a/good": "finished", "a/random": "accepted",
                      "a/of-random": "blocked"}
    assert "exit code 1" in runner.status(tasks["a/bad"])["error"]
    programs.events()
    programs.failing = set()
    todo = rc.tasks_to_run(runner, tasks, set())
    assert list(todo) == ["a/bad", "a/after", "a/last", "a/of-random"]
    states = rc.run_tasks(runner, todo, set())
    assert states == {"a/bad": "finished", "a/after": "finished", "a/last": "finished", "a/of-random": "blocked"}
    assert [name for name, what, _ in programs.events() if what == "start"] == ["a/bad", "a/after", "a/last"]


def test_changed_settings_and_repeating(tmp_path, monkeypatch):
    """A finished task whose own or needed settings changed is an error; --redo repeats it and what depends on it."""
    programs = FakePrograms(monkeypatch, tmp_path)
    tasks = named(task("truth/t"), task("a/fit", "truth/t"), task("a/x", "a/fit"), task("a/y"))
    runner = runner_for(tmp_path, tasks)
    rc.run_tasks(runner, runner.campaign.tasks, set())
    assert rc.tasks_to_run(runner, runner.campaign.tasks, set()) == {}
    tasks["a/fit"].spec = {"of": "another fit"}
    runner = runner_for(tmp_path, tasks)
    with pytest.raises(ValueError, match="have changed since they ran: a/fit, a/x"):
        rc.tasks_to_run(runner, runner.campaign.tasks, set())
    redo = rc.with_dependents(runner.campaign.tasks, set(rc.select_named(runner.campaign.tasks, "a/f*")))
    assert redo == {"a/fit", "a/x"}
    todo = rc.tasks_to_run(runner, runner.campaign.tasks, redo)
    programs.redone.clear()
    assert set(rc.run_tasks(runner, todo, redo)) == redo == programs.redone
    assert rc.tasks_to_run(runner, runner.campaign.tasks, set()) == {}


def test_stopping_ends_the_programs(tmp_path, monkeypatch):
    """After stop no program runs or starts, and the task is not finished."""
    FakePrograms(monkeypatch, tmp_path, seconds=60)
    runner = runner_for(tmp_path, named(task("a/long")))
    result = []
    thread = threading.Thread(target=lambda: result.append(runner.run_task(runner.campaign.tasks["a/long"])))
    thread.start()
    while not (tmp_path / "events.txt").exists():
        time.sleep(0.05)
    runner.stop()
    thread.join(timeout=20)
    assert result == ["stopped"] and runner.status(runner.campaign.tasks["a/long"])["state"] == "stopped"
    assert runner.run_task(runner.campaign.tasks["a/long"]) == "stopped"


def test_an_error_while_preparing_is_a_failure(tmp_path, monkeypatch):
    """The other tasks go on, and the status says what happened."""
    def prepare(runner, entry, redo):
        """Fail."""
        raise FileNotFoundError("sequence.yaml")

    monkeypatch.setattr(rc.Runner, "prepare", prepare)
    runner = runner_for(tmp_path, named(task("a/x")))
    assert runner.run_task(runner.campaign.tasks["a/x"]) == "failed"
    assert "FileNotFoundError: sequence.yaml" in runner.status(runner.campaign.tasks["a/x"])["error"]


def test_one_process_at_a_time(tmp_path):
    """A second runner of the same campaign stops with a message."""
    with rc.only_one(tmp_path / "root"):
        with pytest.raises(RuntimeError, match="another process"):
            with rc.only_one(tmp_path / "root"):
                pass


def test_commands(tmp_path, monkeypatch):
    """What is run for every kind of task, on several ranks and on one."""
    tasks = select_tasks(load_campaign(REPORT, seeds=[0], output_root=str(tmp_path)).tasks, ["e1/final-s0", "e2/floor-lp"])
    check_tasks(tasks, tmp_path / "check")
    campaign = load_campaign(REPORT, seeds=[0], output_root=str(tmp_path))
    runner = rc.Runner(rc.dataclasses.replace(campaign, tasks=tasks), fingerprints(tasks), "mpiexec --oversubscribe")
    # as if everything they need were finished
    root = campaign.root
    check_tasks(copy.deepcopy(tasks), root)
    for entry in tasks.values():
        for command in runner.prepare(entry, redo=entry.name == "e1/fit-s0"):
            print(entry.name, command)
    launcher = ["mpiexec", "--oversubscribe", "-n", "4", sys.executable, "-m"]
    (run,) = runner.prepare(tasks["truth/t-full"], False)
    assert run == [*launcher, "workflows.run_batch", str(root / "specs/truth/t-full.cfg"), "--runs-root", str(root / "truth")]
    (convert,) = runner.prepare(tasks["truth/t-fast-as-lp"], False)
    assert convert == [*launcher, "workflows.convert_state", str(root / "truth/t-fast-50"), "--target", str(root / "truth/t-fast-lp/run.cfg"),
                       "--out", str(root / "truth/t-fast-as-lp")]
    (fit,) = runner.prepare(tasks["e1/fit-s0"], True)  # nothing to validate after an offline fit
    assert fit[:3] == [sys.executable, "-m", "workflows.train_sequence"] and fit[-2:] == ["--from", "fit"]
    train, validate = runner.prepare(tasks["e1/final-s0"], False)
    assert "--from" not in train
    assert validate == [*launcher, "workflows.validate", str(root / "e1/final-s0/01-train/t-full__final"), "--no-initial-guess"]
    spec = load_yaml(root / "specs/e1/final-s0.cfg")
    assert spec["base"]["model_changes"]["blocks"]["neuralthreewayphysics"]["weights_file"] == str(root / "e1/fit-s0/01-fit/weights.npz")
    runner.prepare(tasks["e2/floor-lp"], False)
    result = load_yaml(root / "e2/floor-lp/result.yaml")
    assert result["truth_run_dirs"] == [str(root / "truth/t-fast-as-lp")] and result["window"] == {"start_index": 0, "num_steps": 40}
    tasks["e1/fit-s0"].ranks = 1
    assert runner.mpi(tasks["e1/fit-s0"], "validate", "x") == [sys.executable, "-m", "workflows.validate", "x"]
