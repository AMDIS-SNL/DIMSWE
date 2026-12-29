"""Try a campaign on a machine before it runs: the memory of its trainings, their speed, and how much jobs side by side slow each other.

Usage (from the repository's root, in the environment of the runs)::

    python -m workflows.trial_campaign <trial.cfg> --dry-run     # what will run
    python -m workflows.trial_campaign <trial.cfg>               # run it, or continue
    python -m workflows.trial_campaign <trial.cfg> --only 'e2/*'

``trial.cfg``::

    campaign: campaign.cfg
    seed: 0
    evaluations: 5              # of the loss and its gradient, instead of hundreds
    reserve_gb: 3               # stop a test before the machine has less memory left than this
    tests:
      - {task: e2/residual-trajectory-s0, at_once: [2]}
      - {task: e4/s5-adam-newton-s0}

Every test is a real training of the campaign, with its model, data and loss, that stops after a few evaluations. First comes all
that the tests need (truth runs, offline fits), as in the campaign. Then each training runs

1. alone: its memory, and the time of an evaluation. Its first evaluation compiles, which can take long, and is not in the time;
2. as several copies at once, for each number in ``at_once`` that fits into the cores and the memory just measured.

**Results** are in ``<output_root>/<campaign>-trial/``, apart from the campaign's: ``trial.yaml`` has all numbers, and the table is
printed. Running again keeps finished tests. The compiled code stays in the caches of Firedrake and PyOP2, so the campaign profits.

Limits: memory is measured every two seconds and over a few evaluations only. run_campaign.py measures it again in every task.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import fnmatch
import math
import os
import statistics
import tempfile
import threading
from pathlib import Path
from typing import Any

from workflows.campaign import Campaign, Task, check_keys, check_tasks, fingerprints, load_campaign, select_tasks
from workflows.common import dump_yaml, load_yaml, read_csv, resolve_path, timestamp_utc
from workflows.job_memory import available_gb, total_gb
from workflows.run_campaign import DONE, Runner, only_one, run_tasks, tasks_to_run, versions

TRIAL_KEYS = {"campaign", "seed", "evaluations", "reserve_gb", "tests"}
TEST_KEYS = {"task", "at_once"}
#: a job's memory_gb should be this much above what was measured
MARGIN = 1.1


@dataclasses.dataclass(frozen=True)
class Test:
    """One training to try.

    Attributes:
        name: its task.
        copies: {number at once: names of the copies}; 1 is the training alone.
        planned: evaluations that the campaign gives it; None if some of its steps count Newton iterations instead.
        given_gb: memory_gb in the campaign.
    """

    name: str
    copies: dict[int, tuple[str, ...]]
    planned: int | None
    given_gb: float


# --- the trial's tasks -------------------------------------------------------------------------------------


def shortened(optimizer: dict[str, Any], evaluations: int) -> tuple[dict[str, Any], int | None]:
    """Return an optimizer section that stops early, and the evaluations that it had, None if it counts other things.

    A stage of another backend than SciPy and Optax gets one iteration: a Newton iteration has many Hessian-vector products.
    """
    section = copy.deepcopy(optimizer)
    if section.get("stages"):
        planned, first_order = 0, [stage.get("backend", "scipy") in ("scipy", "optax") for stage in section["stages"]]
        for stage, simple in zip(section["stages"], first_order):
            planned += int(stage["maxiter"])
            stage["maxiter"] = min(evaluations if simple else 1, int(stage["maxiter"]))
        return section, planned if all(first_order) else None
    if section.get("maxiter") is None:
        return section, 0
    planned = int(section["maxiter"])
    section["maxiter"] = min(evaluations, planned)
    return section, planned


def trial_task(task: Task, evaluations: int) -> tuple[Task, int | None]:
    """Return a training that stops after a few evaluations per step, and the evaluations that it had, None if unknown.

    Raises:
        ValueError: the task is no training through the model.
    """
    steps = [step for step in task.spec.get("steps", []) if "pretrain" not in step]
    if task.kind != "train" or not steps:
        raise ValueError(f"{task.name} is no training through the model")
    spec = copy.deepcopy(task.spec)
    spec["base"]["optimizer"], common = shortened(spec["base"].get("optimizer") or {}, evaluations)
    planned = []
    for step in spec["steps"]:
        if "pretrain" in step:
            continue
        own = common
        if "optimizer" in step:
            step["optimizer"], own = shortened(step["optimizer"], evaluations)
            own = common if own == 0 else own
        planned.append(own)
    return dataclasses.replace(task, spec=spec, may_fail=False), None if None in planned else sum(planned)


def load_trial(path: Path, only: list[str] | None = None, output_root: str | None = None, cores: int | None = None,
               memory: float | None = None) -> tuple[Campaign, list[Test], dict[str, Any]]:
    """Return the trial's campaign with all its tasks, the tests, and the loaded file.

    Args:
        path: the trial file.
        only: patterns of the tasks to test; None for all.
        output_root, cores, memory: instead of the campaign's.

    Raises:
        ValueError: unknown keys, no such training, or a pattern that matches no test.
    """
    loaded = load_yaml(path)
    check_keys(loaded, TRIAL_KEYS, str(path))
    evaluations = int(loaded.get("evaluations", 5))
    if evaluations < 3:
        raise ValueError("a trial needs at least 3 evaluations: the first one compiles and does not count")
    full = load_campaign(resolve_path(loaded["campaign"], path.parent), [int(loaded.get("seed", 0))], output_root)
    campaign = dataclasses.replace(full, name=f"{full.name}-trial", root=full.root.parent / f"{full.name}-trial",
                                   cores=cores or full.cores, memory_gb=memory or full.memory_gb)
    entries = [entry for entry in loaded["tests"] if only is None or any(fnmatch.fnmatch(entry["task"], pattern) for pattern in only)]
    if not entries:
        raise ValueError(f"--only {only} matches no test of {[entry['task'] for entry in loaded['tests']]}")
    needs, tests, trials = [], [], {}
    for entry in entries:
        check_keys(entry, TEST_KEYS, f"test {entry.get('task')}")
        name = entry["task"]
        if name not in full.tasks:
            raise ValueError(f"the test {name} is no task of the campaign with seed {loaded.get('seed', 0)}")
        task, planned = trial_task(full.tasks[name], evaluations)
        needs += task.needs
        copies = {}
        for number in dict.fromkeys([1, *map(int, entry.get("at_once") or [])]):
            copies[number] = tuple(f"{name}/{number}-at-once/{k}" for k in range(number)) if number > 1 else (f"{name}/alone",)
            trials.update({other: dataclasses.replace(task, name=other, spec=copy.deepcopy(task.spec)) for other in copies[number]})
        tests.append(Test(name, copies, planned, task.memory_gb))
    tasks = {**(select_tasks(full.tasks, list(dict.fromkeys(needs))) if needs else {}), **trials}
    return dataclasses.replace(campaign, tasks=tasks), tests, loaded


# --- running ---------------------------------------------------------------------------------------------------


class Guard:
    """Stops a runner before the machine runs out of memory, within a with block.

    Attributes:
        lowest: the least memory in GB that was left, None if unknown.
        stopped: whether the runner was stopped.
    """

    def __init__(self, runner: Runner, reserve_gb: float, interval: float = 0.5):
        """Watch every so many seconds."""
        self.runner, self.reserve, self.interval = runner, reserve_gb, interval
        self.lowest, self.stopped = available_gb(), False
        self._end = threading.Event()
        self._thread = threading.Thread(target=self._watch, daemon=True)

    def __enter__(self) -> Guard:
        """Start watching."""
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        """Stop watching."""
        self._end.set()
        self._thread.join()

    def _watch(self) -> None:
        """Compare the memory that is left with the reserve."""
        while not self._end.wait(self.interval):
            left = available_gb()
            if left is None:
                return
            self.lowest = min(self.lowest, left)
            if left < self.reserve:
                self.stopped = True
                self.runner.stop()
                return


def run_together(campaign: Campaign, digests: dict[str, str], names: tuple[str, ...], launcher: str, reserve_gb: float) -> dict[str, Any]:
    """Run tasks at the same time, whatever memory they are given, unless all have finished before.

    Returns:
        {state: finished, failed or out of memory; lowest_available_gb}
    """
    runner = Runner(dataclasses.replace(campaign, memory_gb=math.inf), digests, launcher)
    note = campaign.root / "status" / Path(names[0]).parent / f"{Path(names[0]).name}.memory.yaml"
    statuses = [runner.status(campaign.tasks[name]) for name in names]
    if note.exists() and all(status["state"] in DONE and status["digest"] == digests[name] for name, status in zip(names, statuses)):
        return load_yaml(note)
    with Guard(runner, reserve_gb) as guard:
        states = run_tasks(runner, {name: campaign.tasks[name] for name in names}, set(names))
    state = "out of memory" if guard.stopped else "finished" if all(entry in DONE for entry in states.values()) else "failed"
    result = {"state": state, "lowest_available_gb": None if guard.lowest is None else round(guard.lowest, 1)}
    dump_yaml(result, note)
    return result


def seconds_per_evaluation(rows: list[dict[str, Any]]) -> float | None:
    """The time of one evaluation of the loss and its gradient, from the rows of a history.csv.

    It starts at the first row, after the first evaluation has compiled, and ends before the first Hessian-vector product.
    """
    rows = [row for row in rows if not float(row.get("nhvp") or 0)]
    if len(rows) < 2:
        return None
    count = float(rows[-1]["njev"]) - float(rows[0]["njev"])
    return (float(rows[-1]["seconds"]) - float(rows[0]["seconds"])) / count if count > 0 else None


def measured(campaign: Campaign, names: tuple[str, ...]) -> dict[str, Any]:
    """The largest memory of tasks that have finished, and the median of their times."""
    statuses = [load_yaml(campaign.root / "status" / f"{name}.yaml") for name in names]
    peaks = [status["peak_memory_gb"] for status in statuses if status.get("peak_memory_gb")]
    times = []
    for name in names:
        history = campaign.root / name / campaign.tasks[name].results.job_dir / "history.csv"
        times.append(seconds_per_evaluation(read_csv(history)) if history.exists() else None)
    times = [value for value in times if value is not None]
    return {"peak_memory_gb": max(peaks) if peaks else None, "seconds_per_evaluation": statistics.median(times) if times else None,
            "minutes": round(max(status.get("seconds", 0.0) for status in statuses) / 60.0, 1)}


def run_test(campaign: Campaign, digests: dict[str, str], test: Test, launcher: str, reserve_gb: float) -> dict[str, Any]:
    """Run one test and return its row of trial.yaml."""
    ranks = campaign.tasks[test.copies[1][0]].ranks
    row: dict[str, Any] = {"task": test.name, "ranks": ranks, "given_gb": test.given_gb, "planned_evaluations": test.planned}
    row.update(run_together(campaign, digests, test.copies[1], launcher, reserve_gb))
    if row["state"] != "finished":
        return row
    row.update(measured(campaign, test.copies[1]))
    peak, alone = row["peak_memory_gb"], row["seconds_per_evaluation"]
    if peak:
        row["suggested_gb"] = math.ceil(MARGIN * peak)
        row["fit_at_once"] = min(campaign.cores // ranks, int(campaign.memory_gb // row["suggested_gb"]))
    if alone and test.planned:
        row["hours_planned"] = round(alone * test.planned / 3600.0, 2)
    row["at_once"] = []
    for number, names in test.copies.items():
        if number == 1:
            continue
        entry: dict[str, Any] = {"copies": number}
        if number * ranks > campaign.cores or (peak and number * peak > campaign.memory_gb):
            entry["state"] = "does not fit"
        else:
            entry.update(run_together(campaign, digests, names, launcher, reserve_gb))
            if entry["state"] == "finished":
                entry.update(measured(campaign, names))
                if alone and entry["seconds_per_evaluation"]:
                    entry["slowdown"] = round(entry["seconds_per_evaluation"] / alone, 2)
                    entry["throughput"] = round(number / entry["slowdown"], 2)
        row["at_once"].append(entry)
    return row


def machine() -> dict[str, Any]:
    """What the results belong to: the processor, its cores, the memory and the code."""
    model = "unknown"
    if Path("/proc/cpuinfo").exists():
        lines = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines()
        model = next((line.split(":", 1)[1].strip() for line in lines if line.startswith("model name")), model)
    memory = total_gb()
    return {"processor": model, "threads": os.cpu_count(), "memory_gb": None if memory is None else round(memory, 1), **versions()}


# --- output -------------------------------------------------------------------------------------------------------


def text(value: Any, form: str = ".1f") -> str:
    """A number for the table, '-' if there is none."""
    return "-" if value is None else format(value, form)


def table(rows: list[dict[str, Any]]) -> str:
    """The results as text."""
    lines = [f"{'training':<34} {'at once':>7} {'GB':>6} {'given':>6} {'s/eval':>7} {'slower':>7} {'faster':>7} {'hours':>6}  state"]
    for row in rows:
        lines.append(f"{row['task']:<34} {1:>7} {text(row.get('peak_memory_gb')):>6} {row['given_gb']:>6g} "
                     f"{text(row.get('seconds_per_evaluation')):>7} {'':>7} {'':>7} {text(row.get('hours_planned')):>6}  {row['state']}")
        for entry in row.get("at_once", []):
            slowdown, throughput = (text(entry.get(key), ".2f") for key in ("slowdown", "throughput"))
            lines.append(f"{'':<34} {entry['copies']:>7} {text(entry.get('peak_memory_gb')):>6} {'':>6} "
                         f"{text(entry.get('seconds_per_evaluation')):>7} {slowdown:>7} {throughput:>7} {'':>6}  {entry['state']}")
    lines += ["", "GB: largest memory of one job; given: memory_gb in the campaign; s/eval: one loss with its gradient;",
              "slower: time of an evaluation relative to the job alone; faster: work of all copies relative to one job after the other;",
              "hours: all evaluations that the campaign gives this training, alone"]
    changes = [f"  {row['task']}: memory_gb {row['given_gb']:g} -> {row['suggested_gb']}" for row in rows
               if row.get("suggested_gb") and row["suggested_gb"] != math.ceil(row["given_gb"])]
    if changes:
        lines += ["", f"memory_gb with {round(100 * (MARGIN - 1))} % to spare:", *changes]
    return "\n".join(lines)


def run_trial(path: Path, only: list[str] | None = None, dry_run: bool = False, output_root: str | None = None, cores: int | None = None,
              memory: float | None = None, launcher: str = "mpiexec") -> list[dict[str, Any]]:
    """Check a trial and run it; returns the rows of trial.yaml. The arguments are those of the command line.

    Raises:
        ValueError: anything wrong in the files.
        RuntimeError: something that the tests need has failed.
    """
    campaign, tests, loaded = load_trial(path, only, output_root, cores, memory)
    with tempfile.TemporaryDirectory() as temporary:
        check_tasks(campaign.tasks, Path(temporary))
    trials = {name for test in tests for names in test.copies.values() for name in names}
    needed = {name: task for name, task in campaign.tasks.items() if name not in trials}
    print(f"{len(needed)} tasks that the tests need: {', '.join(needed)}")
    for test in tests:
        print(f"  {test.name}: alone{''.join(f', {number} at once' for number in test.copies if number > 1)}")
    print(f"-> {campaign.root}", flush=True)
    if dry_run:
        return []
    digests, reserve, rows = fingerprints(campaign.tasks), float(loaded.get("reserve_gb", 3)), []
    with only_one(campaign.root):
        runner = Runner(campaign, digests, launcher)
        states = run_tasks(runner, tasks_to_run(runner, needed, set()), set())
        bad = [name for name, state in states.items() if state not in DONE]
        if bad:
            raise RuntimeError(f"the tests need {', '.join(bad)}, which did not finish; see {campaign.root / 'logs'}")
        for test in tests:
            rows.append(run_test(campaign, digests, test, launcher, reserve))
            dump_yaml({"created_at": timestamp_utc(), "machine": machine(), "cores": campaign.cores, "memory_gb": campaign.memory_gb,
                       "launcher": launcher, "tests": rows}, campaign.root / "trial.yaml")
    print(f"\n{table(rows)}\n\n-> {campaign.root / 'trial.yaml'}")
    return rows


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description="Measure the memory and speed of a campaign's trainings on this machine.")
    parser.add_argument("trial_cfg", help="Trial file, relative to the repository's root")
    parser.add_argument("--dry-run", action="store_true", help="Check the tests and list them")
    parser.add_argument("--only", nargs="+", metavar="NAME", help="Patterns of the tasks to test")
    parser.add_argument("--output-root", help="Directory of the trial's directory")
    parser.add_argument("--cores", type=int, help="Cores that jobs may use together")
    parser.add_argument("--memory-gb", type=float, help="Memory that jobs may use together")
    parser.add_argument("--launcher", default="mpiexec", help="Command that starts MPI jobs, with its options")
    return parser.parse_args()


def main() -> None:
    """Run the trial of the command line."""
    args = parse_args()
    rows = run_trial(resolve_path(args.trial_cfg), args.only, args.dry_run, args.output_root, args.cores, args.memory_gb, args.launcher)
    if any(row["state"] == "failed" for row in rows):
        raise SystemExit("some tests failed; see the logs")


if __name__ == "__main__":
    main()
