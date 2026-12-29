"""Run a campaign: its truth runs, trainings and evaluations, several at a time, each after what it needs.

Usage (from the repository's root, in the environment of the runs)::

    python -m workflows.run_campaign <campaign.cfg> --dry-run        # check everything and list the tasks
    python -m workflows.run_campaign <campaign.cfg> --seeds 0        # run what is not finished yet
    python -m workflows.run_campaign <campaign.cfg> --only e3 'e1/final-*'

The files are described in workflows/campaign.py. Every task is checked before the first one starts, exactly as its own program
will, although the truth runs may not exist yet.

**What runs when.** A task starts once all it needs is finished and its cores and memory are free (``resources`` of the campaign,
or ``--cores``, ``--memory-gb``). Tasks that can start do so in the order of the files. A task runs these programs one after the
other, each in MPI processes of its own, so that memory is given back between them:

- a truth run: run_batch.py; a converted one: convert_state.py;
- a training: train_sequence.py, then validate.py for the last step;
- an evaluation: validate.py;
- a measurement: measure.py.

**Results**, in ``<output_root>/<campaign>/``: ``<task>/`` as its program writes it, ``logs/<task>.log``, and ``status/<task>.yaml``
with the state, the times, the largest memory that the task used, the commit and a digest of all settings.

**Running again** skips finished tasks and continues trainings after their last finished step. A finished task whose settings, or
those of a task it needs, have changed since is an error: repeat it with ``--redo``, which also repeats what depends on it.
If a task fails, the others go on, except those that need it, and the exit code is 1.

This process does not use MPI, JAX or Firedrake.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import dataclasses
import fcntl
import fnmatch
import importlib.metadata
import os
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from workflows.campaign import (
    Campaign,
    Task,
    check_tasks,
    evaluation_result,
    fingerprints,
    load_campaign,
    measure_spec,
    select_tasks,
    sequence_spec,
    started,
)
from workflows.common import PROJECT_ROOT, dump_yaml, load_yaml, resolve_path, timestamp_utc
from workflows.job_memory import PeakMemory

#: Set for every job unless already set. MPI libraries bind the ranks of a job to the first cores; several jobs on one machine
#: would then share these cores and leave the others idle. Both variables belong to Open MPI (4 and 5); MPICH does not bind.
JOB_ENVIRONMENT = {"OMPI_MCA_hwloc_base_binding_policy": "none", "PRTE_MCA_hwloc_default_binding_policy": "none", "OMP_NUM_THREADS": "1"}
DONE = ("finished", "accepted")


class Interrupted(RuntimeError):
    """The campaign was stopped while a task was running."""


@dataclasses.dataclass
class Runner:
    """Runs the programs of tasks, and stops them all when asked to.

    Attributes:
        campaign: the campaign, with checked tasks.
        digests: fingerprints of the tasks.
        launcher: the command that starts MPI jobs, with its options.
    """

    campaign: Campaign
    digests: dict[str, str]
    launcher: str
    processes: set[subprocess.Popen] = dataclasses.field(default_factory=set)
    lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)
    stopped: bool = False

    # --- status ------------------------------------------------------------------------------------

    def status_path(self, task: Task) -> Path:
        """The status file of a task."""
        return self.campaign.root / "status" / f"{task.name}.yaml"

    def status(self, task: Task) -> dict[str, Any]:
        """The status of a task; its state is 'new' before the first attempt."""
        path = self.status_path(task)
        return load_yaml(path) if path.exists() else {"state": "new"}

    # --- the programs of a task -------------------------------------------------------------------------

    def mpi(self, task: Task, module: str, *arguments: Any) -> list[str]:
        """The command that runs a workflow module on a task's ranks; one rank needs no launcher."""
        prefix = [] if task.ranks == 1 else [*shlex.split(self.launcher), "-n", str(task.ranks)]
        return [*prefix, sys.executable, "-m", f"workflows.{module}", *map(str, arguments)]

    def prepare(self, task: Task, redo: bool) -> list[list[str]]:
        """Write a task's files and return its commands.

        Args:
            task: a task whose needs are finished.
            redo: repeat a training from its first step, even if steps are finished.
        """
        root, directory = self.campaign.root, self.campaign.root / task.name
        spec = root / "specs" / f"{task.name}.cfg"
        if task.kind == "run":
            dump_yaml(task.spec, spec)
            return [self.mpi(task, "run_batch", spec, "--runs-root", directory.parent)]
        if task.kind == "convert":
            source, target = (root / need for need in task.needs)
            return [self.mpi(task, "convert_state", source, "--target", target / "run.cfg", "--out", directory)]
        if task.kind == "measure":
            dump_yaml(measure_spec(task, self.campaign.tasks, root, known=True), spec)
            return [self.mpi(task, "measure", spec)]
        values = None
        if task.starts_from:
            source = self.campaign.tasks[task.starts_from]
            values = (load_yaml(root / source.name / "sequence.yaml").get("parameters") or {}) if source.results.parameters else {}
        base = started(task, self.campaign.tasks, root, values)
        if task.kind == "evaluate":
            dump_yaml(evaluation_result(task, base), directory / "result.yaml")
            return [self.mpi(task, "validate", directory, "--no-initial-guess")]
        dump_yaml(sequence_spec(task, base, root), spec)
        command = [sys.executable, "-m", "workflows.train_sequence", str(spec), "--ranks", str(task.ranks), "--launcher", self.launcher]
        commands = [[*command, "--from", task.results.first_step] if redo else command]
        if task.results.optimized:
            commands.append(self.mpi(task, "validate", directory / task.results.job_dir, "--no-initial-guess"))
        return commands

    def run_command(self, command: list[str], log: Any, memory: PeakMemory) -> int:
        """Run a command with its output in a log, measure its memory, and return its exit code.

        Raises:
            Interrupted: the campaign has been stopped.
        """
        with self.lock:
            if self.stopped:
                raise Interrupted
            log.write(f"$ {shlex.join(command)}\n")
            log.flush()
            # a group of its own, so that stop reaches the MPI processes too
            process = subprocess.Popen(command, cwd=PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                       env={**JOB_ENVIRONMENT, **os.environ})
            self.processes.add(process)
        with memory.watching(process.pid):
            code = process.wait()
        with self.lock:
            self.processes.discard(process)
            if self.stopped:
                raise Interrupted
        return code

    def run_task(self, task: Task, redo: bool = False) -> str:
        """Run a task to its end, record its status and return its state: finished, failed, accepted or stopped."""
        status = {"state": "running", "digest": self.digests[task.name], "started_at": timestamp_utc(), **versions()}
        dump_yaml(status, self.status_path(task))
        log_path = self.campaign.root / "logs" / f"{task.name}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        begin, memory = time.monotonic(), PeakMemory()
        with open(log_path, "a", encoding="utf-8") as log:
            try:
                log.write(f"=== {task.name}, {status['started_at']}\n")
                state = "finished"
                for command in self.prepare(task, redo):
                    code = self.run_command(command, log, memory)
                    if code != 0:
                        state = "accepted" if task.may_fail else "failed"
                        status["error"] = f"exit code {code} of {shlex.join(command)}"
                        break
            except Interrupted:
                state = "stopped"
            except Exception as error:  # preparing the task failed: the other tasks go on
                state, status["error"] = "failed", f"{type(error).__name__}: {error}"
                log.write(f"{status['error']}\n")
        status.update(state=state, seconds=round(time.monotonic() - begin, 1))
        if memory.gb is not None:
            status["peak_memory_gb"] = round(memory.gb, 2)
        dump_yaml(status, self.status_path(task))
        return state

    def stop(self) -> None:
        """Terminate all running programs and start no more."""
        with self.lock:
            self.stopped = True
            for process in self.processes:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass


def versions() -> dict[str, str]:
    """The commit of the code (with '-dirty' if tracked files differ from it) and the version of Firedrake."""
    described = subprocess.run(["git", "describe", "--always", "--dirty", "--abbrev=12", "--exclude", "*"], cwd=PROJECT_ROOT,
                               capture_output=True, text=True, check=False).stdout.strip()
    try:
        firedrake = importlib.metadata.version("firedrake")
    except importlib.metadata.PackageNotFoundError:
        firedrake = "unknown"
    return {"commit": described or "unknown", "firedrake": firedrake}


# --- what is left to do ---------------------------------------------------------------------------------


def with_dependents(tasks: dict[str, Task], names: set[str]) -> set[str]:
    """Return the named tasks and all that need them, directly or not."""
    found = set(names)
    for name, task in tasks.items():
        if set(task.needs) & found:
            found.add(name)
    return found


def tasks_to_run(runner: Runner, tasks: dict[str, Task], redo: set[str]) -> dict[str, Task]:
    """Return the tasks that are not finished, or are to be repeated.

    Raises:
        ValueError: a finished task whose settings have changed.
    """
    todo, changed = {}, []
    for name, task in tasks.items():
        status = runner.status(task)
        if name in redo or status["state"] not in DONE:
            todo[name] = task
        elif status["digest"] != runner.digests[name]:
            changed.append(name)
    if changed:
        raise ValueError("the settings of these finished tasks, or of tasks they need, have changed since they ran: "
                         f"{', '.join(changed)}. Repeat them with --redo, or use another campaign name")
    return todo


def run_tasks(runner: Runner, todo: dict[str, Task], redo: set[str]) -> dict[str, str]:
    """Run tasks, as many at a time as fit, and return {task: state}.

    A task that fits starts even if one before it still waits for more memory.

    Args:
        runner: runs one task.
        todo: the tasks to run, in order. Tasks they need that are not among them must be finished.
        redo: those to repeat from the start.
    """
    campaign = runner.campaign
    waiting, states = dict(todo), {}
    running: dict[concurrent.futures.Future, Task] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=campaign.cores) as pool:
        try:
            while waiting or running:
                for name, task in list(waiting.items()):
                    needed = [states.get(need, "waiting") if need in todo else runner.status(campaign.tasks[need])["state"]
                              for need in task.needs]
                    if any(state in ("failed", "blocked", "accepted") for state in needed):
                        states[name] = "blocked"
                        print(f"{clock()} blocked   {name}: something it needs has failed", flush=True)
                        del waiting[name]
                        continue
                    cores = sum(other.ranks for other in running.values()) + task.ranks
                    memory = sum(other.memory_gb for other in running.values()) + task.memory_gb
                    if any(state != "finished" for state in needed) or cores > campaign.cores or memory > campaign.memory_gb:
                        continue
                    print(f"{clock()} started   {name}", flush=True)
                    running[pool.submit(runner.run_task, task, name in redo)] = task
                    del waiting[name]
                if not running:
                    continue
                done, _ = concurrent.futures.wait(running, return_when=concurrent.futures.FIRST_COMPLETED)
                for future in done:
                    task = running.pop(future)
                    states[task.name] = future.result()
                    print(f"{clock()} {states[task.name]:<9} {task.name} ({len(waiting)} waiting, {len(running)} running)", flush=True)
                    used = runner.status(task).get("peak_memory_gb") or 0.0
                    if used > task.memory_gb > 0.0:
                        print(f"{clock()} warning   {task.name} used {used:.1f} GB, more than memory_gb: {task.memory_gb:g}", flush=True)
        except KeyboardInterrupt:
            print("stopping the running tasks; run the campaign again to continue", flush=True)
            runner.stop()
            raise
    return states


def clock() -> str:
    """The local time, for the messages."""
    return time.strftime("%m-%d %H:%M:%S")


def print_plan(runner: Runner, tasks: dict[str, Task], todo: dict[str, Task]) -> None:
    """List the tasks with their state, and count them."""
    for name, task in tasks.items():
        state = runner.status(task)["state"] if name not in todo or runner.status(task)["state"] == "failed" else "to do"
        needs = f"  <- {', '.join(task.needs)}" if task.needs else ""
        print(f"  {state:<9} {task.kind:<8} {task.ranks:>2} cores {task.memory_gb:>4g} GB  {name}{needs}")
    kinds = {kind: sum(task.kind == kind for task in tasks.values()) for kind in ("run", "convert", "train", "evaluate", "measure")}
    print(
        f"{len(tasks)} tasks ({', '.join(f'{count} {kind}' for kind, count in kinds.items())}), "
        f"{len(todo)} to do -> {runner.campaign.root}",
        flush=True,
    )


def run_campaign(path: Path, only: list[str] | None = None, seeds: list[int] | None = None, redo: list[str] | None = None,
                 dry_run: bool = False, output_root: str | None = None, cores: int | None = None, memory_gb: float | None = None,
                 launcher: str = "mpiexec") -> dict[str, str]:
    """Check a campaign and run what is not finished; returns {task: state} of the tasks that ran or were blocked.

    Args:
        path: the campaign file.
        only: experiments and patterns of task names; None for all that are not on request.
        seeds: a subset of the campaign's seeds.
        redo: patterns of tasks to repeat, with those that need them.
        dry_run: only check and list.
        output_root, cores, memory_gb: instead of the campaign's.
        launcher: the command that starts MPI jobs.

    Raises:
        ValueError: anything that a task's program would refuse, or a finished task whose settings have changed.
    """
    campaign = load_campaign(path, seeds, output_root)
    tasks = select_tasks(campaign.tasks, only)
    campaign = dataclasses.replace(campaign, tasks=tasks, cores=cores or campaign.cores, memory_gb=memory_gb or campaign.memory_gb)
    for task in tasks.values():
        if task.ranks > campaign.cores or task.memory_gb > campaign.memory_gb:
            raise ValueError(f"{task.name} needs {task.ranks} cores and {task.memory_gb:g} GB, more than --cores and --memory-gb allow")
    with tempfile.TemporaryDirectory() as temporary:
        check_tasks(tasks, Path(temporary))
    runner = Runner(campaign, fingerprints(tasks), launcher)
    repeated = with_dependents(tasks, {name for pattern in redo or [] for name in select_named(tasks, pattern)})
    todo = tasks_to_run(runner, tasks, repeated)
    print_plan(runner, tasks, todo)
    if dry_run:
        return {}
    with only_one(campaign.root):
        return run_tasks(runner, todo, repeated)


@contextlib.contextmanager
def only_one(root: Path) -> Any:
    """Keep a second process from running the same campaign at the same time.

    Raises:
        RuntimeError: another process runs it.
    """
    root.mkdir(parents=True, exist_ok=True)
    with open(root / "lock", "w", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"another process is running the campaign in {root}") from error
        yield


def select_named(tasks: dict[str, Task], pattern: str) -> list[str]:
    """Return the tasks that an entry of --redo names, without those they need."""
    names = [name for name, task in tasks.items() if pattern == task.experiment or fnmatch.fnmatch(name, pattern)]
    if not names:
        raise ValueError(f"--redo {pattern} matches none of the selected tasks")
    return names


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description="Run a campaign of truth runs, trainings and evaluations.")
    parser.add_argument("campaign_cfg", help="Campaign file, relative to the repository's root")
    parser.add_argument("--dry-run", action="store_true", help="Check all tasks and list them")
    parser.add_argument("--only", nargs="+", metavar="NAME", help="Experiments or patterns of task names, and what they need")
    parser.add_argument("--seeds", nargs="+", type=int, help="Use only these seeds")
    parser.add_argument("--redo", nargs="+", metavar="NAME", help="Repeat these tasks and all that depend on them")
    parser.add_argument("--output-root", help="Directory of the campaign's directory")
    parser.add_argument("--cores", type=int, help="Cores that all running tasks may use together")
    parser.add_argument("--memory-gb", type=float, help="Memory that all running tasks may use together")
    parser.add_argument("--launcher", default="mpiexec", help="Command that starts MPI jobs, with its options")
    return parser.parse_args()


def main() -> None:
    """Run the campaign of the command line."""
    args = parse_args()
    states = run_campaign(resolve_path(args.campaign_cfg), args.only, args.seeds, args.redo, args.dry_run, args.output_root, args.cores,
                          args.memory_gb, args.launcher)
    bad = [name for name, state in states.items() if state not in DONE]
    if bad:
        sys.exit(f"{len(bad)} tasks did not finish: {', '.join(bad)}")


if __name__ == "__main__":
    main()
