"""Run offline fits and optimizations in order, each starting where the previous one stopped.

A sequence spec lists steps. Each step is an ordinary spec of ``pretrain_nn`` or ``optimize_params``, made from a base
spec and the step's own changes, and runs as an ordinary job in its own MPI processes. What a step has trained, the
network weights and the listed parameters, becomes the start of the next one::

    sequence_name: curriculum
    base: optimize.cfg                # an optimization spec: a file, relative to this one, or a mapping
    steps:
      - {name: offline, pretrain: pretrain.cfg}
      - {name: h5,  losses: [{type: windowed, window_steps: 5}],  optimizer: {maxiter: 100}}
      - {name: h20, losses: [{type: trajectory, obs_every: 5}],   optimizer: {maxiter: 100}}
    output_root: runs/sequences

This is for changes that ``optimizer.stages`` cannot make, because they change the problem: the loss, the window, the truth
or what is free. ``optimizer.stages`` changes the optimizer on one problem.

Changes. A step's mappings are merged into those of the base; lists and values replace, and ``null`` removes an entry. A
``pretrain`` step starts from its own spec instead, and takes ``truth`` and ``model_changes`` from the base if it has none.

What is passed on:

- the weights of every network, as its ``weights_file``. The networks of all steps must have the same settings;
- the values of the parameters that a step lists, as ``initial``. If the next step does not list one, it is kept fixed.

A step must be a single job: one loss, and one truth run or several with ``truth.mode: joint`` or ``joint-models``.

Output, in ``<output_root>/<sequence_name>/``:

- ``<k>-<name>/step.cfg``: the spec of step k as it ran, with what it got from the previous steps;
- ``<k>-<name>/<job>/`` or ``<k>-<name>/``: what optimize_params or pretrain_nn writes;
- ``sequence.yaml``: one entry per finished step, with losses and evaluations, and what the last one ended with.

All steps are checked before the first one starts. Running the same sequence again skips the finished steps; ``--from NAME``
repeats that step and those after it. A finished step whose spec has changed is an error.

This process does not use MPI, JAX or Firedrake; it starts the jobs with ``<launcher> -n <ranks>``, or directly for one rank.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import yaml

from workflows.common import (
    PROJECT_ROOT,
    dump_yaml,
    load_yaml,
    resolve_path,
    resolve_runs_root,
    resolve_truth_runs,
    timestamp_utc,
)
from workflows.learned import (
    METRIC_NETWORKS,
    active_learned_blocks,
    apply_model_changes,
    network_settings,
    normalize_model_changes,
    set_weights_file,
    weight_file_paths,
)

SEQUENCE_KEYS = ("sequence_name", "base", "steps", "output_root")
#: what a step may change; optimization_name, pretrain_name and output_root belong to the sequence
OPTIMIZE_KEYS = ("truth", "target", "model_changes", "overrides", "networks", "parameters", "penalties", "window", "losses",
                 "normalize", "optimizer")
PRETRAIN_KEYS = ("truth", "outputs", "model_changes", "block", "target", "target_changes", "derivative_weight",
                 "reference_rates", "optimizer")
#: targets whose result a next step can start from; an optimized initial state is not passed on
TARGETS = ("coeffs", "ic-params")
#: settings of a learned block that may differ between steps: they do not change what given weights mean
FREE_SETTINGS = ("weights_file", "seed", "treat_as_coeffs", "coeffs", "quadrature_degree", "k_r", "q_p")


@dataclasses.dataclass(frozen=True)
class Step:
    """One step of a sequence, before it gets anything from the others.

    Attributes:
        name: the step's name.
        kind: 'pretrain' or 'optimize'.
        spec: its spec with absolute paths.
        own: the entries that the sequence spec gives for this step.
        directory: where its results go.
    """

    name: str
    kind: str
    spec: dict[str, Any]
    own: dict[str, Any]
    directory: Path


@dataclasses.dataclass(frozen=True)
class Carried:
    """What the steps so far have trained.

    Attributes:
        weights: {learned block: (weights file, the block's settings)}.
        parameters: {dotted path: value}, None for a value that is not known yet (when the sequence is checked).
    """

    weights: dict[str, tuple[str, dict[str, Any]]] = dataclasses.field(default_factory=dict)
    parameters: dict[str, float | None] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class Plan:
    """A checked step.

    Attributes:
        model_parameters: cfg of the step's model (of the first truth run).
        parameters: the paths of the parameters that the spec lists.
        job_dir: directory of the job's results.
        result: the file that exists once the step is finished.
    """

    model_parameters: dict[str, Any]
    parameters: tuple[str, ...]
    job_dir: Path
    result: Path


# --- the sequence spec -----------------------------------------------------------------------------


def merge(base: dict[str, Any], changes: dict[str, Any]) -> dict[str, Any]:
    """Return base with changes: mappings are merged, lists and values replace, None removes an entry."""
    merged = copy.deepcopy(base)
    for key, value in changes.items():
        if value is None:
            merged.pop(key, None)
        elif isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def with_absolute_paths(spec: dict[str, Any], directory: Path) -> dict[str, Any]:
    """Return a spec whose truth and optimizer paths no longer depend on where its file is.

    Args:
        spec: an optimization or pretraining spec, or a part of one.
        directory: the directory of the file it is from.
    """
    spec = copy.deepcopy(spec)
    truth = spec.get("truth")
    if isinstance(truth, dict):
        if truth.get("manifest"):
            truth["manifest"] = str(resolve_path(truth["manifest"], directory))
        if truth.get("runs"):
            truth["runs"] = [{**entry, "run_dir": str(resolve_path(entry["run_dir"], directory))} if isinstance(entry, dict)
                             else str(resolve_path(entry, directory)) for entry in truth["runs"]]
    optimizer = spec.get("optimizer")
    if isinstance(optimizer, dict):
        for stage in [optimizer, *(optimizer.get("stages") or [])]:
            section = stage.get("pyrol")
            if isinstance(section, dict) and isinstance(section.get("parameter_file"), str):
                section["parameter_file"] = str(resolve_path(section["parameter_file"], directory))
    return spec


def load_part(part: Any, directory: Path, what: str) -> dict[str, Any]:
    """Return a spec given as a mapping or as the path of a file, with absolute paths.

    Args:
        part: the mapping, or a path relative to directory.
        directory: the directory of the sequence spec.
        what: the entry's name, for the messages.
    """
    if isinstance(part, dict):
        return with_absolute_paths(part, directory)
    if not isinstance(part, str):
        raise ValueError(f"{what} must be a spec file or a mapping, got {part!r}")
    path = resolve_path(part, directory)
    if not path.is_file():
        raise ValueError(f"{what}: {path} does not exist")
    return with_absolute_paths(load_yaml(path), path.parent)


def load_sequence(path: Path) -> tuple[Path, list[Step]]:
    """Return (output directory, steps) of a sequence spec.

    Raises:
        ValueError: unknown keys, or missing, repeated or unusable step names.
    """
    sequence = load_yaml(path)
    unknown = sorted(set(sequence) - set(SEQUENCE_KEYS))
    if unknown:
        raise ValueError(f"unknown sequence keys {unknown}; allowed: {list(SEQUENCE_KEYS)}")
    entries = sequence.get("steps")
    if not isinstance(entries, list) or not entries or not all(isinstance(entry, dict) for entry in entries):
        raise ValueError("steps must be a non-empty list of mappings")
    base = load_part(sequence.get("base") or {}, path.parent, "base")
    root = resolve_runs_root(sequence.get("output_root", "runs/sequences")) / str(sequence.get("sequence_name", path.stem))
    steps: list[Step] = []
    for k, entry in enumerate(entries, start=1):
        name = str(entry.get("name", ""))
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError(f"step {k} needs a name of letters, digits, _ and -, got {name!r}")
        if name in [step.name for step in steps]:
            raise ValueError(f"two steps are called {name!r}")
        kind = "pretrain" if "pretrain" in entry else "optimize"
        own = with_absolute_paths({key: value for key, value in entry.items() if key not in ("name", "pretrain")}, path.parent)
        allowed = PRETRAIN_KEYS if kind == "pretrain" else OPTIMIZE_KEYS
        unknown = sorted(set(own) - set(allowed))
        if unknown:
            raise ValueError(f"step {name!r} has unknown keys {unknown}; this kind of step may change {list(allowed)}")
        if kind == "pretrain":
            start = load_part(entry["pretrain"], path.parent, f"step {name!r}: pretrain")
            start = {**{key: copy.deepcopy(base[key]) for key in ("truth", "model_changes") if key in base}, **start}
        else:
            start = base
        spec = merge(start, own)
        directory = root / f"{k:02d}-{name}"
        spec["pretrain_name" if kind == "pretrain" else "optimization_name"] = directory.name
        spec["output_root"] = str(root)
        steps.append(Step(name, kind, spec, own, directory))
    return root, steps


# --- what is passed on -------------------------------------------------------------------------------


def weights_path(block: str) -> str:
    """The dotted path of a learned block's weights_file in a cfg."""
    return f"{block}.networks.{METRIC_NETWORKS[block]}.weights_file" if block in METRIC_NETWORKS else f"{block}.weights_file"


def given_weights_file(spec: dict[str, Any], block: str) -> Any:
    """The weights_file that a spec's model_changes give a learned block, or None."""
    changes = normalize_model_changes(spec.get("model_changes"))
    if weights_path(block) in changes["overrides"]:
        return changes["overrides"][weights_path(block)]
    try:
        return network_settings(changes["blocks"], block).get("weights_file")
    except (KeyError, TypeError):
        return None


def with_carried(step: Step, carried: Carried) -> dict[str, Any]:
    """Return the step's spec with the weights and parameter values of the previous steps as its start.

    Raises:
        ValueError: the step itself gives a start for something that it gets from a previous step, does not use a
            trained network, or changes its settings.
    """
    spec = copy.deepcopy(step.spec)
    if carried.weights:
        changes = normalize_model_changes(spec.get("model_changes"))
        truth = resolve_truth_runs(spec.get("truth") or {}, PROJECT_ROOT)[0]["parameters"]
        model = apply_model_changes(truth, changes)
        active = active_learned_blocks(model)
        for block, (path, settings) in carried.weights.items():
            if block not in active:
                raise ValueError(f"step {step.name!r} does not use {block}, which a previous step has trained")
            if given_weights_file(step.own, block) is not None:
                raise ValueError(f"step {step.name!r} gives a weights_file for {block}, but gets its weights from the previous step")
            ours = network_settings(model, block)
            different = sorted(key for key in {*ours, *settings} - set(FREE_SETTINGS) if ours.get(key) != settings.get(key))
            if different:
                raise ValueError(f"step {step.name!r} changes {different} of {block}; the weights of the previous step would mean "
                                 "something else")
            if weights_path(block) in changes["overrides"] or block not in changes["blocks"]:
                changes["overrides"][weights_path(block)] = path
            else:
                set_weights_file(changes["blocks"], block, path)
        spec["model_changes"] = changes
    if step.kind == "pretrain":
        return spec
    own = step.own.get("parameters") or {}
    parameters = dict(spec.get("parameters") or {})
    for name, value in carried.parameters.items():
        entry = own.get(name)
        if entry is not None and (not isinstance(entry, dict) or entry.get("initial") is not None
                                  or not isinstance(entry.get("fixed", False), bool)):
            raise ValueError(f"step {step.name!r} gives a value for {name}, but gets it from the previous step")
        entry = parameters.get(name, {"fixed": True})
        # the shorthands {name: value} and {fixed: value}
        entry = dict(entry) if isinstance(entry, dict) else {}
        entry["fixed"] = entry.get("fixed", False) is not False
        if value is not None:
            entry["initial"] = value
        parameters[name] = entry
    if parameters:
        spec["parameters"] = parameters
    return spec


def trained_by(step: Step, plan: Plan, carried: Carried, result: dict[str, Any] | None) -> Carried:
    """Return what the sequence has trained after a step.

    Args:
        step: the step.
        plan: its plan.
        carried: what it started from.
        result: its result file, or None before it ran (the values of the parameters are then None).
    """
    weights, parameters = dict(carried.weights), dict(carried.parameters)
    if step.kind == "pretrain":
        block = step.spec["block"]
        weights[block] = (str(plan.job_dir / "weights.npz"), copy.deepcopy(network_settings(plan.model_parameters, block)))
        return Carried(weights, parameters)
    blocks = active_learned_blocks(plan.model_parameters)
    for block, files in weight_file_paths(plan.job_dir, blocks).items():
        weights[block] = (files["optimal"], copy.deepcopy(network_settings(plan.model_parameters, block)))
    for name in plan.parameters:
        parameters[name] = None if result is None else float(result["parameters"][name]["optimal"])
    return Carried(weights, parameters)


# --- checking and running ------------------------------------------------------------------------------


def check_step(step: Step, spec: dict[str, Any]) -> Plan:
    """Check a step's complete spec exactly as its job will, and return its plan. Needs the truth runs' cfgs.

    Raises:
        ValueError: whatever the job would refuse, more than one job, or a target that nothing can continue from.
    """
    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary) / "step.cfg"
        dump_yaml(spec, path)
        try:
            if step.kind == "pretrain":
                from workflows.pretrain_nn import check_pretrain_runs, load_pretrain_spec

                loaded = load_pretrain_spec(path)
                truth_runs = resolve_truth_runs(loaded.get("truth") or {}, path.parent)
                check_pretrain_runs(loaded, truth_runs)
                model = apply_model_changes(truth_runs[0]["parameters"], loaded["model_changes"])
                return Plan(model, (), step.directory, step.directory / "pretrain.yaml")
            from workflows.optimize_params import is_steady_state_spec, load_spec, plan_jobs

            if spec.get("target") not in TARGETS:
                raise ValueError(f"target must be one of {list(TARGETS)}, not {spec.get('target')!r}: an optimized state is not "
                                 "passed on")
            steady, truth_runs = is_steady_state_spec(path)
            if steady:
                raise ValueError("sequences are for time-dependent truth runs")
            loaded = load_spec(path)
            jobs = plan_jobs(loaded, truth_runs, step.directory)
        except (ValueError, KeyError) as error:
            raise ValueError(f"step {step.name!r}: {error}") from error
    if len(jobs) != 1:
        raise ValueError(f"step {step.name!r} is {len(jobs)} jobs ({', '.join(job['name'] for job in jobs)}), but a step must be one: "
                         "give it one loss, and one truth run or truth.mode joint or joint-models")
    model = apply_model_changes(truth_runs[0]["parameters"], loaded["model_changes"])
    return Plan(model, tuple(loaded["parameters"]), jobs[0]["job_dir"], jobs[0]["job_dir"] / "result.yaml")


def check_steps(steps: list[Step]) -> tuple[list[Plan], list[Carried]]:
    """Check all steps in order, without running them; returns their plans and what will have been trained after each."""
    plans, trained = [], [Carried()]
    for step in steps:
        plans.append(check_step(step, with_carried(step, trained[-1])))
        trained.append(trained_by(step, plans[-1], trained[-1], None))
    return plans, trained[1:]


def job_command(kind: str, cfg: Path, ranks: int, launcher: str) -> list[str]:
    """The command that runs a step's spec; one rank needs no launcher."""
    module = "workflows.pretrain_nn" if kind == "pretrain" else "workflows.optimize_params"
    prefix = [] if ranks == 1 else [*shlex.split(launcher), "-n", str(ranks)]
    return [*prefix, sys.executable, "-m", module, str(cfg)]


def run_command(command: list[str]) -> int:
    """Run a command in the repository's root with this process's output, and return its exit code."""
    return subprocess.run(command, cwd=PROJECT_ROOT, check=False).returncode


def step_summary(step: Step, plan: Plan, result: dict[str, Any]) -> dict[str, Any]:
    """Return a finished step's entry in sequence.yaml. Offline fits have no evaluations of the model (njev: 0)."""
    summary = {"name": step.name, "kind": step.kind, "directory": str(plan.job_dir),
               "initial_loss": result.get("initial_loss"), "final_loss": result.get("final_loss")}
    if step.kind == "pretrain":
        return {**summary, "nit": result.get("nit"), "nfev": 0, "njev": 0, "nhvp": 0}
    optimizer = result["optimizer"]
    return {**summary, "loss": result["loss_label"], "seconds": result["optimize_seconds"],
            **{key: optimizer[key] for key in ("nit", "nfev", "njev", "nhvp")}, "message": optimizer["message"]}


def write_sequence_summary(root: Path, source: Path, rows: list[dict[str, Any]], carried: Carried, count: int) -> None:
    """Write sequence.yaml: the finished steps, the total evaluations of the model, and what has been trained."""
    dump_yaml({
        "created_at": timestamp_utc(),
        "source_cfg": str(source),
        "finished": len(rows) == count,
        "steps": rows,
        "total": {key: sum(row[key] for row in rows) for key in ("nfev", "njev", "nhvp")},
        "weights_files": {block: path for block, (path, _) in carried.weights.items()},
        "parameters": dict(carried.parameters),
    }, root / "sequence.yaml")


def run_sequence(path: Path, ranks: int = 1, launcher: str = "mpiexec", start_from: str | None = None,
                 dry_run: bool = False) -> None:
    """Check a whole sequence, then run its unfinished steps in order.

    Args:
        path: the sequence spec.
        ranks: MPI ranks of every job.
        launcher: the command that starts MPI jobs, with its options.
        start_from: repeat this step and those after it, even if they are finished.
        dry_run: only check.

    Raises:
        ValueError: a step that its job would refuse, or a finished step whose spec has changed.
        RuntimeError: a job failed.
    """
    root, steps = load_sequence(path)
    names = [step.name for step in steps]
    if start_from is not None and start_from not in names:
        raise ValueError(f"--from {start_from}: the steps are {names}")
    print(f"Sequence {root.name}: {len(steps)} steps -> {root}", flush=True)
    for step, plan in zip(steps, check_steps(steps)[0]):
        print(f"  {step.directory.name}: {step.kind} -> {plan.job_dir.name}", flush=True)
    if dry_run:
        return

    carried, rows, repeat = Carried(), [], False
    for step in steps:
        # as it will be read from step.cfg
        spec = yaml.safe_load(yaml.safe_dump(with_carried(step, carried)))
        plan = check_step(step, spec)
        cfg = step.directory / "step.cfg"
        repeat = repeat or step.name == start_from
        if not repeat and plan.result.exists() and cfg.exists():
            if load_yaml(cfg) != spec:
                raise ValueError(f"step {step.name!r} is finished, but its spec has changed since ({cfg}); use --from {step.name} "
                                 "to repeat it and the steps after it, or another sequence_name")
            print(f"Step {step.directory.name}: finished before", flush=True)
        else:
            plan.result.unlink(missing_ok=True)
            dump_yaml(spec, cfg)
            print(f"Step {step.directory.name}", flush=True)
            code = run_command(job_command(step.kind, cfg, ranks, launcher))
            if code != 0 or not plan.result.exists():
                raise RuntimeError(f"step {step.name!r} failed (exit code {code}); run the sequence again to continue from it")
        result = load_yaml(plan.result)
        carried = trained_by(step, plan, carried, result)
        rows.append(step_summary(step, plan, result))
        write_sequence_summary(root, path, rows, carried, len(steps))
    print(f"Sequence {root.name} finished: {sum(row['njev'] for row in rows)} gradient evaluations", flush=True)


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description="Run offline fits and optimizations in order, passing on what they train.")
    parser.add_argument("sequence_cfg", help="Sequence spec, relative to the repository's root")
    parser.add_argument("--ranks", type=int, default=1, help="MPI ranks of every job")
    parser.add_argument("--launcher", default="mpiexec", help="Command that starts MPI jobs, e.g. 'mpiexec --bind-to core'")
    parser.add_argument("--from", dest="start_from", metavar="NAME", help="Repeat this step and those after it")
    parser.add_argument("--dry-run", action="store_true", help="Check all steps without running them")
    return parser.parse_args()


def main() -> None:
    """Run the sequence of the command line."""
    args = parse_args()
    if args.ranks < 1:
        raise ValueError("--ranks must be at least 1")
    run_sequence(resolve_path(args.sequence_cfg), args.ranks, args.launcher, args.start_from, args.dry_run)


if __name__ == "__main__":
    main()
