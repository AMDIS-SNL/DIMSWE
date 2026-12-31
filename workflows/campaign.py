"""A campaign: many truth runs, trainings and evaluations described in a few files (read by run_campaign.py).

This module loads a campaign, expands it into tasks and checks them. It needs neither MPI, JAX nor Firedrake.

``campaign.cfg``::

    campaign: learned-microphysics
    output_root: runs/campaigns
    seeds: [0, 1, 2]
    ranks: 4                            # MPI ranks of a task that does not say otherwise
    resources: {cores: 20, memory_gb: 60}   # what all running tasks may use together
    truth: truth.cfg
    experiments: [e1_losses.cfg, ...]

**Truth runs** (``truth.cfg``)::

    defaults: {memory_gb: 4}
    runs:
      t-full: {template: ../../cfg/mtswe-h1-threewaymetric.cfg, changes: [{overrides: {mesh.nx: 25}}]}
      t-slow: {like: t-full, changes: [{overrides: {threewaymetric.k_cv: 24.3}}]}
      t-full-as-lp: {convert: t-full, target: t-lp}     # convert_state.py, to the model of the run t-lp

``changes`` lists model changes (``overrides``, ``blocks``; as in optimization specs), as mappings or files. ``like`` starts from
the cfg of another run.

**Experiments**::

    experiment: e1
    on_request: false                   # true: runs only if named with --only
    defaults: {memory_gb: 9, base: [base/train.cfg]}
    jobs:
      - name: fit-s{seed}
        base: [base/train.cfg, base/rates.cfg]
        steps: [{name: fit, pretrain: pretrain/formula.cfg}]
      - name: "{loss}-s{seed}"
        grid: {loss: {final: {type: final}, every-5: {type: trajectory, obs_every: 5}}}
        starts_from: e1/fit-s{seed}     # the trained weights and parameters of another job
        base: [base/train.cfg, base/rates.cfg]
        changes: {losses: ["{loss}"]}

- A job is a training sequence (train_sequence.py). ``base`` lists spec files or mappings that are merged in order, then
  ``changes``. Without ``steps`` it is one optimization of that spec.
- **Placeholders** ``{name}`` are replaced in all strings of a job: ``{seed}`` and the entries of ``grid``. A string that is only
  a placeholder becomes the value itself. Where the grid gives ``label: value``, names use the label. A job without
  ``{seed}`` in its name runs once. ``seeds`` limits a job to some of the campaign's seeds.
- **Truth runs** are given by their names in ``truth.runs``.
- ``evaluate: true`` makes a job that trains nothing. It runs the model of its spec on its truth runs and compares, like the
  validation of a trained model: for reference lines, held-out flows and weights used in another model.
- ``measure: {of: last, physics: {...}, losses: {...}, maps: {outputs: [...]}}`` makes a job that measures the model of its spec, or
  what the job that it starts from has trained, with measure.py: ``of: all`` measures the result of every step of that job, not
  only of the last. ``maps`` are those of the first truth run and of that job's validation or evaluation on it.
- ``memory_gb``, ``ranks``: what the job needs. ``may_fail: true``: a failure is a result and not repeated.

A task's directory is ``<output_root>/<campaign>/<task name>``.
"""

from __future__ import annotations

import copy
import dataclasses
import fnmatch
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

from workflows.common import (
    CONVERSION_SUMMARY,
    dump_yaml,
    ensure_output_sections,
    expand_parameter_grid,
    format_value_for_name,
    load_yaml,
    resolve_path,
    resolve_runs_root,
    resolve_truth_runs,
    timestamp_utc,
)
from workflows.convert_state import check_convertible, converted_parameters
from workflows.learned import apply_model_changes
from workflows.train_sequence import Carried, Step, check_steps, load_sequence, merge, with_carried

CAMPAIGN_KEYS = {"campaign", "output_root", "seeds", "ranks", "resources", "truth", "experiments"}
RUN_KEYS = {"template", "like", "changes", "convert", "target", "ranks", "memory_gb"}
EXPERIMENT_KEYS = {"experiment", "question", "on_request", "defaults", "jobs"}
JOB_KEYS = {"name", "grid", "seeds", "base", "changes", "steps", "starts_from", "evaluate", "measure", "ranks", "memory_gb", "may_fail"}
MEASURE_KEYS = {"of", "physics", "losses", "maps"}
#: what an evaluation reads from its spec; the rest of a training spec has no meaning for it
EVALUATION_KEYS = ("truth", "target", "model_changes", "parameters", "window")
MEASURED_KEYS = ("truth", "model_changes", "parameters", "window", "normalize")
TRUTH = "truth"
PLACEHOLDER = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


@dataclasses.dataclass
class Task:
    """One unit of work, which run_campaign.py runs as a whole.

    Attributes:
        name: ``truth/<run>`` or ``<experiment>/<job>``.
        kind: 'run', 'convert', 'train', 'evaluate' or 'measure'.
        spec: what defines the task, with truth runs and other jobs by name. For a run, its cfg.
        needs: the tasks whose results it reads.
        ranks, memory_gb: what it needs.
        may_fail: whether a failure is a result.
        on_request: whether it only runs when named.
        starts_from: the task whose weights and parameters it starts from, or None.
        results: for a training, where its results are below its directory (Results); set by check_tasks.
    """

    name: str
    kind: str
    spec: dict[str, Any]
    needs: tuple[str, ...]
    ranks: int
    memory_gb: float
    may_fail: bool = False
    on_request: bool = False
    starts_from: str | None = None
    results: Results | None = None

    @property
    def experiment(self) -> str:
        """The part of the name before the slash."""
        return self.name.split("/")[0]


@dataclasses.dataclass(frozen=True)
class Results:
    """What a checked training sequence leaves behind.

    Attributes:
        job_dir: directory of the last step's job, relative to the task's.
        first_step: name of the first step.
        optimized: whether the last step is an optimization, which can be validated.
        weights: {learned block: (weights file relative to the task's directory, the block's settings)}.
        parameters: paths of the parameters whose values are passed on.
        steps: [(name, directory of the step's job relative to the task's, whether it is an optimization, its weights, its parameters)]
            of all steps, the last two as above.
    """

    job_dir: str
    first_step: str
    optimized: bool
    weights: dict[str, tuple[str, dict[str, Any]]]
    parameters: tuple[str, ...]
    steps: tuple[tuple[str, str, bool, dict[str, tuple[str, dict[str, Any]]], tuple[str, ...]], ...] = ()


@dataclasses.dataclass(frozen=True)
class Campaign:
    """A loaded campaign.

    Attributes:
        name: its name.
        root: directory of all results.
        cores, memory_gb: what the running tasks may use together.
        tasks: {name: Task}, each after those it needs.
    """

    name: str
    root: Path
    cores: int
    memory_gb: float
    tasks: dict[str, Task]


# --- loading and expanding -----------------------------------------------------------------------------


def check_keys(entry: dict[str, Any], allowed: set[str], what: str) -> None:
    """Raise ValueError for keys that mean nothing."""
    unknown = sorted(set(entry) - allowed)
    if unknown:
        raise ValueError(f"{what} has unknown keys {unknown}; allowed: {sorted(allowed)}")


def load_parts(parts: Any, directory: Path) -> list[dict[str, Any]]:
    """Return mappings given as a list of mappings and files (relative to directory), or as one of them."""
    parts = [] if parts is None else parts if isinstance(parts, list) else [parts]
    return [copy.deepcopy(part) if isinstance(part, dict) else load_yaml(resolve_path(part, directory)) for part in parts]


def fill(value: Any, values: dict[str, Any], labels: dict[str, str]) -> Any:
    """Return a structure with the placeholders of its strings replaced.

    Args:
        value: a string, list, mapping or anything else. The keys of mappings stay as they are.
        values: {placeholder: value}, for a string that is only the placeholder.
        labels: {placeholder: text}, for a placeholder within a longer string.

    Raises:
        ValueError: an unknown placeholder.
    """
    if isinstance(value, dict):
        return {key: fill(entry, values, labels) for key, entry in value.items()}
    if isinstance(value, list):
        return [fill(entry, values, labels) for entry in value]
    if not isinstance(value, str):
        return value
    unknown = sorted(set(PLACEHOLDER.findall(value)) - set(values))
    if unknown:
        raise ValueError(f"unknown placeholder {{{unknown[0]}}} in {value!r}; there are {sorted(values)}")
    whole = PLACEHOLDER.fullmatch(value)
    if whole:
        return copy.deepcopy(values[whole[1]])
    return PLACEHOLDER.sub(lambda match: labels[match[1]], value)


def truth_run_cfgs(path: Path) -> dict[str, dict[str, Any]]:
    """Return {run: {cfg | convert and target, ranks, memory_gb}} of a truth file, in its order.

    Raises:
        ValueError: unknown keys, a run without exactly one origin, or ``like`` of a run that does not come before it.
    """
    loaded = load_yaml(path)
    check_keys(loaded, {"defaults", "runs"}, str(path))
    defaults = loaded.get("defaults") or {}
    runs: dict[str, dict[str, Any]] = {}
    for name, given in loaded["runs"].items():
        entry = {**defaults, **given}
        check_keys(entry, RUN_KEYS, f"truth run {name}")
        origin = [key for key in ("template", "like", "convert") if key in entry]
        if len(origin) != 1:
            raise ValueError(f"truth run {name} needs one of template, like and convert, got {origin}")
        run = {key: entry[key] for key in ("ranks", "memory_gb") if key in entry}
        for other in (entry.get("like"), entry.get("convert"), entry.get("target")):
            if other is not None and "cfg" not in runs.get(other, {}):
                raise ValueError(f"truth run {name} refers to {other!r}, which is no simulated run before it")
        if "convert" in entry:
            if "target" not in entry or entry.get("changes"):
                raise ValueError(f"the converted run {name} needs a target (a run of the other model) and takes no changes")
            runs[name] = {**run, "convert": entry["convert"], "target": entry["target"]}
            continue
        cfg = copy.deepcopy(runs[entry["like"]]["cfg"]) if "like" in entry else load_yaml(resolve_path(entry["template"], path.parent))
        ensure_output_sections(cfg)
        for changes in load_parts(entry.get("changes"), path.parent):
            cfg = apply_model_changes(cfg, changes)
        cfg["output"].pop("outfile_name", None)  # its place is the run's directory
        if cfg["timestepping"].get("dt_type") != "direct":
            raise ValueError(f"truth run {name} needs timestepping.dt_type: direct, so that its jobs can be checked before it runs")
        runs[name] = {**run, "cfg": cfg}
    return runs


def grid_points(grid: dict[str, Any]) -> list[tuple[dict[str, Any], dict[str, str]]]:
    """Return [(values, labels)] of all combinations of a grid of lists and of mappings {label: value}."""
    options = {key: list(entry.items()) if isinstance(entry, dict) else [(format_value_for_name(value), value) for value in entry]
               for key, entry in grid.items()}
    return [({key: value for key, (_, value) in point.items()}, {key: str(label) for key, (label, _) in point.items()})
            for point in expand_parameter_grid(options)]


def referenced_runs(spec: Any) -> list[str]:
    """Return the truth runs that a job's specs name, in order and once each."""
    names: list[str] = []

    def visit(value: Any) -> None:
        """Collect truth.runs at every level."""
        if isinstance(value, dict):
            truth = value.get("truth")
            if isinstance(truth, dict):
                if "manifest" in truth:
                    raise ValueError("jobs of a campaign name their truth runs in truth.runs; truth.manifest is not used")
                names.extend(truth.get("runs") or [])
            for entry in value.values():
                visit(entry)
        elif isinstance(value, list):
            for entry in value:
                visit(entry)

    visit(spec)
    return list(dict.fromkeys(names))


def expand_job(job: dict[str, Any], experiment: dict[str, Any], directory: Path, seeds: list[int], ranks: int) -> list[Task]:
    """Return the tasks of one entry of an experiment's jobs: one per grid point and seed."""
    job = {**(experiment.get("defaults") or {}), **job}
    check_keys(job, JOB_KEYS, f"job {job.get('name')} of {experiment['experiment']}")
    allowed = [seed for seed in seeds if seed in job.get("seeds", seeds)]
    tasks = []
    for values, labels in grid_points(job.get("grid") or {}):
        for seed in allowed if "{seed}" in job["name"] else [None]:
            if seed is not None:
                values, labels = {**values, "seed": seed}, {**labels, "seed": str(seed)}
            name = f"{experiment['experiment']}/{fill(job['name'], labels, labels)}"
            # within a longer string, a value that is a text itself is used as it is
            texts = {key: values[key] if isinstance(values[key], str) else label for key, label in labels.items()}
            entry = fill({key: value for key, value in job.items() if key not in ("name", "grid")}, values, texts)

            def loaded(parts: Any) -> list[dict[str, Any]]:
                """The mappings and files of a part of the job, with the placeholders in the files replaced too."""
                return fill(load_parts(parts, directory), values, texts)

            base: dict[str, Any] = {}
            for part in [*loaded(entry.get("base")), entry.get("changes") or {}]:
                base = merge(base, part)
            spec: dict[str, Any] = {"base": base}
            if entry.get("evaluate"):
                if entry.get("steps"):
                    raise ValueError(f"{name}: an evaluation trains nothing, so it has no steps")
                spec["base"] = {key: value for key, value in base.items() if key in EVALUATION_KEYS}
            elif entry.get("measure"):
                check_keys(entry["measure"], MEASURE_KEYS, f"measure of {name}")
                spec = {"base": {key: value for key, value in base.items() if key in MEASURED_KEYS}, "measure": entry["measure"]}
            else:
                spec["steps"] = [{**step, "pretrain": loaded(step["pretrain"])[0]} if "pretrain" in step else step
                                 for step in entry.get("steps") or [{"name": "train"}]]
            start = entry.get("starts_from")
            needs = [f"{TRUTH}/{run}" for run in referenced_runs(spec)] + ([start] if start else [])
            if start:
                spec["starts_from"] = start
            tasks.append(
                Task(
                    name,
                    "evaluate" if job.get("evaluate") else "measure" if job.get("measure") else "train",
                    spec,
                    tuple(needs),
                    int(job.get("ranks", ranks)),
                    float(job.get("memory_gb", 0)),
                    bool(job.get("may_fail")),
                    bool(experiment.get("on_request")),
                    start,
                )
            )
    return tasks


def in_order(tasks: dict[str, Task]) -> dict[str, Task]:
    """Return the tasks with each one after those it needs, else in their order.

    Raises:
        ValueError: a task needs one that does not exist, or itself through others.
    """
    ordered: dict[str, Task] = {}
    active: list[str] = []

    def add(name: str, by: str) -> None:
        """Add a task after its needs."""
        if name in ordered:
            return
        if name not in tasks:
            raise ValueError(f"{by} needs {name}, which is not a task of this campaign")
        if name in active:
            raise ValueError(f"tasks need each other: {' -> '.join([*active, name])}")
        active.append(name)
        for need in tasks[name].needs:
            add(need, name)
        active.pop()
        ordered[name] = tasks[name]

    for name in tasks:
        add(name, name)
    return ordered


def load_campaign(path: Path, seeds: list[int] | None = None, output_root: str | None = None) -> Campaign:
    """Load a campaign file and everything it names, and expand it into tasks.

    Args:
        path: the campaign file.
        seeds: use only these seeds of the campaign's.
        output_root: directory of the campaign's directory, instead of the file's.

    Raises:
        ValueError: something is unknown, missing or given twice.
    """
    loaded = load_yaml(path)
    check_keys(loaded, CAMPAIGN_KEYS, str(path))
    all_seeds = [int(seed) for seed in loaded["seeds"]]
    if seeds is not None and set(seeds) - set(all_seeds):
        raise ValueError(f"the campaign's seeds are {all_seeds}, not {sorted(set(seeds) - set(all_seeds))}")
    used = all_seeds if seeds is None else [seed for seed in all_seeds if seed in seeds]
    ranks, resources = int(loaded.get("ranks", 1)), loaded["resources"]
    tasks: dict[str, Task] = {}
    for name, run in truth_run_cfgs(resolve_path(loaded["truth"], path.parent)).items():
        size = (int(run.get("ranks", ranks)), float(run.get("memory_gb", 0)))
        if "convert" in run:
            spec = {"convert": run["convert"], "target": run["target"]}
            needs = (f"{TRUTH}/{run['convert']}", f"{TRUTH}/{run['target']}")
            tasks[f"{TRUTH}/{name}"] = Task(f"{TRUTH}/{name}", "convert", spec, needs, *size)
        else:
            tasks[f"{TRUTH}/{name}"] = Task(f"{TRUTH}/{name}", "run", run["cfg"], (), *size)
    experiments = set()
    for part in loaded["experiments"]:
        source = resolve_path(part, path.parent)
        experiment = load_yaml(source)
        check_keys(experiment, EXPERIMENT_KEYS, str(source))
        if experiment["experiment"] in {TRUTH, *experiments}:
            raise ValueError(f"{source}: the name {experiment['experiment']!r} is taken")
        experiments.add(experiment["experiment"])
        for job in experiment["jobs"]:
            for task in expand_job(job, experiment, source.parent, used, ranks):
                if task.name in tasks:
                    raise ValueError(f"two jobs are called {task.name}; use every entry of the grid in the name")
                tasks[task.name] = task
    cores, memory = int(resources["cores"]), float(resources["memory_gb"])
    for task in tasks.values():
        if task.ranks > cores or task.memory_gb > memory:
            raise ValueError(f"{task.name} needs {task.ranks} cores and {task.memory_gb:g} GB, more than the campaign's {cores} and "
                             f"{memory:g} GB")
    root = resolve_runs_root(output_root or loaded.get("output_root", "runs/campaigns")) / str(loaded["campaign"])
    return Campaign(str(loaded["campaign"]), root, cores, memory, in_order(tasks))


def select_tasks(tasks: dict[str, Task], only: list[str] | None) -> dict[str, Task]:
    """Return the named tasks and all they need, in order.

    Args:
        tasks: all tasks, in order.
        only: experiments and patterns of task names (``e5``, ``truth``, ``e1/final-*``); None: all jobs that are not on request.

    Raises:
        ValueError: an entry of only that matches nothing.
    """
    if only is None:
        chosen = {name for name, task in tasks.items() if not task.on_request and task.experiment != TRUTH}
    else:
        chosen = set()
        for pattern in only:
            found = {name for name, task in tasks.items() if pattern == task.experiment or fnmatch.fnmatch(name, pattern)}
            if not found:
                raise ValueError(f"--only {pattern} matches no task; the experiments are {sorted({t.experiment for t in tasks.values()})}")
            chosen |= found
    for name in reversed(tasks):
        if name in chosen:
            chosen.update(tasks[name].needs)
    return {name: task for name, task in tasks.items() if name in chosen}


# --- the files of a task -------------------------------------------------------------------------------


def with_run_directories(spec: Any, root: Path) -> Any:
    """Return a job's specs with the names in truth.runs replaced by the runs' directories."""
    if isinstance(spec, list):
        return [with_run_directories(entry, root) for entry in spec]
    if not isinstance(spec, dict):
        return spec
    changed = {key: with_run_directories(value, root) for key, value in spec.items()}
    if isinstance(changed.get("truth"), dict) and changed["truth"].get("runs"):
        changed["truth"]["runs"] = [str(root / TRUTH / run) for run in changed["truth"]["runs"]]
    return changed


def started(task: Task, tasks: dict[str, Task], root: Path, values: dict[str, float | None] | None) -> dict[str, Any]:
    """Return a job's base spec, with the weights and parameters of the job it starts from.

    Args:
        task: a training or an evaluation.
        tasks: the tasks before it, with their results.
        root: the campaign's directory.
        values: the trained values of the parameters, or None before they are known.
    """
    base = with_run_directories(task.spec["base"], root)
    if task.starts_from is None:
        return base
    source = tasks[task.starts_from]
    if source.results is None:
        raise ValueError(f"{task.name} starts from {source.name}, which trains nothing")
    return with_trained(task, base, root / source.name, source.results.weights, source.results.parameters, values)


def with_trained(task: Task, base: dict[str, Any], source: Path, weights: dict[str, tuple[str, dict[str, Any]]],
                 parameters: tuple[str, ...], values: dict[str, float | None] | None) -> dict[str, Any]:
    """Return a base spec with trained weights and parameter values as its start.

    Args:
        task: the job that starts there.
        base: its base spec, with the directories of the truth runs.
        source: directory of the task that has trained them.
        weights, parameters: as in Results.
        values: the values of the parameters, or None before they are known.
    """
    carried = Carried({block: (str(source / path), settings) for block, (path, settings) in weights.items()},
                      {name: None if values is None else values[name] for name in parameters})
    return with_carried(Step(task.name, "optimize", base, {}, source), carried)


def trained_values(result: Path) -> dict[str, float]:
    """The optimal values of the parameters in a result.yaml; none if there is no such file, as after an offline fit."""
    if not result.exists():
        return {}
    return {name: entry["optimal"] for name, entry in (load_yaml(result).get("parameters") or {}).items()}


def measure_spec(task: Task, tasks: dict[str, Task], root: Path, known: bool) -> dict[str, Any]:
    """Return the spec of measure.py of a task.

    Args:
        task: the measurement.
        tasks: the tasks before it.
        root: the campaign's directory.
        known: whether the job that it starts from has finished, so that the values of its parameters are known.

    Raises:
        ValueError: maps of a job that has neither a validation nor an evaluation on the first truth run.
    """
    given, base = task.spec["measure"], with_run_directories(task.spec["base"], root)
    source = tasks[task.starts_from] if task.starts_from else None
    if source is None or source.results is None:
        models = [("model", base)]
    else:
        models, values = [], {}
        for name, job_dir, _, weights, parameters in source.results.steps:
            values.update(trained_values(root / source.name / job_dir / "result.yaml"))
            models.append((name, with_trained(task, base, root / source.name, weights, parameters, values if known else None)))
        if given.get("of", "last") == "last":
            models = models[-1:]
    spec = {"truth": {"runs": base["truth"]["runs"]}, "output": str(root / task.name),
            **{key: given[key] for key in ("physics", "losses") if key in given},
            **{key: base[key] for key in ("window", "normalize") if key in base},
            "steps": [{"name": name, "model_changes": model.get("model_changes"), "parameters": start_values(model)}
                      for name, model in models]}
    if given.get("maps"):
        run = task.spec["base"]["truth"]["runs"][0]
        if source is None or (source.kind == "train" and not source.results.optimized):
            raise ValueError("maps need starts_from a job with a validation or an evaluation")
        runs = source.spec["base"]["truth"]["runs"]
        if run not in runs:
            raise ValueError(f"{source.name} has not been run on {run}, so there are no maps of it")
        directory = root / source.name / (source.results.job_dir if source.results else "")
        # as validate.py names its cases
        case = "optimal" if len(runs) == 1 else f"optimal__{run}"
        spec["maps"] = {**given["maps"], "runs": {"truth": str(root / TRUTH / run), "model": str(directory / "validation" / case)}}
    return spec


def start_values(base: dict[str, Any]) -> dict[str, float]:
    """The values that a spec gives its parameters; one without a value keeps that of the truth."""
    from workflows.optimize_params import normalize_parameter_specs

    parameters = normalize_parameter_specs("coeffs", base.get("parameters"))
    return {path: float(entry["initial"]) for path, entry in parameters.items() if entry["initial"] is not None}


def sequence_spec(task: Task, base: dict[str, Any], root: Path) -> dict[str, Any]:
    """Return the training sequence (train_sequence.py) of a task."""
    directory = root / task.name
    return {"sequence_name": directory.name, "base": base, "steps": with_run_directories(task.spec["steps"], root),
            "output_root": str(directory.parent)}


def evaluation_result(task: Task, base: dict[str, Any]) -> dict[str, Any]:
    """Return a result.yaml for validate.py that stands for a model as it is given, without training.

    Raises:
        ValueError: a model that some truth run cannot start, or a parameter without a value.
    """
    from workflows.truth_checks import check_state_variables

    runs = resolve_truth_runs(base["truth"], Path())
    for run in runs:
        check_state_variables(run["parameters"], apply_model_changes(run["parameters"], base.get("model_changes")),
                              f"{task.name} on {run['run_name']}")
    return {"created_at": timestamp_utc(), "job_name": task.name.replace("/", "__"), "target": "coeffs", "loss_label": "none",
            "truth_run_dirs": [str(run["run_dir"]) for run in runs], "model_changes": base.get("model_changes"), "networks": {},
            "parameters": {path: {"initial": value, "optimal": value} for path, value in start_values(base).items()},
            "window": {"start_index": 0, **base["window"]},
            "optimizer": {"success": True, "nit": 0, "nfev": 0, "method": "none"}}


def check_tasks(tasks: dict[str, Task], root: Path) -> None:
    """Check every task as its own program will, in an empty directory, and set the trainings' results.

    The truth runs do not exist yet, but their cfgs are known. They are written to root with an empty checkpoint, which no
    check opens.

    Args:
        tasks: tasks in order, each with those it needs.
        root: a temporary directory in the place of the campaign's.

    Raises:
        ValueError: names the task, and says what its program would refuse.
    """
    for task in tasks.values():
        directory = root / task.name
        try:
            if task.kind in ("run", "convert"):
                cfg = task.spec
                if task.kind == "convert":
                    source, target = (tasks[need].spec for need in task.needs)
                    check_convertible(source, target)
                    cfg = converted_parameters(source, target)
                    dump_yaml({}, directory / CONVERSION_SUMMARY)
                dump_yaml(cfg, directory / "run.cfg")
                (directory / "sim.h5").touch()
                continue
            if task.kind == "measure":
                from workflows.measure import check_measures, load_measure_spec

                path = root / "specs" / f"{task.name}.cfg"
                dump_yaml(measure_spec(task, tasks, root, known=False), path)
                spec = load_measure_spec(path)
                check_measures(spec, resolve_truth_runs(spec["truth"], path.parent), root / "specs")
                continue
            base = started(task, tasks, root, None)
            if task.kind == "evaluate":
                evaluation_result(task, base)
                continue
            path = root / "specs" / f"{task.name}.cfg"
            dump_yaml(sequence_spec(task, base, root), path)
            _, steps = load_sequence(path)
            plans, trained = check_steps(steps)
            rows = tuple(
                (
                    step.name,
                    str(plan.job_dir.relative_to(directory)),
                    step.kind == "optimize",
                    relative_weights(carried, directory),
                    tuple(carried.parameters),
                )
                for step, plan, carried in zip(steps, plans, trained)
            )
            _, job_dir, optimized, weights, parameters = rows[-1]
            task.results = Results(job_dir, steps[0].name, optimized, weights, parameters, rows)
        except (ValueError, KeyError, FileNotFoundError) as error:
            raise ValueError(f"{task.name}: {error}") from error


def relative_weights(carried: Carried, directory: Path) -> dict[str, tuple[str, dict[str, Any]]]:
    """Return the trained weights with their files relative to a task's directory."""
    return {block: (os.path.relpath(file, directory), settings) for block, (file, settings) in carried.weights.items()}


def fingerprints(tasks: dict[str, Task]) -> dict[str, str]:
    """Return {task: digest of everything that defines its result}: its spec and those of the tasks it needs."""
    digests: dict[str, str] = {}
    for name, task in tasks.items():
        content = json.dumps([task.kind, task.spec, [digests[need] for need in task.needs]], sort_keys=True, default=str)
        digests[name] = hashlib.sha256(content.encode()).hexdigest()[:16]
    return digests
