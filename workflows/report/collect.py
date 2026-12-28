"""Collect the results of a campaign into a few CSV files, from which all figures and tables are made.

Usage: python -m workflows.report.collect <campaign.cfg> [--out DIR] [--only NAME ...] [--seeds N ...] [--allow-missing]

Reads what run_campaign.py has written; needs neither MPI nor Firedrake. Every selected task must be finished, or have failed where
a failure is a result (``may_fail``). ``--allow-missing`` goes on without the others and lists them in ``missing.csv``, which the
figures and tables show, so that a half-finished campaign cannot look complete.

Every row starts with the ``task``, its ``experiment``, its ``job`` (the name without the seed) and ``seed`` (empty without one):

- ``jobs.csv``: state, cost and losses of every task that ran. ``evaluations`` is the cost of a training in gradients of one model
  run: njev, plus HVP_COST per Hessian-vector product, times the models of a joint job;
- ``errors.csv``: relative L2 errors of every variable along every validated run (``truth``, ``output``, ``time``, ``training``);
- ``statistics.csv``: total water, moist energy and entropy along the same runs, and in the truth;
- ``history.csv``: loss against ``evaluations`` for every training;
- ``parameters.csv``: trained coefficients, with the truth's value where it has one;
- ``defects.csv``: the black boxes' defects of water, energy and entropy, at both kinds of states (penalties of result.yaml);
- ``physics.csv``, ``losses.csv``: of measure.py. Their ``job`` is that of the measured task, and ``step`` the step of its training;
- ``conversion.csv``: the errors of the converted truth runs;
- ``maps/<task>.npz``, ``rates/<task>.npz``: copies of the arrays of measure.py, with ``/`` as ``__``;
- ``missing.csv``: the tasks without results, and ``versions.csv``: the commits and Firedrake versions, with their tasks counted.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any

from workflows.campaign import Task, check_tasks, load_campaign, select_tasks
from workflows.common import CONVERSION_SUMMARY, is_fixed_field, load_yaml, read_csv, resolve_path, write_csv

#: cost of a Hessian-vector product in gradients (losses included), measured in the pilot: 22.5 s against 14.2 s
HVP_COST = 1.6
STATISTICS = ("total_water", "total_energy", "total_entropy")
TABLES = ("jobs", "errors", "statistics", "history", "parameters", "defects", "physics", "losses", "conversion", "missing", "versions")


class MissingResults(RuntimeError):
    """Some tasks of the campaign have no results."""


def identity(name: str) -> dict[str, Any]:
    """The first columns of a task's rows."""
    experiment, job = name.split("/")
    seed = re.search(r"-s(\d+)$", job)
    return {"task": name, "experiment": experiment, "job": job[:seed.start()] if seed else job, "seed": int(seed[1]) if seed else ""}


def cost(counts: dict[str, Any], models: int = 1) -> float:
    """The cost of an optimization in gradients of one model run."""
    return models * (float(counts.get("njev") or 0) + HVP_COST * float(counts.get("nhvp") or 0))


def validation_rows(name: str, job_dir: Path, runs: list[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (rows of errors.csv, rows of statistics.csv) of a validated job.

    Args:
        name: the task.
        job_dir: the directory with ``validation/``.
        runs: the truth runs, in the order of the job.
    """
    import h5py

    errors, statistics = [], []
    for run in runs:
        case = job_dir / "validation" / ("optimal" if len(runs) == 1 else f"optimal__{run}")
        end = load_yaml(case / "errors-summary.yaml")["training_window_time"][1]
        rows = read_csv(case / "errors.csv")
        for row in rows:
            common = {**identity(name), "truth": run, "output": int(row["output_index"]), "time": row["time"],
                      "training": int(row["time"] <= end * (1 + 1e-9))}
            for column, value in row.items():
                field, _, metric = column.partition("__")
                if metric == "rel_l2" and not is_fixed_field(field):
                    errors.append({**common, "field": field, "rel_l2": value})
        # the statistics of the run at its outputs, and the truth's from the difference
        with h5py.File(case / "sim.h5", "r") as handle:
            for statistic in STATISTICS:
                if statistic not in handle or f"{statistic}__diff" not in rows[0]:
                    continue
                series = handle[statistic][:]
                stride = max((len(series) - 1) // max(len(rows) - 1, 1), 1)
                for row in rows:
                    value = float(series[int(row["output_index"]) * stride])
                    statistics.append({**identity(name), "truth": run, "output": int(row["output_index"]), "time": row["time"],
                                       "statistic": statistic, "value": value, "truth_value": value - row[f"{statistic}__diff"]})
    return errors, statistics


def training_rows(task: Task, directory: Path) -> dict[str, list[dict[str, Any]]]:
    """Return the rows of a finished training by table."""
    tables: dict[str, list[dict[str, Any]]] = {name: [] for name in ("jobs", "history", "parameters", "defects")}
    spent, losses, seconds, message = 0.0, [], 0.0, ""
    for name, job_dir, optimized, _, _ in task.results.steps:
        if not optimized:
            report = load_yaml(directory / job_dir / "pretrain.yaml")
            losses.append((report["initial_loss"], report["final_loss"]))
            message = report["message"]
            continue
        result = load_yaml(directory / job_dir / "result.yaml")
        models, optimizer = int(result.get("models", 1)), result["optimizer"]
        for row in read_csv(directory / job_dir / "history.csv"):
            tables["history"].append(
                {
                    **identity(task.name),
                    "step": name,
                    "stage": row.get("stage", ""),
                    "iteration": int(row["iteration"]),
                    "evaluations": spent + cost(row, models),
                    "loss": row["loss"],
                    "grad_norm": row["grad_norm"],
                }
            )
        spent += cost(optimizer, models)
        losses.append((result["initial_loss"], result["final_loss"]))
        seconds, message = seconds + result["optimize_seconds"], optimizer["message"]
        for parameter, entry in (result.get("parameters") or {}).items():
            tables["parameters"].append({**identity(task.name), "step": name, "parameter": parameter, "free": int(bool(entry.get("free"))),
                                         "initial": entry["initial"], "optimal": entry["optimal"], "true": entry.get("true", "")})
        reports = result.get("penalties") or {}
        for sampling, report in ((reports.get("sampling"), reports), ((reports.get("other_sampling") or {}).get("sampling"),
                                                                      reports.get("other_sampling"))):
            for case in ("initial", "optimal"):
                if sampling and case in report:
                    entry = report[case]
                    tables["defects"].append(
                        {
                            **identity(task.name),
                            "step": name,
                            "sampling": sampling,
                            "case": case,
                            **entry["relative_defects"],
                            "negative_entropy_fraction": entry["negative_entropy_fraction"],
                        }
                    )
    tables["jobs"].append({"initial_loss": losses[-1][0], "final_loss": losses[-1][1], "evaluations": spent, "optimize_seconds": seconds,
                           "message": message})
    return tables


def measured_rows(task: Task, directory: Path) -> dict[str, list[dict[str, Any]]]:
    """Return the rows of physics.csv and losses.csv of a finished measurement."""
    measured = task.starts_from or task.name
    tables: dict[str, list[dict[str, Any]]] = {"physics": [], "losses": []}
    for step in load_yaml(directory / "measures.yaml")["steps"]:
        for run, groups in (step["physics"] or {}).items():
            tables["physics"] += [{**identity(measured), "step": step["name"], "truth": run, "outputs": group, **values}
                                  for group, values in groups.items()]
        tables["losses"] += [{**identity(measured), "step": step["name"], "loss": label, "value": value}
                             for label, value in (step["losses"] or {}).items()]
    return tables


def collect(path: Path, out: Path, only: list[str] | None = None, seeds: list[int] | None = None, allow_missing: bool = False,
            output_root: str | None = None) -> dict[str, list[dict[str, Any]]]:
    """Collect a campaign's results into out and return the tables.

    Args:
        path: the campaign file.
        out: the directory to write; what it holds of an earlier collection is replaced.
        only, seeds, output_root: as for run_campaign.py.
        allow_missing: go on without the results of unfinished tasks.

    Raises:
        MissingResults: a task has no results, and allow_missing is not set.
    """
    campaign = load_campaign(path, seeds, output_root)
    tasks = select_tasks(campaign.tasks, only)
    with tempfile.TemporaryDirectory() as temporary:
        check_tasks(tasks, Path(temporary))  # where every training leaves its results
    statuses = {}
    for name in tasks:
        status = campaign.root / "status" / f"{name}.yaml"
        statuses[name] = load_yaml(status) if status.exists() else {"state": "new"}
    missing = [
        {**identity(name), "state": status["state"]} for name, status in statuses.items() if status["state"] not in ("finished", "accepted")
    ]
    # what starts from a failure that is a result cannot have any results
    failed = {name for name, status in statuses.items() if status["state"] == "accepted"}
    missing = [row for row in missing if not failed & set(tasks[row["task"]].needs)]
    if missing and not allow_missing:
        raise MissingResults(f"{len(missing)} of {len(tasks)} tasks have no results: {', '.join(row['task'] for row in missing[:10])}"
                             f"{', ...' if len(missing) > 10 else ''}. Finish the campaign, or use --allow-missing")

    tables: dict[str, list[dict[str, Any]]] = {name: [] for name in TABLES}
    tables["missing"] = missing
    for part in ("maps", "rates"):
        shutil.rmtree(out / part, ignore_errors=True)
        (out / part).mkdir(parents=True)
    for name, task in tasks.items():
        status, directory = statuses[name], campaign.root / name
        row = {**identity(name), "kind": task.kind, "state": status["state"], "seconds": status.get("seconds", ""), "initial_loss": "",
               "final_loss": "", "evaluations": "", "optimize_seconds": "", "message": status.get("error", "")}
        if status["state"] == "finished":
            if task.kind == "train":
                rows = training_rows(task, directory)
                row.update(rows.pop("jobs")[0])
                for table, entries in rows.items():
                    tables[table] += entries
            if task.kind == "evaluate" or (task.kind == "train" and task.results.optimized):
                job_dir = directory / (task.results.job_dir if task.results else "")
                errors, statistics = validation_rows(name, job_dir, task.spec["base"]["truth"]["runs"])
                tables["errors"] += errors
                tables["statistics"] += statistics
            if task.kind == "measure":
                for table, entries in measured_rows(task, directory).items():
                    tables[table] += entries
                for part in ("maps", "rates"):
                    if (directory / f"{part}.npz").exists():
                        shutil.copy(directory / f"{part}.npz", out / part / f"{(task.starts_from or name).replace('/', '__')}.npz")
            if task.kind == "convert":
                largest = load_yaml(directory / CONVERSION_SUMMARY)["largest"]
                tables["conversion"] += [{**identity(name), "quantity": quantity, "largest": value} for quantity, value in largest.items()]
        if status["state"] in ("finished", "accepted"):
            tables["jobs"].append(row)
    # made-up results (placeholder.py) stay marked as such
    (out / "PLACEHOLDER").unlink(missing_ok=True)
    if (campaign.root / "PLACEHOLDER").exists():
        shutil.copy(campaign.root / "PLACEHOLDER", out / "PLACEHOLDER")
    versions = Counter((status["commit"], status["firedrake"]) for status in statuses.values() if "commit" in status)
    tables["versions"] = [{"commit": commit, "firedrake": firedrake, "tasks": count} for (commit, firedrake), count in versions.items()]
    if len(versions) > 1:
        print(f"warning: the tasks ran with {len(versions)} versions of the code or of Firedrake (versions.csv)")
    for table, rows in tables.items():
        target = out / f"{table}.csv"
        target.unlink(missing_ok=True)
        if rows:
            write_csv(target, rows)
    print(f"{len(tables['jobs'])} tasks with results, {len(missing)} without -> {out}")
    return tables


def main() -> None:
    """Collect the campaign of the command line."""
    parser = argparse.ArgumentParser(description="Collect the results of a campaign into CSV files")
    parser.add_argument("campaign_cfg", help="Campaign file")
    parser.add_argument("--out", help="Directory to write (default: report/data in the campaign's directory)")
    parser.add_argument("--only", nargs="+", metavar="NAME", help="Experiments or patterns of task names")
    parser.add_argument("--seeds", nargs="+", type=int, help="Only these seeds")
    parser.add_argument("--output-root", help="Directory of the campaign's directory")
    parser.add_argument("--allow-missing", action="store_true", help="Go on without the results of unfinished tasks")
    args = parser.parse_args()
    path = resolve_path(args.campaign_cfg)
    out = resolve_path(args.out) if args.out else load_campaign(path, None, args.output_root).root / "report" / "data"
    collect(path, out, args.only, args.seeds, args.allow_missing, args.output_root)


if __name__ == "__main__":
    main()
