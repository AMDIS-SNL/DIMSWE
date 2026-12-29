"""LaTeX tables and numbers of the report on data-driven microphysics, from the files of collect.py.

Usage: python -m workflows.report.tables <data directory> <output directory>

- ``<table>.tex``: a ``tabular`` with booktabs rules, to be put in a ``table`` of the report. Tables made from made-up or incomplete
  data say so in their first line.
- ``numbers.tex``: every number that the text may quote. ``\\result{e1/every-5/cloud/run}`` prints one; a key that does not exist
  stops LaTeX. So the text never contains a result as a plain number, and changes with the data.

Keys of numbers.tex:

- ``<experiment>/<job>/<field>/<when>``: relative error of ``cloud``, ``rain``, ``vapour``, ``velocity``, ``depth`` or ``buoyancy``
  at the end of ``training`` or of the ``run``, in per cent: the median over the seeds. ``.../min`` and ``.../max`` give the range. Jobs
  that ran on several truths have ``<job>@<truth>``;
- ``<experiment>/<job>/rate/<condensation|rain>/<training|forecast>``: errors of the rates in per cent, after the last step;
- ``<experiment>/<job>/drift/<water|energy>``: largest relative difference of the total from the truth's;
- ``<experiment>/<job>/parameter/<name>``: a trained coefficient; ``<experiment>/<job>/evaluations``: the cost;
- ``count/tasks``, ``count/trainings``, ``count/missing``.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from statistics import median
from typing import Any

from workflows.common import resolve_path
from workflows.report.figures import FLOWS_LP, LOSSES, MODELS_LP, STRATEGIES, Data

FIELDS = {"Qc": "cloud", "Qr": "rain", "Qv": "vapour", "v": "velocity", "m": "velocity", "h": "depth", "S": "buoyancy", "Eta": "entropy"}
MODELS_E5 = {
    "learned part": {"e1/every-5": "rates", "e5/mobility": "mobility"},
    "black box": {"e5/blackbox-free": "no penalty"},
    **{f"black box, penalty at {who} states": {
        f"e5/blackbox-{sampling}-{key}": f"$\\lambda = {text}$" for key, text in (("0p01", "10^{-2}"), ("1", "1"), ("100", "10^2"))}
       for sampling, who in (("truth", "the truth's"), ("trajectory", "its own"))},
}


def number(value: float | None, digits: int = 2) -> str:
    """A number in LaTeX: with significant digits, as a power of ten where that is shorter to read, or a dash."""
    if value is None or math.isnan(value):
        return "--"
    if value == 0:
        return "0"
    exponent = math.floor(math.log10(abs(value)))
    if -4 < exponent < 5:
        decimals = max(digits - 1 - exponent, 0)
        return f"{value:.{decimals}f}" if value >= 0 else f"$-${abs(value):.{decimals}f}"
    mantissa, exponent = f"{value:.{digits - 1}e}".split("e")
    return f"${mantissa}\\times10^{{{int(exponent)}}}$"


def seeds_cell(values: list[float], scale: float = 100.0) -> str:
    """The median of the seeds, with their range where there are several."""
    if not values:
        return "--"
    text = number(scale * median(values))
    return text if len(values) == 1 else f"{text} \\seedrange{{{number(scale * min(values))}}}{{{number(scale * max(values))}}}"


def tabular(columns: str, header: list[str], rows: list[list[str]], warning: str | None) -> str:
    """A tabular with booktabs rules; a row that is a single text starts a group."""
    lines = [f"\\begin{{tabular}}{{{columns}}}", "\\toprule"]
    if warning:
        lines += [f"\\multicolumn{{{len(header)}}}{{c}}{{\\textcolor{{red}}{{\\textbf{{{warning}}}}}}} \\\\"]
    lines += [" & ".join(header) + " \\\\", "\\midrule"]
    for row in rows:
        lines.append(
            (" & ".join(row) if len(row) > 1 else f"\\addlinespace\n\\multicolumn{{{len(header)}}}{{l}}{{\\emph{{{row[0]}}}}}") + " \\\\"
        )
    return "\n".join([*lines, "\\bottomrule", "\\end{tabular}", ""])


def split(job: str) -> dict[str, str]:
    """The columns that select a job."""
    experiment, name = job.split("/")
    return {"experiment": experiment, "job": name}


def rate_errors(data: Data, job: str, column: str, outputs: str) -> list[float]:
    """Errors of a rate after the last step, one per seed."""
    last = {row["seed"]: row[column] for row in data.table("physics", **split(job), outputs=outputs)}
    return list(last.values())


def drifts(data: Data, job: str, statistic: str) -> list[float]:
    """Largest relative difference of a total from the truth's, one per seed."""
    largest: dict[Any, float] = {}
    for row in data.table("statistics", **split(job), statistic=statistic):
        largest[row["seed"]] = max(largest.get(row["seed"], 0.0), abs(row["value"] - row["truth_value"]) / abs(row["truth_value"]))
    return list(largest.values())


def costs(data: Data, job: str) -> list[float]:
    """Cost in gradients, one per seed."""
    return [row["evaluations"] for row in data.table("jobs", **split(job), state="finished") if row["evaluations"] != ""]


def forecast_row(data: Data, job: str, label: str) -> list[str]:
    """Label, cloud and rain at the end of training and of the run, and the errors of the two rates in the training window."""
    return [label, *(seeds_cell(data.errors(job, field, when)) for field in ("Qc", "Qr") for when in ("training", "run")),
            *(seeds_cell(rate_errors(data, job, column, "training")) for column in ("phase_change", "rain"))]


FORECAST_HEADER = ["", "cloud, tr.", "cloud, end", "rain, tr.", "rain, end", "cond.", "rain prod."]


def table_e1(data: Data) -> str | None:
    """E1: errors by loss."""
    jobs = {f"e1/{name}": label for name, label in LOSSES.items() if data.seeds(f"e1/{name}")}
    rows = [forecast_row(data, job, label) for job, label in jobs.items()]
    if data.seeds("e1/fit-forecast"):
        rows += [["without training through the model"]]
        for start, label in (("fit", "start: fit to the fast limit"), ("fit-of-truth", "fit to the truth's rates")):
            row = forecast_row(data, f"e1/{start}-forecast", label)
            rows.append(row[:5] + [seeds_cell(rate_errors(data, f"e1/{start}", column, "training")) for column in ("phase_change", "rain")])
    return tabular("lrrrrrr", FORECAST_HEADER, rows, data.warning()) if jobs else None


def table_e2(data: Data) -> str | None:
    """E2: LP on H1 truth, with floors, controls and transfers."""
    groups = {
        "same physics as the truth": {
            "floor-lp": "LP",
            "floor-lpeta": "LP, entropy form",
            "floor-lpeta-noratio": "the same, no ratio limiter",
        },
        "trained on H1 truth": {
            "residual-trajectory": "correction",
            "residual-windowed": "correction, windows",
            "mobility-trajectory": "mobility",
            "mobility-windowed": "mobility, windows",
            "coefficients-h1-to-lp": "coefficients",
            "coefficients-h1-to-lp-windowed": "coefficients, windows",
            "coefficients-h1-to-lpeta": "coefficients, entropy form",
        },
        "trained on LP truth": {
            "residual-control": "correction",
            "mobility-control": "mobility",
            "coefficients-control-lp": "coefficients",
            "coefficients-control-lpeta": "coefficients, entropy form",
        },
        "correction learned in LP, used in": {"transfer-lpeta": "LP, entropy form", "transfer-h1": "H1"},
    }
    rows: list[list[str]] = []
    for title, jobs in groups.items():
        found = [forecast_row(data, f"e2/{job}", label)[:5] for job, label in jobs.items() if data.seeds(f"e2/{job}")]
        rows += [[title], *found] if found else []
    return tabular("lrrrr", FORECAST_HEADER[:5], rows, data.warning()) if rows else None


def table_e2_flows(data: Data) -> str | None:
    """E2: LP on other flows, against LP with the exact physics."""
    models = {job: label for job, label in {"e2/floor-lp-flows": "exact physics", **MODELS_LP}.items() if data.seeds(job)}
    if not any(job in MODELS_LP for job in models):
        return None
    rows: list[list[str]] = []
    for when, title in (("training", "end of training"), ("run", "end of run")):
        rows.append([title])
        rows += [[label, *(seeds_cell(data.errors(job, "Qc", when, flow)) for job in models)] for flow, label in FLOWS_LP.items()]
    return tabular("l" + "r" * len(models), ["", *models.values()], rows, data.warning())


def table_e3(data: Data) -> str | None:
    """E3: trained coefficients of the fast limit."""
    names = {"thermodynamics.L": "$L$", "threewayphysics.k_r": "$k_r$", "threewayphysics.q_p": "$q_p$", "threewayphysics.r_c": "$r_c$",
             "threewayphysics.r_e": "$r_e$"}
    rows: list[list[str]] = []
    cases = [(tau, "") for tau in (150, 600, 2400)] + [(tau, "-dt400") for tau in (150, 600, 2400)]
    for tau, step in cases:
        for kind, label in (("plain", "no factors"), ("factors", "factors only"), ("all", "all")):
            job = f"{kind}-tau{tau}{step}"
            values = {row["parameter"]: row for row in data.table("parameters", experiment="e3", job=job)}
            if values:
                cells = [number(values[name]["optimal"], 3) if name in values and values[name]["free"] else "" for name in names]
                predicted = 1 - math.exp(-(400 if step else 800) * 1.4 / tau)
                rows.append([f"{tau}", "400" if step else "800", label, *cells, number(predicted, 3) if kind != "plain" else "",
                             seeds_cell(data.errors(f"e3/{job}", "Qc", "run"))])
    header = ["$\\tau_{cv}$ (s)", "$\\Delta t$ (s)", "trained", *names.values(), "$r_c$, pred.", "cloud, end"]
    return tabular("rrlrrrrrrr", header, rows, data.warning()) if rows else None


def table_e4(data: Data) -> str | None:
    """E4: errors, loss and cost by strategy; the last two without the range over the seeds, which F8 shows."""
    rows = []
    for job, label in STRATEGIES.items():
        if not data.table("jobs", **split(job)):
            continue
        attempts, finished = len(data.table("jobs", **split(job))), len(data.seeds(job))
        losses = {row["seed"]: row["value"] for row in data.table("losses", **split(job), loss="every-5")}
        rows.append(
            [
                label,
                f"{finished} of {attempts}",
                *(number(median(found)) if found else "--" for found in (costs(data, job), list(losses.values()))),
                *(seeds_cell(data.errors(job, "Qc", when)) for when in ("training", "run")),
                seeds_cell(rate_errors(data, job, "phase_change", "training")),
            ]
        )
    if not data.table("jobs", experiment="e4"):  # S2 alone, from E1
        return None
    return tabular("lrrrrrr", ["", "finished", "cost", "loss", "cloud, tr.", "cloud, end", "cond."], rows, data.warning())


def table_e5(data: Data) -> str | None:
    """E5: errors and conservation by model."""
    if not data.table("jobs", experiment="e5"):  # the learned rates alone, from E1
        return None
    rows: list[list[str]] = []
    for title, jobs in MODELS_E5.items():
        found = [row_e5(data, job, label) for job, label in jobs.items() if data.seeds(job)]
        rows += [[title], *found] if found else []
    header = ["", "cloud, tr.", "cloud, end", "water drift", "energy drift", "water def.", "energy def."]
    return tabular("lrrrrrr", header, rows, data.warning())


def row_e5(data: Data, job: str, label: str) -> list[str]:
    """Errors of cloud, drifts of the run, and defects of the physics of a model."""
    conserved = [drifts(data, job, statistic) for statistic in ("total_water", "total_energy")]
    conserved += [rate_errors(data, job, column, "training") for column in ("water_defect", "energy_defect")]
    return [label, *(seeds_cell(data.errors(job, "Qc", when)) for when in ("training", "run")),
            *(number(median(found)) if found else "--" for found in conserved)]


def table_cost(data: Data) -> str | None:
    """Tasks and hours of every experiment."""
    rows = []
    for experiment in dict.fromkeys(row["experiment"] for row in data.table("jobs")):
        found = data.table("jobs", experiment=experiment)
        rows.append([experiment, str(len(found)), str(sum(row["kind"] == "train" for row in found)),
                     number(sum(row["evaluations"] for row in found if row["evaluations"] != ""), 3) or "0",
                     number(sum(row["seconds"] for row in found if row["seconds"] != "") / 3600, 3)])
    return tabular("lrrrr", ["experiment", "tasks", "trainings and fits", "gradients", "hours"], rows, data.warning()) if rows else None


TABLES = {
    "e1-losses": table_e1,
    "e2-other-model": table_e2,
    "e2-flows": table_e2_flows,
    "e3-relaxation": table_e3,
    "e4-strategies": table_e4,
    "e5-structure": table_e5,
    "cost": table_cost,
}

PREAMBLE = r"""% written by workflows/report/tables.py; do not edit
\providecommand{\seedrange}[2]{{\scriptsize(#1--#2)}}
\makeatletter
\def\result@define#1#2{\expandafter\gdef\csname result@#1\endcsname{#2}}
\providecommand{\result}[1]{\ifcsname result@#1\endcsname\csname result@#1\endcsname\else
  \PackageError{numbers}{there is no result '#1'}{See the keys in numbers.tex.}\fi}
"""


def numbers(data: Data) -> dict[str, str]:
    """All entries of numbers.tex by key."""
    values: dict[str, str] = {}

    def add(key: str, found: list[float], scale: float = 1.0, digits: int = 2) -> None:
        """Add the median of the seeds, and their range."""
        if found:
            values[key] = number(scale * median(found), digits)
            values[f"{key}/min"], values[f"{key}/max"] = number(scale * min(found), digits), number(scale * max(found), digits)

    last: dict[tuple, dict[str, Any]] = {}
    truths: dict[str, set[str]] = {}
    for row in data.table("errors"):
        job = f"{row['experiment']}/{row['job']}"
        truths.setdefault(job, set()).add(row["truth"])
        for when in ("training", "run") if row["training"] else ("run",):
            key = (job, row["truth"], row["field"], when, row["seed"])
            if key not in last or row["output"] > last[key]["output"]:
                last[key] = row
    grouped: dict[str, list[float]] = {}
    for (job, truth, field, when, _), row in last.items():
        name = job if len(truths[job]) == 1 else f"{job}@{truth}"
        grouped.setdefault(f"{name}/{FIELDS.get(field, field)}/{when}", []).append(row["rel_l2"])
    for key, found in grouped.items():
        add(key, found, 100.0)
    for job in dict.fromkeys(f"{row['experiment']}/{row['job']}" for row in data.table("physics")):
        for column, name in (("phase_change", "condensation"), ("rain", "rain")):
            for outputs in ("training", "forecast"):
                add(f"{job}/rate/{name}/{outputs}", rate_errors(data, job, column, outputs), 100.0)
    for job, found in truths.items():
        if len(found) == 1:
            for statistic, name in (("total_water", "water"), ("total_energy", "energy")):
                add(f"{job}/drift/{name}", drifts(data, job, statistic))
    for job in dict.fromkeys(f"{row['experiment']}/{row['job']}" for row in data.table("jobs", kind="train")):
        add(f"{job}/evaluations", costs(data, job), digits=3)
    trained: dict[str, dict[Any, float]] = {}
    for row in data.table("parameters"):
        trained.setdefault(f"{row['experiment']}/{row['job']}/parameter/{row['parameter'].split('.')[-1].replace('_', '-')}", {})[
            row["seed"]
        ] = row["optimal"]
    for key, found in trained.items():
        add(key, list(found.values()), digits=3)
    jobs = data.table("jobs")
    values.update({"count/tasks": str(len(jobs)), "count/trainings": str(sum(row["kind"] == "train" for row in jobs)),
                   "count/missing": str(len(data.table("missing")))})
    return values


def make_tables(directory: Path, out: Path) -> list[str]:
    """Write all tables that the data allow and numbers.tex; returns the names of the tables."""
    data = Data(directory)
    out.mkdir(parents=True, exist_ok=True)
    made = []
    for name, table in TABLES.items():
        text = table(data)
        if text is None:
            print(f"  {name}: no data")
            continue
        (out / f"{name}.tex").write_text(text, encoding="utf-8")
        made.append(name)
    entries = numbers(data)
    lines = [f"\\result@define{{{key}}}{{{value}}}" for key, value in sorted(entries.items())]
    (out / "numbers.tex").write_text("\n".join([PREAMBLE + "\n".join(lines), "\\makeatother", ""]), encoding="utf-8")
    print(f"{len(made)} tables and {len(entries)} numbers -> {out}")
    return made


def main() -> None:
    """Write the tables of the command line."""
    parser = argparse.ArgumentParser(description="LaTeX tables and numbers of the report on data-driven microphysics")
    parser.add_argument("data", help="Directory written by collect.py")
    parser.add_argument("out", help="Directory of the tables")
    args = parser.parse_args()
    make_tables(resolve_path(args.data), resolve_path(args.out))


if __name__ == "__main__":
    main()
