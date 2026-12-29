"""Figures of the report on data-driven microphysics, from the files of collect.py.

Usage: python -m workflows.report.figures <data directory> <output directory> [--only f3 f9] [--context slides] [--best JOB]

One function per figure, named as in the plan. Each returns a matplotlib figure, or None if the data have nothing for it, which is
printed. Figures made from made-up data (placeholder.py) or an incomplete campaign are stamped.

Seeds are shown one by one, and with their median where a number stands for them. "End of training" is the last output of the
training window, "end of run" the last output of the forecast.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from statistics import median
from typing import Any

from workflows.common import read_csv, resolve_path
from workflows.report.style import (AQUA, BLUE, INK, INK_MUTED, INK_SECONDARY, MODELS, ORANGE, OTHERS, WIDTHS, WINDOW, apply_style,
                                    sequential, stamp)

LOSSES = {"every-5": "every 5th step", "final": "last step", "windowed-5": "windows of 5", "windowed-10": "windows of 10",
          "si-weights": "SI weights", "energy": "energy norm", "moisture": "water only", "dry": "no water", "every-1": "every step"}
STRATEGIES = {
    "e4/s1-random": "S1 random start",
    "e1/every-5": "S2 fit, L-BFGS",
    "e4/s3-horizons": "S3 growing horizons",
    "e4/s4-adam-lbfgs": "S4 Adam, L-BFGS",
    "e4/s5-adam-newton": "S5 Adam, Newton",
    "e4/s6-coefficients-first": "S6 coeffs. first",
    "e4/s7-three-flows": "S7 three flows",
}
#: steps whose own loss is E1's loss on T-full; for all others the loss is measured afterwards (measures.cfg)
OWN_LOSS = {"e4/s3-horizons": ("h20",), "e4/s7-three-flows": ()}
FLOWS = {"t-test-offset": "other offset", "t-test-ro": "weaker vortices", "t-full-wave": "gravity wave", "t-test-cyclones": "two cyclones",
         "t-full-topo": "vortex, seamount", "t-test-tc5": "TC5", "t-test-density": "density wave"}
#: the flows of e2_flows.cfg, the one that was trained on first
FLOWS_LP = {"t-fast-as-lp": "as trained", "t-fast-as-lp-offset": "other offset", "t-fast-as-lp-cyclones": "two cyclones",
            "t-fast-as-lp-wave": "gravity wave"}
MODELS_LP = {"e2-flows/residual": "correction, H1 truth", "e2-flows/residual-control": "correction, LP truth",
             "e2-flows/mobility": "mobility, H1 truth"}
STRENGTHS = {"0p01": 0.01, "1": 1.0, "100": 100.0}
PENALTY_COLORS = {"truth": BLUE, "trajectory": ORANGE}
#: moist-adiabatic factor at rest, 1/(1 + alpha L/(h/2)) for alpha = 20, L = 0.01 and h = 1
#: (dimswe.thermodynamics.saturation_adjustment_gamma)
GAMMA = 1.0 / 1.4


class Data:
    """The collected files, read when needed.

    Args:
        directory: what collect.py has written.
    """

    def __init__(self, directory: Path):
        """Remember the directory."""
        self.directory = directory
        self._tables: dict[str, list[dict[str, Any]]] = {}

    def table(self, name: str, **where: Any) -> list[dict[str, Any]]:
        """The rows of a CSV file whose columns have the given values; none if there is no such file."""
        if name not in self._tables:
            path = self.directory / f"{name}.csv"
            self._tables[name] = read_csv(path) if path.exists() else []
        return [row for row in self._tables[name] if all(row.get(key) == value for key, value in where.items())]

    def arrays(self, kind: str, task: str) -> Any:
        """The arrays of maps or rates of a task, or None."""
        import numpy as np

        path = self.directory / kind / f"{task.replace('/', '__')}.npz"
        return dict(np.load(path)) if path.exists() else None

    def seeds(self, job: str) -> list[float]:
        """The seeds of a job (experiment/name) with errors, sorted."""
        experiment, name = job.split("/")
        return sorted({row["seed"] for row in self.table("jobs", experiment=experiment, job=name, state="finished")}, key=str)

    def series(self, job: str, field: str, truth: str | None = None) -> dict[Any, tuple[list[float], list[float]]]:
        """{seed: (times, errors)} of a field of a job along its run on a truth (default: any, for jobs with one)."""
        experiment, name = job.split("/")
        where = {"experiment": experiment, "job": name, "field": field, **({"truth": truth} if truth else {})}
        result: dict[Any, tuple[list[float], list[float]]] = {}
        for row in self.table("errors", **where):
            times, values = result.setdefault(row["seed"], ([], []))
            times.append(row["time"])
            values.append(row["rel_l2"])
        return result

    def errors(self, job: str, field: str, when: str, truth: str | None = None) -> list[float]:
        """The error of a field at the end of training ('training') or of the run ('run'), one per seed."""
        experiment, name = job.split("/")
        where = {"experiment": experiment, "job": name, "field": field, **({"truth": truth} if truth else {})}
        last: dict[Any, dict[str, Any]] = {}
        for row in self.table("errors", **where):
            if (when == "run" or row["training"]) and (row["seed"] not in last or row["output"] > last[row["seed"]]["output"]):
                last[row["seed"]] = row
        return [row["rel_l2"] for row in last.values()]

    def warning(self) -> str | None:
        """What figures and tables must say about these data, or None for complete results."""
        if (self.directory / "PLACEHOLDER").exists():
            return "PLACEHOLDER"
        return "INCOMPLETE" if self.table("missing") else None


# ---------------------------------------------------------------------------------------------
# Parts
# ---------------------------------------------------------------------------------------------

def percent_axis(axis: Any, which: str = "x") -> None:
    """Label a logarithmic axis of relative errors in per cent, at 1, 2 and 5 times the powers of ten, or fewer on a long axis."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter, NullLocator

    line = axis.xaxis if which == "x" else axis.yaxis
    low, high = axis.get_xlim() if which == "x" else axis.get_ylim()
    decades = math.log10(high / low)
    line.set_major_locator(LogLocator(base=10, subs=(1, 2, 5) if decades < 1.6 else (1, 3) if decades < 2.6 else (1,), numticks=20))
    line.set_major_formatter(FuncFormatter(lambda value, _: f"{100 * value:.3g} %"))
    line.set_minor_locator(NullLocator())
    line.set_minor_formatter(NullFormatter())


def dot_rows(axis: Any, rows: list[tuple[str, list[float]]], color: str = BLUE, references: dict[str, float] | None = None) -> None:
    """Draw one row per entry: a dot per seed and a bar at the median, the first entry on top, on a logarithmic axis.

    Args:
        axis: the axes.
        rows: [(label, values)].
        color: color of the dots.
        references: {label: value} of vertical lines.
    """
    for k, (_, values) in enumerate(rows):
        axis.plot(values, [k] * len(values), "o", color=color, markeredgecolor="white", markeredgewidth=0.6, alpha=0.85, zorder=3)
        if values:
            axis.plot([median(values)] * 2, [k - 0.32, k + 0.32], "-", color=INK, linewidth=1.4, zorder=4)
    for label, value in (references or {}).items():
        axis.axvline(value, color=INK_MUTED, linewidth=0.9, linestyle=(0, (4, 3)), zorder=1)
        axis.annotate(
            label,
            (value, 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(2, 1),
            textcoords="offset points",
            color=INK_SECONDARY,
            fontsize="x-small",
            ha="center",
            va="bottom",
        )
    axis.set_yticks(range(len(rows)), [label for label, _ in rows])
    axis.set_ylim(len(rows) - 0.5, -0.5)
    axis.set_xscale("log")
    percent_axis(axis)
    axis.grid(axis="y", visible=False)


def shade_training(axis: Any, end: float) -> None:
    """Mark the training window."""
    axis.axvspan(0.0, end, color=WINDOW, linewidth=0, zorder=0)


def training_end(data: Data, job: str) -> float:
    """The time of the last output of a job's training window."""
    experiment, name = job.split("/")
    return max((row["time"] for row in data.table("errors", experiment=experiment, job=name, training=1.0)), default=0.0)


def draw_map(axis: Any, arrays: dict[str, Any], values: Any, limit: float) -> Any:
    """Draw one field on the unit square from 0 to limit."""
    image = axis.pcolormesh(arrays["x"], arrays["y"], values, cmap=sequential(), vmin=0.0, vmax=limit, shading="gouraud", rasterized=True)
    axis.set_aspect("equal")
    axis.set_xticks([])
    axis.set_yticks([])
    axis.grid(visible=False)
    return image


def present(data: Data, jobs: dict[str, str]) -> dict[str, str]:
    """The entries whose job has results."""
    return {job: label for job, label in jobs.items() if data.seeds(job)}


# ---------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------

def f1_truth(plt: Any, data: Data, width: float, best: str) -> Any:
    """Cloud and rain of T-full at the end of training, in the middle and at the end of the forecast."""
    arrays = next((found for seed in data.seeds("e1/every-5") if (found := data.arrays("maps", f"e1/every-5-s{int(seed)}"))), None)
    if arrays is None:
        return None
    outputs = arrays["outputs"]
    figure, axes = plt.subplots(2, len(outputs), figsize=(width, width * 2 / len(outputs) * 0.88), squeeze=False)
    for row, (index, name) in enumerate(((1, "cloud"), (2, "rain"))):
        limit = float(arrays["truth"][:, index].max())
        for column, output in enumerate(outputs):
            image = draw_map(axes[row][column], arrays, arrays["truth"][column, index], limit)
            if row == 0:
                axes[row][column].set_title(f"step {int(output)}")
        axes[row][0].set_ylabel(name)
        figure.colorbar(image, ax=list(axes[row]), shrink=0.85, aspect=18, label=f"{name} water ($q_0$)")
    return figure


def f3_losses(plt: Any, data: Data, width: float, best: str) -> Any:
    """E1: error of cloud at the end of training and of the run, by loss."""
    jobs = present(data, {f"e1/{name}": label for name, label in LOSSES.items()})
    if not jobs:
        return None
    figure, axes = plt.subplots(1, 2, figsize=(width, 0.23 * len(jobs) + 0.9), sharey=True)
    for axis, when, title in zip(axes, ("training", "run"), ("end of training", "end of run")):
        lines = {
            label: median(values)
            for job, label in (("references/fast-limit", "fast limit"), ("e1/fit-of-truth-forecast", "best possible"))
            if (values := data.errors(job, "Qc", when, "t-full"))
        }
        dot_rows(axis, [(label, data.errors(job, "Qc", when)) for job, label in jobs.items()], references=lines)
        axis.set_xlabel(f"relative error of cloud, {title}")
    return figure


def f3_cross(plt: Any, data: Data, width: float, best: str) -> Any:
    """E1: every trained model in every loss, relative to the best model in that loss (median over the seeds)."""
    from matplotlib.colors import LogNorm

    trained = [name for name in LOSSES if data.table("losses", experiment="e1", job=name)]
    if not trained:
        return None
    values = {(name, loss): median(row["value"] for row in data.table("losses", experiment="e1", job=name, loss=loss))
              for name in trained for loss in LOSSES}
    ratios = [[values[name, loss] / min(values[other, loss] for other in trained) for loss in LOSSES] for name in trained]
    figure, axis = plt.subplots(figsize=(width * 0.85, 0.27 * len(trained) + 1.1))
    axis.imshow(ratios, cmap=sequential(), norm=LogNorm(1.0, 100.0), aspect="auto")
    for i, row in enumerate(ratios):
        for j, value in enumerate(row):
            axis.text(j, i, f"{value:.1f}" if value < 9.95 else f"{value:.0f}", ha="center", va="center", fontsize="small",
                      color="white" if value > 9 else INK, weight="bold" if trained[i] == list(LOSSES)[j] else "normal")
    axis.set_xticks(range(len(LOSSES)), list(LOSSES.values()), rotation=35, ha="right")
    axis.set_yticks(range(len(trained)), [LOSSES[name] for name in trained])
    axis.set_xlabel("evaluated with")
    axis.set_ylabel("trained with")
    axis.grid(visible=False)
    axis.tick_params(length=0)
    for spine in axis.spines.values():
        spine.set_visible(False)
    return figure


def f4_rates(plt: Any, data: Data, width: float, best: str) -> Any:
    """E1: learned against true rates in the training window (first seed), for the losses."""
    chosen = [name for name in ("every-5", "final", "si-weights", "moisture", "dry") if data.seeds(f"e1/{name}")]
    pairs = []
    for name in chosen:
        arrays = data.arrays("rates", f"e1/{name}-s{int(data.seeds(f'e1/{name}')[0])}")
        if arrays:
            learned = next(key for key in arrays if key.startswith("t-full/") and key != "t-full/truth")
            window = arrays["outputs"] < 20
            pairs.append((name, arrays["t-full/truth"][window], arrays[learned][window]))
    if not pairs:
        return None
    figure, axes = plt.subplots(2, len(pairs), figsize=(width, width / len(pairs) * 2 * 1.02), sharex="row", sharey="row", squeeze=False)
    for row, title in enumerate(("condensation", "rain production")):
        limit = max(float(abs(truth[:, row]).max()) for _, truth, _ in pairs) * 1.05
        for axis, (name, truth, learned) in zip(axes[row], pairs):
            axis.plot([-limit, limit], [-limit, limit], "-", color=INK_MUTED, linewidth=0.8, zorder=1)
            axis.plot(
                truth[:, row].ravel(), learned[:, row].ravel(), ".", color=BLUE, markersize=1.6, alpha=0.35, zorder=2, rasterized=True
            )
            axis.set_xlim(-limit if row == 0 else -0.03 * limit, limit)
            axis.set_ylim(-limit if row == 0 else -0.03 * limit, limit)
            axis.set_aspect("equal")
            axis.locator_params(nbins=3)
            if row == 0:
                axis.set_title(LOSSES[name])
        axes[row][0].set_ylabel(f"{title}\nlearned rate")
    figure.supxlabel("true rate ($q_0 c/L_x$)", color=INK_SECONDARY, fontsize="medium")
    return figure


def f5_other_model(plt: Any, data: Data, width: float, best: str) -> Any:
    """E2: errors of cloud and rain in time, LP trained on H1 truth, with the floors of the same physics."""
    curves = {
        "e2/floor-lp": ("same physics, LP", INK_MUTED, "-"),
        "e2/floor-lpeta": ("same physics, LP entropy form", INK_MUTED, (0, (2, 1.5))),
        "e2/residual-trajectory": ("learned correction", BLUE, "-"),
        "e2/mobility-trajectory": ("learned mobility", AQUA, "-"),
    }
    curves = {job: entry for job, entry in curves.items() if data.seeds(job)}
    if not curves:
        return None
    figure, axes = plt.subplots(1, 2, figsize=(width, width * 0.42))
    for axis, field, title in zip(axes, ("Qc", "Qr"), ("cloud", "rain")):
        for job, (label, color, style) in curves.items():
            for k, (times, values) in enumerate(data.series(job, field).values()):
                axis.plot(times[1:], values[1:], color=color, linestyle=style, linewidth=1.3, label=label if k == 0 else None)
        shade_training(axis, training_end(data, next(iter(curves))))
        axis.set_yscale("log")
        percent_axis(axis, "y")
        axis.set_title(title)
        axis.set_xlabel("time ($L_x/c$)")
    axes[0].set_ylabel("relative error")
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    return figure


def f6_transfer(plt: Any, data: Data, width: float, best: str) -> Any:
    """E2: the correction learned in LP, used in LP, in LP's entropy form and in H1, against the same models without it."""
    rows = {"LP, as trained": ("e2/residual-trajectory", "e2/floor-lp"), "LP, entropy form": ("e2/transfer-lpeta", "e2/floor-lpeta"),
            "H1 (the truth's model)": ("e2/transfer-h1", None)}
    if not data.seeds("e2/transfer-h1"):
        return None
    figure, axes = plt.subplots(1, 2, figsize=(width, 1.55), sharey=True)
    for axis, when, title in zip(axes, ("training", "run"), ("end of training", "end of run")):
        dot_rows(axis, [(label, data.errors(job, "Qc", when)) for label, (job, _) in rows.items()])
        for k, (_, floor) in enumerate(rows.values()):
            if floor:
                axis.plot(data.errors(floor, "Qc", when), [k], "D", color="white", markeredgecolor=INK, markersize=5, zorder=5,
                          label="without correction (none in H1: it is exact)" if k == 0 else None)
        axis.autoscale_view()
        percent_axis(axis)
        axis.set_xlabel(f"relative error of cloud, {title}")
    axes[0].plot([], [], "o", color=BLUE, label="with the correction learned in LP")
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    return figure


def f6_flows(plt: Any, data: Data, width: float, best: str) -> Any:
    """E2: errors of cloud on other flows, relative to LP with the exact physics on the same flow."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter, NullLocator

    jobs, floor = present(data, MODELS_LP), "e2/floor-lp-flows"
    if not jobs or not data.seeds(floor):
        return None
    marks = dict(zip(MODELS_LP, ((-0.24, BLUE), (0.0, ORANGE), (0.24, AQUA))))
    figure, axes = plt.subplots(1, 2, figsize=(width, 2.3), sharey=True)
    for axis, when, title in zip(axes, ("training", "run"), ("end of training", "end of run")):
        for k, flow in enumerate(FLOWS_LP):
            lowest = median(data.errors(floor, "Qc", when, flow))
            for job, label in jobs.items():
                shift, color = marks[job]
                ratios = [value / lowest for value in data.errors(job, "Qc", when, flow)]
                axis.plot(ratios, [k + shift] * len(ratios), "o", color=color, markeredgecolor="white", markeredgewidth=0.6, zorder=3,
                          label=label if k == 0 else None)
            text = f"{100 * lowest:.{0 if lowest >= 0.1 else 1}f} %"
            axis.annotate(text, (1.0, k), xycoords=axis.get_yaxis_transform(), xytext=(3, 0), textcoords="offset points",
                          va="center", color=INK_SECONDARY, fontsize="small")
        axis.axvline(1.0, color=INK, linewidth=1.0, zorder=2)
        axis.set_xscale("log")
        low, high = axis.get_xlim()
        axis.set_xlim(min(low, 0.7), max(high, 1.4))
        axis.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        axis.xaxis.set_minor_locator(NullLocator())
        axis.xaxis.set_minor_formatter(NullFormatter())
        axis.set_title(title)
    axes[0].set_yticks(range(len(FLOWS_LP)), list(FLOWS_LP.values()))
    axes[0].set_ylim(len(FLOWS_LP) - 0.5, -0.5)
    figure.supxlabel("error of cloud / error with the exact physics (at the right edge)", color=INK_SECONDARY, fontsize="medium")
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=3)
    return figure


def f7_relaxation(plt: Any, data: Data, width: float, best: str) -> Any:
    """E3: learned relaxation factors against the prediction, and the latent energy with and without them."""
    # time step over the relaxation time of the excess, gamma tau (seconds of the double vortex)
    cases = {f"{kind}-tau{tau}": dt / (GAMMA * tau) for tau in (150, 600, 2400) for kind, dt in (("factors", 800), ("all", 800))}
    cases.update({f"factors-tau{tau}-dt400": 400 / (GAMMA * tau) for tau in (150, 600, 2400)})

    def value(job, parameter):
        """The trained value of a coefficient, or None."""
        rows = data.table("parameters", experiment="e3", job=job, parameter=parameter)
        return rows[-1] if rows else None

    points = [(name, x, job) for job, x in cases.items() for name in ("r_c", "r_e") if value(job, f"threewayphysics.{name}")]
    if not points:
        return None
    figure, axes = plt.subplots(1, 2, figsize=(width, width * 0.4), width_ratios=(1.35, 1))
    xs = [0.2 * 1.05 ** k for k in range(80)]
    axes[0].plot(xs, [1 - math.exp(-x) for x in xs], "-", color=INK, linewidth=1.2, label="predicted, $1-e^{-\\Delta t/\\gamma\\tau}$")
    seen = set()
    for name, x, job in points:
        color, label = {"r_c": (BLUE, "condensing"), "r_e": (ORANGE, "evaporating")}[name]
        free = job.startswith("all")
        text = f"{label}{', all coefficients' if free else ''}"
        axes[0].plot([x], [value(job, f"threewayphysics.{name}")["optimal"]], "o", color="white" if free else color, markeredgecolor=color,
                     label=None if text in seen else text, markeredgewidth=1.2, zorder=3)
        seen.add(text)
    axes[0].set_xscale("log")
    axes[0].set_xticks([0.25, 0.5, 1, 2, 4, 8], ["0.25", "0.5", "1", "2", "4", "8"])
    axes[0].minorticks_off()
    axes[0].set_ylim(0, 1.05)
    axes[0].set_xlabel("time step / relaxation time, $\\Delta t/\\gamma\\tau$")
    axes[0].set_ylabel("relaxation factor")
    axes[0].legend(loc="lower right")
    for kind, color, label in (("plain", ORANGE, "without factors"), ("all", BLUE, "with factors")):
        found = [(tau, row["optimal"] / row["true"]) for tau in (150, 600, 2400) if (row := value(f"{kind}-tau{tau}", "thermodynamics.L"))]
        axes[1].plot([tau for tau, _ in found], [ratio for _, ratio in found], "o-", color=color, label=label)
    axes[1].axhline(1.0, color=INK, linewidth=1.0)
    axes[1].set_xscale("log")
    axes[1].set_xticks([150, 600, 2400], ["150", "600", "2400"])
    axes[1].minorticks_off()
    axes[1].set_xlabel("$\\tau_{cv}$ of the truth (s)")
    axes[1].set_ylabel("fitted / true latent energy")
    axes[1].legend(loc="best")
    return figure


def f8_strategies(plt: Any, data: Data, width: float, best: str) -> Any:
    """E4: E1's loss against cost, one panel per strategy, with the others in gray."""
    jobs = present(data, STRATEGIES)
    if len(jobs) < 2:
        return None

    def curves(job):
        """[(evaluations, losses)] of every seed, where the training's own loss is E1's."""
        experiment, name = job.split("/")
        found: dict[Any, tuple[list[float], list[float]]] = {}
        for row in data.table("history", experiment=experiment, job=name):
            if row["step"] in OWN_LOSS.get(job, (row["step"],)):
                xs, ys = found.setdefault(row["seed"], ([], []))
                xs.append(row["evaluations"])
                ys.append(row["loss"])
        return list(found.values())

    def measured(job):
        """[(evaluations, loss)] measured after each step of every seed."""
        experiment, name = job.split("/")
        spent = {}
        for row in data.table("history", experiment=experiment, job=name):
            spent[row["seed"], row["step"]] = row["evaluations"]
        return [
            (spent[row["seed"], row["step"]], row["value"])
            for row in data.table("losses", experiment=experiment, job=name, loss="every-5")
            if (row["seed"], row["step"]) in spent
        ]

    columns = 4
    rows = math.ceil(len(jobs) / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(width, 1.45 * rows + 0.3), sharex=True, sharey=True, squeeze=False)
    for axis, (job, label) in zip(axes.flat, jobs.items()):
        for other in jobs:
            for xs, ys in curves(other) if other != job else []:
                axis.plot(xs, ys, color=OTHERS, linewidth=0.7, zorder=1)
        for xs, ys in curves(job):
            axis.plot(xs, ys, color=BLUE, linewidth=1.4, zorder=3)
        points = measured(job) if job in OWN_LOSS else []
        axis.plot([x for x, _ in points], [y for _, y in points], "o", color="white", markeredgecolor=BLUE, markersize=4.5, zorder=4)
        axis.set_title(label)
        axis.set_yscale("log")
    for axis in list(axes.flat)[len(jobs):]:
        axis.set_visible(False)
    figure.supxlabel("cost (gradients of one model run)", color=INK_SECONDARY, fontsize="medium")
    figure.supylabel("loss, every 5th step", color=INK_SECONDARY, fontsize="medium")
    return figure


def f9_tradeoff(plt: Any, data: Data, width: float, best: str) -> Any:
    """E5: error of cloud at the end of the run against the drift of water and energy, over the strength of the penalty."""
    models = {"e1/every-5": "learned rates", "e5/mobility": "learned mobility", "e5/blackbox-free": "black box, no penalty"}
    if not data.seeds("e5/blackbox-free"):
        return None

    def drift(job, statistic):
        """Median over the seeds of the largest relative difference from the truth's total."""
        experiment, name = job.split("/")
        largest: dict[Any, float] = {}
        for row in data.table("statistics", experiment=experiment, job=name, statistic=statistic):
            largest[row["seed"]] = max(largest.get(row["seed"], 0.0), abs(row["value"] - row["truth_value"]) / abs(row["truth_value"]))
        return max(median(largest.values()), 1e-16)

    figure, axes = plt.subplots(1, 2, figsize=(width, width * 0.46), sharey=True)
    for axis, statistic, title in zip(axes, ("total_water", "total_energy"), ("total water", "moist energy")):
        def point(job):
            """Its place in the panel."""
            return drift(job, statistic), median(data.errors(job, "Qc", "run"))

        free = point("e5/blackbox-free")
        for sampling, color in PENALTY_COLORS.items():
            path = [free] + [point(job) for key in STRENGTHS if data.seeds(job := f"e5/blackbox-{sampling}-{key}")]
            axis.plot(
                *zip(*path),
                "o-",
                color=color,
                linewidth=1.2,
                label=f"penalty at the {'truth' if sampling == 'truth' else 'model'}'s states",
                zorder=2,
            )
            for (x, y), strength in zip(path[1:], STRENGTHS.values()):
                axis.annotate(
                    f"{strength:g}", (x, y), xytext=(0, 5), textcoords="offset points", ha="center", fontsize="x-small", color=INK_SECONDARY
                )
        for job, label in models.items():
            if data.seeds(job):
                x, y = point(job)
                axis.plot([x], [y], "D", color=INK, markersize=5, zorder=4)
                axis.annotate(label, (x, y), xytext=(6, -3 if job != "e5/blackbox-free" else 7), textcoords="offset points",
                              ha="left" if job != "e5/blackbox-free" else "right", va="center", fontsize="small")
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.margins(0.12)
        percent_axis(axis, "y")
        axis.set_xlabel(f"largest drift of {title} from the truth")
    axes[0].set_ylabel("relative error of cloud, end of run")
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    return figure


def f10_budgets(plt: Any, data: Data, width: float, best: str) -> Any:
    """E5: total water, moist energy and entropy relative to the truth in time (first seed)."""
    jobs = {"e1/every-5": ("learned rates", "rates"), "e5/mobility": ("learned mobility", "mobility"),
            "e5/blackbox-free": ("black box, no penalty", "blackbox-free"), best: ("black box, penalty", "blackbox-penalized")}
    if not data.seeds("e5/blackbox-free"):
        return None
    figure, axes = plt.subplots(1, 3, figsize=(width, width * 0.36))
    for axis, statistic, title in zip(axes, ("total_water", "total_energy", "total_entropy"), ("total water", "moist energy", "entropy")):
        for job, (label, model) in jobs.items():
            if not data.seeds(job):
                continue
            experiment, name = job.split("/")
            rows = data.table("statistics", experiment=experiment, job=name, seed=data.seeds(job)[0], statistic=statistic)
            color, style = MODELS[model]
            axis.plot(
                [row["time"] for row in rows],
                [(row["value"] - row["truth_value"]) / abs(row["truth_value"]) for row in rows],
                color=color,
                linestyle=style,
                label=label,
            )
        shade_training(axis, training_end(data, "e5/blackbox-free"))
        axis.axhline(0.0, color=INK, linewidth=0.8, zorder=1)
        axis.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2), useMathText=True)
        axis.set_title(title, loc="right")
        axis.set_xlabel("time ($L_x/c$)")
    axes[0].set_ylabel("relative difference from the truth")
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=4)
    return figure


def f11_maps(plt: Any, data: Data, width: float, best: str) -> Any:
    """E5: cloud and rain at the end of the run: truth and models (first seed)."""
    jobs = {"e1/every-5": "learned rates", best: "black box, penalty", "e5/blackbox-free": "black box, no penalty"}
    found = {label: arrays for job, label in jobs.items() if data.seeds(job)
             and (arrays := data.arrays("maps", f"{job}-s{int(data.seeds(job)[0])}"))}
    if not found:
        return None
    first = next(iter(found.values()))
    panels = {"truth": first["truth"][-1], **{label: arrays["model"][-1] for label, arrays in found.items()}}
    figure, axes = plt.subplots(2, len(panels), figsize=(width, width / len(panels) * 2 * 0.9), squeeze=False)
    for row, (index, name) in enumerate(((1, "cloud"), (2, "rain"))):
        limit = float(first["truth"][-1, index].max())
        for axis, (label, values) in zip(axes[row], panels.items()):
            image = draw_map(axis, first, values[index], limit)
            if row == 0:
                axis.set_title(label)
        axes[row][0].set_ylabel(name)
        figure.colorbar(image, ax=list(axes[row]), shrink=0.85, aspect=18, extend="max", label=f"{name} water ($q_0$)")
    return figure


def f12_other_flows(plt: Any, data: Data, width: float, best: str) -> Any:
    """Error of cloud at the end of the run on flows that were not trained on (median over the seeds)."""
    from matplotlib.colors import LogNorm

    short = best.split("/")[1]
    jobs = present(
        data,
        {
            "references/no-physics": "no moist physics",
            "references/fast-limit": "fast limit",
            "tests/e1-every-5": "learned rates",
            "tests/e4-s7": "learned rates, three flows",
            "tests/e5-mobility": "learned mobility",
            "tests/e5-blackbox-free": "black box, no penalty",
            f"tests/e5-{short}": "black box, penalty",
        },
    )
    if not any(job.startswith("tests/") for job in jobs):
        return None
    values = [[median(data.errors(job, "Qc", "run", flow)) for flow in FLOWS] for job in jobs]
    figure, axis = plt.subplots(figsize=(width, 0.27 * len(jobs) + 0.9))
    axis.imshow(values, cmap=sequential(), norm=LogNorm(0.01, 2.0), aspect="auto")
    for i, job in enumerate(jobs):
        for j, flow in enumerate(FLOWS):
            trained = job == "tests/e4-s7" and flow in ("t-full-wave", "t-full-topo")
            percent = 100 * values[i][j]
            text = f"{percent:.{0 if percent >= 10 else 1}f} %{'*' if trained else ''}"
            axis.text(j, i, text, ha="center", va="center", fontsize="small",
                      color="white" if values[i][j] > 0.25 else INK)
    axis.set_xticks(range(len(FLOWS)), list(FLOWS.values()), rotation=25, ha="right")
    axis.set_yticks(range(len(jobs)), list(jobs.values()))
    axis.grid(visible=False)
    axis.tick_params(length=0)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.set_title("relative error of cloud at the end of the run (* trained on this flow)")
    return figure


FIGURES = {"f1-truth": f1_truth, "f3-losses": f3_losses, "f3-cross": f3_cross, "f4-rates": f4_rates, "f5-other-model": f5_other_model,
           "f6-transfer": f6_transfer, "f6-flows": f6_flows, "f7-relaxation": f7_relaxation, "f8-strategies": f8_strategies,
           "f9-tradeoff": f9_tradeoff,
           "f10-budgets": f10_budgets, "f11-maps": f11_maps, "f12-other-flows": f12_other_flows}


def make_figures(directory: Path, out: Path, only: list[str] | None = None, context: str = "report", best: str = "e5/blackbox-trajectory-1",
                 suffix: str = "pdf") -> list[str]:
    """Make the figures that the data allow, and return their names.

    Args:
        directory: what collect.py has written.
        out: the directory for ``<name>.<suffix>``.
        only: names or their beginnings (``f3``).
        context: 'report' or 'slides'.
        best: the penalized black box that stands for the others in the figures that show one.
        suffix: file format.

    Raises:
        ValueError: an entry of only that is no figure.
    """
    names = [name for name in FIGURES if only is None or any(name == entry or name.startswith(f"{entry}-") for entry in only)]
    if only is not None and any(not any(name == entry or name.startswith(f"{entry}-") for name in names) for entry in only):
        raise ValueError(f"the figures are {list(FIGURES)}, not all of {only}")
    plt, data = apply_style(context), Data(directory)
    out.mkdir(parents=True, exist_ok=True)
    made = []
    for name in names:
        figure = FIGURES[name](plt, data, WIDTHS[context], best)
        if figure is None:
            print(f"  {name}: no data")
            continue
        warning = data.warning()
        if warning:
            stamp(figure, warning)
        figure.savefig(out / f"{name}.{suffix}", dpi=200)
        plt.close(figure)
        made.append(name)
    print(f"{len(made)} figures -> {out}")
    return made


def main() -> None:
    """Make the figures of the command line."""
    parser = argparse.ArgumentParser(description="Figures of the report on data-driven microphysics")
    parser.add_argument("data", help="Directory written by collect.py")
    parser.add_argument("out", help="Directory of the figures")
    parser.add_argument("--only", nargs="+", metavar="FIGURE", help="Names, or their beginnings such as f3")
    parser.add_argument("--context", choices=sorted(WIDTHS), default="report")
    parser.add_argument("--best", default="e5/blackbox-trajectory-1", metavar="JOB", help="The penalized black box to show")
    parser.add_argument("--format", default="pdf", help="File format")
    args = parser.parse_args()
    make_figures(resolve_path(args.data), resolve_path(args.out), args.only, args.context, args.best, args.format)


if __name__ == "__main__":
    main()
