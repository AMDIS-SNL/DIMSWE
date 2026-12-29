"""Made-up results of a whole campaign, to build and check the figures, the tables and the report before the runs exist.

Usage: python -m workflows.report.placeholder <campaign.cfg> --output-root <directory> [--seeds N ...] [--only NAME ...]

Writes the files that collect.py reads, for the selected tasks (as run_campaign.py selects them), with invented numbers of
roughly the expected size.
**They are not results.** The file PLACEHOLDER in the campaign's directory says so. collect.py passes it on, and every figure and
table made from such data is marked.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import re
import tempfile
from typing import Any
import zlib

from workflows.campaign import Task, check_tasks, fingerprints, load_campaign, select_tasks
from workflows.common import CONVERSION_SUMMARY, dump_yaml, resolve_path, write_csv
from workflows.report.collect import STATISTICS, identity

MARKER = "PLACEHOLDER"
FIELDS = ("v", "h", "S", "Qv", "Qc", "Qr")
#: invented relative error of cloud at the end of the training window, by a part of the task's name; the first match counts
CLOUD_ERRORS = (("e2-flows/residual-control", 0.075),
                ("no-physics", 1.0), ("fast-limit", 0.08), ("fit-of-truth", 0.006), ("fit-forecast", 0.08), ("s1-random", 0.6),
                ("si-weights", 0.05), ("dry", 0.03), ("final", 0.02), ("floor", 0.07), ("free", 0.03), ("-100", 0.06), ("mobility", 0.008),
                ("residual", 0.05), ("factors", 0.03), ("plain", 0.05), ("", 0.013))


class Noise:
    """Repeatable random numbers that depend on a text."""

    def __init__(self, text: str):
        """Seed the generator with the text."""
        import numpy as np

        self.generator = np.random.default_rng(zlib.crc32(text.encode()))

    def factor(self, spread: float = 0.3) -> float:
        """A factor around 1."""
        return float(math.exp(spread * self.generator.standard_normal()))


def cloud_error(name: str) -> float:
    """The invented error of a task."""
    return next(value for part, value in CLOUD_ERRORS if part in name) * Noise(name).factor()


def write_validation(name: str, case: Path, cfg: dict[str, Any], train_end: int) -> None:
    """Write errors.csv, errors-summary.yaml and the statistics of a run.

    Args:
        name: the task.
        case: the directory of the validation.
        cfg: the truth run's cfg.
        train_end: number of steps of the training window.
    """
    import h5py
    import numpy as np

    stepping, frequency = cfg["timestepping"], cfg["output"]["output_freq"]
    outputs = stepping["num_steps"] // frequency + 1
    dt, end, rows = stepping["dt"] * frequency, train_end / frequency, []
    fields = [{"v": "m"}.get(field, field) if cfg["model"]["type"] == "metriplectic" else field for field in FIELDS]
    fields = ["Eta" if field == "S" and cfg["model"].get("thermo_variable") == "entropy" else field for field in fields]
    size = cloud_error(name) * Noise(case.name).factor(0.1)
    strength = next((value for part, value in (("0p01", 0.01), ("-100", 100.0), ("-1-", 1.0)) if part in name), 0.0)
    drift = 6e-4 / math.sqrt(1 + 30 * strength) * Noise(name).factor() if "blackbox" in name else 1e-15
    energy = 1.0 - 1e-5 * np.arange(outputs)
    values = {
        "total_water": 1.0 + drift * np.arange(outputs) / outputs,
        "total_energy": energy * (1 + drift * np.arange(outputs) / outputs / 3),
        "total_entropy": 0.01 + 1e-5 * np.arange(outputs) * (1 + size),
    }
    truth = {"total_water": np.ones(outputs), "total_energy": energy, "total_entropy": 0.01 + 1e-5 * np.arange(outputs)}
    for k in range(outputs):
        growth = (k / end) ** 1.5 if k <= end else 1.0 + 6.0 * ((k - end) / max(outputs - end, 1)) ** 2
        row: dict[str, Any] = {"output_index": k, "step": k * frequency, "time": k * dt}
        for field, factor in zip(fields, (0.05, 0.01, 0.01, 0.02, 1.0, 1.4)):
            # without physics there is no cloud and no rain at all
            missing = "no-physics" in name and field in ("Qc", "Qr")
            row[f"{field}__rel_l2"] = 1.0 if missing else min(size * factor * growth, 1.5)
        for statistic in STATISTICS:
            row[f"{statistic}__diff"] = values[statistic][k] - truth[statistic][k]
        rows.append(row)
    write_csv(case / "errors.csv", rows)
    dump_yaml({"training_window_time": [0.0, end * dt]}, case / "errors-summary.yaml")
    with h5py.File(case / "sim.h5", "w") as handle:
        for statistic in STATISTICS:
            handle[statistic] = values[statistic]


def write_training(task: Task, directory: Path) -> None:
    """Write the results of every step of a training."""
    noise, final = Noise(task.name), cloud_error(task.name) ** 2
    loss, count = max(5e-3 * noise.factor(), 4 * final), len(task.results.steps)
    for k, (_, job_dir, optimized, _, _) in enumerate(task.results.steps):
        end = loss * (final / loss) ** (1 / (count - k))
        if not optimized:
            dump_yaml({"initial_loss": 2.0, "final_loss": 1e-3, "message": MARKER}, directory / job_dir / "pretrain.yaml")
            continue
        # a power law towards the final loss; two stages where the spec has them
        evaluations, stages = [0, 3, 10, 30, 60, 100, 150, 200, 300], "stages" in task.spec["base"].get("optimizer", {})
        evaluations = evaluations[:6] if count > 1 or identity(task.name)["job"] in ("s1-random", "s7-three-flows") else evaluations
        rows = [{"iteration": i, "loss": end + (loss - end) / (1 + n / 8) ** 1.2, "grad_norm": 1e-2 / (1 + n), "nfev": n, "njev": n,
                 "nhvp": 0, **({"stage": int(n > 100)} if stages else {})} for i, n in enumerate(evaluations)]
        write_csv(directory / job_dir / "history.csv", rows)
        parameters = {}
        for name, entry in ((task.spec["base"].get("parameters") or {}).items() if count == 1 else ()):
            start = entry.get("initial", entry.get("fixed", 0.0))
            start = float(start) if not isinstance(start, bool) else 0.01
            case = re.search(r"tau(\d+)(-dt400)?", task.name)
            tau = 1 - math.exp(-(400 if case and case[2] else 800) * 1.4 / float(case[1] if case else 600))
            free = entry.get("fixed", False) is False
            true = {"k_r": 5.0, "q_p": 0.005, "L": 0.01}.get(name.split(".")[1])
            value = tau if name.endswith(("r_c", "r_e")) else true if true is not None else start
            parameters[name] = {"initial": start, "optimal": value * (Noise(task.name + name).factor(0.04) if free else 1.0), "free": free,
                                **({} if true is None else {"true": true})}
            if name.endswith(("r_c", "r_e")):
                parameters[name]["optimal"] = min(parameters[name]["optimal"] * (0.9 if name.endswith("r_e") else 1.0), 1.0)
        result = {"initial_loss": loss, "final_loss": end, "optimize_seconds": 14.0 * evaluations[-1], "parameters": parameters,
                  "models": len(task.spec["base"]["truth"]["runs"]), "optimizer": {"njev": evaluations[-1], "nhvp": 0, "message": MARKER}}
        if "blackbox" in task.name:
            strength = float((task.spec["base"].get("penalties") or {}).get("water", 0.0))

            def report(scale):
                """The defects at one kind of states."""
                shrink = scale / math.sqrt(1 + 30 * strength)
                return {"relative_defects": {"water": 0.04 * shrink, "energy": 0.36 * shrink, "entropy": 0.02 * shrink},
                        "negative_entropy_fraction": 0.1 * shrink}

            sampling = (task.spec["base"].get("penalties") or {}).get("sampling", "truth")
            other = "trajectory" if sampling == "truth" else "truth"
            result["penalties"] = {"sampling": sampling, "initial": report(1.0), "optimal": report(noise.factor()),
                                   "other_sampling": {"sampling": other, "initial": report(1.2), "optimal": report(1.3 * noise.factor())}}
        dump_yaml(result, directory / job_dir / "result.yaml")
        loss = end


def write_measures(task: Task, tasks: dict[str, Task], directory: Path) -> None:
    """Write measures.yaml and the arrays of a measurement."""
    import numpy as np

    measured, given = task.starts_from or task.name, task.spec["measure"]
    size, run = cloud_error(measured), task.spec["base"]["truth"]["runs"][0]
    results = tasks[measured].results if task.starts_from else None
    names = [row[0] for row in results.steps] if results else ["model"]
    names = names if given.get("of") == "all" else names[-1:]
    generator, black_box = Noise(task.name).generator, "blackbox" in measured
    steps = []
    for k, name in enumerate(names):
        error = size * 3.0 * 2.0 ** (len(names) - 1 - k)
        physics = {
            group: {
                "phase_change": error * factor,
                "rain": 0.7 * error * factor,
                "water_defect": 0.04 * size if black_box else 1e-15,
                "entropy_ratio": 1.0 + size,
                "entropy_smallest": -0.3 if black_box else 0.02,
                "energy_defect": 0.4 * size if black_box else 2e-15,
            }
            for group, factor in (("training", 1.0), ("forecast", 4.0))
        }
        losses = {label: error ** 2 * 0.02 * Noise(label).factor(0.8) * (0.4 if measured.startswith(f"e1/{label}-s") else 1.0)
                  for label in given.get("losses") or {}}
        steps.append({"name": name, "physics": {run: physics} if "physics" in given else {}, "losses": losses})
    dump_yaml({"steps": steps}, directory / "measures.yaml")
    if "physics" in given:
        outputs = sorted({index for group in given["physics"].values() for index in group})
        truth = 0.03 * generator.standard_normal((len(outputs), 2, 40)) * np.array([1.0, 0.4])[:, None]
        truth[:, 1] = np.abs(truth[:, 1])
        arrays = {f"{run}/{name}": truth * (1 + size * generator.standard_normal(truth.shape)) for name in names}
        np.savez_compressed(directory / "rates.npz", **{"outputs": np.array(outputs), f"{run}/truth": truth, **arrays})
    if "maps" in given:
        x = np.linspace(0.0, 1.0, 51)
        X, Y = np.meshgrid(x, x)

        def water(shift):
            """Vapour, a ring of cloud and spots of rain at every output."""
            r = np.hypot(X - 0.5 - shift, Y - 0.5)
            return np.stack([np.stack([1.0 - 0.3 * np.exp(-20 * r ** 2), 0.016 * np.exp(-((r - 0.1 - 0.002 * k) / 0.05) ** 2),
                                       1e-4 * k * np.exp(-((r - 0.12) / 0.04) ** 2)]) for k in given["maps"]["outputs"]])

        np.savez_compressed(
            directory / "maps.npz", outputs=np.array(given["maps"]["outputs"]), x=x, y=x, truth=water(0.0), model=water(size)
        )


def write_placeholder(path: Path, output_root: str, seeds: list[int] | None = None, only: list[str] | None = None) -> Path:
    """Write made-up results of a campaign and return its directory.

    Raises:
        ValueError: the directory has real results.
    """
    campaign = load_campaign(path, seeds, output_root)
    root, tasks = campaign.root, select_tasks(campaign.tasks, only)
    if root.exists() and not (root / MARKER).exists():
        raise ValueError(f"{root} exists and has no {MARKER} file; made-up results must not be mixed with real ones")
    with tempfile.TemporaryDirectory() as temporary:
        check_tasks(tasks, Path(temporary))
    root.mkdir(parents=True, exist_ok=True)
    (root / MARKER).write_text("The numbers in this directory are made up (workflows/report/placeholder.py).\n", encoding="utf-8")
    runs = {name.split("/")[1]: task.spec if task.kind == "run" else tasks[task.needs[1]].spec for name, task in tasks.items()
            if task.kind in ("run", "convert")}
    digests, failed = fingerprints(tasks), set()
    for name, task in tasks.items():
        directory, state = root / name, "finished"
        directory.mkdir(parents=True, exist_ok=True)
        if failed & set(task.needs):
            continue
        if task.may_fail and identity(name)["seed"] == 1:
            state = "accepted"  # a failure that is a result
            failed.add(name)
        elif task.kind == "convert":
            dump_yaml({"largest": {"saturation_error__rms": 1e-3, "total_energy__change": 2e-7}}, directory / CONVERSION_SUMMARY)
        elif task.kind == "measure":
            write_measures(task, tasks, directory)
        elif task.kind in ("train", "evaluate"):
            if task.kind == "train":
                write_training(task, directory)
            if task.kind == "evaluate" or task.results.optimized:
                truths = task.spec["base"]["truth"]["runs"]
                for run in truths:
                    case = directory / (task.results.job_dir if task.results else "") / "validation"
                    write_validation(name, case / ("optimal" if len(truths) == 1 else f"optimal__{run}"), runs[run],
                                     task.spec["base"]["window"]["num_steps"])
        dump_yaml({"state": state, "digest": digests[name], "seconds": 100.0, "commit": MARKER, "firedrake": MARKER,
                   **({"error": MARKER} if state == "accepted" else {})}, root / "status" / f"{name}.yaml")
    return root


def main() -> None:
    """Write made-up results for the campaign of the command line."""
    parser = argparse.ArgumentParser(description="Write made-up results of a campaign, to check figures and tables")
    parser.add_argument("campaign_cfg", help="Campaign file")
    parser.add_argument("--output-root", required=True, help="Directory of the campaign's directory; not that of real runs")
    parser.add_argument("--seeds", nargs="+", type=int, help="Only these seeds")
    parser.add_argument("--only", nargs="+", metavar="NAME", help="Experiments or patterns of task names")
    args = parser.parse_args()
    root = write_placeholder(resolve_path(args.campaign_cfg), args.output_root, args.seeds, args.only)
    print(f"made-up results -> {root}")


if __name__ == "__main__":
    main()
