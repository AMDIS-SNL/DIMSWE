"""Measure trained models: their physics against the truth's, their losses, and maps of cloud and rain.

Validation (validate.py) compares fields along a run. This script adds what a run does not show::

    truth: {runs: [../../runs/truth/t-full]}
    steps:                                # the models: changes of the truth's cfg, and parameter values
      - {name: train, model_changes: {...}, parameters: {threewayphysics.k_r: 4.8}}
    physics: {training: [0, 1, 2], forecast: [20, 30]}    # groups of truth outputs
    losses: {every-5: {type: trajectory, obs_every: 5}}   # by label
    window: {start_index: 0, num_steps: 20}               # of the losses
    normalize: true
    maps: {outputs: [20, 60], runs: {truth: <run directory>, model: <run directory>}}
    output: runs/measures/train

**physics** takes one step from each of the truth's saved states with the truth's model and with the measured one, and compares
what their physics stages did (workflows/physics_stage.py). The two share the dynamics, so both stages see the same
state. It works for every model: networks, black boxes and formulas. Per group of outputs:

- ``phase_change``, ``rain``: relative L2 error of the change of vapour and of rain;
- ``water_defect``, ``energy_defect``: what the stage adds to total water and moist energy, relative to the vapour (or its latent
  energy) that it converts: sums over the states of the absolute values of the integrals;
- ``entropy_ratio``, ``entropy_smallest``: the total entropy that the stage produces over that of the truth, summed, and the
  smallest value of any state in units of the truth's mean.

**losses** evaluates the losses of optimize_params.py at the given weights, without weight decay and penalties. So models trained
with different losses, or stages with different windows, can be compared. Needs a model with a network or a listed parameter.

**maps** writes the mixing ratios of finished runs on a regular grid.

Output, in the directory ``output``: ``measures.yaml``; ``rates.npz`` with the cell means of the two rates of every state, for the
truth and for each step; ``maps.npz``.

Usage: mpiexec -n <ranks> python -m workflows.measure <measure.cfg>
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys
from typing import Any

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from workflows.common import (  # noqa: E402
    dump_yaml,
    is_mpi_root,
    load_yaml,
    resolve_path,
    resolve_truth_runs,
    root_print,
    set_by_dotted_path,
    timestamp_utc,
    to_builtin,
)
from workflows.learned import apply_model_changes  # noqa: E402
from workflows.physics_stage import physics_stage_substeps  # noqa: E402
from workflows.truth_checks import check_state_variables  # noqa: E402

SPEC_KEYS = {"truth", "steps", "physics", "losses", "window", "normalize", "maps", "output"}
WATER = ("Qv", "Qc", "Qr")


# ---------------------------------------------------------------------------------------------
# The spec (pure Python)
# ---------------------------------------------------------------------------------------------

def load_measure_spec(path: Path) -> dict[str, Any]:
    """Load a spec, with its defaults.

    Raises:
        ValueError: unknown keys, no steps, or losses without a window.
    """
    spec = load_yaml(path)
    unknown = sorted(set(spec) - SPEC_KEYS)
    if unknown:
        raise ValueError(f"unknown keys {unknown} of a measurement; allowed: {sorted(SPEC_KEYS)}")
    for key in ("physics", "losses", "maps"):
        spec[key] = dict(spec.get(key) or {})
    if not spec.get("steps"):
        raise ValueError("steps must list the models to measure")
    if spec["losses"] and "num_steps" not in (spec.get("window") or {}):
        raise ValueError("losses need a window with num_steps")
    return spec


def step_parameters(run: dict[str, Any], step: dict[str, Any]) -> dict[str, Any]:
    """Return the cfg of a step's model on a truth run."""
    parameters = apply_model_changes(run["parameters"], step.get("model_changes"))
    for name, value in (step.get("parameters") or {}).items():
        set_by_dotted_path(parameters, name, value)
    return parameters


def loss_spec(spec: dict[str, Any], step: dict[str, Any], label: str) -> dict[str, Any]:
    """Return the optimization spec whose loss at its start is the wanted one."""
    return {"optimization_name": "measure", "truth": spec["truth"], "target": "coeffs", "window": spec["window"],
            "normalize": spec.get("normalize", True), "losses": [{**spec["losses"][label], "label": label}],
            "model_changes": step.get("model_changes"), "parameters": dict(step.get("parameters") or {}), "output_root": "unused"}


def loss_job(spec: dict[str, Any], step: dict[str, Any], label: str, runs: list[dict[str, Any]], directory: Path) -> tuple[Any, Any]:
    """Return (loaded optimization spec, planned job) of one loss of one step on the first truth run."""
    from workflows.optimize_params import load_spec, plan_jobs

    path = directory / "loss.cfg"
    dump_yaml(loss_spec(spec, step, label), path)
    loaded = load_spec(path)
    return loaded, plan_jobs(loaded, runs[:1], directory)[0]


def check_measures(spec: dict[str, Any], runs: list[dict[str, Any]], directory: Path) -> None:
    """Check a spec against its truth runs, without loading any state.

    Args:
        spec: the loaded spec.
        runs: its truth runs.
        directory: a directory for temporary files.

    Raises:
        ValueError: outputs that a run does not have, a physics stage that cannot be separated, another state, or a loss that
            optimize_params.py refuses.
    """
    for run in runs:
        parameters = run["parameters"]
        count = parameters["timestepping"]["num_steps"] // parameters["output"]["output_freq"] + 1
        for group, outputs in {**spec["physics"], "maps": spec["maps"].get("outputs") or []}.items():
            if any(not 0 <= int(index) < count for index in outputs):
                raise ValueError(f"{group}: outputs must lie in [0, {count - 1}] for {run['run_name']}")
        for step in spec["steps"]:
            model = step_parameters(run, step)
            check_state_variables(parameters, model, f"measuring {step['name']} on {run['run_name']}")
            if spec["physics"]:
                physics_stage_substeps(parameters)
                physics_stage_substeps(model)
    for step in spec["steps"]:
        for label in spec["losses"]:
            loss_job(spec, step, label, runs, directory)


# ---------------------------------------------------------------------------------------------
# Measuring (Firedrake)
# ---------------------------------------------------------------------------------------------

class StageChanges:
    """What a model's physics stage does to given states: its integrals, and the cell means of its rates.

    Args:
        parameters: the model's cfg.
        mesh: the mesh of the states.
        states: {output index: state Function}.
    """

    def __init__(self, parameters: dict[str, Any], mesh: Any, states: dict[int, Any]):
        """Run one step from every state."""
        from workflows.opt_helpers import build_model
        from workflows.physics_stage import physics_stage_states

        self.model = build_model(parameters, mesh)
        self.names = list(self.model.get_x_var_list())
        self.dt = float(parameters["timestepping"]["dt"])
        self.pairs = dict(zip(sorted(states), physics_stage_states(parameters, mesh, states)))
        self.dx = self.model.spaces.dx

    def split(self, state: Any) -> dict[str, Any]:
        """{variable: its component} of a state."""
        return {name: state.subfunctions[k] for k, name in enumerate(self.names)}

    def change(self, index: int, name: str) -> Any:
        """The change of a density in the stage, as an expression."""
        before, after = self.pairs[index]
        return self.split(after)[name] - self.split(before)[name]

    def structure(self, index: int) -> dict[str, float]:
        """Integrals over the domain: the defects of water and energy, what they are relative to, and the entropy produced."""
        from firedrake import assemble, sqrt

        from dimswe.statistics import total_entropy_density

        def size(expression):
            """Integral of the magnitude."""
            return float(assemble(sqrt(expression ** 2) * self.dx))

        before, after = (self.split(state) for state in self.pairs[index])
        thermodynamics = self.model.dynamics.thermodynamics
        converted = size(self.change(index, "Qv"))
        values = {"water": abs(float(assemble(sum(self.change(index, name) for name in WATER) * self.dx))), "converted": converted,
                  "entropy": float(assemble(total_entropy_density(thermodynamics, after) * self.dx)
                                   - assemble(total_entropy_density(thermodynamics, before) * self.dx))}
        if "S" in self.names:  # at fixed depth the moist energy changes by B_S dS - L dQv
            L = float(thermodynamics.latent_energy())
            B_S = before["h"] / 2.0 + self.model.dynamics.hamiltonian.bottom_topography
            values["energy"] = abs(float(assemble((B_S * self.change(index, "S") - L * self.change(index, "Qv")) * self.dx)))
            values["latent"] = L * converted
        return values

    def cell_rates(self) -> Any:
        """Cell means of condensation and of rain production, (states, 2, cells of this rank)."""
        import numpy as np
        from firedrake import FunctionSpace, TestFunction, assemble

        test = TestFunction(FunctionSpace(self.model.mesh, "DG", 0))
        volume = np.array(assemble(test * self.dx).dat.data_ro)
        return np.array([[sign * np.array(assemble(self.change(index, name) * test * self.dx).dat.data_ro) / volume / self.dt
                          for name, sign in (("Qv", -1.0), ("Qr", 1.0))] for index in self.pairs])


def compare_physics(model: StageChanges, truth: StageChanges, outputs: list[int]) -> dict[str, float]:
    """Return the measures of the physics over a group of outputs (module docstring)."""
    import numpy as np
    from firedrake import assemble

    def error(name):
        """Relative L2 error of the change of a density over all states; relative to the vapour if the truth has none."""
        def total(expression):
            """Sum over the states of the squared L2 norms."""
            return sum(float(assemble(expression(index) ** 2 * truth.dx)) for index in outputs)

        size = total(lambda index: truth.change(index, name)) or total(lambda index: truth.change(index, "Qv"))
        return float(np.sqrt(total(lambda index: model.change(index, name) - truth.change(index, name)) / size))

    ours, theirs = ([changes.structure(index) for index in outputs] for changes in (model, truth))

    def total(rows, key):
        """Sum over the states."""
        return sum(row[key] for row in rows)

    measures = {"phase_change": error("Qv"), "rain": error("Qr"),
                "water_defect": total(ours, "water") / max(total(ours, "converted"), 1e-300),
                "entropy_ratio": total(ours, "entropy") / total(theirs, "entropy"),
                "entropy_smallest": min(row["entropy"] for row in ours) * len(theirs) / abs(total(theirs, "entropy"))}
    if "energy" in ours[0]:
        measures["energy_defect"] = total(ours, "energy") / max(total(ours, "latent"), 1e-300)
    return measures


def gathered(values: Any) -> Any:
    """Join arrays (..., cells) of all ranks along their last axis, on every rank."""
    import numpy as np
    from mpi4py import MPI

    return np.concatenate(MPI.COMM_WORLD.allgather(values), axis=-1)


def measure_physics(spec: dict[str, Any], runs: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Return ({step: {run: {group: measures}}}, arrays of rates.npz)."""
    import numpy as np

    from workflows.opt_helpers import TRUTH_STATE_NAME, load_truth_run

    outputs = sorted({int(index) for group in spec["physics"].values() for index in group})
    results: dict[str, dict[str, Any]] = {step["name"]: {} for step in spec["steps"]}
    arrays: dict[str, Any] = {"outputs": np.array(outputs)}
    for run in runs:
        mesh, loaded = load_truth_run(run["checkpoint"], outputs)
        states = loaded[TRUTH_STATE_NAME]
        truth = StageChanges(run["parameters"], mesh, states)
        arrays[f"{run['run_name']}/truth"] = gathered(truth.cell_rates())
        for step in spec["steps"]:
            model = StageChanges(step_parameters(run, step), mesh, states)
            arrays[f"{run['run_name']}/{step['name']}"] = gathered(model.cell_rates())
            measures = {group: compare_physics(model, truth, [int(index) for index in given]) for group, given in spec["physics"].items()}
            results[step["name"]][run["run_name"]] = measures
            root_print(f"  {step['name']} on {run['run_name']}: {measures}")
    return results, arrays


def measure_losses(spec: dict[str, Any], runs: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Return {step: {loss: value}} on the first truth run."""
    import tempfile

    from mpi4py import MPI

    from workflows.optimize_params import Job

    values: dict[str, dict[str, float]] = {}
    # every rank writes the small specs into a directory of its own
    with tempfile.TemporaryDirectory() as temporary:
        for step in spec["steps"]:
            values[step["name"]] = {}
            for label in spec["losses"]:
                loaded, planned = loss_job(spec, step, label, runs, Path(temporary))
                job = Job(loaded, planned)
                problem, _, _ = job.build_problem()
                values[step["name"]][label] = float(problem.full_fun(problem.x0_full))
                root_print(f"  {step['name']}, {label}: {values[step['name']][label]:.4e}")
                del job, problem
                gc.collect()
            MPI.COMM_WORLD.barrier()
    return values


def regular_grid(x: Any, y: Any, values: Any) -> tuple[Any, Any, Any]:
    """Return (x, y, values on their grid) of scattered points of a regular grid; repeated points are averaged.

    Args:
        x, y: coordinates (points).
        values: (fields, points).
    """
    import numpy as np

    axes, positions = [], []
    for coordinate in (x, y):
        rounded = np.round(np.asarray(coordinate) / max(np.ptp(coordinate), 1e-300) * 1e6).astype(int)
        _, first, position = np.unique(rounded, return_index=True, return_inverse=True)
        axes.append(np.asarray(coordinate)[first])
        positions.append(position)
    shape = (len(axes[1]), len(axes[0]))
    index = positions[1] * shape[1] + positions[0]
    counts = np.bincount(index, minlength=shape[0] * shape[1])
    if np.any(counts == 0):
        raise ValueError("the points do not form a regular grid; maps need a mesh of equal rectangles")
    return (
        axes[0],
        axes[1],
        np.stack([np.bincount(index, weights=row, minlength=len(counts)) / counts for row in values]).reshape(-1, *shape),
    )


def sample_maps(maps: dict[str, Any]) -> dict[str, Any]:
    """Return the arrays of maps.npz: ``x``, ``y``, ``outputs``, and per run (outputs, 3, y, x) of q_v, q_c and q_r.

    The points are evenly spaced: twice as many per direction as cells, and one more. (Firedrake's default would be Gauss points.)
    """
    import numpy as np
    from firedrake import CheckpointFile, FiniteElement, Function, FunctionSpace, SpatialCoordinate

    arrays: dict[str, Any] = {"outputs": np.array(maps["outputs"])}
    for label, directory in maps["runs"].items():
        fields = []
        with CheckpointFile(str(Path(directory) / "sim.h5"), "r") as checkpoint:
            mesh = checkpoint.load_mesh()
            nodal = Function(FunctionSpace(mesh, FiniteElement("DQ", mesh.ufl_cell(), 2, variant="equispaced")))

            def values(expression):
                """The expression at all points, from all ranks."""
                return gathered(np.array(nodal.interpolate(expression).dat.data_ro))

            X = SpatialCoordinate(mesh)
            x, y = values(X[0]), values(X[1])
            for output in maps["outputs"]:
                h, *water = (checkpoint.load_function(mesh, name, idx=int(output)) for name in ("h", *WATER))
                arrays["x"], arrays["y"], grid = regular_grid(x, y, np.stack([values(Q / h) for Q in water]))
                fields.append(grid)
        arrays[label] = np.stack(fields)
    return arrays


def main() -> None:
    """Measure what the spec of the command line asks for."""
    parser = argparse.ArgumentParser(description="Measure the physics, losses and maps of trained models")
    parser.add_argument("measure_cfg", help="Spec of the measurement")
    args = parser.parse_args()
    path = resolve_path(args.measure_cfg)
    spec = load_measure_spec(path)
    runs = resolve_truth_runs(spec["truth"], path.parent)
    output = resolve_path(spec["output"], path.parent)

    import numpy as np
    from mpi4py import MPI

    if is_mpi_root():
        output.mkdir(parents=True, exist_ok=True)
    MPI.COMM_WORLD.barrier()
    physics, losses = {}, {}
    if spec["physics"]:
        physics, arrays = measure_physics(spec, runs)
        if is_mpi_root():
            np.savez_compressed(output / "rates.npz", **arrays)
    if spec["losses"]:
        losses = measure_losses(spec, runs)
    if spec["maps"]:
        arrays = sample_maps(spec["maps"])
        if is_mpi_root():
            np.savez_compressed(output / "maps.npz", **arrays)
    if is_mpi_root():
        rows = [{"name": step["name"], "physics": physics.get(step["name"], {}), "losses": losses.get(step["name"], {})}
                for step in spec["steps"]]
        dump_yaml(to_builtin({"created_at": timestamp_utc(), "source_cfg": str(path), "truth_runs": [run["run_name"] for run in runs],
                              "steps": rows}), output / "measures.yaml")
    MPI.COMM_WORLD.barrier()


if __name__ == "__main__":
    main()
