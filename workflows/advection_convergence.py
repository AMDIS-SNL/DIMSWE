"""Run an nx refinement sweep of an advection cfg and summarize the observed convergence rates.

Each run uses the template cfg (an advection model, model.type: advection, whose initial condition
has an exact solution at the final time), with optional dotted overrides or a built-in case
(--case), on nx cells per direction. The time step is scaled with the cell size so that every run
has the same CFL number and reaches the same final time (dt = dt_ref * nx_ref / nx, num_steps
scaled accordingly), and the runs go to runs/<name>/nx<nx>/sim.h5 (with run.cfg provenance).

The final L2 errors (the last sample of every ``l2error_<a>`` statistic) are read back, observed
rates log(e_coarse / e_fine) / log(nx_fine / nx_coarse) are computed between consecutive
resolutions, and summary.yaml / summary.csv are written in the layout of
workflows/elliptic_convergence.py, so ``plot_model.py <sweep>/summary.yaml`` plots them
(dimswe.plotting.plot_elliptic.plot_convergence; convergence.png unless --no-plot). The expected
L2 rate is the spatial order r for every quantity: the upwinded DG densities and covector forms
live in the DG space of the complex, of polynomial degree r - 1 (rate r), and the conforming
k-forms (CG, Hcurl, Hdiv of order r) converge at least at rate r; smooth data on uniform meshes
can do better (CG 0-forms often show r + 1), so it is a lower bound.

Built-in cases (--case), each with every implemented quantity type of the dimension:

- translation-2d / translation-3d: a constant velocity on the periodic box;
- rotation-2d / rotation-3d: solid-body rotation (3D about the tilted axis) on the bounded box
  with natural faces (exact inflow data);
- rotation-2d-cosine: the rotation with a reversing cosine amplitude (aux velocity);
- strain-2d / shear-2d / shear-2d-cosine: the affine flows (shear-2d-cosine: reversing);
- moving-rotation-2d: rotation about a moving centre; helix-3d: the 3D rotation translated along
  its axis (a steady helix).

Example:
    bash workflows/advection_convergence.sh 1 cfg/advection.cfg --case rotation-2d --nx 8 16 32
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from workflows.common import (
    deep_copy_parameters,
    dump_yaml,
    is_mpi_root,
    load_yaml,
    resolve_path,
    resolve_runs_root,
    root_print,
    set_by_dotted_path,
    timestamp_utc,
    write_csv,
)
from workflows.elliptic_convergence import compute_observed_rates, parse_overrides, refinement_parameters

# Faces of the bounded boxes (all natural in the bounded cases).
FACES = {2: ["left", "right", "bottom", "top"], 3: ["left", "right", "bottom", "top", "back", "front"]}
# Every implemented quantity type per dimension (2D: both 1-form complexes; 3D: degrees 0-3).
QUANTITIES = {
    2: [{"name": "rho"}, {"name": "phi", "degree": 0},
        {"name": "wc", "degree": 1, "complex": "grad-curl", "index_set": ["y"]},
        {"name": "wd", "degree": 1, "complex": "curl-div", "index_set": ["x"]},
        {"name": "m", "bundle": "CV", "direction": [1.0, 0.5]}],
    3: [{"name": "a0", "degree": 0}, {"name": "a1", "degree": 1, "index_set": ["z"]},
        {"name": "a2", "degree": 2, "index_set": ["x", "y"]}, {"name": "a3"},
        {"name": "m", "bundle": "CV", "direction": [0.3, 1.0, -0.5]}],
}
# The built-in cases: (dimension, periodic, initial-conditions keys, final time, max speed).
CASES: dict[str, dict[str, Any]] = {
    "translation-2d": {"dim": 2, "periodic": True, "final_time": 0.2, "speed": 1.0,
                       "ics": {"name": "advection-translation", "u0": 1.0, "direction": [1.0, 0.4], "width": 0.15}},
    "translation-3d": {"dim": 3, "periodic": True, "final_time": 0.1, "speed": 1.0,
                       "ics": {"name": "advection-translation", "u0": 1.0, "direction": [1.0, 0.4, 0.2], "width": 0.2}},
    "rotation-2d": {"dim": 2, "periodic": False, "final_time": 0.1, "speed": 2 * math.pi / math.sqrt(2),
                    "ics": {"name": "advection-rotation", "period": 1.0, "width": 0.1}},
    "rotation-2d-cosine": {"dim": 2, "periodic": False, "final_time": 0.1, "speed": 2 * math.pi / math.sqrt(2),
                           "ics": {"name": "advection-rotation", "period": 0.2, "amplitude": "cosine", "width": 0.1}},
    "rotation-3d": {"dim": 3, "periodic": False, "final_time": 0.05, "speed": 2 * math.pi * math.sqrt(2.0 / 3.0),
                    "ics": {"name": "advection-rotation", "period": 1.0, "axis": [1.0, 1.0, 1.0], "width": 0.15}},
    "strain-2d": {"dim": 2, "periodic": False, "final_time": 0.1, "speed": 1.0,
                  "ics": {"name": "advection-affine", "flow": "strain", "lambdas": [1.0, -0.5], "width": 0.1}},
    "shear-2d": {"dim": 2, "periodic": False, "final_time": 0.1, "speed": 1.0,
                 "ics": {"name": "advection-affine", "flow": "shear", "gamma": 2.0, "width": 0.1}},
    "shear-2d-cosine": {"dim": 2, "periodic": False, "final_time": 0.1, "speed": 1.0,
                        "ics": {"name": "advection-affine", "flow": "shear", "gamma": 2.0, "amplitude": "cosine",
                                "period": 0.1, "width": 0.1}},
    "moving-rotation-2d": {"dim": 2, "periodic": False, "final_time": 0.1, "speed": 2 * math.pi / math.sqrt(2) + 0.5,
                           "ics": {"name": "advection-rotation", "period": 1.0, "translation_velocity": [0.4, 0.3],
                                   "width": 0.1}},
    "helix-3d": {"dim": 3, "periodic": False, "final_time": 0.05, "speed": 2 * math.pi * math.sqrt(2.0 / 3.0) + 0.5,
                 "ics": {"name": "advection-rotation", "period": 1.0, "axis": [1.0, 1.0, 1.0],
                         "translation_velocity": [0.3, 0.3, 0.3], "width": 0.15}},
}
#: Default CFL number abs(u) dt / h (upwind DG1 + RK4 is stable up to about 0.46).
DEFAULT_CFL = 0.2


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cfg", help="Template advection cfg (model.type: advection)")
    parser.add_argument("--nx", type=int, nargs="+", required=True,
                        help="Cells per direction for each run (sets mesh.nx, mesh.ny and mesh.nz)")
    parser.add_argument("--case", choices=sorted(CASES),
                        help="Built-in case: replaces the template's mesh type, quantities and initial condition")
    parser.add_argument("--cfl", type=float, default=DEFAULT_CFL, help="CFL number abs(u) dt / h of every run")
    parser.add_argument("--final-time", type=float,
                        help="Final time (default: the case's, or the template's num_steps * dt)")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="PATH=VALUE",
                        help="Dotted-path override applied to every run, value parsed as YAML; may be repeated")
    parser.add_argument("--name", help="Sweep name (default: the case, or the cfg file stem)")
    parser.add_argument("--runs-root", help="Runs root directory (default: runs/)")
    parser.add_argument("--skip-existing", action="store_true", help="Reuse runs whose sim.h5 already exists")
    parser.add_argument("--no-plot", action="store_true", help="Do not write convergence.png")
    return parser.parse_args(argv)


def apply_case(template: dict[str, Any], case: str) -> dict[str, Any]:
    """The template with a built-in case's mesh type, quantities, boundary conditions and initial condition."""
    spec = CASES[case]
    dim = spec["dim"]
    parameters = deep_copy_parameters(template)
    mesh_type = {2: "rectangle", 3: "box"}[dim] + ("-periodic" if spec["periodic"] else "")
    parameters["mesh"] = {**parameters.get("mesh", {}), "type": mesh_type, "simplicial_cells": False}
    parameters["mesh"].pop("periodic_directions", None)
    parameters["mesh"].pop("dim", None)
    model = parameters.setdefault("model", {})
    model["type"] = "advection"
    model["quantities"] = deep_copy_parameters({"q": QUANTITIES[dim]})["q"]
    model["boundary_conditions"] = {} if spec["periodic"] else {face: "natural" for face in FACES[dim]}
    model.setdefault("forcing_terms", [])
    parameters["initial-conditions"] = deep_copy_parameters(spec["ics"])
    return parameters


def case_settings(template: dict[str, Any], case: str | None, final_time: float | None) -> tuple[float, float]:
    """(final time, max speed) of the sweep: from the case, or from the template's run length and velocity."""
    if case is not None:
        spec = CASES[case]
        return (final_time if final_time is not None else spec["final_time"]), spec["speed"]
    timestepping = template["timestepping"]
    end = final_time if final_time is not None else timestepping["num_steps"] * timestepping["dt"]
    speed = float(template.get("advection-convergence", {}).get("speed", 1.0))
    return end, speed


def time_steps(nx: int, final_time: float, speed: float, cfl: float, length: float = 1.0) -> tuple[int, float]:
    """(num_steps, dt) reaching final_time with abs(u) dt / h <= cfl, h = length / nx."""
    if not (final_time > 0 and speed > 0 and cfl > 0):
        raise ValueError("final time, speed and CFL number must be positive")
    num_steps = max(1, math.ceil(final_time * speed * nx / (cfl * length)))
    return num_steps, final_time / num_steps


def advection_refinement_parameters(template: dict[str, Any], nx: int, overrides: dict[str, Any], run_directory: Path,
                                    final_time: float, speed: float, cfl: float) -> dict[str, Any]:
    """Parameters of one run: the elliptic refinement (overrides, mesh size, output path) plus the CFL time step.

    Statistics are recorded at the first and the last step only (stat_freq = num_steps), and the
    fields at the last step (output_freq = num_steps).
    """
    parameters = refinement_parameters(template, nx, overrides, run_directory)
    num_steps, dt = time_steps(nx, final_time, speed, cfl)
    parameters["timestepping"] = {**parameters.get("timestepping", {}), "dt_type": "direct", "dt": dt,
                                  "num_steps": num_steps}
    parameters["timestepping"].setdefault("method", "RK4")
    parameters["output"].update({"stat_freq": num_steps, "output_freq": num_steps})
    parameters["output"].setdefault("output_aux_vars", False)
    parameters["output"].setdefault("loglevel", 0)
    return parameters


def read_final_errors(h5_path: str | Path) -> dict[str, float]:
    """The last finite sample of every ``l2error_<a>`` statistic of a sim.h5 (NaN samples are skipped)."""
    import h5py
    import numpy as np

    errors: dict[str, float] = {}
    with h5py.File(h5_path, "r") as handle:
        for name, dataset in handle.items():
            if name.startswith("l2error_") and isinstance(dataset, h5py.Dataset) and dataset.size > 0:
                values = np.asarray(dataset[()], dtype=float).reshape(-1)
                finite = values[np.isfinite(values)]
                if finite.size:
                    errors[name] = float(finite[-1])
    return errors


def expected_rates(parameters: dict[str, Any]) -> dict[str, int]:
    """The expected (lower-bound) L2 rate of every quantity: the spatial order r (see the module doc)."""
    order = int(parameters["spatial-discretization"]["order"])
    return {entry["name"] if isinstance(entry, dict) else entry: order for entry in parameters["model"]["quantities"]}


def run_sweep(template: dict[str, Any], nxs: list[int], overrides: dict[str, Any], sweep_directory: Path,
              final_time: float, speed: float, cfl: float = DEFAULT_CFL, case: str | None = None,
              skip_existing: bool = False, plot: bool = True) -> list[dict[str, Any]]:
    """Run (or reuse) every resolution, then write and return the summary rows (see the module doc)."""
    from mpi4py import MPI

    from run_model import run_model

    comm = MPI.COMM_WORLD
    errors = []
    for nx in nxs:
        run_directory = sweep_directory / f"nx{nx}"
        parameters = advection_refinement_parameters(template, nx, overrides, run_directory, final_time, speed, cfl)
        h5_path = Path(parameters["output"]["outfile_name"] + ".h5")
        exists = comm.bcast(h5_path.exists() if is_mpi_root() else None, root=0)
        if skip_existing and exists:
            root_print(f"reusing {h5_path}")
        else:
            if is_mpi_root():
                run_directory.mkdir(parents=True, exist_ok=True)
                dump_yaml(parameters, run_directory / "run.cfg")
            comm.Barrier()
            root_print(f"running nx = {nx} ({parameters['timestepping']['num_steps']} steps) -> {h5_path}")
            run_model(parameters)
        comm.Barrier()
        errors.append(comm.bcast(read_final_errors(h5_path) if is_mpi_root() else None, root=0))

    rows = compute_observed_rates(nxs, errors)
    if is_mpi_root():
        effective = advection_refinement_parameters(template, nxs[0], overrides, sweep_directory, final_time, speed, cfl)
        summary = {
            "created": timestamp_utc(),
            "overrides": overrides,
            "nx": [int(n) for n in sorted(nxs)],
            "advection": {
                "case": case or effective["initial-conditions"].get("name"),
                "final_time": float(final_time),
                "cfl": float(cfl),
                "expected_rates": expected_rates(effective),
            },
            "spatial-discretization": effective.get("spatial-discretization", {}),
            "rows": rows,
        }
        dump_yaml(summary, sweep_directory / "summary.yaml")
        write_csv(sweep_directory / "summary.csv", rows)
        if plot:
            from dimswe.plotting.plot_elliptic import plot_convergence
            plot_convergence(summary, sweep_directory / "convergence.png")
    comm.Barrier()
    return rows


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    args = parse_args(argv)
    cfg_path = resolve_path(args.cfg)
    template = load_yaml(cfg_path)
    if template.get("model", {}).get("type") != "advection" and args.case is None:
        raise SystemExit(f"{cfg_path} is not an advection cfg (model.type: advection); use --case to build one")
    if args.case is not None:
        template = apply_case(template, args.case)
    overrides = parse_overrides(args.overrides)
    for path, value in overrides.items():
        set_by_dotted_path(template, path, value)
    final_time, speed = case_settings(template, args.case, args.final_time)
    name = args.name or args.case or cfg_path.stem
    sweep_directory = resolve_runs_root(args.runs_root) / name
    rows = run_sweep(template, args.nx, {}, sweep_directory, final_time, speed, cfl=args.cfl, case=args.case,
                     skip_existing=args.skip_existing, plot=not args.no_plot)
    root_print(f"summary: {sweep_directory / 'summary.yaml'}")
    for row in rows:
        rates = {key[len('rate_'):]: value for key, value in row.items() if key.startswith("rate_") and value is not None}
        root_print(f"nx = {row['nx']}: " + ", ".join(f"{key} {value:.2f}" for key, value in sorted(rates.items())))


if __name__ == "__main__":
    main()
