"""Convert a run of one shallow-water model into a truth run of another (for example H1 into Lie-Poisson).

Optimization, pretraining and validation copy truth states onto the trained model component by component, so
the two must have the same variables (workflows/truth_checks.py). To train a model on truth from a different one,
this script writes the saved states of a run in the variables and spaces of the other model:

    momentum     m = h v,  v = m / h
    thermo       Eta = h eta(S/h, Qv/h),  S = h theta(Eta/h, Qv/h)
    h, moisture  themselves

Each converted variable is formed pointwise and projected in L2, so the total of every projected density is kept. A
variable whose element is the same in both models is copied. Energy is not conserved, nor is the total of the
thermodynamic density that the target model does not carry; conversion.csv has every change.

On spheres the velocities of H1 and LP are tangential at the nodes, so v is projected among such fields, and the momentum
of LP is the one whose velocity P(m / h) is the projection of the source's velocity, as in the model's own initial state.
The velocity of an LP source is that P(m / h), with which the model transports, and not m / h itself.
So a solid-body rotation stays one, if the mesh degree is not above that of the momentum. The projection of h v would keep
the total of the momentum instead; the change of the angular momentum is in conversion.csv.

The result is a run directory like those of run_batch.py, with the source's mesh, output times and parameters and
the target cfg's model, spaces and time stepping:

    run.cfg            cfg of the target model (it describes the model, not how the states were made)
    sim.h5             the converted states, with the target model's diagnostics and statistics
    conversion.csv     per output: relative changes of the totals, smallest values, error of q_v - q_sat
    conversion.yaml    source run, variables and the largest entries of conversion.csv

List it under truth.runs of an optimization spec like any other run. Validation runs then start from the converted
initial state, not from the projected initial condition.

Usage: bash workflows/convert_state.sh <mpi-ranks> <run-directory> --target <model.cfg> --out <directory> [--dry-run]
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from workflows.common import (  # noqa: E402
    CONVERSION_SUMMARY,
    deep_copy_parameters,
    dump_yaml,
    ensure_output_sections,
    is_mpi_root,
    load_run_directory,
    load_yaml,
    resolve_path,
    root_print,
    timestamp_utc,
    to_builtin,
    write_csv,
)
from workflows.truth_checks import MOMENTUM_VARIABLES, THERMO_VARIABLES, state_variables  # noqa: E402

CONVERSION_TABLE = "conversion.csv"
# Sections of the converted run that come from the source run: what was simulated, and the constants
SOURCE_SECTIONS = ("mesh", "initial-conditions", "thermodynamics", "physical_scales")
# Blocks of physical terms: the source's values are used where it has the term too, so that the converted run's cfg
# holds the true coefficients
TERM_BLOCKS = ("threewayphysics", "neuralthreewayphysics", "blackboxphysics", "threewaymetric", "thermoviscousmetric",
               "hyperthermoviscousmetric")
# Model settings that belong to the flow or to the thermodynamics, not to the formulation
SOURCE_MODEL_KEYS = ("entropy", "boundary_conditions")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Convert a run into a truth run of another shallow-water model")
    parser.add_argument("run_dir", help="Run directory to convert (run.cfg and sim.h5)")
    parser.add_argument("--target", required=True, help="Cfg of the model to convert to")
    parser.add_argument("--out", required=True, help="Directory of the converted run")
    parser.add_argument("--dry-run", action="store_true", help="Check that the runs fit and print the plan")
    return parser.parse_args()


# ---------------------------------------------------------------------------------------------
# cfgs (pure Python)
# ---------------------------------------------------------------------------------------------

def active_terms(parameters: dict[str, Any]) -> set[str]:
    """Return the forcing terms and metric brackets a cfg uses."""
    model = parameters.get("model") or {}
    brackets = model.get("metric_bracket") or []
    return set(model.get("forcing_terms") or []) | set([brackets] if isinstance(brackets, str) else brackets)


def check_convertible(source: dict[str, Any], target: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Return the state variables of source and target, after checking that one can be formed from the other.

    Raises:
        ValueError: a model that is not a shallow-water one, or variables other than the momentum and the
            thermodynamic density that differ (dry and moist models, tracers).
    """
    names = []
    for label, parameters in (("source run", source), ("target cfg", target)):
        variables = state_variables(parameters)
        if variables is None:
            raise ValueError(f"The {label} is not a shallow-water model (advdens-cf-h1, or metriplectic with cf or lp)")
        names.append(variables)
    exchangeable = set(MOMENTUM_VARIABLES.values()) | set(THERMO_VARIABLES.values())
    others = [set(variables) - exchangeable for variables in names]
    if others[0] != others[1]:
        raise ValueError(f"The source run has the variables {', '.join(names[0])} and the target cfg {', '.join(names[1])}. "
                         "Only the momentum and the thermodynamic density can be converted; the water species and the tracers "
                         "must be the same")
    return names[0], names[1]


def converted_parameters(source: dict[str, Any], target: dict[str, Any]) -> dict[str, Any]:
    """Return the cfg of the converted run.

    It is the target cfg with what the source run determines: mesh, initial condition, constants, time step, output times
    and the parameters of the physical terms both have.

    Args:
        source: the source run's cfg, with the time step it took (common.load_run_directory).
        target: the cfg of the model to convert to.
    """
    parameters = deep_copy_parameters(target)
    given = deep_copy_parameters(source)
    for section in SOURCE_SECTIONS:
        parameters.pop(section, None)
        if section in given:
            parameters[section] = given[section]
    if str(given["mesh"].get("type", "")).endswith("sphere") and given["mesh"].get("degree") is None:
        # the default depends on the model, and the converted states are on the source's mesh
        from dimswe.meshes import surface_mesh_degree
        parameters["mesh"]["degree"] = surface_mesh_degree(given)
    for key in SOURCE_MODEL_KEYS:
        parameters["model"].pop(key, None)
        if key in given["model"]:
            parameters["model"][key] = given["model"][key]
    for block in TERM_BLOCKS:
        if block in given and block in active_terms(source) and block in active_terms(target):
            parameters[block] = given[block]
    stepping = parameters["timestepping"]
    stepping.pop("cfl_const", None)
    stepping.update(dt_type="direct", dt=given["timestepping"]["dt"], num_steps=given["timestepping"]["num_steps"])
    ensure_output_sections(parameters)
    frequency = given["output"]["output_freq"]
    # statistics exist only where there are states
    parameters["output"].update(output_freq=frequency, stat_freq=frequency, output_aux_vars=False)
    return parameters


# ---------------------------------------------------------------------------------------------
# states (Firedrake)
# ---------------------------------------------------------------------------------------------

def converted_expressions(state: dict[str, Any], names: list[str], entropy: Any, transport_velocity: Any = None) -> dict[str, Any]:
    """Return the variables names as expressions of a state of another model.

    Args:
        state: {variable: Function} of the source model.
        names: the variables wanted: momentum (v or m), h, S or Eta, moisture, tracers.
        entropy: the MoistEntropy that relates S and Eta.
        transport_velocity: the velocity of the state, if it is not v or m / h.

    Returns:
        {name: expression}; the state's own Function for a variable it has.
    """
    from dimswe.thermodynamics import buoyancy_density, entropy_density

    h, Qv = state["h"], state.get("Qv")
    formulas = {
        "v": lambda: velocity(state) if transport_velocity is None else transport_velocity,
        "m": lambda: h * state["v"],
        "S": lambda: buoyancy_density(entropy, h, state["Eta"], Qv),
        "Eta": lambda: entropy_density(entropy, h, state["S"], Qv),
    }
    return {name: state[name] if name in state else formulas[name]() for name in names}


def velocity(state: dict[str, Any]) -> Any:
    """Return the velocity of a state {variable: Function} of any of the models: v, or m / h."""
    return state["v"] if "v" in state else state["m"] / state["h"]


class StateConverter:
    """Converts states of one model into those of another on the same mesh.

    The source state is held in one Function per variable, so the projections are set up once.

    Args:
        model: the target model, initialized (its topography is used for the saturation error).
        source_names: the source model's variables, in state-vector order.
        source_state: a mixed Function of the source model, for its spaces.
        source_parameters: the source model's cfg. Its quadrature degree is that of the velocity of an LP run on a sphere.
    """

    def __init__(self, model: Any, source_names: list[str], source_state: Any, source_parameters: dict[str, Any] | None = None):
        from firedrake import Function, dx

        from dimswe.meshes import is_surface_mesh

        self.model = model
        self.source = {name: Function(part.function_space().collapse(), name=name)
                       for name, part in zip(source_names, source_state.subfunctions, strict=True)}
        self.names = list(model.get_x_var_list())
        self.xn, self.xn_sub, _ = model.get_x_var("xn0")
        self.entropy = model.dynamics.thermodynamics.entropy
        # one rule for every integral: exact for the products of the polynomial fields; the entropy is not polynomial
        degree = 3 * max(self._degree(part.function_space()) for part in (*source_state.subfunctions, *self.xn.subfunctions)) + 2
        self.dx = dx(degree=degree)
        # an LP source on a sphere: the function that computes its transport velocity, which is then source_velocity
        self.compute_velocity, self.source_velocity = None, velocity(self.source)
        if "m" in self.source and is_surface_mesh(model.mesh) and not ("m" in self.names and self._is_copy("m")):
            self.compute_velocity, self.source_velocity = self._transport_velocity(source_parameters)
        self.expressions = converted_expressions(self.source, self.names, self.entropy, self.source_velocity)
        # LP on a sphere: the momentum follows from the velocity and the converted depth, once that is known
        self.momentum_map = None if "m" not in self.names or self._is_copy("m") else model.get_momentum_map()
        self.projections = {name: self._projection(name) for name in self.names
                            if not self._is_copy(name) and not (name == "m" and self.momentum_map is not None)}

    @staticmethod
    def _degree(space: Any) -> int:
        """The largest polynomial degree of a space (tensor-product elements have one per direction)."""
        degree = space.ufl_element().embedded_superdegree
        return max(degree) if isinstance(degree, tuple) else int(degree)

    def _is_copy(self, name: str) -> bool:
        """Whether the source has this variable in the same element."""
        return name in self.source and (self.source[name].function_space().ufl_element()
                                        == self.xn_sub[name].function_space().ufl_element())

    def _projection(self, name: str) -> Any:
        """The L2 projection of a converted variable onto its space: (function that solves it, result)."""
        from firedrake import (Function, LinearVariationalProblem, LinearVariationalSolver, TestFunction, TrialFunction,
                               inner)

        space = self.xn_sub[name].function_space().collapse()
        result, test = Function(space, name=name), TestFunction(space)
        tangency = self.model.get_tangency(name)
        if tangency is not None:
            # H1 on a sphere: among the velocities that are tangential at the nodes
            return self._tangential_projection(self.expressions[name], result, tangency, self.dx), result
        problem = LinearVariationalProblem(inner(TrialFunction(space), test) * self.dx,
                                           inner(self.expressions[name], test) * self.dx, result, constant_jacobian=True)
        solver = LinearVariationalSolver(problem, solver_parameters={"ksp_type": "preonly", "pc_type": "lu"})
        return solver.solve, result

    @staticmethod
    def _tangential_projection(expression: Any, result: Any, tangency: Any, measure: Any) -> Any:
        """The function that projects expression onto result among the fields that are tangential at the nodes, with a cell measure."""
        from firedrake import TestFunction, TrialFunction, assemble, inner

        from dimswe.assembly import MassSolver

        space = result.function_space()
        test = TestFunction(space)
        mass = MassSolver(inner(TrialFunction(space), test) * measure, {"ksp_type": "preonly", "pc_type": "lu"},
                          options_prefix="convert-velocity", tangency=tangency)
        right_hand_side = inner(expression, test) * measure
        return lambda: mass.solve(result, assemble(right_hand_side))

    def _transport_velocity(self, source_parameters: dict[str, Any] | None) -> tuple[Any, Any]:
        """The velocity u = P(m / h) of an LP state on a sphere, as that model computes it: (function that solves for it, u)."""
        from firedrake import Function, dx

        from dimswe.meshes import quadrature_degree
        from dimswe.tangency import TangencyConstraint

        space = self.source["m"].function_space()
        u = Function(space, name="u")
        measure = self.dx if source_parameters is None else dx(degree=quadrature_degree(source_parameters))
        return self._tangential_projection(velocity(self.source), u, TangencyConstraint(space), measure), u

    def convert(self, source_state: Any) -> Any:
        """Convert one source state (a mixed Function on the source's spaces); returns the target's mixed Function."""
        for function, part in zip(self.source.values(), source_state.subfunctions, strict=True):
            function.dat.data[:] = part.dat.data_ro
        if self.compute_velocity is not None:
            self.compute_velocity()
        for name in self.names:
            if name == "m" and self.momentum_map is not None:
                continue
            if name in self.projections:
                solve, result = self.projections[name]
                solve()
            else:
                result = self.source[name]
            self.xn_sub[name].dat.data[:] = result.dat.data_ro
        if self.momentum_map is not None:
            self.momentum_map.solve(self.xn_sub["m"], self.source_velocity, self.xn_sub["h"])
        self.model.apply_essential_bcs(self.xn_sub)
        return self.xn

    def report(self) -> dict[str, float]:
        """What the last conversion changed: relative changes of totals, smallest values, error of q_v - q_sat.

        On spheres also the change of the angular momentum, the largest of its three components relative to the integral of the size of h v.
        """
        from firedrake import assemble, sqrt

        from dimswe.meshes import is_surface_mesh

        everything = [name for name in ("h", "S", "Eta", "Qv", "Qc", "Qr") if name in self.source or name in self.names]
        before = converted_expressions(self.source, everything, self.entropy)
        after = converted_expressions(self.xn_sub, everything, self.entropy)
        row: dict[str, float] = {}
        for name in everything:
            # relative to the total of the magnitude, since the entropy density can have either sign
            size = float(assemble(sqrt(before[name] ** 2) * self.dx))
            change = float(assemble(after[name] * self.dx)) - float(assemble(before[name] * self.dx))
            row[f"total_{name}__change"] = change / size if size > 0 else change
        for name in self.names:
            if name not in MOMENTUM_VARIABLES.values():
                with self.xn_sub[name].dat.vec_ro as values:
                    row[f"min_{name}"] = float(values.min()[1])
        if "Qv" in self.names:
            row.update(self._saturation_error())
        if is_surface_mesh(self.model.mesh):
            row["angular_momentum__change"] = self._angular_momentum_change()
        return row

    def _angular_momentum_change(self) -> float:
        """The change of the integral of h v . (e_i x x), i = 1, 2, 3, that is largest in magnitude, relative to that of the size of h v."""
        from firedrake import SpatialCoordinate, as_vector, assemble, cross, dot, sqrt

        x = SpatialCoordinate(self.model.mesh)
        old, new = self.source["h"] * velocity(self.source), self.xn_sub["h"] * velocity(self.xn_sub)
        size = float(assemble(sqrt(dot(old, old)) * self.dx))
        axes = [as_vector([float(i == k) for k in range(3)]) for i in range(3)]
        changes = [float(assemble(dot(new - old, cross(axis, x)) * self.dx)) for axis in axes]
        largest = max(changes, key=abs)
        return largest / size if size > 0 else largest

    def _saturation_error(self) -> dict[str, float]:
        """RMS and largest change of q_v - q_sat. Condensation depends on it, so an error looks like cloud."""
        from firedrake import Function, FunctionSpace, assemble
        from firedrake.petsc import PETSc

        def excess(state):
            """q_v - q_sat of a state."""
            h = state["h"]
            theta = converted_expressions(state, ["S"], self.entropy)["S"] / h
            varpi = h / 2.0 + self.model.dynamics.hamiltonian.bottom_topography
            return state["Qv"] / h - self.entropy.qsat(theta, varpi)

        mesh = self.model.mesh
        difference = excess(self.xn_sub) - excess(self.source)
        nodal = Function(FunctionSpace(mesh, "DG", 3)).interpolate(difference)
        with nodal.dat.vec_ro as values:
            largest = float(values.norm(PETSc.NormType.NORM_INFINITY))
        mean_square = float(assemble(difference ** 2 * self.dx)) / float(assemble(1.0 * self.dx(domain=mesh)))
        return {"saturation_error__rms": mean_square ** 0.5, "saturation_error__max": largest}


def shared_statistics(source_file: Path, source: dict[str, Any], statistics: dict[str, Any], count: int) -> dict[str, Any]:
    """Return {name: source values at the output times} of the energy, entropy and water statistics both runs have."""
    import h5py

    output_freq, stat_freq = source["output"]["output_freq"], source["output"]["stat_freq"]
    if output_freq % stat_freq:
        return {}
    values = {}
    with h5py.File(source_file, "r") as handle:
        for name in ("total_energy", "total_entropy", "total_water"):
            if name in handle and name in statistics:
                values[name] = handle[name][::output_freq // stat_freq][:count]
    return values


def convert_run(run: dict[str, Any], parameters: dict[str, Any], out_dir: Path) -> list[dict[str, float]]:
    """Convert every output of a run and write the converted run directory; returns the rows of conversion.csv.

    Args:
        run: the source run (common.load_run_directory).
        parameters: the converted run's cfg (converted_parameters).
        out_dir: the directory to write.
    """
    from firedrake import CheckpointFile
    from mpi4py import MPI

    from dimswe.logger import EmptyLogger
    from dimswe.models import get_model
    from dimswe.output import Output
    from workflows.opt_helpers import TRUTH_STATE_NAME, output_time

    parameters = deep_copy_parameters(parameters)
    parameters["output"]["outfile_name"] = str(out_dir / "sim")
    if is_mpi_root():
        out_dir.mkdir(parents=True, exist_ok=True)
        dump_yaml(to_builtin(parameters), out_dir / "run.cfg")
    MPI.COMM_WORLD.barrier()

    source_names = state_variables(run["parameters"])
    count = parameters["timestepping"]["num_steps"] // parameters["output"]["output_freq"] + 1
    rows = []
    with CheckpointFile(str(run["checkpoint"]), "r") as checkpoint:
        mesh = checkpoint.load_mesh()
        model = get_model(parameters, EmptyLogger(), mesh=mesh)
        t = model.get_t_var()
        coeff_sub = model.get_coeff_var("coeff")[1]
        converter = None
        for index in range(count):
            state = checkpoint.load_function(mesh, TRUTH_STATE_NAME, idx=index)
            if converter is None:
                # initialize sets the topography and the Coriolis parameter; the state itself is overwritten
                model.initialize(model.get_x_var("initial")[1], t)
                model.set_coeffs(parameters, coeff_sub)
                converter = StateConverter(model, source_names, state, run["parameters"])
                model.create_diagnostics(converter.xn_sub, t, coeff_sub)
                model.create_statistics(converter.xn_sub, t, coeff_sub)
                output = Output([converter.xn, None], converter.xn_sub, coeff_sub, parameters, model, EmptyLogger())
            converter.convert(state)
            time = output_time(parameters, model, index)
            t.assign(time)
            model.compute_statistics(index * parameters["output"]["output_freq"], index)
            model.compute_diagnostics()
            output.output(t, index * parameters["output"]["output_freq"], index, index)
            rows.append({"output_index": index, "time": time, **converter.report()})
    statistics = model.get_statistics()
    for name, before in shared_statistics(run["checkpoint"], run["parameters"], statistics, count).items():
        for row, old, new in zip(rows, before, statistics[name]):
            row[f"{name}__change"] = float((new - old) / abs(old)) if old else float(new - old)
    return rows


def summarize(rows: list[dict[str, float]]) -> dict[str, float]:
    """Return the entry of largest magnitude of every column (the smallest value for min_*)."""
    columns = [name for name in rows[0] if name not in ("output_index", "time")]
    return {name: min(row[name] for row in rows) if name.startswith("min_") else max((row[name] for row in rows), key=abs)
            for name in columns}


def main() -> None:
    """Convert one run directory."""
    args = parse_args()
    run = load_run_directory(args.run_dir)
    target = load_yaml(resolve_path(args.target))
    out_dir = resolve_path(args.out)
    if out_dir == run["run_dir"]:
        raise ValueError("--out must not be the directory of the source run")
    source_names, target_names = check_convertible(run["parameters"], target)
    parameters = converted_parameters(run["parameters"], target)
    root_print(f"Converting {run['run_dir']} ({', '.join(source_names)}) to ({', '.join(target_names)}) -> {out_dir}")
    if args.dry_run:
        return

    rows = convert_run(run, parameters, out_dir)
    summary = summarize(rows)
    if is_mpi_root():
        write_csv(out_dir / CONVERSION_TABLE, rows)
        # written last: validate.py takes this file as the sign of a converted run
        dump_yaml(to_builtin({"created_at": timestamp_utc(), "source_run": str(run["run_dir"]),
                              "target_cfg": str(resolve_path(args.target)), "source_variables": source_names,
                              "variables": target_names, "outputs": len(rows), "largest": summary}),
                  out_dir / CONVERSION_SUMMARY)
    for name, value in summary.items():
        root_print(f"  {name:<28} {value:.3e}")


if __name__ == "__main__":
    main()
