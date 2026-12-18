"""Find optimal model parameters against truth runs with adjoint-based optimization.

Step 2 of the optimization workflow. For every truth run (or for all truth runs jointly) and
every listed loss, this builds the model on the truth mesh, loads the truth states the loss
needs, and minimizes the loss with dimswe.optimize_common and dimswe.optimize_scipy. Each optimization writes its own directory::

    <output_root>/<optimization_name>/<truth-run>__<loss-label>/
        optimize.cfg       resolved optimization spec for this job
        result.yaml        initial, optimal and true values, final loss, optimizer status,
                           evaluation counts (nit, nfev, njev, nhvp, hessp_used) and the
                           optimizer wall time (optimize_seconds)
        history.csv        loss, gradient norm, parameters and cumulative nfev/njev/nhvp per
                           optimizer iteration
        optimal.cfg        truth cfg with the optimal parameters written back
        optimal_ic.h5      optimized initial state (ic-field target only)
        weights/           initial and optimal network weights (models with learned components)
        taylor-test.yaml   gradient check results (when optimizer.check_gradient is enabled)

Learned components (dimswe.ml): the spec's model_changes turn the truth cfg into the model being
trained (for example model.hamiltonian: tswe-nn and a neural_hamiltonian block), and the coeffs
target then trains the network weights next to the listed coefficients (workflows/learned.py).

Truth runs of time-invariant (elliptic) models are optimized as steady-state problems instead: one
forward/adjoint solve per evaluation and no time window (see workflows/steady_state.py for the spec).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time
import traceback
from typing import Any

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from workflows.common import (
    build_observation_schedule,
    check_paths_exist,
    classify_parameter,
    deep_copy_parameters,
    dump_yaml,
    format_value_for_name,
    load_yaml,
    loss_label,
    resolve_path,
    resolve_runs_root,
    resolve_truth_runs,
    root_print,
    set_by_dotted_path,
    timestamp_utc,
    to_builtin,
    validate_target_and_losses,
    write_csv,
)

DEFAULT_OPTIMIZER = {
    "method": "L-BFGS-B",
    "gtol": 1.0e-6,
    "ftol": 1.0e-10,
    "maxiter": 100,
    "check_gradient": False,
    # relative: gtol is a fraction of the initial gradient's largest component, so stopping does
    # not depend on the overall size of the loss; absolute: gtol is passed to scipy unchanged
    "tolerance": "relative",
    # Hessian-vector products: null passes them to every method that uses them (Newton-CG,
    # trust-ncg, trust-krylov, trust-constr), true requires them, false never passes them
    "use_hessp": None,
    # false optimizes without bounds, including the model's default coefficient bounds; needed for
    # second-order methods that cannot handle bounds (Newton-CG, trust-ncg, trust-krylov)
    "use_bounds": True,
    # step tolerance, only used by Newton-CG (its only stopping tolerance) and trust-constr;
    # null keeps scipy's default
    "xtol": None,
    # storage of the gradient and HVP sweeps (docs/hvp_performance_plan.md, items A1/A2): states
    # stores the trajectory and recomputes stage values within each step; stages also stores the
    # stage values and stage adjoints during each gradient, so the gradient skips the recompute
    # and HVPs at the gradient's point only solve the tangent and second-order adjoint stages.
    # null (the default) selects stages whenever the timestepper supports it (explicit RK and
    # LieSplit of those), else states (dimswe.optimize_common.resolve_checkpoint)
    "checkpoint": None,
    # inversion of the mass matrices of the explicit RK stage solves (dimswe.assembly.MassSolver):
    # auto divides by a diagonal (lumped) mass and uses the cellwise inverse for DG fields where
    # they apply, and LU-factors the rest; diagonal and cellwise restrict that choice; factor
    # always LU-factors (the previous behaviour). All are exact; each cheap inverse is checked once.
    "mass_inverse": "auto",
    # weight decay (lambda/2) ||theta - theta0||^2 on the trained network weights, with theta0 the
    # initial weights (workflows/learned.py); 0 switches it off
    "weight_decay": 0.0,
}

# allowed optimizer.checkpoint values (dimswe.optimize_common.CHECKPOINT_MODES, kept in sync by
# tests/unit/test_workflow_optimizer_tables.py)
CHECKPOINT_MODES = ("states", "stages")
# allowed optimizer.mass_inverse values (dimswe.assembly.MASS_INVERSE_MODES, kept in sync by
# tests/unit/test_workflow_optimizer_tables.py)
MASS_INVERSE_MODES = ("auto", "diagonal", "cellwise", "factor")

# scipy.optimize.minimize methods, upper case. These tables mirror dimswe.optimize_scipy (which cannot
# be imported here without Firedrake); tests/unit/test_workflow_optimizer_tables.py keeps them in sync.
KNOWN_METHODS = (
    "NELDER-MEAD", "POWELL", "CG", "BFGS", "NEWTON-CG", "L-BFGS-B", "TNC", "COBYLA", "COBYQA",
    "SLSQP", "TRUST-CONSTR", "DOGLEG", "TRUST-NCG", "TRUST-EXACT", "TRUST-KRYLOV",
)
# methods that consume Hessian-vector products
HESSP_METHODS = ("NEWTON-CG", "TRUST-NCG", "TRUST-KRYLOV", "TRUST-CONSTR")
# HVP methods that cannot run without them
HESSP_REQUIRED_METHODS = ("TRUST-NCG", "TRUST-KRYLOV")
# methods that need the full Hessian matrix, which DIMSWE does not provide
FULL_HESSIAN_METHODS = ("DOGLEG", "TRUST-EXACT")
# methods that honour bounds
BOUNDED_METHODS = ("L-BFGS-B", "TNC", "SLSQP", "TRUST-CONSTR", "NELDER-MEAD", "POWELL", "COBYLA", "COBYQA")
# methods that use xtol
XTOL_METHODS = ("NEWTON-CG", "TRUST-CONSTR")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for parameter optimization."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("optimize_cfg", help="Path to the optimization YAML spec")
    parser.add_argument("--dry-run", action="store_true", help="Validate the spec and print planned jobs")
    parser.add_argument("--skip-existing", action="store_true", help="Skip jobs whose result.yaml already exists")
    parser.add_argument("--only", nargs="*", default=None, help="Only run jobs whose name contains one of these strings")
    parser.add_argument("--check-gradient", action="store_true", help="Run a Taylor test before optimizing")
    return parser.parse_args()


def normalize_parameter_specs(target: str, parameter_specs: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Normalize the parameters section of a spec into {path: {initial, bounds, scale, fixed}}.

    Entries may be a mapping or a bare number (the initial value). ``initial`` may be omitted, in
    which case the value from the truth cfg is used, which is mainly useful for fixed entries.
    """
    normalized = {}
    for path, spec in (parameter_specs or {}).items():
        if not isinstance(spec, dict):
            spec = {"initial": spec}
        unknown = set(spec) - {"initial", "bounds", "scale", "fixed"}
        if unknown:
            raise ValueError(f"Parameter '{path}' has unknown keys {sorted(unknown)}")
        entry = {
            "initial": spec.get("initial"),
            "bounds": spec.get("bounds"),
            "scale": spec.get("scale"),
            "fixed": spec.get("fixed", False),
        }
        if entry["fixed"] is not False and entry["fixed"] is not True:
            # `fixed: 3.2` is shorthand for a fixed parameter with that value
            entry["initial"] = entry["fixed"]
            entry["fixed"] = True
        if entry["bounds"] is not None:
            bounds = entry["bounds"]
            if not isinstance(bounds, list) or len(bounds) != 2:
                raise ValueError(f"Parameter '{path}' bounds must be [low, high]")
            low = float("-inf") if bounds[0] is None else float(bounds[0])
            high = float("inf") if bounds[1] is None else float(bounds[1])
            if not low <= high:
                raise ValueError(f"Parameter '{path}' bounds must satisfy low <= high")
            entry["bounds"] = [low, high]
        if entry["scale"] is not None and float(entry["scale"]) <= 0:
            raise ValueError(f"Parameter '{path}' scale must be positive")
        normalized[path] = entry
    return normalized


def target_has_bounds(
    target: str,
    use_bounds: bool,
    parameter_specs: dict[str, dict[str, Any]] | None = None,
    default_bounds: dict[str, tuple[float, float]] | None = None,
) -> bool:
    """Return True if an optimization target passes bounds to scipy.

    - coeffs: always bounded (the model's coefficient bounds, possibly narrowed per parameter)
      unless use_bounds is false.
    - ic-params: bounded when use_bounds is true and a free parameter has a finite bound, from
      its spec bounds or, when the spec sets none, from default_bounds (the initial condition's
      PARAMETER_BOUNDS, e.g. subsaturation in [0, 1]). At validation time only the spec bounds are
      known, since the workflow cannot import dimswe without Firedrake; Job.build_problem repeats
      the check with the defaults.
    - ic-field: never bounded.

    Args:
        target: optimization target.
        use_bounds: optimizer.use_bounds.
        parameter_specs: normalized spec parameters ({path: {initial, bounds, scale, fixed}}).
        default_bounds: {path: (low, high)} default bounds of the initial condition.
    """
    if not use_bounds:
        return False
    if target == "coeffs":
        return True
    if target != "ic-params":
        return False
    for path, entry in (parameter_specs or {}).items():
        if entry.get("fixed"):
            continue
        bounds = entry.get("bounds")
        if bounds is None:
            bounds = (default_bounds or {}).get(path)
        if bounds is not None and any(math.isfinite(float(value)) for value in bounds):
            return True
    return False


def bounded_method_message(method: str, target: str) -> str:
    """The error for a second-order method that would ignore the target's bounds (one wording for every target)."""
    source = ("the model's coefficient bounds" if target == "coeffs"
              else "its parameter bounds (spec bounds, or the initial condition's defaults such as "
                   "initial-conditions.subsaturation in [0, 1])")
    return (
        f"optimizer.method {method} cannot handle bounds, and the {target} target is bounded by {source}; "
        "use trust-constr (or a first-order method such as L-BFGS-B), or set optimizer.use_bounds: false "
        "to optimize without bounds"
    )


def merge_ic_bounds(
    names: list[str],
    spec_bounds: dict[str, list[float] | None],
    default_lb: Any,
    default_ub: Any,
) -> tuple[Any, Any]:
    """Combine spec bounds with the initial condition's default bounds for the ic-params target.

    A parameter with spec bounds uses them, and they must lie inside its default bounds (so
    initial-conditions.subsaturation cannot be given [-0.1, 0.1]); otherwise it gets the defaults.

    Args:
        names: dotted parameter paths, in the order of the defaults.
        spec_bounds: {path: [low, high] or None}.
        default_lb, default_ub: default bounds per name (from ParametricInitialCondition.default_bounds).

    Returns:
        (lb, ub) as float numpy arrays.

    Raises:
        ValueError: spec bounds outside the default bounds.
    """
    import numpy as np

    lb = np.array(default_lb, dtype=float)
    ub = np.array(default_ub, dtype=float)
    for k, name in enumerate(names):
        bounds = spec_bounds.get(name)
        if bounds is None:
            continue
        low, high = float(bounds[0]), float(bounds[1])
        if low < lb[k] or high > ub[k]:
            raise ValueError(
                f"Parameter '{name}' bounds [{low}, {high}] lie outside the initial condition's default "
                f"bounds [{lb[k]}, {ub[k]}]"
            )
        lb[k], ub[k] = low, high
    return lb, ub


def check_initial_in_bounds(names: list[str], initial: Any, lb: Any, ub: Any, free: Any) -> None:
    """Check the start point of a bounded target (coeffs and ic-params alike).

    Raises if a free parameter starts outside its bounds, and warns (on rank 0) if one starts exactly
    on a bound: L-BFGS-B projects the gradient onto the bounds, so a parameter on a bound with an
    outward-pointing gradient contributes zero and can make the optimizer stop at once. Fixed
    parameters are not checked (free_mask excludes them).

    Args:
        names: parameter names.
        initial, lb, ub: arrays of initial values and bounds.
        free: boolean array, True for free parameters.

    Raises:
        ValueError: a free parameter starts outside its bounds.
    """
    outside = [name for k, name in enumerate(names) if free[k] and not lb[k] <= initial[k] <= ub[k]]
    if outside:
        raise ValueError(f"Initial values of {outside} lie outside their bounds {list(zip(lb, ub))}")
    on_bound = [name for k, name in enumerate(names) if free[k] and initial[k] in (lb[k], ub[k])]
    if on_bound:
        root_print(f"  warning: {on_bound} start exactly on a bound and may be unable to move; start strictly inside the bounds")


def validate_optimizer_spec(optimizer_spec: dict[str, Any], target: str, parameter_specs: dict[str, dict[str, Any]]) -> None:
    """Validate the optimizer section of a spec, including second-order method restrictions.

    optimizer_spec must already include the defaults. Raises ValueError for unknown methods,
    methods needing a full Hessian, invalid use_hessp / use_bounds / xtol values, HVPs requested
    for a method that does not use them (or disabled for one that requires them), and bounds
    combined with a second-order method that would ignore them. First-order methods are only
    checked for a known name, so existing configurations validate as before.
    """
    method = optimizer_spec["method"]
    if not isinstance(method, str) or method.upper() not in KNOWN_METHODS:
        raise ValueError(f"Unknown optimizer.method {method!r}; expected one of the scipy.optimize.minimize methods")
    name = method.upper()
    if name in FULL_HESSIAN_METHODS:
        raise ValueError(
            f"optimizer.method {method} needs the full Hessian matrix, which DIMSWE does not provide; "
            f"use a Hessian-vector-product method instead: {', '.join(HESSP_METHODS)}"
        )

    use_hessp = optimizer_spec["use_hessp"]
    if use_hessp not in (None, True, False):
        raise ValueError("optimizer.use_hessp must be true, false or null")
    if use_hessp is True and name not in HESSP_METHODS:
        raise ValueError(
            f"optimizer.use_hessp is true, but {method} does not use Hessian-vector products; "
            f"use one of {', '.join(HESSP_METHODS)}"
        )
    if use_hessp is False and name in HESSP_REQUIRED_METHODS:
        raise ValueError(f"optimizer.method {method} requires Hessian-vector products; do not set optimizer.use_hessp: false")

    use_bounds = optimizer_spec["use_bounds"]
    if not isinstance(use_bounds, bool):
        raise ValueError("optimizer.use_bounds must be true or false")
    if not use_bounds:
        bounded = [path for path, entry in parameter_specs.items() if entry.get("bounds") is not None]
        if bounded:
            raise ValueError(f"Parameters {bounded} set bounds, but optimizer.use_bounds is false, so they would be ignored")
    if (target_has_bounds(target, use_bounds, parameter_specs) and name in HESSP_METHODS
            and name not in BOUNDED_METHODS):
        raise ValueError(bounded_method_message(method, target))

    # null defers the choice to the timestepper (dimswe.optimize_common.resolve_checkpoint)
    if optimizer_spec["checkpoint"] is not None and optimizer_spec["checkpoint"] not in CHECKPOINT_MODES:
        raise ValueError(f"optimizer.checkpoint must be null or one of {', '.join(CHECKPOINT_MODES)}, "
                         f"not {optimizer_spec['checkpoint']!r}")

    if optimizer_spec["mass_inverse"] not in MASS_INVERSE_MODES:
        raise ValueError(f"optimizer.mass_inverse must be one of {', '.join(MASS_INVERSE_MODES)}, "
                         f"not {optimizer_spec['mass_inverse']!r}")

    from workflows.learned import validate_weight_decay

    validate_weight_decay(optimizer_spec.get("weight_decay", 0.0))

    xtol = optimizer_spec["xtol"]
    if xtol is not None:
        if isinstance(xtol, bool) or not isinstance(xtol, (int, float)) or xtol <= 0:
            raise ValueError("optimizer.xtol must be a positive number or null")
        if name not in XTOL_METHODS:
            raise ValueError(f"optimizer.xtol is only used by {', '.join(XTOL_METHODS)}, not {method}")


def load_spec(path: Path) -> dict[str, Any]:
    """Load, default and validate an optimization spec."""
    spec = load_yaml(path)
    spec["_source_path"] = str(path)
    spec.setdefault("optimization_name", path.stem)
    spec.setdefault("normalize", True)
    spec.setdefault("overrides", {})
    spec["optimizer"] = {**DEFAULT_OPTIMIZER, **(spec.get("optimizer") or {})}
    truth = spec.get("truth") or {}
    truth.setdefault("mode", "per-run")
    spec["truth"] = truth
    target = spec.get("target")
    validate_target_and_losses(target, spec.get("losses", []), truth["mode"])
    if "window" not in spec or "num_steps" not in spec["window"]:
        raise ValueError("window.num_steps is required")
    spec["window"].setdefault("start_index", 0)
    if target in ("ic-field", "ic-params") and spec["window"]["start_index"] != 0:
        raise ValueError("Initial-condition targets must use window.start_index 0")
    spec["parameters"] = normalize_parameter_specs(target, spec.get("parameters"))
    from workflows.learned import normalize_model_changes, normalize_network_specs

    spec["model_changes"] = normalize_model_changes(spec.get("model_changes"))
    spec["networks"] = normalize_network_specs(spec.get("networks"))
    # the coeffs target can train network weights alone; whether the model has any is only known
    # from the truth cfg, so check_spec_against_truth checks that something is free
    learned = target == "coeffs" and bool(spec["model_changes"]["blocks"] or spec["networks"]
                                          or spec["model_changes"]["overrides"])

    if target in ("coeffs", "ic-params") and not spec["parameters"] and not learned:
        raise ValueError(f"Target '{target}' needs a parameters section")
    if (target in ("coeffs", "ic-params") and spec["parameters"] and not learned
            and all(entry["fixed"] for entry in spec["parameters"].values())):
        raise ValueError("At least one parameter must be free")
    # parameter kinds are checked against each truth cfg in check_spec_against_truth
    for parameter_path in spec["parameters"]:
        if not parameter_path.count(".") == 1:
            raise ValueError(f"Parameter '{parameter_path}' must be a two-level dotted path")
        if target == "coeffs" and parameter_path.startswith("initial-conditions."):
            raise ValueError("Initial-condition parameters cannot be optimized with the coeffs target")
        if target != "coeffs" and not parameter_path.startswith("initial-conditions."):
            raise ValueError(f"Target '{target}' parameters must be initial-condition parameters")
    if target == "ic-field":
        for entry in spec["parameters"].values():
            if entry["bounds"] is not None or entry["scale"] is not None or entry["fixed"]:
                raise ValueError("ic-field parameters only set the initial guess; bounds/scale/fixed are not used")
    validate_optimizer_spec(spec["optimizer"], target, spec["parameters"])
    return spec


def check_spec_against_truth(spec: dict[str, Any], truth_parameters: dict[str, Any]) -> None:
    """Check that the optimized parameters exist in a truth cfg and have the expected kind.

    The checks use the model cfg, which is the truth cfg with the spec's model_changes (and, for
    the active components, its overrides), so the parameters of learned blocks added by
    model_changes are found. Learned components also get their networks resolved, and their
    optimizer settings (weight decay needs network weights) checked.
    """
    from workflows.learned import (
        apply_model_changes,
        check_learned_optimizer,
        coefficient_sections,
        resolve_networks,
    )

    model_parameters = apply_model_changes(truth_parameters, spec.get("model_changes"))
    paths = list(spec["parameters"])
    check_paths_exist(model_parameters, paths, f"truth cfg (with model_changes) for '{spec['optimization_name']}'")
    check_paths_exist(
        model_parameters,
        [path for path in spec["overrides"] if not path.startswith("output.")],
        "optimization overrides",
    )
    # the model actually used for optimization, i.e. after overrides
    effective = deep_copy_parameters(model_parameters)
    for path, value in spec["overrides"].items():
        set_by_dotted_path(effective, path, value)
    expected = "coeff" if spec["target"] == "coeffs" else "ic"
    for path in paths:
        kind = classify_parameter(path, model_parameters)
        if kind != expected:
            raise ValueError(f"'{path}' is a '{kind}' parameter, but target '{spec['target']}' needs '{expected}'")
        if spec["target"] == "coeffs":
            section = path.split(".")[0]
            if section not in coefficient_sections(effective):
                raise ValueError(f"Coefficient '{path}' belongs to inactive forcing term '{section}'")
    networks = resolve_networks(spec, effective)
    check_learned_optimizer(spec["optimizer"], effective)
    if spec["target"] == "coeffs":
        free_coefficients = [path for path, entry in spec["parameters"].items() if not entry["fixed"]]
        free_networks = [block for block, entry in networks.items() if entry["free"]]
        if not free_coefficients and not free_networks:
            raise ValueError("At least one parameter or network must be free")


def plan_jobs(spec: dict[str, Any], truth_runs: list[dict[str, Any]], output_dir: Path) -> list[dict[str, Any]]:
    """Expand a spec into one job per (truth group, loss) with its observation schedule."""
    window = spec["window"]
    if spec["truth"]["mode"] == "joint":
        groups = [{"name": spec["truth"].get("label", "joint"), "runs": truth_runs}]
    else:
        groups = [{"name": run["run_name"], "runs": [run]} for run in truth_runs]

    jobs = []
    for group in groups:
        reference = group["runs"][0]["parameters"]
        for run in group["runs"]:
            check_spec_against_truth(spec, run["parameters"])
            for key in ("dt", "num_steps"):
                if run["parameters"]["timestepping"][key] != reference["timestepping"][key]:
                    raise ValueError("Jointly optimized truth runs must share timestepping settings")
            if run["parameters"]["output"]["output_freq"] != reference["output"]["output_freq"]:
                raise ValueError("Jointly optimized truth runs must share output.output_freq")
        output_freq = reference["output"]["output_freq"]
        available = reference["timestepping"]["num_steps"] // output_freq + 1
        for loss in spec["losses"]:
            schedule = build_observation_schedule(
                loss, window["start_index"], window["num_steps"], output_freq, available
            )
            label = loss_label(loss)
            job_name = f"{format_value_for_name(group['name'])}__{label}"
            jobs.append(
                {
                    "name": job_name,
                    "group": group["name"],
                    "truth_runs": group["runs"],
                    "loss": loss,
                    "loss_label": label,
                    "schedule": schedule,
                    "job_dir": output_dir / job_name,
                }
            )
    return jobs


def describe_job(job: dict[str, Any]) -> str:
    """Return a human-readable summary of a planned job."""
    schedule = job["schedule"]
    return (
        f"{job['name']}: truth={[run['run_name'] for run in job['truth_runs']]} "
        f"loss={job['loss_label']} blocks={len(schedule['block_start_indices'])}x{schedule['block_steps']} steps "
        f"observations={schedule['obs_steps']}"
    )


def resolve_parameter_values(spec: dict[str, Any], truth_parameters: dict[str, Any], names: list[str]) -> dict[str, Any]:
    """Return initial values, bounds, scales and free flags for the given dotted paths.

    Paths that are not listed in the spec keep their truth value and are held fixed.
    """
    from workflows.common import get_by_dotted_path

    resolved = {}
    for path in names:
        entry = spec["parameters"].get(path)
        truth_value = float(get_by_dotted_path(truth_parameters, path))
        if entry is None:
            resolved[path] = {"initial": truth_value, "bounds": None, "scale": None, "free": False}
            continue
        initial = truth_value if entry["initial"] is None else float(entry["initial"])
        resolved[path] = {
            "initial": initial,
            "bounds": entry["bounds"],
            "scale": entry["scale"],
            "free": not entry["fixed"],
        }
    return resolved


# cumulative evaluation counters recorded per iteration in history.csv; they come after the
# existing columns so consumers that read columns by name (or position) are unaffected
HISTORY_COUNTERS = ("nfev", "njev", "nhvp")


class History:
    """Collect optimizer iterations and write them as CSV.

    Each row holds the iteration, loss, gradient norm and parameter values. If a problem is given
    (an object with nfev / njev / nhvp counters, normally the ReducedProblem), the cumulative
    numbers of objective, gradient and Hessian-vector-product evaluations so far are appended,
    which shows the cost per iteration of first- versus second-order methods.

    networks, for models with trained network weights, lists (block, start, stop, initial) for
    each network: its slice of the parameter vector after the named coefficients and its initial
    weights. Each network then gets the columns <block>.weights_norm and <block>.weights_change
    (||theta|| and ||theta - theta0||) instead of one column per weight.
    """

    def __init__(self, names: list[str] | None, problem: Any = None, networks: list[tuple] | None = None):
        self.names = names
        self.problem = problem
        self.networks = networks or []
        self.rows: list[dict[str, Any]] = []

    def __call__(self, iteration: int, x_full: Any, fun_value: float | None, grad_norm: float | None) -> None:
        row: dict[str, Any] = {
            "iteration": iteration,
            "loss": float("nan") if fun_value is None else fun_value,
            "grad_norm": float("nan") if grad_norm is None else grad_norm,
        }
        if self.names is not None:
            # the weights of trained networks follow the named coefficients
            expected = len(self.names) + sum(stop - start for _, start, stop, _ in self.networks)
            if len(x_full) != expected:
                raise ValueError(f"History expected {expected} parameter values, got {len(x_full)}")
            for name, value in zip(self.names, x_full[:len(self.names)], strict=True):
                row[name] = float(value)
        for block, start, stop, initial in self.networks:
            import numpy as np

            theta = np.asarray(x_full[start:stop], dtype=float)
            row[f"{block}.weights_norm"] = float(np.linalg.norm(theta))
            row[f"{block}.weights_change"] = float(np.linalg.norm(theta - np.asarray(initial, dtype=float)))
        if self.problem is not None:
            for counter in HISTORY_COUNTERS:
                row[counter] = int(getattr(self.problem, counter, 0))
        self.rows.append(row)
        root_print(f"  iteration {iteration}: loss={row['loss']:.6e} |grad|={row['grad_norm']:.3e}")


class Job:
    """One optimization: a model on the truth mesh, its truth data, objective and optimizer."""

    def __init__(self, spec: dict[str, Any], job: dict[str, Any]):
        from dimswe.logger import EmptyLogger
        from dimswe.optimize_common import Lagrangian_ODEConstrainedOptimization
        from dimswe.timestepping import get_timestepper
        from workflows.losses import build_data_blocks, build_objective, needed_output_indices
        from workflows.opt_helpers import (
            build_model,
            enable_coefficients,
            load_truth_run,
            optimization_solver_parameters,
            output_time,
            truth_states_on_model,
        )

        self.spec = spec
        self.job = job
        self.target = spec["target"]
        self.schedule = job["schedule"]
        truth_runs = job["truth_runs"]

        from workflows.learned import apply_model_changes, resolve_networks

        # the model setup comes from the (first) truth run, so dt and discretization match the truth;
        # model_changes turn it into the model being trained (learned components)
        self.truth_parameters = truth_runs[0]["parameters"]
        parameters = apply_model_changes(self.truth_parameters, spec.get("model_changes"))
        for path, value in spec["overrides"].items():
            set_by_dotted_path(parameters, path, value)
        if self.target == "coeffs":
            enable_coefficients(parameters, list(spec["parameters"]))
        self.parameters = parameters
        self.networks = resolve_networks(spec, parameters)
        # filled by build_problem for models with network weights
        self.layout: list[dict[str, Any]] = []
        self.history_networks: list[tuple] = []
        self.initial_weights = None

        indices = needed_output_indices(self.schedule)
        loaded_runs = [load_truth_run(run["checkpoint"], indices) for run in truth_runs]
        self.mesh = loaded_runs[0][0]
        self.model = build_model(parameters, self.mesh)
        self.truth_states = [
            truth_states_on_model(self.model, mesh, loaded["xn0"], prefix=f"truth{r}")
            for r, (mesh, loaded) in enumerate(loaded_runs)
        ]
        start_times = [
            [output_time(run["parameters"], self.model, index) for index in self.schedule["block_start_indices"]]
            for run in truth_runs
        ]
        data_blocks, t_blocks = build_data_blocks(self.schedule, self.truth_states, start_times)
        self.objective = build_objective(self.model, self.schedule, data_blocks, t_blocks, spec["normalize"])

        self.timestepper = get_timestepper(parameters, self.model, EmptyLogger(), optimization_solver_parameters(spec["optimizer"]["mass_inverse"]))
        self.dt = parameters["timestepping"]["dt"]
        self.coeff, self.coeff_sub, _ = self.model.get_coeff_var("coeff")
        self.model.set_coeffs(parameters, self.coeff_sub)
        self.timestepper.set_coeff(self.coeff)
        self.optimizer = Lagrangian_ODEConstrainedOptimization(self.model, self.timestepper, self.objective, self.dt,
                                                               checkpoint=spec["optimizer"]["checkpoint"])
        self.optimizer.verbose = False

    def build_problem(self) -> tuple[Any, list[str] | None, dict[str, Any]]:
        """Build the ReducedProblem, the parameter names, and the resolved parameter values."""
        import numpy as np

        if self.target == "coeffs":
            from workflows.opt_helpers import coefficient_paths

            names = coefficient_paths(self.model)
            resolved = resolve_parameter_values(self.spec, self.parameters, names)
            initial = np.array([resolved[name]["initial"] for name in names], dtype=float)
            model_lb, model_ub = self.model.get_coeff_bounds()
            lb = np.array(model_lb, dtype=float)
            ub = np.array(model_ub, dtype=float)
            for k, name in enumerate(names):
                if resolved[name]["bounds"] is not None:
                    lb[k], ub[k] = resolved[name]["bounds"]
            # dtype: a model whose only parameters are network weights has no named coefficients
            free = np.array([resolved[name]["free"] for name in names], dtype=bool)
            # with optimizer.use_bounds false the bounds are never passed to scipy, so the start
            # point need not lie inside them
            if self.spec["optimizer"]["use_bounds"]:
                check_initial_in_bounds(names, initial, lb, ub, free)
            # fixed coefficients are excluded by free_mask, so their bounds must just contain them
            lb[~free] = np.minimum(lb[~free], initial[~free])
            ub[~free] = np.maximum(ub[~free], initial[~free])
            scale = np.array([
                resolved[name]["scale"] if resolved[name]["scale"] is not None else (abs(resolved[name]["initial"]) or 1.0)
                for name in names
            ], dtype=float)
            weight_mask = np.zeros(len(names), dtype=bool)
            if self.model.has_network_weights():
                initial, lb, ub, scale, free, weight_mask = self.append_network_weights(
                    initial, lb, ub, scale, free)
            problem = self.optimizer.reduced_problem(
                initial, opt_type="coeffs", bounds=(lb, ub), scaling_factors=scale, free_mask=free
            )
            if weight_mask.any():
                from workflows.learned import add_weight_decay

                add_weight_decay(problem, weight_mask, initial[weight_mask],
                                 float(self.spec["optimizer"]["weight_decay"]))
            return problem, names, resolved

        if self.target == "ic-params":
            from dimswe.optimize_common import ParametricInitialCondition

            names = list(self.spec["parameters"])
            ic_names = [name.split(".", 1)[1] for name in names]
            resolved = resolve_parameter_values(self.spec, self.parameters, names)
            initial = np.array([resolved[name]["initial"] for name in names])
            self.ic_map = ParametricInitialCondition(self.model, self.parameters, ic_names)
            free = np.array([resolved[name]["free"] for name in names])
            scale = np.array([
                resolved[name]["scale"] if resolved[name]["scale"] is not None else (abs(resolved[name]["initial"]) or 1.0)
                for name in names
            ], dtype=float)
            bounds = self.ic_params_bounds(names, resolved, initial, free)
            problem = self.optimizer.reduced_problem(
                initial, opt_type="ic-params", coeffs0=self.coeff, ic_map=self.ic_map,
                bounds=bounds, scaling_factors=scale, free_mask=free,
            )
            return problem, names, resolved

        # ic-field: the initial guess is the analytic IC with perturbed parameter values
        from dimswe.numpy_helpers import create_flattened_numpy_arr_from_mixed_function
        from workflows.opt_helpers import parameters_with_values, per_variable_scaling, project_initial_state

        names = list(self.spec["parameters"])
        resolved = resolve_parameter_values(self.spec, self.parameters, names)
        guess_parameters = parameters_with_values(
            self.parameters, {name: resolved[name]["initial"] for name in names}
        )
        self.initial_guess_state = project_initial_state(self.model, guess_parameters, "x0_guess")
        initial = create_flattened_numpy_arr_from_mixed_function(self.initial_guess_state).copy()
        scale = per_variable_scaling(self.model, self.truth_states[0][self.schedule["block_start_indices"][0]][0])
        problem = self.optimizer.reduced_problem(initial, opt_type="ics", coeffs0=self.coeff, scaling_factors=scale)
        return problem, None, resolved


    def append_network_weights(self, initial: Any, lb: Any, ub: Any, scale: Any, free: Any) -> tuple:
        """Append the network weights to the coefficient arrays of the coeffs problem.

        The parameter vector is [coefficients, weights] (dimswe.dynamics); the weights are
        unbounded, scaled by networks.<block>.scale, and free unless networks.<block>.fixed.
        Returns the extended (initial, lb, ub, scale, free) and the mask of trained weights.
        """
        import numpy as np

        from workflows.learned import network_layout

        self.layout = network_layout(self.model)
        theta = np.asarray(self.model.get_numpy_weights(), dtype=float)
        self.initial_weights = theta.copy()
        w_free = np.zeros(theta.size, dtype=bool)
        w_scale = np.ones(theta.size)
        ncoeff = len(initial)
        for entry in self.layout:
            block = entry["block"]
            piece = slice(entry["offset"], entry["offset"] + entry["size"])
            w_free[piece] = self.networks[block]["free"]
            w_scale[piece] = self.networks[block]["scale"]
            self.history_networks.append((block, ncoeff + piece.start, ncoeff + piece.stop, theta[piece].copy()))
        weight_mask = np.concatenate([np.zeros(ncoeff, dtype=bool), w_free])
        return (np.concatenate([initial, theta]), np.concatenate([lb, np.full(theta.size, -np.inf)]),
                np.concatenate([ub, np.full(theta.size, np.inf)]), np.concatenate([scale, w_scale]),
                np.concatenate([free, w_free]), weight_mask)

    def ic_params_bounds(self, names: list[str], resolved: dict[str, Any], initial: Any, free: Any) -> tuple[Any, Any] | None:
        """Bounds of the ic-params target: spec bounds inside the initial condition's defaults (§4a).

        With optimizer.use_bounds false, or when no free parameter has a finite bound, the problem
        is unbounded (None), as before. Otherwise this checks the start point
        (check_initial_in_bounds) and repeats the method-against-bounds check of
        validate_optimizer_spec with the default bounds now known, so a second-order method that
        would ignore them fails before the job starts.

        Args:
            names: dotted parameter paths.
            resolved: resolve_parameter_values output.
            initial: initial parameter values (array).
            free: boolean array of free parameters.

        Returns:
            (lb, ub) arrays, or None for an unbounded problem.
        """
        import numpy as np

        optimizer_spec = self.spec["optimizer"]
        default_lb, default_ub = self.ic_map.default_bounds()
        defaults = {name: (default_lb[k], default_ub[k]) for k, name in enumerate(names)}
        # spec bounds must lie inside the defaults even when use_bounds is false (validation then
        # already rejects spec bounds, so only the defaults are left)
        lb, ub = merge_ic_bounds(names, {name: resolved[name]["bounds"] for name in names}, default_lb, default_ub)
        if not target_has_bounds("ic-params", optimizer_spec["use_bounds"], self.spec["parameters"], defaults):
            return None
        method = optimizer_spec["method"]
        if method.upper() in HESSP_METHODS and method.upper() not in BOUNDED_METHODS:
            raise ValueError(bounded_method_message(method, "ic-params"))
        check_initial_in_bounds(names, initial, lb, ub, free)
        # fixed parameters are excluded by free_mask, so their bounds must just contain them
        lb[~free] = np.minimum(lb[~free], initial[~free])
        ub[~free] = np.maximum(ub[~free], initial[~free])
        return lb, ub


def run_taylor_test(problem: Any, job_dir: Path) -> dict[str, Any]:
    """Run a Taylor test of the reduced gradient in a fixed random direction."""
    import numpy as np
    from mpi4py import MPI

    from dimswe.optimize_common import taylor_test

    # a fixed seed gives the same direction on every rank, as replicated parameters require
    # (the ic-field target, whose vector is rank-local, only runs in serial)
    direction = np.random.default_rng(1234).standard_normal(problem.z0.size)
    eps, remainders, rates = taylor_test(problem, direction)
    result = {"eps": eps, "remainders": remainders, "rates": rates, "expected_rate": 2.0}
    root_print(f"  Taylor test rates (expect ~2): {np.round(rates, 3).tolist()}")
    if MPI.COMM_WORLD.Get_rank() == 0:
        dump_yaml(to_builtin(result), job_dir / "taylor-test.yaml")
    return result


def initial_gradient_report(problem: Any, names: list[str] | None, networks: list[tuple] | None = None) -> dict[str, Any]:
    """Evaluate the loss and gradient at the starting point and describe them.

    The evaluation is memoized by the ReducedProblem, so the optimizer reuses it at no extra cost.
    Gradient components are in the scaled optimizer variables (value / scale). Trained networks
    (History's networks entries) are reported by the norm of their gradient part.
    """
    import numpy as np

    loss = problem.fun(problem.z0)
    gradient = np.asarray(problem.jac(problem.z0), dtype=float)
    report: dict[str, Any] = {
        "loss": float(loss),
        "grad_norm": float(np.linalg.norm(gradient)),
        "grad_max": float(np.max(np.abs(gradient))) if gradient.size else 0.0,
    }
    if names is not None:
        # the gradient over the full parameter vector, zero on fixed entries
        full = np.zeros(len(problem.free_mask))
        full[np.asarray(problem.free_mask, dtype=bool)] = gradient
        report["gradient"] = {name: float(full[k]) for k, name in enumerate(names) if problem.free_mask[k]}
        for block, start, stop, _ in networks or []:
            if np.any(problem.free_mask[start:stop]):
                report.setdefault("network_gradient_norm", {})[block] = float(np.linalg.norm(full[start:stop]))
    root_print(f"  initial loss {report['loss']:.6e}, |grad| {report['grad_norm']:.3e}, max |grad_i| {report['grad_max']:.3e}")
    for name, value in report.get("gradient", {}).items():
        root_print(f"    dJ/d({name}/scale) = {value:.3e}")
    for block, value in report.get("network_gradient_norm", {}).items():
        root_print(f"    |dJ/d({block} weights/scale)| = {value:.3e}")
    return report


ZERO_GRADIENT_MESSAGE = (
    "The loss gradient is exactly zero at the initial guess, although the loss is {loss:.6e}, so "
    "the optimizer cannot move. The loss does not depend on the free parameters there. For "
    "threewayphysics this usually means a threshold is never crossed in the training window: rain "
    "only forms where cloud water exceeds qprecip, so if it never does, gamma_r and qprecip have no "
    "effect. Use a longer training window (window.num_steps), an initial guess closer to the truth "
    "(for example a smaller initial qprecip), or check that the parameters are active in the model."
)


def optimizer_gtol(optimizer_spec: dict[str, Any], report: dict[str, Any]) -> float:
    """Return the gtol passed to scipy, scaled by the initial gradient for relative tolerances."""
    gtol = float(optimizer_spec["gtol"])
    tolerance = optimizer_spec.get("tolerance", "relative")
    if tolerance == "absolute":
        return gtol
    if tolerance != "relative":
        raise ValueError("optimizer.tolerance must be 'relative' or 'absolute'")
    return gtol * report["grad_max"]


def true_values(job: dict[str, Any], names: list[str]) -> dict[str, float] | None:
    """Return the truth parameter values of a job (None for joint jobs whose runs differ).

    Parameters that the truth cfg does not have (those of a learned block added by
    model_changes) have no true value and are left out.
    """
    from workflows.common import get_by_dotted_path, has_dotted_path

    names = [name for name in names
             if all(has_dotted_path(run["parameters"], name) for run in job["truth_runs"])]
    if len(job["truth_runs"]) != 1:
        values = {}
        for name in names:
            run_values = {float(get_by_dotted_path(run["parameters"], name)) for run in job["truth_runs"]}
            if len(run_values) != 1:
                return None
            values[name] = run_values.pop()
        return values
    return {name: float(get_by_dotted_path(job["truth_runs"][0]["parameters"], name)) for name in names}


def optimizer_summary(optimizer_spec: dict[str, Any], result: Any, problem: Any, gtol: float) -> dict[str, Any]:
    """Return the optimizer section of result.yaml.

    Contains the resolved optimizer spec (including method, use_hessp, use_bounds, xtol) and the
    outcome: scipy's success, status and message, the gtol actually used, the number of optimizer
    iterations, and the problem's counts of actual objective, gradient and Hessian-vector-product
    evaluations (nfev, njev, nhvp; memoized repeats are not counted). hessp_used records whether
    HVPs were passed to scipy, since use_hessp: null resolves per method. Results written before
    HVP support lack nhvp and hessp_used; readers should default them to 0 and false.
    """
    return {
        **optimizer_spec,
        "success": bool(result.success),
        "status": int(result.status),
        "message": str(result.message),
        "gtol_used": gtol,
        "nit": int(getattr(result, "nit", -1)),
        "nfev": int(problem.nfev),
        "njev": int(problem.njev),
        "nhvp": int(getattr(problem, "nhvp", 0)),
        "hessp_used": bool(getattr(result, "hessp_used", False)),
    }


def run_job(spec: dict[str, Any], job: dict[str, Any], check_gradient: bool) -> None:
    """Run one optimization job and write its outputs."""
    from mpi4py import MPI

    rank = MPI.COMM_WORLD.Get_rank()
    if spec["target"] == "ic-field" and MPI.COMM_WORLD.Get_size() > 1:
        raise RuntimeError(
            "The ic-field target is serial only: scipy treats the rank-local initial state as the "
            "whole optimization vector. Run it with 1 MPI rank, or use the ic-params target."
        )
    job_dir = job["job_dir"]
    if rank == 0:
        job_dir.mkdir(parents=True, exist_ok=True)
        job_spec = {key: value for key, value in spec.items() if not key.startswith("_")}
        job_spec.update({
            "source_cfg": spec["_source_path"],
            "job_name": job["name"],
            "truth_run_dirs": [str(run["run_dir"]) for run in job["truth_runs"]],
            "loss": job["loss"],
            "schedule": job["schedule"],
        })
        dump_yaml(to_builtin(job_spec), job_dir / "optimize.cfg")
    MPI.COMM_WORLD.barrier()

    root_print(f"Job: {describe_job(job)}")
    state = Job(spec, job)
    problem, names, resolved = state.build_problem()

    if check_gradient or spec["optimizer"]["check_gradient"]:
        run_taylor_test(problem, job_dir)

    report = initial_gradient_report(problem, names, state.history_networks)
    if report["grad_max"] == 0.0:
        raise RuntimeError(ZERO_GRADIENT_MESSAGE.format(loss=report["loss"]))

    history = History(names, problem=problem, networks=state.history_networks)
    # record the checkpoint mode actually used (null in the spec resolves per timestepper)
    optimizer_spec = {**spec["optimizer"], "checkpoint": state.optimizer.checkpoint}
    gtol = optimizer_gtol(optimizer_spec, report)
    # wall time of the optimizer loop alone (excluding setup, the gradient report and output), so
    # first- and second-order methods can be compared by cost as well as by evaluation counts
    start_time = time.perf_counter()
    x_opt, result = state.optimizer.optimize(
        None,
        method=optimizer_spec["method"],
        gtol=gtol,
        ftol=float(optimizer_spec["ftol"]),
        maxiter=int(optimizer_spec["maxiter"]),
        callback=history,
        return_result=True,
        problem=problem,
        use_hessp=optimizer_spec["use_hessp"],
        use_bounds=bool(optimizer_spec["use_bounds"]),
        xtol=None if optimizer_spec["xtol"] is None else float(optimizer_spec["xtol"]),
    )
    optimize_seconds = time.perf_counter() - start_time
    initial_loss = history.rows[0]["loss"] if history.rows else float("nan")
    final_loss = float(result.fun)
    root_print(f"  finished: {result.message} loss {initial_loss:.6e} -> {final_loss:.6e} after {int(getattr(result, 'nit', -1))} iteration(s)")
    root_print(f"  evaluations: nfev={problem.nfev} njev={problem.njev} nhvp={problem.nhvp} (method {optimizer_spec['method']})")
    if int(getattr(result, "nit", 0)) == 0:
        root_print(
            "  warning: the optimizer stopped without taking a step; see initial_gradient in "
            "result.yaml, and consider a tighter gtol or optimizer.tolerance: relative"
        )

    summary: dict[str, Any] = {
        "created_at": timestamp_utc(),
        "job_name": job["name"],
        "target": spec["target"],
        "loss": job["loss"],
        "loss_label": job["loss_label"],
        "truth_runs": [run["run_name"] for run in job["truth_runs"]],
        "truth_run_dirs": [str(run["run_dir"]) for run in job["truth_runs"]],
        "window": spec["window"],
        "schedule": job["schedule"],
        "normalize": spec["normalize"],
        "optimizer": optimizer_summary(optimizer_spec, result, problem, gtol),
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "optimize_seconds": optimize_seconds,
        "initial_gradient": report,
        "mpi_world_size": MPI.COMM_WORLD.Get_size(),
    }

    optimal_parameters = deep_copy_parameters(state.parameters)
    if names is not None:
        initial_values = {name: resolved[name]["initial"] for name in names}
        optimal_values = {name: float(value) for name, value in zip(names, x_opt[:len(names)], strict=True)}
        summary["parameters"] = {
            name: {
                "initial": initial_values[name],
                "optimal": optimal_values[name],
                "free": resolved[name]["free"],
            }
            for name in names
        }
        truths = true_values(job, names)
        if truths is not None:
            for name in truths:
                entry = summary["parameters"][name]
                entry["true"] = truths[name]
                entry["abs_error"] = abs(entry["optimal"] - truths[name])
                entry["rel_error"] = entry["abs_error"] / abs(truths[name]) if truths[name] != 0 else float("nan")
                entry["initial_abs_error"] = abs(entry["initial"] - truths[name])
        for name, value in optimal_values.items():
            set_by_dotted_path(optimal_parameters, name, value)
        initial_parameters = deep_copy_parameters(state.parameters)
        for name, value in initial_values.items():
            set_by_dotted_path(initial_parameters, name, value)
        if state.layout:
            summary["networks"] = write_network_weights(state, x_opt[len(names):], job_dir,
                                                        initial_parameters, optimal_parameters)
    else:
        # ic-field: write the optimized initial state, and record which IC parameters seeded the guess
        from dimswe.numpy_helpers import set_mixed_function_from_flattened_array
        from workflows.opt_helpers import OPTIMAL_IC_NAME, save_state

        summary["initial_guess_parameters"] = {name: resolved[name]["initial"] for name in resolved}
        x0_opt, _, _ = state.model.get_x_var(OPTIMAL_IC_NAME)
        set_mixed_function_from_flattened_array(x0_opt, x_opt)
        save_state(job_dir / "optimal_ic.h5", state.mesh, x0_opt, OPTIMAL_IC_NAME)
        save_state(job_dir / "initial_guess_ic.h5", state.mesh, state.initial_guess_state, OPTIMAL_IC_NAME)
        summary["optimal_ic"] = str(job_dir / "optimal_ic.h5")
        summary["initial_guess_ic"] = str(job_dir / "initial_guess_ic.h5")
        initial_parameters = deep_copy_parameters(state.parameters)
        for name in resolved:
            set_by_dotted_path(initial_parameters, name, resolved[name]["initial"])

    # the trained model relative to the truth cfg, which validate.py applies again
    summary["model_changes"] = spec.get("model_changes") or {"overrides": {}, "blocks": {}}

    if rank == 0:
        write_csv(job_dir / "history.csv", history.rows)
        dump_yaml(to_builtin(optimal_parameters), job_dir / "optimal.cfg")
        dump_yaml(to_builtin(initial_parameters), job_dir / "initial_guess.cfg")
        dump_yaml(to_builtin(summary), job_dir / "result.yaml")
    MPI.COMM_WORLD.barrier()


def write_network_weights(state: Job, optimal_weights: Any, job_dir: Path,
                          initial_parameters: dict[str, Any], optimal_parameters: dict[str, Any]) -> dict[str, Any]:
    """Write a job's initial and optimal network weights and point the cfgs at them.

    Each network's weights go to weights/{initial,optimal}__<block>.npz (with the network
    configuration, as dimswe.ml.networks.save_params writes them); initial_guess.cfg and
    optimal.cfg get the matching <block>.weights_file. Returns the networks section of
    result.yaml: per block the number of weights, whether they were trained, the two files and
    the norms of the weights and of their change.
    """
    import numpy as np

    from workflows.learned import save_weights, weight_file_paths

    optimal_weights = np.asarray(optimal_weights, dtype=float)
    paths = weight_file_paths(job_dir, [entry["block"] for entry in state.layout])
    save_weights(state.layout, state.initial_weights, {block: files["initial"] for block, files in paths.items()})
    save_weights(state.layout, optimal_weights, {block: files["optimal"] for block, files in paths.items()})
    networks = {}
    for entry in state.layout:
        block = entry["block"]
        piece = slice(entry["offset"], entry["offset"] + entry["size"])
        initial_parameters[block]["weights_file"] = paths[block]["initial"]
        optimal_parameters[block]["weights_file"] = paths[block]["optimal"]
        networks[block] = {
            "n_params": entry["size"],
            "free": state.networks[block]["free"],
            "scale": state.networks[block]["scale"],
            "initial_weights_file": paths[block]["initial"],
            "optimal_weights_file": paths[block]["optimal"],
            "initial_norm": float(np.linalg.norm(state.initial_weights[piece])),
            "optimal_norm": float(np.linalg.norm(optimal_weights[piece])),
            "change_norm": float(np.linalg.norm(optimal_weights[piece] - state.initial_weights[piece])),
        }
        root_print(f"  {block}: {entry['size']} weights, |theta - theta0| = {networks[block]['change_norm']:.3e}")
    return networks


def load_steady_spec(path: Path) -> dict[str, Any]:
    """Load and default a steady-state spec (elliptic truth runs; see workflows/steady_state.py)."""
    from workflows.steady_state import validate_steady_spec

    spec = load_yaml(path)
    spec["_source_path"] = str(path)
    spec.setdefault("optimization_name", path.stem)
    spec.setdefault("overrides", {})
    spec["optimizer"] = {**DEFAULT_OPTIMIZER, **(spec.get("optimizer") or {})}
    spec["truth"] = {"mode": "per-run", **(spec.get("truth") or {})}
    validate_steady_spec(spec)
    return spec


def is_steady_state_spec(spec_path: Path) -> tuple[bool, list[dict[str, Any]]]:
    """Resolve the truth runs and tell whether they are time-invariant (elliptic) runs.

    Time-invariant truth runs route the optimization to workflows/steady_state.py (one truth
    solve, no time window). Mixing elliptic and time-dependent truth runs is an error.
    """
    from workflows.steady_state import is_time_invariant_cfg

    raw = load_yaml(spec_path)
    truth_runs = resolve_truth_runs(raw.get("truth") or {}, spec_path.parent)
    kinds = {is_time_invariant_cfg(run["parameters"]) for run in truth_runs}
    if len(kinds) > 1:
        raise ValueError("truth runs mix time-invariant (elliptic) and time-dependent models")
    return kinds.pop(), truth_runs


def main() -> None:
    """Validate the spec, plan jobs, and run each optimization.

    Elliptic truth runs are optimized as steady-state problems (workflows/steady_state.py);
    everything else goes through the time-dependent path below.
    """
    args = parse_args()
    spec_path = resolve_path(args.optimize_cfg)
    steady, truth_runs = is_steady_state_spec(spec_path)
    if steady:
        from workflows.steady_state import plan_steady_jobs, run_steady_job

        spec = load_steady_spec(spec_path)
        run_one = run_steady_job
        output_root = resolve_runs_root(spec.get("output_root", "runs/optimizations"))
        output_dir = output_root / spec["optimization_name"]
        jobs = plan_steady_jobs(spec, truth_runs, output_dir)
    else:
        spec = load_spec(spec_path)
        run_one = run_job
        output_root = resolve_runs_root(spec.get("output_root", "runs/optimizations"))
        output_dir = output_root / spec["optimization_name"]
        jobs = plan_jobs(spec, truth_runs, output_dir)
    if args.only:
        jobs = [job for job in jobs if any(token in job["name"] for token in args.only)]

    root_print(f"Optimization '{spec['optimization_name']}' target={spec['target']}"
               f"{' (steady state)' if steady else ''} -> {output_dir}")
    for job in jobs:
        root_print(f"  planned {describe_job(job) if not steady else job['name']}")
    if args.dry_run:
        return

    from mpi4py import MPI

    failures = []
    for job in jobs:
        if args.skip_existing and (job["job_dir"] / "result.yaml").exists():
            root_print(f"Skipping existing job {job['name']}")
            continue
        try:
            run_one(spec, job, args.check_gradient)
        except Exception as exc:  # pragma: no cover - defensive error reporting
            error_text = f"{type(exc).__name__}: {exc}"
            # the job summary below only carries the message, so print the full traceback from the
            # failing rank (not root_print: the root rank may not be the one that failed)
            print(f"[rank {MPI.COMM_WORLD.Get_rank()}] job {job['name']} failed:\n{traceback.format_exc()}", flush=True)
        else:
            error_text = None
        errors = [text for text in MPI.COMM_WORLD.allgather(error_text) if text]
        if errors:
            failures.append((job["name"], errors[0]))
            root_print(f"Job failed: {job['name']}: {errors[0]}")
    if failures:
        raise RuntimeError(f"{len(failures)} optimization job(s) failed: {failures}")


if __name__ == "__main__":
    main()
