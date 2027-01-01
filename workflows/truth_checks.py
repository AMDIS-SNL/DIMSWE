"""Checks that truth runs can be used by the model being trained (pure Python, no Firedrake).

Two mistakes used to go unnoticed and give wrong results without an error:

- **A model with other state variables than the truth.** Truth states are copied onto the model component
  by component, in order (``opt_helpers.copy_function_data``). A curl-form truth ``(v, h, S, ...)`` has as many
  components as a Lie-Poisson model ``(m, h, S, ...)``, so its velocity would be interpolated into the momentum.
  In the same way a buoyancy density ``S`` would be read as an entropy density ``Eta``.
  ``check_state_variables`` compares the variable names.
- **A joint optimization over truth runs of different models.** ``truth.mode: joint`` builds one model, from the
  first truth run. ``check_joint_parameters`` compares the cfgs. The data that come from the initial condition
  (topography, Coriolis parameter, constants) are compared once the model exists, by
  ``opt_helpers.check_joint_initial_conditions``.

``truth.mode: joint-models`` has a model per run, so these may differ. Its runs share the network weights, which must mean the
same in all of them (``check_joint_networks``).

The checks in this module run when the jobs are planned, so ``optimize_params.py --dry-run`` reports them too.
"""

from __future__ import annotations

from typing import Any

from workflows.common import deep_copy_parameters, root_print, set_by_dotted_path
from workflows.learned import (
    BLACK_BOX_BLOCK,
    HAMILTONIAN_BLOCK,
    LEARNED_HAMILTONIAN_SUFFIX,
    METRIC_BLOCK,
    PHYSICS_BLOCK,
    active_learned_blocks,
    apply_model_changes,
    coefficient_sections,
    network_settings,
)

# Momentum variable of each Poisson bracket of the metriplectic model (dimswe.variables).
MOMENTUM_VARIABLES = {"cf": "v", "lp": "m"}
# Thermodynamic density of model.thermo_variable (mirrors dimswe.moist_thermodynamics.THERMO_VARIABLES;
# tests/unit/test_truth_checks.py compares the resulting names with the models' own).
THERMO_VARIABLES = {"buoyancy": "S", "entropy": "Eta"}
# Top-level cfg sections that do not change the model (physical_scales are the units of the plots). The initial
# conditions may differ between joint runs; what the model takes from them is checked by
# opt_helpers.check_joint_initial_conditions.
NON_MODEL_SECTIONS = ("output", "plot", "physical_scales", "initial-conditions")
# Blocks of optional components, which the model ignores unless they are active (coefficient_sections). Blocks
# with a treat_as_coeffs flag are recognized as well, such as hyperviscosity.
OPTIONAL_BLOCKS = (HAMILTONIAN_BLOCK, METRIC_BLOCK, PHYSICS_BLOCK, BLACK_BOX_BLOCK, "threewayphysics", "thermoviscousmetric", "wavespeedmetric",
                   "hyperthermoviscousmetric")

_MISSING = object()


def effective_parameters(truth_parameters: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    """Return the cfg of the model a spec optimizes: the truth cfg with its model_changes and overrides."""
    parameters = deep_copy_parameters(apply_model_changes(truth_parameters, spec.get("model_changes")))
    for path, value in (spec.get("overrides") or {}).items():
        set_by_dotted_path(parameters, path, value)
    return parameters


def state_variables(parameters: dict[str, Any]) -> list[str] | None:
    """Return the names of a cfg's prognostic variables, in state-vector order.

    This gives ``model.get_x_var_list()`` without building the model.

    Args:
        parameters: the nested cfg dict.

    Returns:
        The names for the shallow-water models (``advdens-cf-h1`` and ``metriplectic``); None for other models.
    """
    model = parameters.get("model") or {}
    hamiltonian = str(model.get("hamiltonian", "")).removesuffix(LEARNED_HAMILTONIAN_SUFFIX)
    tracers = list(model.get("tracer_names") or [])
    moisture = ["Qv", "Qc", "Qr"] if hamiltonian == "mtswe" else []
    if model.get("type") == "advdens-cf-h1":
        return ["v", "h", "S"] + tracers + moisture + list(model.get("dg_tracer_names") or [])
    if model.get("type") != "metriplectic":
        return None
    momentum = MOMENTUM_VARIABLES.get(model.get("poisson_bracket"))
    thermo = THERMO_VARIABLES.get(model.get("thermo_variable", "buoyancy"))
    if momentum is None or thermo is None:
        return None  # an invalid cfg: the model itself reports it
    # in entropy form the vapour is an active density, which comes before the tracers
    active = moisture[:1] if thermo == "Eta" else []
    return [momentum, "h", thermo] + active + tracers + moisture[len(active):]


def check_state_variables(truth_parameters: dict[str, Any], model_parameters: dict[str, Any], context: str) -> None:
    """Raise if the trained model's state variables are not the truth run's, in the same order.

    Args:
        truth_parameters: the truth run's cfg.
        model_parameters: the cfg of the model that reads the truth states.
        context: what is being set up, for the error message.

    Raises:
        ValueError: the state variables or, for models without known names, the model types differ.
    """
    truth_type = (truth_parameters.get("model") or {}).get("type")
    model_type = (model_parameters.get("model") or {}).get("type")
    truth_names, model_names = state_variables(truth_parameters), state_variables(model_parameters)
    if truth_names is None or model_names is None:
        if truth_type != model_type:
            raise ValueError(f"{context}: the truth run's model.type is {truth_type!r}, but the trained model's is "
                             f"{model_type!r}, so the truth states cannot be used as its states")
        return
    if truth_names != model_names:
        raise ValueError(
            f"{context}: the truth run's state is ({', '.join(truth_names)}), but the trained model's is "
            f"({', '.join(model_names)}). Truth states are copied component by component, so different variables "
            "would be mixed up. Use truth runs with the trained model's variables (model.type, "
            "model.poisson_bracket, model.thermo_variable, model.hamiltonian and the tracers set them)"
        )


def check_time_step(model_parameters: dict[str, Any], context: str) -> None:
    """Raise if the trained model would compute its own time step.

    The optimizer steps with ``timestepping.dt``, from one saved truth output to the next. Truth cfgs come with
    the step their run took, as ``dt_type: direct`` (``common.with_time_step_taken``), so only model_changes or
    overrides can ask for ``dt_type: cfl``.

    Args:
        model_parameters: the cfg of the trained model.
        context: what is being set up, for the error message.

    Raises:
        ValueError: ``timestepping.dt_type`` is ``cfl``.
    """
    if (model_parameters.get("timestepping") or {}).get("dt_type") == "cfl":
        raise ValueError(f"{context}: timestepping.dt_type: cfl cannot be set in model_changes or overrides. An "
                         "optimization takes the truth run's time step, so that its states are at the times of the outputs")


def flatten_parameters(parameters: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Return a nested cfg as {dotted path: value}; an empty mapping is a value of its own."""
    flat: dict[str, Any] = {}
    for key, value in parameters.items():
        path = f"{prefix}{key}"
        if isinstance(value, dict) and value:
            flat.update(flatten_parameters(value, f"{path}."))
        else:
            flat[path] = value
    return flat


def ignored_sections(parameters: dict[str, Any]) -> set[str]:
    """Return the top-level sections of a cfg that its model does not depend on.

    These are the sections in ``NON_MODEL_SECTIONS``, and the blocks of components the model does not
    use, such as a truth run's ``threewayphysics`` when ``neuralthreewayphysics`` replaces it.
    """
    active = coefficient_sections(parameters)
    inactive = {name for name, section in parameters.items()
                if name not in active and isinstance(section, dict)
                and (name in OPTIONAL_BLOCKS or "treat_as_coeffs" in section)}
    return set(NON_MODEL_SECTIONS) | inactive


def set_by_spec(parameter_specs: dict[str, dict[str, Any]]) -> set[str]:
    """Return the parameters whose value comes from the spec, not from the truth cfg.

    Free parameters are optimized, and fixed ones with a value are held at it. A fixed parameter without a value
    keeps the truth's, so the joint runs must agree on it.
    """
    return {path for path, entry in parameter_specs.items() if not entry["fixed"] or entry["initial"] is not None}


def model_differences(spec: dict[str, Any], first: dict[str, Any], second: dict[str, Any]) -> list[str]:
    """Return the settings in which the models trained on two truth runs differ, as 'path (value and value)'.

    Compares the cfgs with the spec's model_changes and overrides. Left out are the initial conditions, output, plot and unit
    settings, blocks that neither model uses, and parameters that the spec sets (``set_by_spec``).
    """
    reference, parameters = (effective_parameters(run["parameters"], spec) for run in (first, second))
    flat_reference, flat = flatten_parameters(reference), flatten_parameters(parameters)
    given = set_by_spec(spec["parameters"])
    ignored = ignored_sections(reference) & ignored_sections(parameters)
    differences = []
    for path in sorted(set(flat) | set(flat_reference)):
        keys = path.split(".")
        if keys[0] in ignored or path in given or keys[-1] == "treat_as_coeffs":
            continue
        one, other = flat_reference.get(path, _MISSING), flat.get(path, _MISSING)
        if one is _MISSING or other is _MISSING or one != other:
            differences.append(f"{path} ({_show(one)} and {_show(other)})")
    return differences


def check_joint_parameters(spec: dict[str, Any], truth_runs: list[dict[str, Any]]) -> None:
    """Raise if jointly optimized truth runs would need different models.

    A joint job builds one model from the first run's cfg. The cfgs, with the spec's model_changes and overrides,
    may differ only in the initial conditions, in output, plot and unit settings, in blocks the model does not use, and
    in parameters the spec sets (``set_by_spec``).

    Args:
        spec: a loaded optimization spec.
        truth_runs: the runs of one joint job, as from ``common.resolve_truth_runs``.

    Raises:
        ValueError: names the first run that differs, and every setting that does.
    """
    for run in truth_runs[1:]:
        differences = model_differences(spec, truth_runs[0], run)
        if differences:
            raise ValueError(
                f"Joint optimization builds one model for all truth runs, but '{truth_runs[0]['run_name']}' and "
                f"'{run['run_name']}' differ in {', '.join(differences)}. Use runs that share these settings, "
                "optimize or fix them in the spec's parameters, set them in model_changes, or use truth.mode: joint-models "
                "(a model for each run) or per-run"
            )


def check_joint_networks(spec: dict[str, Any], truth_runs: list[dict[str, Any]]) -> None:
    """Raise if the models of a joint-models job have different networks, since they share the weights.

    The whole settings of each network must agree, with the initial weights (``seed``, ``weights_file``) and the scales,
    except parameters that the spec sets. Other differences between the models are allowed and printed.

    Args:
        spec: a loaded optimization spec.
        truth_runs: the runs of the job.

    Raises:
        ValueError: names the first run that differs, and what differs.
    """
    reference = effective_parameters(truth_runs[0]["parameters"], spec)
    blocks = active_learned_blocks(reference)
    given = set_by_spec(spec["parameters"])
    for run in truth_runs[1:]:
        names = f"'{truth_runs[0]['run_name']}' and '{run['run_name']}'"
        parameters = effective_parameters(run["parameters"], spec)
        others = active_learned_blocks(parameters)
        if others != blocks:
            raise ValueError(f"The models of {names} have different learned components, {blocks} and {others}; set them in "
                             "model_changes")
        for block in blocks:
            first, other = network_settings(reference, block), network_settings(parameters, block)
            different = sorted(key for key in {*first, *other}
                               if first.get(key) != other.get(key) and f"{block}.{key}" not in given and key != "treat_as_coeffs")
            if different:
                raise ValueError(f"The models of {names} share the weights of {block}, but its settings {different} differ; set the "
                                 "block in model_changes")
        differences = model_differences(spec, truth_runs[0], run)
        if differences:
            root_print(f"  the models of {names} also differ in {', '.join(differences)}")


def _show(value: Any) -> str:
    """Return a cfg value for an error message."""
    return "not set" if value is _MISSING else repr(value)
