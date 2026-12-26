"""Build data blocks and loss objectives for the optimization workflow.

The three loss types differ in how often the model output is compared with the truth:

- ``final``: integrate over the whole training window and compare once, at its end.
- ``windowed``: split the window into blocks of ``window_steps`` steps. Each block starts from the
  truth state at its start and is compared at its end, so errors cannot build up across windows.
- ``trajectory``: integrate over the whole window from one start state and compare every
  ``obs_every`` steps (``obs_every`` equal to the output frequency compares at every truth output).

All of them use dimswe.optimize_common.ObservationL2Objective; the schedule
(workflows.common.build_observation_schedule) decides the blocks and observation steps.

What is compared is a second choice, the same for every type. By default all variables count, each
relative to its own size in the truth (``normalize``). A loss can instead have

- ``variables``: the variables that count; the others are treated as not observed;
- ``weights``: the factor of each variable's squared error, given instead of computed;
- ``norm: energy``: the energy norm for momentum or velocity, ``h`` and ``S`` (``energy_form``).

``check_loss_options`` and ``loss_weighting`` need only Python.
"""

from __future__ import annotations

import math
from typing import Any

# default coefficient of the buoyancy variance in the energy norm; above 1/4 the norm is positive definite
DEFAULT_CASIMIR = 1.0


def check_loss_options(loss: dict[str, Any], names: list[str] | None) -> None:
    """Check what a loss compares (variables, weights, norm) against the model's state variables.

    Args:
        loss: the loss specification.
        names: the state variables in order (workflows.truth_checks.state_variables), or None for models whose
            names are not known without building them; then only these options' own consistency is checked.

    Raises:
        ValueError: unknown or repeated variables, weights that do not fit them, or an energy norm that is not
            defined for the state or not positive.
    """
    variables, weights, norm = loss.get("variables"), loss.get("weights"), loss.get("norm", "L2")
    if norm not in ("L2", "energy"):
        raise ValueError(f"loss norm must be L2 or energy, not {norm!r}")
    if variables is not None:
        if not isinstance(variables, list) or not variables or len(set(variables)) != len(variables):
            raise ValueError(f"loss variables must be a list of different state variables, got {variables!r}")
        if names is not None and set(variables) - set(names):
            raise ValueError(f"loss variables {sorted(set(variables) - set(names))} are not in the state ({', '.join(names)})")
    counted = variables if variables is not None else names
    if weights is not None:
        if norm == "energy":
            raise ValueError("a loss takes either weights or norm: energy, not both")
        if not isinstance(weights, dict) or not weights:
            raise ValueError(f"loss weights must map state variables to numbers, got {weights!r}")
        if counted is not None and set(weights) != set(counted):
            raise ValueError(f"loss weights must be given for exactly the variables that count ({', '.join(counted)}), "
                             f"got {', '.join(weights)}")
        values = [float(value) for value in weights.values()]
        if min(values) < 0 or max(values) == 0 or not all(math.isfinite(value) for value in values):
            raise ValueError(f"loss weights must be nonnegative and not all zero, got {weights!r}")
    if "casimir" in loss and norm != "energy":
        raise ValueError("casimir belongs to norm: energy")
    if norm == "energy":
        if not float(loss.get("casimir", DEFAULT_CASIMIR)) > 0.25:
            raise ValueError("the energy norm is positive only with casimir > 1/4")
        if counted is not None and (not {"h", "S"} <= set(counted) or not {"v", "m"} & set(counted)):
            raise ValueError("norm: energy needs velocity or momentum, h and S among the variables that count, got "
                             + ", ".join(counted))


def energy_form(names: list[str], casimir: float) -> tuple[dict[str, float], dict[tuple[str, str], float]]:
    """Return the energy norm of the thermal shallow-water models as (weights, couplings).

    The energy ``½ ∫ h v·v + hS`` has no definite second variation: it is ``½ ∫ δv·δv + δh δS`` about rest (``h = S = 1``
    in model units). Adding conserved functionals of the buoyancy ``s = S/h`` (Casimirs) makes it one that does. With
    ``δs = δS − δh`` the norm is the integral of::

        ½ (δv·δv + δh² + δh δs + c δs²) = ½ (δv·δv + c δh² + c δS² + (1 − 2c) δh δS)

    which is positive definite for ``c > 1/4``. The momentum ``m = hv`` takes the place of ``v`` in the Lie-Poisson
    models, since the two perturbations agree about rest.

    Args:
        names: the state variables.
        casimir: the coefficient ``c``.

    Returns:
        ({variable: weight}, {("h", "S"): coupling}) as ObservationL2Objective takes them.
    """
    motion = "v" if "v" in names else "m"
    return {motion: 1.0, "h": casimir, "S": casimir}, {("h", "S"): 0.5 * (1.0 - 2.0 * casimir)}


def loss_weighting(
    loss: dict[str, Any], names: list[str], sizes: dict[str, float] | None, energy_size: float | None = None
) -> tuple[dict[str, float] | None, dict[tuple[str, str], float]]:
    """Return the weights and couplings of a loss's quadratic form, as ObservationL2Objective takes them.

    Args:
        loss: the loss specification (checked with check_loss_options).
        names: the state variables.
        sizes: {variable: 1/size²} from the truth, or None without normalization.
        energy_size: 1/size² of the truth's perturbation in the energy norm (norm: energy with normalization).

    Returns:
        ({variable: weight} of every state variable, or None for the plain unweighted loss; {(a, b): coupling}).
    """
    if loss.get("weights") is None and loss.get("variables") is None and loss.get("norm", "L2") == "L2":
        return sizes, {}
    counted = loss.get("variables") or names
    if loss.get("weights") is not None:
        weights = {name: float(value) for name, value in loss["weights"].items()}
    else:
        weights = {name: 1.0 if sizes is None else sizes[name] for name in counted}
    couplings = {}
    if loss.get("norm") == "energy":
        diagonal, couplings = energy_form(names, float(loss.get("casimir", DEFAULT_CASIMIR)))
        factor = 1.0 if energy_size is None else energy_size
        weights.update({name: factor * value for name, value in diagonal.items()})
        couplings = {pair: factor * value for pair, value in couplings.items()}
    return {name: weights.get(name, 0.0) for name in names}, couplings


def needed_output_indices(schedule: dict[str, Any]) -> list[int]:
    """Return every truth output index needed by a schedule (block starts and observations)."""
    indices = set(schedule["block_start_indices"])
    for block in schedule["block_obs_indices"]:
        indices.update(block)
    return sorted(indices)


def build_data_blocks(
    schedule: dict[str, Any],
    truth_states_per_run: list[dict[int, list[Any]]],
    start_times_per_run: list[list[float]],
) -> tuple[list[list[list[Any]]], list[list[Any]]]:
    """Assemble data blocks and block start times for ObservationL2Objective.

    truth_states_per_run[r] maps a truth output index to an [x, None] state for truth run r, and
    start_times_per_run[r][k] is the model time at the start of block k of run r. Blocks from all
    truth runs are concatenated, so a joint optimization sums the loss over all of them.
    """
    from firedrake import Constant

    data_blocks = []
    t_blocks = []
    for states, start_times in zip(truth_states_per_run, start_times_per_run, strict=True):
        for block_start, obs_indices, start_time in zip(
            schedule["block_start_indices"], schedule["block_obs_indices"], start_times, strict=True
        ):
            data_blocks.append([states[block_start]] + [states[index] for index in obs_indices])
            t_blocks.append([Constant(start_time)])
    return data_blocks, t_blocks


def build_objective(
    model: Any,
    schedule: dict[str, Any],
    data_blocks: list[list[list[Any]]],
    t_blocks: list[list[Any]],
    normalize: bool,
    loss: dict[str, Any] | None = None,
) -> Any:
    """Create the ObservationL2Objective for a schedule.

    With normalize enabled, each variable is weighted by 1/max||truth||^2 over the observed truth
    states, and the loss is averaged over all observations, so different variables and different
    loss types give losses of comparable size. The energy norm is divided as a whole by the largest energy
    norm of the truth's deviation from its domain means. Given weights are used as they are; the average over the
    observations remains.

    Args:
        loss: the loss specification with what is compared (variables, weights, norm); None: all variables.
    """
    from dimswe.optimize_common import ObservationL2Objective
    from workflows.opt_helpers import energy_norm_weight, variable_weights

    loss = loss or {}
    names = list(model.get_x_var_list())
    check_loss_options(loss, names)
    sizes = energy_size = None
    loss_scale = 1.0
    if normalize:
        observed = [state for block in data_blocks for state in block[1:]]
        sizes = variable_weights(model, observed)
        if loss.get("norm") == "energy":
            energy_size = energy_norm_weight(model, observed, float(loss.get("casimir", DEFAULT_CASIMIR)))
        loss_scale = 1.0 / len(observed)
    var_weights, var_couplings = loss_weighting(loss, names, sizes, energy_size)
    return ObservationL2Objective(
        data_blocks,
        t_blocks,
        schedule["block_steps"],
        schedule["obs_steps"],
        model.spaces.dx,
        var_weights=var_weights,
        loss_scale=loss_scale,
        var_couplings=var_couplings,
    )
