"""Pretrain a learned component offline, by regression on states of truth runs.

A cheap warm start before the PDE-constrained optimization (plans/jax-nn-plan.md section 6): the
network is fitted, pointwise at the quadrature points the model evaluates it at, to the analytic
part it replaces, so a fully learned component starts close to the analytic model:

- ``neural_hamiltonian`` (architecture ``mlp`` or ``icnn``): the learned density e_theta(h, S[, b])
  against the analytic internal (hS/2) or potential (hS/2 + S b) energy density, and, weighted
  by ``derivative_weight``, its h and S derivatives against the analytic ones (the learned parts
  of B_h and B_S, which drive the dynamics). Never the kinetic energy. A ``residual`` network
  already starts at the analytic energy, so it is rejected.
- ``neuralthreewayphysics`` (mode ``rates``): the condensation, evaporation and autoconversion
  rates against the analytic rates of one threewayphysics Newton step (before the caps), with ``k_r``,
  ``q_p`` from ``reference_rates`` (default: the block's values) and the model's ``thermodynamics``.
  With ``target: truth`` they are fitted to what the physics of the truth run did instead, see below.

- ``blackboxphysics``: the four free sources, only with ``target: truth``.

``target: truth`` (moist physics only) is the better start for training on the truth run:

- **States:** those the physics stage sees, one step's dynamics and limiters after each saved state
  (workflows/physics_stage.py), instead of the saved states.
- **Rates:** what the truth's physics stage did with them, whatever physics that is, instead of the fast limit's rates.
- **Compared:** the net phase change ``C - E`` and the autoconversion after the caps, projected onto the space of the water
  variables, as the model applies them. Condensation and evaporation are not compared separately. Where there is no
  cloud, evaporation has no effect, but in dry air it would be the largest rate by far, and rain would hardly
  count next to it. Each of the two terms is divided by the mean square of the truth's, so its root is a relative error.
  For ``blackboxphysics`` the terms are the four sources of ``S``, ``Qv``, ``Qc`` and ``Qr``, in the same way.

With ``target_changes`` (as ``model_changes``, applied to the truth cfg) the physics stage is that of the changed model
instead: from the same saved states, its step and its physics. With ``threewayphysics`` in place of the truth's physics this is a
start that knows the fast limit's formula and the truth's saved states, but not the truth's rates, for training on
observations.

Each term of the other fits is nondimensionalized (energies by g H0^2, h derivatives by g H0, S derivatives by H0,
rates by rate_scale), and the mean squared misfit over all points is minimized with
scipy.optimize.minimize (L-BFGS-B) on JAX gradients. Every rank gathers all points and runs the
same fit; rank 0 writes the outputs.

Spec::

    pretrain_name: tswe-energy-mlp
    truth: {manifest: ../generated/truth-tswe-nn/manifest.yaml}   # and/or runs: [...]
    outputs: null               # truth output indices to use (default: all)
    model_changes: {...}        # as in the optimization spec: the model with the learned block
    block: neural_hamiltonian   # or neuralthreewayphysics, blackboxphysics
    target: analytic            # or truth (physics only): what to fit
    target_changes: {...}       # target truth only: the model whose physics stage is fitted, as changes of the truth cfg
    derivative_weight: 1.0      # Hamiltonian only
    reference_rates: {}         # physics with target analytic: k_r, q_p of the target rates
    optimizer: {maxiter: 500, gtol: 1.0e-10, ftol: 2.2e-9}
    output_root: runs/pretrain

Outputs, under <output_root>/<pretrain_name>/: ``weights.npz`` (use it as the block's
weights_file) and ``pretrain.yaml`` (points, initial and final loss per term, optimizer status; with ``target: truth``
also ``relative_errors``).

Usage: bash workflows/pretrain_nn.sh <mpi-ranks> <pretrain.cfg>
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from workflows.common import (  # noqa: E402
    dump_yaml,
    load_yaml,
    resolve_path,
    resolve_runs_root,
    resolve_truth_runs,
    root_print,
    timestamp_utc,
    to_builtin,
)
from workflows.learned import (  # noqa: E402
    BLACK_BOX_BLOCK,
    HAMILTONIAN_BLOCK,
    PHYSICS_BLOCK,
    active_learned_blocks,
    apply_model_changes,
    normalize_model_changes,
)
from workflows.physics_stage import physics_stage_substeps  # noqa: E402
from workflows.truth_checks import check_state_variables  # noqa: E402

DEFAULT_OPTIMIZER = {"maxiter": 500, "gtol": 1.0e-10, "ftol": 2.220446049250313e-09}  # ftol: scipy's default
TARGETS = ("analytic", "truth")
PRETRAINED_BLOCKS = (HAMILTONIAN_BLOCK, PHYSICS_BLOCK, BLACK_BOX_BLOCK)


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pretrain_cfg", help="Path to the pretraining YAML spec")
    parser.add_argument("--dry-run", action="store_true", help="Validate the spec and print the plan")
    return parser.parse_args()


def load_pretrain_spec(path: Path) -> dict[str, Any]:
    """Load, default and validate a pretraining spec (pure Python)."""
    spec = load_yaml(path)
    allowed = {"pretrain_name", "truth", "outputs", "model_changes", "block", "target", "target_changes", "derivative_weight",
               "reference_rates", "optimizer", "output_root"}
    unknown = set(spec) - allowed
    if unknown:
        raise ValueError(f"unknown pretraining spec keys {sorted(unknown)}; allowed: {sorted(allowed)}")
    spec["_source_path"] = str(path)
    spec.setdefault("pretrain_name", path.stem)
    spec["model_changes"] = normalize_model_changes(spec.get("model_changes"))
    if spec.get("block") not in PRETRAINED_BLOCKS:
        raise ValueError(f"block must be one of {', '.join(PRETRAINED_BLOCKS)}, not {spec.get('block')!r}")
    spec["derivative_weight"] = float(spec.get("derivative_weight", 1.0))
    if spec["derivative_weight"] < 0:
        raise ValueError("derivative_weight must be nonnegative")
    spec["reference_rates"] = dict(spec.get("reference_rates") or {})
    if set(spec["reference_rates"]) - {"k_r", "q_p"}:
        raise ValueError("reference_rates takes k_r and q_p")
    spec.setdefault("target", "analytic")
    if spec["target"] not in TARGETS:
        raise ValueError(f"target must be one of {list(TARGETS)}, not {spec['target']!r}")
    if spec["target"] == "truth" and spec["block"] == HAMILTONIAN_BLOCK:
        raise ValueError(f"target: truth fits the moist physics ({PHYSICS_BLOCK}, {BLACK_BOX_BLOCK}), not {spec['block']}")
    if spec["target"] == "analytic" and spec["block"] == BLACK_BOX_BLOCK:
        raise ValueError(f"{BLACK_BOX_BLOCK} is fitted with target: truth; add target_changes with threewayphysics for the "
                         "fast limit's sources")
    if spec["target"] == "truth" and spec["reference_rates"]:
        raise ValueError("reference_rates are the analytic target's; target: truth takes the rates of the truth runs")
    if spec.get("target_changes") and spec["target"] != "truth":
        raise ValueError("target_changes give the model whose physics stage is fitted; they need target: truth")
    spec["target_changes"] = normalize_model_changes(spec.get("target_changes"))
    spec["optimizer"] = {**DEFAULT_OPTIMIZER, **(spec.get("optimizer") or {})}
    spec.setdefault("outputs", None)   # None: all outputs
    if spec["outputs"] is not None:
        spec["outputs"] = [int(index) for index in spec["outputs"]]
    return spec


def check_block(spec: dict[str, Any], model_parameters: dict[str, Any]) -> None:
    """Check that the block is active and has something to pretrain (pure Python)."""
    block = spec["block"]
    if block not in active_learned_blocks(model_parameters):
        raise ValueError(f"{block} is not active in the truth cfg with model_changes")
    settings = model_parameters[block]
    if block == HAMILTONIAN_BLOCK and model_parameters.get("model", {}).get("thermo_variable") == "entropy":
        raise ValueError("pretraining fits the buoyancy-form energy (h, S); an entropy-form learned Hamiltonian is "
                         "trained from its residual start (architecture: residual) instead")
    if block == HAMILTONIAN_BLOCK and settings.get("architecture", "residual") == "residual":
        raise ValueError("a residual Hamiltonian network already starts at the analytic energy; pretrain an "
                         "mlp or icnn architecture")
    if block == BLACK_BOX_BLOCK and model_parameters.get("model", {}).get("thermo_variable") == "entropy":
        raise ValueError(f"{block} is for models in buoyancy form")
    if block == PHYSICS_BLOCK and model_parameters.get("model", {}).get("thermo_variable") == "entropy":
        raise ValueError("pretraining the learned rates reads the buoyancy-form state (h, S); their features are the same in "
                         "entropy form, so weights pretrained in buoyancy form can be used there")
    if block == PHYSICS_BLOCK and settings.get("mode", "residual") != "rates":
        raise ValueError("a residual physics network already starts at the analytic rates; pretrain mode: rates")
    if block == PHYSICS_BLOCK and spec.get("target", "analytic") == "analytic":
        for name in ("k_r", "q_p"):
            if spec["reference_rates"].get(name, settings.get(name)) is None:
                raise ValueError(f"the target rates need {name}: set reference_rates.{name} or {block}.{name}")


def point_values(model: Any, owner: Any, block: str, state: Any) -> Any:
    """Return the network's features at this rank's quadrature points, shape (npoints, nfeatures).

    Hamiltonian: (h, S[, b]); physics: (qv, qc, qr, s, h, q_sat, b), as the model passes them.
    """
    import numpy as np
    from firedrake import Function

    names = model.get_x_var_list()
    fields = {name: state.subfunctions[k] for k, name in enumerate(names)}
    h, S = fields["h"], fields["S"]
    if block == HAMILTONIAN_BLOCK:
        expressions = [h, S] + ([owner.bottom_topography] if owner.config.learns_topography else [])
    else:
        expressions = physics_expressions(owner, fields)
    columns = []
    for expression in expressions:
        values = Function(owner.point_space.space())
        values.interpolate(expression)
        columns.append(np.asarray(values.dat.data_ro).reshape(-1).copy())
    return np.stack(columns, axis=-1)


def physics_expressions(owner: Any, fields: dict[str, Any]) -> list[Any]:
    """The features (qv, qc, qr, s, h, q_sat, b) of the learned rates in a state, as UFL expressions."""
    h, S = fields["h"], fields["S"]
    s = S / h
    b = owner.hamiltonian.bottom_topography
    # the model's saturation curve at the pointwise ϖ = h/2 + b (the network feature q_sat)
    q_sat = owner.thermodynamics.entropy.qsat(s, h / 2. + b)
    return [fields["Qv"] / h, fields["Qc"] / h, fields["Qr"] / h, s, h, q_sat, b]


def truth_outputs(spec: dict[str, Any], run: dict[str, Any]) -> list[int]:
    """The output indices of a truth run to use: the spec's, or all; checked against what the run saved."""
    stepping = run["parameters"]["timestepping"]
    available = stepping["num_steps"] // run["parameters"]["output"]["output_freq"] + 1
    indices = spec["outputs"] if spec["outputs"] is not None else list(range(available))
    if not indices or max(indices) >= available or min(indices) < 0:
        raise ValueError(f"outputs must lie in [0, {available - 1}] for {run['run_name']}")
    return indices


def stage_parameters(spec: dict[str, Any], run: dict[str, Any]) -> dict[str, Any]:
    """Return the cfg of the model whose physics stage is fitted: the truth's, with the spec's target_changes.

    Raises:
        ValueError: the changed model has other state variables, so that the truth's states are not its own, or its
            physics cannot be separated (physics_stage_substeps).
    """
    parameters = apply_model_changes(run["parameters"], spec.get("target_changes"))
    check_state_variables(run["parameters"], parameters, f"target_changes on {run['run_name']}")
    physics_stage_substeps(parameters)
    return parameters


def gather_points(spec: dict[str, Any], truth_runs: list[dict[str, Any]]) -> tuple[Any, Any, dict[str, Any]]:
    """Load the truth states and return (all points on every rank, the block's owner, model parameters)."""
    import numpy as np
    from mpi4py import MPI

    from workflows.opt_helpers import TRUTH_STATE_NAME, build_model, load_truth_run, truth_states_on_model

    local = []
    owner = None
    model_parameters = None
    for run in truth_runs:
        parameters = apply_model_changes(run["parameters"], spec["model_changes"])
        check_block(spec, parameters)
        # the truth states are copied onto this model by position
        check_state_variables(run["parameters"], parameters, f"pretraining on {run['run_name']}")
        mesh, loaded = load_truth_run(run["checkpoint"], truth_outputs(spec, run))
        model = build_model(parameters, mesh)
        owner = next(o for o in model.dynamics.parameter_owners if getattr(o, "name", None) == spec["block"])
        model_parameters = parameters
        states = truth_states_on_model(model, mesh, loaded[TRUTH_STATE_NAME], prefix="pretrain")
        for state in states.values():
            local.append(point_values(model, owner, spec["block"], state[0]))
    local_points = np.concatenate(local) if local else np.zeros((0, 0))
    points = np.concatenate(MPI.COMM_WORLD.allgather(local_points))
    return points, owner, model_parameters


def physics_stage_points(model: Any, owner: Any, pairs: list[tuple[Any, Any]], dt: float) -> dict[str, Any]:
    """Return what the fit to the truth's physics compares, on this rank, by cell of every state.

    Args:
        model: the model with the learned rates.
        owner: its neuralthreewayphysics or blackboxphysics term.
        pairs: [(before, after)]: states around the truth's physics stage, on the model's mesh and with its variables.
        dt: the time step of the truth run.

    Returns:
        arrays whose first axis runs over all cells of all states:

        - ``points`` (cells, points, features) before the physics;
        - ``changes`` per volume and time: (cells, points, 2), the truth's condensation minus evaporation and its
          production of rain, or for a black box (cells, points, 4), its sources of S, Qv, Qc and Qr;
        - ``weights`` (cells, points), the quadrature weights;
        - ``projector_of`` (cells), the number of each cell's projection onto the water variables' space in
          ``projectors`` (projections, points, points) (workflows/physics_stage.py). On a uniform mesh all cells share one;
        - for a black box on a model with continuous S (H1) ``thermo_nodes`` (cells, points), the number of the node of S at
          each point, different for different states (shared_nodes).
    """
    import numpy as np

    from workflows.physics_stage import cell_layout, shared_nodes, space_projectors, values_by_cell

    black_box = owner.name == BLACK_BOX_BLOCK
    names = model.get_x_var_list()
    space = owner.point_space.space()
    layout = cell_layout(space)
    projectors, weights = space_projectors(pairs[0][0].subfunctions[names.index("Qv")].function_space(), owner.point_space,
                                           layout)
    projector_of = np.arange(len(projectors))
    if len(projectors) and np.allclose(projectors, projectors[:1], rtol=0, atol=1e-12):
        projectors, projector_of = projectors[:1], np.zeros(len(projectors), dtype=int)
    points, changes = [], []
    for before, after in pairs:
        start = {name: before.subfunctions[k] for k, name in enumerate(names)}
        end = {name: after.subfunctions[k] for k, name in enumerate(names)}
        points.append(values_by_cell(space, layout, physics_expressions(owner, start)))
        if black_box:
            changed = [(end[name] - start[name]) / dt for name in owner.output_functions()]
        else:
            changed = [(start["Qv"] - end["Qv"]) / dt, (end["Qr"] - start["Qr"]) / dt]
        changes.append(values_by_cell(space, layout, changed))
    count = len(pairs)
    data = {"points": np.concatenate(points), "changes": np.concatenate(changes),
            "weights": np.tile(weights, (count, 1)), "projectors": projectors, "projector_of": np.tile(projector_of, count)}
    if black_box:
        S_space, Qv_space = (pairs[0][0].subfunctions[names.index(name)].function_space() for name in ("S", "Qv"))
        if S_space.ufl_element() != Qv_space.ufl_element():
            nodes = shared_nodes(S_space, owner.point_space, layout)
            data["thermo_nodes"] = np.concatenate([nodes + index * S_space.dim() for index in range(count)])
    return data


def join_physics_stage_points(parts: list[dict[str, Any]]) -> dict[str, Any]:
    """Join the arrays of several physics_stage_points (runs or ranks), renumbering their projections.

    The nodes of S (thermo_nodes) keep their numbers, since ranks share nodes.
    """
    import numpy as np

    offsets = np.cumsum([0] + [len(part["projectors"]) for part in parts[:-1]])
    parts = [{**part, "projector_of": part["projector_of"] + offset} for part, offset in zip(parts, offsets)]
    return {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}


def gather_physics_stages(spec: dict[str, Any], truth_runs: list[dict[str, Any]]) -> tuple[dict[str, Any], Any]:
    """Run the truth's physics stages and return (physics_stage_points of all runs on every rank, the learned term)."""
    from mpi4py import MPI

    from workflows.opt_helpers import TRUTH_STATE_NAME, build_model, load_truth_run
    from workflows.physics_stage import physics_stage_states

    local: list[dict[str, Any]] = []
    owner = None
    first_node = 0  # nodes of S of different runs get different numbers
    for run in truth_runs:
        parameters = apply_model_changes(run["parameters"], spec["model_changes"])
        check_block(spec, parameters)
        check_state_variables(run["parameters"], parameters, f"pretraining on {run['run_name']}")
        mesh, loaded = load_truth_run(run["checkpoint"], truth_outputs(spec, run))
        model = build_model(parameters, mesh)
        owner = next(o for o in model.dynamics.parameter_owners if getattr(o, "name", None) == spec["block"])
        stage = stage_parameters(spec, run)
        pairs = physics_stage_states(stage, mesh, loaded[TRUTH_STATE_NAME])
        part = physics_stage_points(model, owner, pairs, float(stage["timestepping"]["dt"]))
        if "thermo_nodes" in part:
            part["thermo_nodes"] = part["thermo_nodes"] + first_node
            first_node += len(pairs) * pairs[0][0].subfunctions[model.get_x_var_list().index("S")].function_space().dim()
        local.append(part)
    return join_physics_stage_points(MPI.COMM_WORLD.allgather(join_physics_stage_points(local))), owner


def hamiltonian_loss(owner: Any, points: Any, derivative_weight: float) -> tuple[Any, dict[str, Any]]:
    """Return the loss function of theta and its terms for the learned energy density.

    Target: the analytic internal (hS/2) or potential (hS/2 + S b) energy density and its h and S
    derivatives, nondimensionalized by g H0^2, g H0 and H0.
    """
    import jax
    import jax.numpy as jnp

    density = owner.density
    z = jnp.asarray(points)
    h, S = z[:, 0], z[:, 1]
    potential = owner.config.learns_topography
    b = z[:, 2] if potential else 0.0
    target = h * S / 2. + (S * b if potential else 0.0)
    target_dh = S / 2.
    target_dS = h / 2. + (b if potential else 0.0)
    E0, H0, g = density.energy_scale, density.reference_depth, density.reference_buoyancy

    value_and_gradient = jax.vmap(jax.value_and_grad(density, argnums=0), in_axes=(0, None))

    def terms(theta):
        """The three mean squared misfits."""
        e, de = value_and_gradient(z, theta)
        return {"energy": jnp.mean(((e - target) / E0) ** 2),
                "dh": jnp.mean(((de[:, 0] - target_dh) / (g * H0)) ** 2),
                "dS": jnp.mean(((de[:, 1] - target_dS) / H0) ** 2)}

    def loss(theta):
        """Energy misfit plus derivative_weight times the derivative misfits."""
        t = terms(theta)
        return t["energy"] + derivative_weight * (t["dh"] + t["dS"])

    return loss, terms


def physics_loss(owner: Any, points: Any, reference: dict[str, float]) -> tuple[Any, dict[str, Any]]:
    """Return the loss function of theta and its terms for the learned rates (mode rates).

    Target: the analytic rates of one threewayphysics Newton step before the caps (condensation
    ``γ (q_v − q_sat)_+/dt``, evaporation ``γ (q_sat − q_v)_+/dt``, autoconversion ``k_r (q_c − q_p)_+``),
    divided by rate_scale, with ``γ`` the moist-adiabatic factor of the model's entropy at ``ϖ = h/2 + b``.
    """
    import jax
    import jax.numpy as jnp
    import numpy as np

    from dimswe.ml.rates import RATE_NAMES
    from dimswe.thermodynamics import saturation_adjustment_gamma

    values = np.asarray(points)
    qv, qc, s, h, q_sat, b = (values[:, k] for k in (0, 1, 3, 4, 5, 6))
    gamma = saturation_adjustment_gamma(owner.thermodynamics.entropy, s, h / 2. + b)
    targets = [jnp.asarray(np.maximum(0.0, gamma * (qv - q_sat) / owner.dt)),
               jnp.asarray(np.maximum(0.0, gamma * (q_sat - qv) / owner.dt)),
               jnp.asarray(reference["k_r"] * np.maximum(0.0, qc - reference["q_p"]))]
    z = jnp.asarray(points)
    rates = [jax.vmap(rate, in_axes=(0, None)) for rate in owner.rate_functions()]

    def terms(theta):
        """Mean squared misfit of each rate."""
        return {name: jnp.mean(((rate(z, theta) - target) / owner.rate_scale) ** 2)
                for name, rate, target in zip(RATE_NAMES, rates, targets)}

    def loss(theta):
        """Sum of the rate misfits."""
        return sum(terms(theta).values())

    return loss, terms


def water_projection(data: dict[str, Any]) -> Any:
    """Return the L2 projection onto the space of the water variables, acting on values (cells, points) of a fit's data."""
    import jax.numpy as jnp
    import numpy as np

    projectors = np.asarray(data["projectors"])
    if np.allclose(projectors, projectors[:1], rtol=0, atol=1e-12):
        projectors = jnp.asarray(projectors[:1])  # one for all cells: much less memory than one each
    else:
        projectors = jnp.asarray(projectors[data["projector_of"]])
    return lambda values: (projectors @ values[..., None])[..., 0]


def thermo_projection(data: dict[str, Any]) -> Any:
    """Return what a model does with pointwise sources of S, acting on values (cells, points) of a fit's data.

    With continuous S and lumped mass (H1) that is the average over the cells that share a node, weighted by their
    volumes; else the projection of the water variables, whose space S then has.
    """
    import jax
    import jax.numpy as jnp
    import numpy as np

    if "thermo_nodes" not in data:
        return water_projection(data)
    # consecutive numbers of the nodes that occur
    present, nodes = np.unique(data["thermo_nodes"], return_inverse=True)
    nodes = jnp.asarray(nodes.reshape(np.shape(data["thermo_nodes"])))
    weights = jnp.asarray(data["weights"])

    def node_sums(values):
        """Sum of values (cells, points) over the points at each node."""
        return jax.ops.segment_sum(values.reshape(-1), nodes.reshape(-1), num_segments=len(present))

    volumes = node_sums(weights)
    return lambda values: (node_sums(weights * values) / volumes)[nodes]


def black_box_loss(owner: Any, data: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """Return the loss function of theta and its terms for free sources against the truth's physics stage.

    One term per source: the squared L2 norm of the misfit, as the model applies the source, over that of the truth's change.
    A model that does nothing has 1 in each. A density that the truth does not change is measured in units of the
    source's scale.

    Args:
        owner: the blackboxphysics term (its pointwise sources).
        data: the arrays of physics_stage_points.
    """
    import jax
    import jax.numpy as jnp

    z, changes, weights = (jnp.asarray(data[name]) for name in ("points", "changes", "weights"))
    h = z[..., 4]
    project_water, project_thermo = water_projection(data), thermo_projection(data)
    functions = owner.output_functions()
    # over the points of a cell, then over the cells
    sources = {name: jax.vmap(jax.vmap(function, in_axes=(0, None)), in_axes=(0, None)) for name, function in functions.items()}

    def mean_square(values):
        """Mean square over the domain, by the quadrature rule of the physics."""
        return jnp.sum(weights * values ** 2) / jnp.sum(weights)

    sizes = [float(mean_square(changes[..., k])) or function.scale ** 2 for k, function in enumerate(functions.values())]

    def terms(theta):
        """Relative squared misfit of each source."""
        misfits = {}
        for k, (name, source) in enumerate(sources.items()):
            project = project_thermo if name == "S" else project_water
            misfits[name] = mean_square(project(h * source(z, theta)) - changes[..., k]) / sizes[k]
        return misfits

    def loss(theta):
        """Sum of the relative misfits."""
        return sum(terms(theta).values())

    return loss, terms


def physics_stage_loss(owner: Any, data: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """Return the loss function of theta and its terms for the learned rates against the truth's physics stage.

    The model's changes are the capped rates (dimswe.ml.rates.capped_changes) times h, projected onto the space of
    the water variables. Both terms are squared L2 norms of the misfit over those of the truth's change, so a model that does
    nothing has 1 in each. A process that is absent in the truth is measured in units of rate_scale.

    Args:
        owner: the neuralthreewayphysics term (its rate functions and time step).
        data: the arrays of physics_stage_points.
    """
    import jax
    import jax.numpy as jnp

    from dimswe.ml.rates import capped_changes

    z, changes, weights = (jnp.asarray(data[name]) for name in ("points", "changes", "weights"))
    project = water_projection(data)
    qv, qc, h = z[..., 0], z[..., 1], z[..., 4]
    dt = float(owner.dt)
    # over the points of a cell, then over the cells
    rates = [jax.vmap(jax.vmap(rate, in_axes=(0, None)), in_axes=(0, None)) for rate in owner.rate_functions()]

    def mean_square(values):
        """Mean square over the domain, by the quadrature rule of the physics."""
        return jnp.sum(weights * values ** 2) / jnp.sum(weights)

    sizes = [float(mean_square(changes[..., k])) for k in range(2)]
    sizes = [size if size > 0 else owner.rate_scale ** 2 for size in sizes]

    def terms(theta):
        """Relative squared misfit of the net phase change and of the autoconversion."""
        modelled = capped_changes(*(rate(z, theta) for rate in rates), qv, qc, dt)
        return {name: mean_square(project(h * change) - changes[..., k]) / sizes[k]
                for k, (name, change) in enumerate(zip(("phase_change", "autoconversion"), modelled))}

    def loss(theta):
        """Sum of the two relative misfits."""
        return sum(terms(theta).values())

    return loss, terms


def fit(loss: Any, terms: Any, theta0: Any, optimizer: dict[str, Any]) -> dict[str, Any]:
    """Minimize loss(theta) with L-BFGS-B from theta0; return the weights and a report."""
    import jax
    import numpy as np
    import scipy.optimize

    value_and_grad = jax.jit(jax.value_and_grad(loss))

    def fun(theta):
        """Loss and gradient as float64 numpy, for scipy."""
        value, gradient = value_and_grad(theta)
        return float(value), np.asarray(gradient, dtype=np.float64)

    initial_terms = {name: float(value) for name, value in terms(theta0).items()}
    if not np.any(fun(np.asarray(theta0, dtype=np.float64))[1]):
        raise ValueError("the gradient is exactly zero at the starting weights, so the fit cannot start. With learned rates this "
                         "means that no point has cloud and evaporation exceeds condensation everywhere: use truth outputs "
                         "with cloud, or another seed")
    result = scipy.optimize.minimize(fun, np.asarray(theta0, dtype=np.float64), jac=True, method="L-BFGS-B",
                                     options={"maxiter": int(optimizer["maxiter"]), "gtol": float(optimizer["gtol"]),
                                              "ftol": float(optimizer["ftol"])})
    final_terms = {name: float(value) for name, value in terms(result.x).items()}
    return {
        "theta": np.asarray(result.x, dtype=np.float64),
        "initial_loss": float(loss(theta0)),
        "final_loss": float(result.fun),
        "initial_terms": initial_terms,
        "final_terms": final_terms,
        "success": bool(result.success),
        "message": str(result.message),
        "nit": int(result.nit),
        "nfev": int(result.nfev),
    }


def check_pretrain_runs(spec: dict[str, Any], truth_runs: list[dict[str, Any]]) -> None:
    """Check a pretraining spec against its truth runs, without loading any state (pure Python).

    Raises:
        ValueError: a block that cannot be fitted, or truth runs that do not suit the model or the target.
    """
    for run in truth_runs:
        parameters = apply_model_changes(run["parameters"], spec["model_changes"])
        check_block(spec, parameters)
        # checked here as well as in gather_points, so that a dry run reports it
        check_state_variables(run["parameters"], parameters, f"pretraining on {run['run_name']}")
        truth_outputs(spec, run)
        if spec["target"] == "truth":
            stage_parameters(spec, run)


def main() -> None:
    """Load the spec, gather the points, fit and write the weights."""
    args = parse_args()
    spec_path = resolve_path(args.pretrain_cfg)
    spec = load_pretrain_spec(spec_path)
    truth_runs = resolve_truth_runs(spec.get("truth") or {}, spec_path.parent)
    check_pretrain_runs(spec, truth_runs)
    output_dir = resolve_runs_root(spec.get("output_root", "runs/pretrain")) / spec["pretrain_name"]
    root_print(f"Pretraining {spec['block']} on {[run['run_name'] for run in truth_runs]} -> {output_dir}")
    if args.dry_run:
        return

    import numpy as np
    from mpi4py import MPI

    from dimswe.ml.networks import save_params
    from dimswe.ml.weights import get_weights

    if spec["target"] == "truth":
        data, owner = gather_physics_stages(spec, truth_runs)
        points = data["points"].reshape(-1, data["points"].shape[-1])
    else:
        points, owner, model_parameters = gather_points(spec, truth_runs)
    root_print(f"  {points.shape[0]} points, {points.shape[1]} features")
    if spec["target"] == "truth":
        loss, terms = (black_box_loss if spec["block"] == BLACK_BOX_BLOCK else physics_stage_loss)(owner, data)
    elif spec["block"] == HAMILTONIAN_BLOCK:
        loss, terms = hamiltonian_loss(owner, points, spec["derivative_weight"])
    else:
        settings = model_parameters[PHYSICS_BLOCK]
        reference = {name: float(spec["reference_rates"].get(name, settings.get(name))) for name in ("k_r", "q_p")}
        loss, terms = physics_loss(owner, points, reference)
    theta0 = np.asarray(get_weights(owner.weights), dtype=np.float64)
    report = fit(loss, terms, theta0, spec["optimizer"])
    root_print(f"  loss {report['initial_loss']:.6e} -> {report['final_loss']:.6e} in {report['nit']} iterations "
               f"({report['message']})")
    if spec["target"] == "truth":
        report["relative_errors"] = {name: float(np.sqrt(value)) for name, value in report["final_terms"].items()}
        root_print("  relative errors: " + ", ".join(f"{name} {error:.3g}" for name, error in report["relative_errors"].items()))

    if MPI.COMM_WORLD.Get_rank() == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        save_params(str(output_dir / "weights.npz"), owner.network, report.pop("theta"))
        summary = {
            "created_at": timestamp_utc(),
            "source_cfg": spec["_source_path"],
            "block": spec["block"],
            "target": spec["target"],
            "target_changes": spec["target_changes"],
            "truth_runs": [run["run_name"] for run in truth_runs],
            "n_points": int(points.shape[0]),
            "n_params": int(owner.network.n_params),
            "weights_file": str(output_dir / "weights.npz"),
            **report,
        }
        dump_yaml(to_builtin(summary), output_dir / "pretrain.yaml")
    MPI.COMM_WORLD.barrier()


if __name__ == "__main__":
    main()
