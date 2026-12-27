"""The moist-physics stage of truth runs: the states before and after it, and what it changed.

A LieSplit step runs the dynamics, the limiters and then the moist physics. So the physics sees
the state that the earlier stages leave, not the saved state at the start of the step: transport has already
moved air away from saturation, by an amount that decides whether it condenses or evaporates. A
component that replaces the physics must be fitted to these states and to what the truth's physics did with
them (``pretrain_nn.py``, ``target: truth``).

- ``physics_stage_states`` takes one step from each saved state with the truth's own model and keeps the states
  before and after its physics stage. The truth may use any moist physics (``threewayphysics``,
  ``threewaymetric`` with its substeps, or learned rates).
- ``cell_layout``, ``values_by_cell`` and ``cell_projectors`` turn fields into arrays of the values at the
  physics' quadrature points, cell by cell. The projectors are needed because the water fields have fewer values
  per cell than the physics has points: a model adds the L2 projection of its pointwise rates, so only
  the projected rates can be compared with what the truth's stage changed.

``physics_stage_substeps``, ``physics_stage_method`` and ``cell_projectors`` need only Python and NumPy.
"""

from __future__ import annotations

from typing import Any

import numpy as np

# terms that are a model's moist physics: forcing terms and the phase-change bracket
PHYSICS_TERMS = ("threewayphysics", "neuralthreewayphysics", "blackboxphysics", "threewaymetric")


def physics_stage_substeps(parameters: dict[str, Any]) -> tuple[int, int]:
    """Return the numbers of LieSplit substeps completed before and after the moist-physics stage.

    They are the positions, among the states of a step (its start is number 0), of the states directly before
    and after the physics.

    Args:
        parameters: the run's cfg.

    Raises:
        ValueError: the run does not have exactly one stage of moist physics that contains nothing else, so its
            effect cannot be separated.
    """
    stepping = parameters["timestepping"]
    if stepping.get("method") != "LieSplit":
        raise ValueError("the moist physics can only be separated with timestepping.method: LieSplit, not "
                         f"{stepping.get('method')!r}")
    stages = [list(terms) if isinstance(terms, (list, tuple)) else [terms] for terms in stepping["termlist"]]
    physics = [index for index, terms in enumerate(stages) if set(terms) & set(PHYSICS_TERMS)]
    if len(physics) != 1 or len(stages[physics[0]]) != 1:
        raise ValueError("the run needs exactly one stage in timestepping.termlist with moist physics and nothing else "
                         f"(one of {list(PHYSICS_TERMS)}), got {stages}")
    subcycles = [int(count) for count in stepping["subcycle_list"]]
    before = sum(subcycles[:physics[0]])
    return before, before + subcycles[physics[0]]


def physics_stage_method(parameters: dict[str, Any]) -> tuple[str, int]:
    """Return (time integrator, number of substeps) of the moist-physics stage (see physics_stage_substeps)."""
    before, after = physics_stage_substeps(parameters)
    stepping = parameters["timestepping"]
    stages = [set(terms) if isinstance(terms, (list, tuple)) else {terms} for terms in stepping["termlist"]]
    index = next(index for index, terms in enumerate(stages) if terms & set(PHYSICS_TERMS))
    return stepping["timestepper_list"][index], after - before


def physics_stage_states(parameters: dict[str, Any], mesh: Any, states: dict[int, Any]) -> list[tuple[Any, Any]]:
    """Take one step from each saved truth state and return its states around the physics stage.

    Args:
        parameters: the truth run's cfg. Its own physics is used, not that of a model to be trained.
        mesh: the mesh of the truth run.
        states: {output index: state Function} as loaded from the checkpoint (load_truth_run).

    Returns:
        [(before, after)] in output order: two Functions in the truth model's state space each. The physics changes the
        thermodynamic variable and the water variables only; divide the change by the time step for the
        average tendency of the stage.
    """
    from dimswe.logger import EmptyLogger
    from dimswe.timestepping import get_timestepper
    from workflows.opt_helpers import build_model, optimization_solver_parameters, output_time, truth_states_on_model

    first, last = physics_stage_substeps(parameters)
    model = build_model(parameters, mesh)
    timestepper = get_timestepper(parameters, model, EmptyLogger(), optimization_solver_parameters())
    if model.has_coeff():
        coeff, coeff_sub, _ = model.get_coeff_var("coeff")
        model.set_coeffs(parameters, coeff_sub)
        timestepper.set_coeff(coeff)
    end, end_sub, _ = model.get_full_var("physics_stage_end", split_x_and_aux=True)
    pairs = []
    for index, state in truth_states_on_model(model, mesh, states, prefix="physics_stage_start").items():
        timestepper.take_forward_step(end, end_sub, state, output_time(parameters, model, index), parameters["timestepping"]["dt"])
        # xks holds the state after each substep, for this step only, so copy
        pairs.append(tuple(timestepper.xks[number][0][0].copy(deepcopy=True) for number in (first, last)))
    return pairs


def cell_layout(space: Any) -> np.ndarray:
    """Return the positions of this rank's quadrature-point values by cell, shape (cells, points per cell).

    The cells are told apart by the values of a cellwise constant field, so nothing is assumed about how
    Firedrake numbers the points. Within a cell the order is arbitrary but the same for all fields of the space.

    Args:
        space: a scalar Quadrature-element space (dimswe.ml.point_spaces.PointSpace.space()).
    """
    from firedrake import Function, FunctionSpace

    number = Function(FunctionSpace(space.mesh(), "DG", 0))
    cells = number.dat.data_ro.shape[0]
    number.dat.data[:] = np.arange(cells)
    owner = Function(space)
    owner.interpolate(number)
    owner = np.rint(np.asarray(owner.dat.data_ro).reshape(-1)).astype(int)
    if cells == 0:
        return np.zeros((0, 1), dtype=int)
    if owner.size % cells or not np.array_equal(np.bincount(owner, minlength=cells), np.full(cells, owner.size // cells)):
        raise ValueError("the quadrature points are not evenly distributed over the cells")
    return np.argsort(owner, kind="stable").reshape(cells, -1)


def values_by_cell(space: Any, layout: np.ndarray, expressions: list[Any]) -> np.ndarray:
    """Return expressions at the quadrature points by cell, shape (cells, points per cell, number of expressions)."""
    from firedrake import Function

    columns = []
    for expression in expressions:
        values = Function(space)
        values.interpolate(expression)
        columns.append(np.asarray(values.dat.data_ro).reshape(-1)[layout])
    return np.stack(columns, axis=-1)


def shared_nodes(target: Any, points: Any, layout: np.ndarray) -> np.ndarray:
    """Return the number of the continuous space's node at each quadrature point, by cell, shape (cells, points per cell).

    With a lumped mass matrix the quadrature points are the nodes of a continuous (CG) space, and a node on an edge belongs
    to several cells. A model then adds at each node the average of its pointwise source over these cells. The numbers
    are the same on all ranks, so contributions to one node can be found after gathering.

    Args:
        target: the scalar CG space, such as that of ``S`` on H1.
        points: the PointSpace of the physics (dimswe.ml.point_spaces).
        layout: its cell_layout.

    Raises:
        ValueError: the points are not the nodes of the space, as without lumped mass.
    """
    from firedrake import Function
    from mpi4py import MPI

    number = Function(target)
    owned = number.dat.data_ro.size
    comm = target.mesh().comm
    first = comm.exscan(owned) or 0  # None on the first rank
    number.dat.data[:] = first + np.arange(owned)
    values = values_by_cell(points.space(), layout, [number])[..., 0]
    nodes = np.rint(values)
    if comm.allreduce(float(np.max(np.abs(values - nodes), initial=0.0)), op=MPI.MAX) > 1e-6:
        raise ValueError(f"the quadrature points of the physics are not the nodes of {target}; the sources of a continuous "
                         "density can only be compared with spatial-discretization.lump_mass: true")
    return nodes.astype(int)


def cell_projectors(samples: np.ndarray, weights: np.ndarray, tolerance: float = 1e-10) -> np.ndarray:
    """Return, per cell, the matrix of the L2 projection onto a finite-element space, acting on point values.

    With ``P`` the matrix of a cell and ``f`` a function's values at its points, ``P f`` are the point values of the projection of
    ``f`` onto the space, with all integrals by the quadrature rule of the points.

    Args:
        samples: (cells, points, functions): point values of functions that span the space on each cell, such as
            random members of it. Their number may exceed the dimension of the space.
        weights: (cells, points): the quadrature weights times the cell's volume element.
        tolerance: singular values below this fraction of the largest one do not count.

    Raises:
        ValueError: the dimension found is not the same on every cell.
    """
    root = np.sqrt(weights)
    # an orthonormal basis of the weighted point values, by cell
    basis, singular, _ = np.linalg.svd(root[:, :, None] * samples, full_matrices=False)
    keep = singular > tolerance * singular[:, :1]
    if len(keep) and not np.array_equal(keep, np.broadcast_to(keep[:1], keep.shape)):
        raise ValueError("the space does not have the same dimension on every cell")
    basis = basis * keep[:, None, :]
    return (basis @ np.swapaxes(basis, 1, 2)) * root[:, None, :] / root[:, :, None]


def space_projectors(target: Any, points: Any, layout: np.ndarray, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Return (projectors, weights) of a discontinuous space at the points of a rule (see cell_projectors).

    Args:
        target: the discontinuous scalar space of a water variable.
        points: the PointSpace of the physics (dimswe.ml.point_spaces).
        layout: its cell_layout.
        seed: seed of the random members of the space that span it on each cell.

    Raises:
        ValueError: the space is not discontinuous, so that the projection couples cells.
    """
    from firedrake import Function, TestFunction, assemble

    space = points.space()
    weights = np.asarray(assemble(TestFunction(space) * points.measure).dat.data_ro).reshape(-1)[layout]
    member = Function(target)
    cells, per_cell = layout.shape
    local_dofs = member.dat.data_ro.size
    if cells and local_dofs % cells:
        raise ValueError(f"{target} is not discontinuous, so its projection cannot be done cell by cell")
    dimension = local_dofs // cells if cells else 1
    rng = np.random.default_rng(seed)
    samples = []
    # twice as many as needed: random functions are then never close to linearly dependent
    for _ in range(min(2 * dimension, per_cell)):
        member.dat.data[:] = rng.standard_normal(member.dat.data_ro.shape)
        samples.append(values_by_cell(space, layout, [member])[..., 0])
    projectors = cell_projectors(np.stack(samples, axis=-1), weights)
    if cells and int(np.rint(np.trace(projectors[0]))) != dimension:
        raise ValueError(f"{target} has {dimension} values per cell, but {np.trace(projectors[0]):.1f} of them can be seen "
                         "at the quadrature points of the physics")
    return projectors, weights
