r"""Maximum wave speeds of the shallow-water models, for ``timestepping.dt_type: cfl``.

``run_model`` computes ``dt = cfl_const * spacing / max_wavespeed`` once, before the time loop. For
the thermal shallow-water models (H1, CF and LP, dry and moist) this module provides the wave
speed: the fastest characteristic speed of the thermal shallow-water (Ripa) system,

.. math::

    \lambda_{\max} = \lvert v\rvert + \sqrt{S},

where ``S = h s`` is the depth-weighted buoyancy, so ``sqrt(S) = sqrt(s h)`` is the gravity-wave
speed. It follows from the Hamiltonian ``H = h |v|^2 / 2 + h S / 2 + S b`` (dimswe.hamiltonians):
linearizing about a uniform state ``(h0, s0)`` gives ``d^2 h' / dt^2 = s0 h0 lap(h')``. The moist
models use the same Hamiltonian, so the same speed. The speed is sampled at the equispaced nodes
of a DG space on the mesh, which include the cell vertices (a lower bound of the true maximum), and
reduced over all MPI ranks.

The length scale is the node spacing ``delta = cell spacing / order`` of the order-r spaces (the
same delta as the hyperviscosity, dimswe.dissipation), so ``cfl_const`` is the CFL number of the
nodes rather than of the cells.
"""
import numpy as np
import ufl
from firedrake import Function, FunctionSpace, inner, sqrt


def _mpi_max():
    """The mpi4py MAX operation (imported lazily, as in dimswe.advection)."""
    from mpi4py import MPI
    return MPI.MAX


def thermal_shallow_water_speed(state, dim):
    """The pointwise fastest characteristic speed ``|v| + sqrt(max(S, 0))`` of thermal shallow water.

    Args:
        state: dict of UFL expressions with the buoyancy density ``'S'`` and either the velocity
            ``'v'`` or the momentum ``'m'`` and depth ``'h'`` (v = m / h), as returned by the
            advected-density initial conditions.
        dim: spatial dimension; in 1D the velocity is a scalar.

    Returns:
        A scalar UFL expression of the local wave speed.

    Raises:
        ValueError: the state has no buoyancy density ``S``, or neither ``v`` nor ``m`` and ``h``
            (for example the compressible-Euler Riemann problems, which set ``rho``, not ``h``).
    """
    if 'S' not in state:
        raise ValueError("the thermal shallow-water wave speed needs the buoyancy density 'S'")
    if 'v' in state:
        velocity = state['v']
    elif 'm' in state and 'h' in state:
        velocity = state['m'] / state['h']
    else:
        raise ValueError("the thermal shallow-water wave speed needs the velocity 'v', or the momentum "
                         "'m' and the depth 'h'; got " + str(sorted(state)))
    speed = abs(velocity) if dim == 1 else sqrt(inner(velocity, velocity))
    # S = h s should be positive; clip it so a (nonphysical) negative S gives no NaN.
    gravity_wave_speed = sqrt(ufl.max_value(state['S'], 0.0))
    return speed + gravity_wave_speed


def max_nodal_value(expr, mesh, degree):
    """max of a scalar UFL expression over the equispaced nodes of a DG space of the given degree (all ranks).

    The equispaced nodes include the cell vertices, so a maximum on a vertex (for example a linear
    profile on a box) is sampled exactly.

    Args:
        expr: scalar UFL expression on ``mesh``.
        mesh: Firedrake mesh.
        degree: polynomial degree of the DG space the expression is interpolated into (>= 0).

    Returns:
        The maximum nodal value as a float (-inf on a rank without nodes, before the reduction).
    """
    # Equispaced nodes include the cell vertices and facets, where maxima often lie (the default
    # DG variant on tensor-product cells uses interior Gauss-Legendre points only).
    sample = Function(FunctionSpace(mesh, 'DG', degree, variant='equispaced')).interpolate(expr)
    values = np.asarray(sample.dat.data_ro).reshape(-1)
    local = float(values.max()) if values.size else -np.inf
    return mesh.comm.allreduce(local, op=_mpi_max())


def max_thermal_shallow_water_wavespeed(state, mesh, dim, order):
    """The maximum of ``|v| + sqrt(S)`` over the mesh, sampled at the nodes of a DG space of the model's order.

    Args:
        state: dict of UFL expressions (see thermal_shallow_water_speed), typically the initial
            condition's ``get_value(mesh, t0)``.
        mesh: Firedrake mesh.
        dim: spatial dimension.
        order: ``spatial-discretization.order`` (the sampling degree; at least 1).

    Returns:
        The maximum wave speed (a float).

    Raises:
        ValueError: missing state fields (see thermal_shallow_water_speed), or a speed that is
            not positive and finite (no CFL time step exists).
    """
    speed = max_nodal_value(thermal_shallow_water_speed(state, dim), mesh, max(int(order), 1))
    if not (np.isfinite(speed) and speed > 0):
        raise ValueError("dt_type: cfl needs a positive, finite wave speed; got " + str(speed))
    return speed


def node_spacing(cell_spacing, order):
    """The node spacing cell_spacing / order of order-r spaces (order < 1 counts as 1).

    Args:
        cell_spacing: the smallest cell spacing of the mesh (run_model.minimum_cell_spacing).
        order: ``spatial-discretization.order``.

    Returns:
        The CFL length scale of the shallow-water models.
    """
    return cell_spacing / max(int(order), 1)
