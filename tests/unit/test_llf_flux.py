"""Tests of the smooth local Lax-Friedrichs flux ('llf', plans/dg-positivity-limiter-plan.md 2.5).

- With |u . n| >> width on every facet, the LLF transport of a density equals full upwinding (sign
  switch) to relative width^2 / (2 |u . n|), interior and boundary facets alike.
- It conserves mass on periodic meshes (tested with the constant test function).
- Its dissipation is at least that of upwinding: (q, L q) with LLF >= with upwinding for any q.
- facet_normal_velocity with the transport velocity's own normal component reproduces the default
  upwinding for a continuous velocity.
- 'llf' raises for anything but a scalar density.
"""
import numpy as np
import pytest
from firedrake import (Constant, FacetNormal, Function, FunctionSpace, PeriodicRectangleMesh, RectangleMesh,
                       TestFunction, VectorFunctionSpace, assemble, dot, ds, dS, dx)
from ufl import avg

from dimswe.dg_forms import BoundaryTrace, UpwindSwitch
from dimswe.differential_forms import FormType
from dimswe.transport_operators import TransportVelocity, lie_derivative

WIDTH = 1e-6


def _problem(periodic=True, quadrilateral=True):
    """A DG1 density with a random field, a constant velocity with nonzero normal components."""
    if periodic:
        mesh = PeriodicRectangleMesh(4, 4, 1.0, 1.0, quadrilateral=quadrilateral)
    else:
        mesh = RectangleMesh(4, 4, 1.0, 1.0, quadrilateral=quadrilateral)
    space = FunctionSpace(mesh, 'DQ' if quadrilateral else 'DG', 1)
    q = Function(space)
    q.dat.data[:] = np.random.default_rng(2).normal(size=q.dat.data.shape)
    u = Function(VectorFunctionSpace(mesh, 'DG', 0)).assign(Constant((1.0, 0.5)))
    return mesh, space, q, u


def _transport(mesh, space, q, test, u, switch, boundary=None, facet_normal_velocity=None):
    """The weak transport (test, L_u q) of the density q."""
    form = FormType(2, 2, 'S', 'curl-div')
    return lie_derivative(form, TransportVelocity.from_field(u), q, test, switch, FacetNormal(mesh), dx, dS,
                          boundary=boundary, facet_normal_velocity=facet_normal_velocity)


@pytest.mark.parametrize('quadrilateral', [True, False], ids=['quadrilateral', 'triangle'])
def test_llf_matches_upwinding_for_large_normal_velocity(quadrilateral):
    """|u . n| >= 0.35 on every facet (diagonals included): LLF equals sign upwinding to round-off level."""
    mesh, space, q, u = _problem(quadrilateral=quadrilateral)
    test = TestFunction(space)
    llf = assemble(_transport(mesh, space, q, test, u, UpwindSwitch(1.0, 'llf', WIDTH))).dat.data_ro
    upwind = assemble(_transport(mesh, space, q, test, u, UpwindSwitch(1.0, 'sign'))).dat.data_ro
    assert np.allclose(llf, upwind, rtol=1e-9, atol=1e-10 * np.abs(upwind).max())


def test_llf_boundary_flux_matches_upwinding():
    """On a non-periodic mesh with inflow data, the LLF boundary terms equal upwinding as well."""
    mesh, space, q, u = _problem(periodic=False)
    test = TestFunction(space)
    exterior = Function(space).assign(0.3)
    boundary = BoundaryTrace(ds, u, exterior)
    llf = assemble(_transport(mesh, space, q, test, u, UpwindSwitch(1.0, 'llf', WIDTH), boundary)).dat.data_ro
    upwind = assemble(_transport(mesh, space, q, test, u, UpwindSwitch(1.0, 'sign'), boundary)).dat.data_ro
    assert np.allclose(llf, upwind, rtol=1e-9, atol=1e-10 * np.abs(upwind).max())


def test_llf_conserves_mass_and_dissipates_at_least_as_upwinding():
    """(1, L q) = 0 on a periodic mesh; (q, L q) with LLF (large width) >= (q, L q) with upwinding."""
    mesh, space, q, u = _problem()
    one = Function(space).assign(1.0)
    switch = UpwindSwitch(1.0, 'llf', 0.7)
    assert abs(assemble(_transport(mesh, space, q, one, u, switch))) < 1e-12
    llf_energy = assemble(_transport(mesh, space, q, q, u, switch))
    upwind_energy = assemble(_transport(mesh, space, q, q, u, UpwindSwitch(1.0, 'sign')))
    assert llf_energy >= upwind_energy - 1e-12


def test_facet_normal_velocity_reproduces_default_upwinding():
    """For a continuous velocity, deciding on avg(u) . n+ is the same as deciding on u+ . n+."""
    mesh, space, q, u = _problem()
    test = TestFunction(space)
    n = FacetNormal(mesh)
    switch = UpwindSwitch(1.0, 'tanh', 1e-2)
    default = assemble(_transport(mesh, space, q, test, u, switch)).dat.data_ro
    explicit = assemble(_transport(mesh, space, q, test, u, switch,
                                   facet_normal_velocity=dot(avg(u), n('+')))).dat.data_ro
    assert np.allclose(default, explicit, rtol=1e-12, atol=1e-14)


def test_llf_rejected_for_lower_degree_forms():
    """'llf' has no trace weight: a 0-form transport with it raises ValueError."""
    mesh, space, q, u = _problem()
    cg = FunctionSpace(mesh, 'CG', 1)
    a = Function(cg)
    with pytest.raises(ValueError, match='llf'):
        lie_derivative(FormType(0, 2, 'S', 'curl-div'), TransportVelocity.from_field(u), a, TestFunction(cg),
                       UpwindSwitch(1.0, 'llf', WIDTH), FacetNormal(mesh), dx, dS)
    with pytest.raises(ValueError, match='llf'):
        UpwindSwitch(1.0, 'llf', WIDTH).weight(Constant(1.0))
