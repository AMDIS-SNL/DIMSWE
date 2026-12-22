"""Tests of the positivity limiter on meshes (plans/dg-positivity-limiter-plan.md 2.3, bound 'bernstein').

On triangles, bilinear quadrilaterals, prisms and the cubed sphere, for random DG fields with negative
regions:

- Lambda conserves every cell mean exactly (theta is a cell constant);
- in every cell with a non-negative mean, every Bernstein coefficient of Lambda(q), and so Lambda(q)
  on the whole cell, is non-negative (to round-off);
- 0 <= theta <= 1 there, and cells far from zero are left unchanged to round-off;
- the aux equation of the bound has the shape the time steppers need ([lhs, rhs], rhs only depends on
  the state).
"""
from types import SimpleNamespace

import numpy as np
import pytest
from firedrake import (ExtrudedMesh, Function, FunctionSpace, TestFunction, TrialFunction, CubedSphereMesh,
                       UnitSquareMesh, assemble, dx, solve)

from dimswe.bernstein import ufl_attribute
from dimswe.positivity_limiter import BernsteinBound, LimiterConfig


def _bilinear_square():
    """A quadrilateral mesh of the unit square with interior vertices moved: bilinear, non-affine cells."""
    mesh = UnitSquareMesh(4, 4, quadrilateral=True)
    coords = mesh.coordinates.dat.data
    x, y = coords[:, 0].copy(), coords[:, 1].copy()
    coords[:, 0] = x + 0.05 * np.sin(2 * np.pi * x) * np.sin(2 * np.pi * y)
    coords[:, 1] = y + 0.04 * np.sin(2 * np.pi * x) * np.sin(4 * np.pi * y)
    return mesh


MESHES = {
    'triangle': (lambda: UnitSquareMesh(4, 4), 'DG', 2),
    'bilinear-quadrilateral': (_bilinear_square, 'DQ', 2),
    'prism': (lambda: ExtrudedMesh(UnitSquareMesh(2, 2), 2), 'DG', 1),
    'cubed-sphere': (lambda: CubedSphereMesh(1.0, refinement_level=1, degree=2), 'DQ', 1),
}


def _setup(name):
    """Mesh, density space, a field with negative regions, its bound and its Bernstein coefficients."""
    make_mesh, family, degree = MESHES[name]
    mesh = make_mesh()
    space = FunctionSpace(mesh, family, degree)
    q = Function(space)
    rng = np.random.default_rng(7)
    # mostly positive values with negative excursions: some cells have negative coefficients
    q.dat.data[:] = 1e-3 * (rng.random(q.dat.data.shape) - 0.25)
    spaces = SimpleNamespace(mesh=mesh, dx=dx(domain=mesh, degree=3 * degree + 2))
    elem_degree = ufl_attribute(space.ufl_element(), 'degree')
    bound = BernsteinBound(spaces, elem_degree, 'q', LimiterConfig(width=1e-8))
    b = Function(bound.aux_spaces[0])
    lhs, rhs = bound.aux_expressions(q, {bound.aux_name: TestFunction(b.function_space())},
                                     {bound.aux_name: TrialFunction(b.function_space())})[bound.aux_name]
    solve(lhs == rhs, b)
    return mesh, space, q, bound, b, spaces


def _coefficients(bound, field):
    """The Bernstein coefficients of a field, as an (ncells, M) array."""
    b = Function(bound.coefficients.space)
    lhs, rhs = bound.coefficients.coefficient_expressions(field, TestFunction(b.function_space()),
                                                         TrialFunction(b.function_space()))
    solve(lhs == rhs, b)
    return b.dat.data_ro.reshape(-1, bound.coefficients.ncoeff)


@pytest.mark.parametrize('name', sorted(MESHES))
def test_limiter_conserves_means_and_makes_cells_positive(name):
    """Means are unchanged; cells with a non-negative mean become non-negative on the whole cell."""
    mesh, space, q, bound, b, spaces = _setup(name)
    aux = {bound.aux_name: b}
    limited = Function(space).interpolate(bound.limited(q, aux))

    V0 = FunctionSpace(mesh, 'DG', 0)
    volumes = assemble(TestFunction(V0) * spaces.dx).dat.data_ro
    means = assemble(q * TestFunction(V0) * spaces.dx).dat.data_ro / volumes
    limited_means = assemble(limited * TestFunction(V0) * spaces.dx).dat.data_ro / volumes
    scale = np.abs(q.dat.data_ro).max()
    assert np.allclose(limited_means, means, rtol=1e-10, atol=1e-13 * scale)

    before = _coefficients(bound, q)
    after = _coefficients(bound, limited)
    positive = means >= 0
    assert np.any(before[positive].min(axis=1) < 0), 'the test field must need limiting'
    assert after[positive].min() >= -1e-12 * scale

    theta = Function(V0).interpolate(bound.theta(aux)).dat.data_ro
    assert np.all(theta[positive] <= 1 + 1e-14) and np.all(theta[positive] >= -1e-14)
    # cells whose coefficients are all well above the width change only by the near-identity bound
    # (plan 2.3.4): |after - before| = (1 - theta) |b - qbar| <= (1 + eps) d^2 / (4 c qbar) |b - qbar|
    untouched = before.min(axis=1) > 1e-5
    c = before[untouched].min(axis=1, keepdims=True)
    qbar = means[untouched][:, None]
    allowed = 1.1 * bound.width**2 / (4 * c * qbar) * np.abs(before[untouched] - qbar) + 1e-14 * scale
    assert np.all(np.abs(after[untouched] - before[untouched]) <= allowed)


def test_aux_expressions_shape():
    """One aux variable per density, named <density>_bern<suffix>, in a DG0 vector space of size M."""
    mesh = UnitSquareMesh(2, 2)
    spaces = SimpleNamespace(mesh=mesh, dx=dx(domain=mesh))
    bound = BernsteinBound(spaces, 2, 'Qc', LimiterConfig(), suffix='_s')
    assert bound.aux_names == ['Qc_bern_s']
    assert bound.coefficients.ncoeff == 6 and bound.exponent == 19


ZS_MESHES = {
    'triangle': (lambda: UnitSquareMesh(4, 4), 'DG', 2),
    'quadrilateral': (lambda: UnitSquareMesh(4, 4, quadrilateral=True), 'DQ', 1),
    'bilinear-quadrilateral': (_bilinear_square, 'DQ', 1),
    'prism': (lambda: ExtrudedMesh(UnitSquareMesh(2, 2), 2), 'DG', 1),
}


@pytest.mark.parametrize('name', sorted(ZS_MESHES))
def test_zhang_shu_bound_conserves_and_is_positive_on_the_point_set(name):
    """bound: zhang-shu: means unchanged; Lambda(q) >= 0 at every point of S_K in cells with mean >= 0."""
    from firedrake import conditional, lt
    from dimswe.positivity_limiter import make_bound
    make_mesh, family, degree = ZS_MESHES[name]
    mesh = make_mesh()
    space = FunctionSpace(mesh, family, degree)
    q = Function(space)
    q.dat.data[:] = 1e-3 * (np.random.default_rng(11).random(q.dat.data.shape) - 0.25)
    quadrature = 3 * degree + 3
    spaces = SimpleNamespace(mesh=mesh, dx=dx(domain=mesh, degree=quadrature), quadrature_spec=('degree', quadrature))
    bound = make_bound(spaces, ufl_attribute(space.ufl_element(), 'degree'), 'q',
                       LimiterConfig(bound='zhang-shu', width=1e-8))
    aux = {}
    hats = {name_: TestFunction(V) for name_, V in zip(bound.aux_names, bound.aux_spaces)}
    trials = {name_: TrialFunction(V) for name_, V in zip(bound.aux_names, bound.aux_spaces)}
    equations = bound.aux_expressions(q, hats, trials)
    for name_, V in zip(bound.aux_names, bound.aux_spaces):
        aux[name_] = Function(V)
        lhs, rhs = equations[name_]
        solve(lhs == rhs, aux[name_])
    limited = Function(space).interpolate(bound.limited(q, aux))

    V0 = FunctionSpace(mesh, 'DG', 0)
    volumes = assemble(TestFunction(V0) * spaces.dx).dat.data_ro
    means = assemble(q * TestFunction(V0) * spaces.dx).dat.data_ro / volumes
    limited_means = assemble(limited * TestFunction(V0) * spaces.dx).dat.data_ro / volumes
    scale = np.abs(q.dat.data_ro).max()
    assert np.allclose(limited_means, means, rtol=1e-10, atol=1e-13 * scale)

    # sum over S_K (the bound's own unit-weight rules) of the negative part of Lambda(q), per cell
    negative = conditional(lt(limited, 0), -limited, 0)
    total = sum(negative * TestFunction(V0) / bound.jacobian * measure for measure in bound.npow_measures)
    worst = assemble(total).dat.data_ro
    before = sum(conditional(lt(q, 0), -q, 0) * TestFunction(V0) / bound.jacobian * measure
                 for measure in bound.npow_measures)
    assert np.any(assemble(before).dat.data_ro[means >= 0] > 0), 'the test field must need limiting'
    assert worst[means >= 0].max() <= 1e-12 * scale
    assert bound.point_set.cfl_fraction > 0
