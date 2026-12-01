"""Unit tests of the cellwise weak exterior derivative and codifferential in dimswe.dg_forms.

The identities are checked on fully periodic meshes (no exterior facets) for every dimension,
2D complex and form degree. The smooth fields are interpolated into CG spaces, so all integrands
are polynomials and the default quadrature is exact: for a continuous w (or z) whose facet trace
is its own value, the cellwise weak forms must equal the strong integrals to round-off. The
upwinded curl-form vorticity term of the current bracket is reproduced with
cellwise_weak_codifferential (TODO-diff-forms §1.3).
"""
from types import SimpleNamespace

import numpy
import pytest
from firedrake import (FacetNormal, Function, FunctionSpace, SpatialCoordinate,
                       VectorFunctionSpace, as_vector, assemble, conditional, cos, dS, dot, dx, gt,
                       inner, pi, sin)

from dimswe.dg_forms import (cellwise_weak_codifferential, cellwise_weak_d, facet_pairing,
                             normal_component, upwind_trace)
from dimswe.differential_forms import (boundary_pairing, codifferential, exterior_derivative,
                                       is_scalar_form)
from dimswe.meshes import get_mesh_and_spaces
from dimswe.ufl_helpers import rot2D, skewgrad

# (dim, complex, simplicial) meshes: 3D uses tetrahedra, since the Q boxes are extruded and need
# dS_h + dS_v instead of dS.
MESHES = [(1, None, False), (2, 'grad-curl', False), (2, 'curl-div', False), (2, 'curl-div', True),
          (2, 'grad-curl', True), (3, None, True)]
PERIODIC_TYPES = {1: 'line-periodic', 2: 'rectangle-periodic', 3: 'box-periodic'}


def mesh_id(case):
    """Readable pytest id of a (dim, complex, simplicial) case."""
    dim, cx, simplicial = case
    return str(dim) + "D" + ("-" + cx if cx else "") + ("-simplex" if simplicial else "")


def periodic_mesh_and_spaces(dim, simplicial, n=4, order=2):
    """Fully periodic unit mesh (Q family on quads/intervals, P- on simplices) and its complex."""
    parameters = {'mesh': {'type': PERIODIC_TYPES[dim], 'nx': n, 'ny': n, 'nz': max(n, 3),
                           'simplicial_cells': simplicial},
                  'spatial-discretization': {'family': 'P-' if simplicial else 'Q', 'order': order,
                                             'lump_mass': False}}
    domain = SimpleNamespace(Lx=1.0, Ly=1.0, Lz=1.0, xc=0.5, yc=0.5, zc=0.5)
    return get_mesh_and_spaces(parameters, domain)


def smooth_cg_field(mesh, dim, scalar, rng, degree=2):
    """Periodic trigonometric field interpolated into CG (scalar, or a dim-vector; scalar in 1D)."""
    X = SpatialCoordinate(mesh)

    def component():
        k = rng.integers(1, 3, size=dim)
        phase = float(rng.uniform(-1.0, 1.0))
        return float(rng.uniform(0.5, 1.5)) * sin(2 * pi * sum(int(k[i]) * X[i] for i in range(dim)) + phase)

    if scalar or dim == 1:
        f = Function(FunctionSpace(mesh, 'CG', degree))
        f.interpolate(component() + 0.3)
        return f
    f = Function(VectorFunctionSpace(mesh, 'CG', degree))
    f.interpolate(as_vector([component() for _ in range(dim)]))
    return f


def constant_velocity(mesh, dim):
    """Piecewise-constant (DG0) velocity (1, 0.37, 0.21)[:dim]; a scalar in 1D. No facet is parallel to it."""
    values = (1.0, 0.37, 0.21)[:dim]
    if dim == 1:
        return Function(FunctionSpace(mesh, 'DG', 0)).assign(values[0])
    return Function(VectorFunctionSpace(mesh, 'DG', 0)).interpolate(as_vector(values))


def random_dg_field(spaces, scalar, rng):
    """DG Function (spaces.DG, or spaces.DGV for vector proxies) with random degrees of freedom."""
    f = Function(spaces.DG if scalar else spaces.DGV)
    f.dat.data[:] = rng.standard_normal(f.dat.data.shape)
    return f


@pytest.mark.parametrize("alpha_s", [0.0, 1.0])
def test_upwind_trace(alpha_s):
    """alpha_s = 1 picks the side the velocity comes from; alpha_s = 0 is the facet average."""
    mesh, spaces = periodic_mesh_and_spaces(2, simplicial=True)
    n = FacetNormal(mesh)
    a = random_dg_field(spaces, True, numpy.random.default_rng(1))
    v = constant_velocity(mesh, 2)
    trace = upwind_trace(a, v, n, alpha_s)
    if alpha_s == 1.0:
        expected = conditional(gt(dot(v('+'), n('+')), 0.0), a('+'), a('-'))
    else:
        expected = 0.5 * (a('+') + a('-'))
    assert assemble((a('+') - a('-')) ** 2 * dS) > 1e-3  # a really jumps
    assert assemble((trace - expected) ** 2 * dS) < 1e-24


def test_normal_component_in_1d():
    """In 1D a scalar w gives w n_0, and the facet pairing of a 0-form is w z n_0."""
    mesh, spaces = periodic_mesh_and_spaces(1, simplicial=False)
    n = FacetNormal(mesh)
    rng = numpy.random.default_rng(2)
    w = random_dg_field(spaces, True, rng)
    z = random_dg_field(spaces, True, rng)
    trace = 0.5 * (w('+') + w('-'))
    expected = trace * z('+') * n('+')[0] + trace * z('-') * n('-')[0]
    assert abs(assemble((normal_component(w, n)('+') - w('+') * n('+')[0]) * dS)) < 1e-14
    assert abs(assemble((facet_pairing(trace, z, 0, 1, None, n) - expected) * dS)) < 1e-14


@pytest.mark.parametrize("case", MESHES, ids=mesh_id)
def test_facet_pairing_matches_boundary_pairing(case):
    """facet_pairing is boundary_pairing summed over the two sides with their own normals."""
    dim, cx, simplicial = case
    mesh, spaces = periodic_mesh_and_spaces(dim, simplicial, n=3, order=2)
    n = FacetNormal(mesh)
    rng = numpy.random.default_rng(3 + dim)
    for j in range(dim):
        w = random_dg_field(spaces, is_scalar_form(j, dim), rng)
        z = random_dg_field(spaces, is_scalar_form(j + 1, dim), rng)
        trace = upwind_trace(w, constant_velocity(mesh, dim), n, 1.0)
        expected = (boundary_pairing(trace, z('+'), j, dim, cx, n('+'))
                    + boundary_pairing(trace, z('-'), j, dim, cx, n('-')))
        value = assemble(facet_pairing(trace, z, j, dim, cx, n) * dS)
        assert abs(value - assemble(expected * dS)) < 1e-12 * max(1.0, abs(value))


@pytest.mark.parametrize("case", MESHES, ids=mesh_id)
def test_cellwise_weak_d_of_continuous_field_is_strong(case):
    """For continuous w with w~ = w^+, the cellwise weak d equals int (d w, z) dx (periodic mesh)."""
    dim, cx, simplicial = case
    mesh, spaces = periodic_mesh_and_spaces(dim, simplicial)
    n = FacetNormal(mesh)
    rng = numpy.random.default_rng(10 + dim + (5 if cx == 'curl-div' else 0))
    for j in range(dim):
        w = smooth_cg_field(mesh, dim, is_scalar_form(j, dim), rng)
        z = random_dg_field(spaces, is_scalar_form(j + 1, dim), rng)
        weak = assemble(cellwise_weak_d(w, w('+'), z, j, dim, cx, n, dx, dS))
        strong = assemble(inner(exterior_derivative(w, j, dim, cx), z) * dx)
        assert abs(strong) > 1e-3  # not vacuous
        assert abs(weak - strong) < 1e-10 * max(1.0, abs(strong)), (j, weak, strong)


@pytest.mark.parametrize("case", MESHES, ids=mesh_id)
def test_cellwise_weak_codifferential_of_continuous_field_is_strong(case):
    """For continuous z with z~ = z^+, the cellwise weak delta equals int (delta z, phi) dx."""
    dim, cx, simplicial = case
    mesh, spaces = periodic_mesh_and_spaces(dim, simplicial)
    n = FacetNormal(mesh)
    rng = numpy.random.default_rng(20 + dim + (5 if cx == 'curl-div' else 0))
    for j in range(1, dim + 1):
        z = smooth_cg_field(mesh, dim, is_scalar_form(j, dim), rng)
        phi = random_dg_field(spaces, is_scalar_form(j - 1, dim), rng)
        weak = assemble(cellwise_weak_codifferential(z, z('+'), phi, j, dim, cx, n, dx, dS))
        strong = assemble(inner(codifferential(z, j, dim, cx), phi) * dx)
        assert abs(strong) > 1e-3
        assert abs(weak - strong) < 1e-10 * max(1.0, abs(strong)), (j, weak, strong)


def test_cellwise_weak_codifferential_rejects_zero_forms():
    """The codifferential of a 0-form does not exist."""
    with pytest.raises(ValueError):
        cellwise_weak_codifferential(None, None, None, 0, 2, 'curl-div', None, dx, dS)


@pytest.mark.parametrize("simplicial", [False, True])
def test_reproduces_curl_form_vorticity_term(simplicial):
    """-cellwise_weak_codifferential(v, v~, phi, 1, 2, 'curl-div') is the hand-written CF vorticity term.

    The current bracket writes int curl2D(v) phi with an upwinded v as
    -(skewgrad phi, v) dx + (phi^+ nperp^+ + phi^- nperp^-) . v~ dS, nperp = rot2D(n).
    """
    mesh, spaces = periodic_mesh_and_spaces(2, simplicial)
    n = FacetNormal(mesh)
    rng = numpy.random.default_rng(30)
    v = Function(spaces.Hdiv)
    v.dat.data[:] = rng.standard_normal(v.dat.data.shape)
    phi = random_dg_field(spaces, True, rng)
    vtilde = upwind_trace(v, v, n, 1.0)
    nperp = rot2D(n)
    handwritten = assemble(-inner(skewgrad(phi), v) * dx
                           + inner(phi('+') * nperp('+') + phi('-') * nperp('-'), vtilde) * dS)
    new = assemble(-cellwise_weak_codifferential(v, vtilde, phi, 1, 2, 'curl-div', n, dx, dS))
    assert abs(handwritten) > 1e-3
    assert abs(new - handwritten) < 1e-12 * max(1.0, abs(handwritten))


def test_skip_cell_term():
    """skip_cell_term drops exactly the cell integral."""
    mesh, spaces = periodic_mesh_and_spaces(2, simplicial=False)
    n = FacetNormal(mesh)
    rng = numpy.random.default_rng(40)
    X = SpatialCoordinate(mesh)
    w = as_vector([cos(2 * pi * X[0]), sin(2 * pi * X[1])])
    z = random_dg_field(spaces, True, rng)
    full = assemble(cellwise_weak_d(w, w('+'), z, 1, 2, 'curl-div', n, dx, dS))
    facet_only = assemble(cellwise_weak_d(w, w('+'), z, 1, 2, 'curl-div', n, dx, dS, skip_cell_term=True))
    cell = assemble(inner(w, codifferential(z, 2, 2, 'curl-div')) * dx)
    assert abs(full - facet_only - cell) < 1e-12 * max(1.0, abs(full))
