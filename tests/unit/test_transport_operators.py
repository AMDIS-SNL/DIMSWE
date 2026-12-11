"""Unit tests of the DG Lie derivative operators in dimswe.transport_operators.

The first tests check CVLieDerivative, the weak Lie derivative of a covector-valued volume form
(such as the momentum density m in the Lie-Poisson bracket), against the strong form
(L_u m)_i = d_j(u_j m_i) + m_j d_i u_j, and check its antisymmetry in (u, mtest).

The tests below them cover lie_derivative (TODO-diff-forms step 2):

- the wrappers SVLieDerivative/CVLieDerivative equal frozen copies of the previous
  implementations (tests/legacy_operators.py), assembled as vectors with test functions in the transported
  and in the velocity (diamond) slot, for Lie-Poisson and curl-form style arguments, orders 1
  and 2, quadrilaterals and triangles, and alpha_s = 0, 0.5, 1;
- for continuous fields on periodic meshes the weak forms equal the strong Lie derivative
  (lie_derivative_expr for densities in every dimension and 2D complex, the covector formula for
  the momentum);
- the cases that are not implemented raise NotImplementedError (vector-valued forms for every
  degree, covector-valued forms below top degree);
- scalar-valued k-forms of every degree, dimension and 2D complex (step 5): agreement with the
  strong Lie derivative for continuous fields, the strong i_u d a term equals its cellwise form,
  upwinding never adds energy (and centred transport conserves it for 0-forms and densities), and
  the discrete operator converges under refinement.
"""
from types import SimpleNamespace

import pytest

import numpy as np
from firedrake import (
    Function,
    PeriodicRectangleMesh,
    SpatialCoordinate,
    VectorFunctionSpace,
    FacetNormal,
    as_vector,
    assemble,
    cos,
    div,
    dot,
    dS,
    dx,
    grad,
    inner,
    outer,
    pi,
    sin,
)

from firedrake import FunctionSpace, TestFunction, sign
from ufl import avg

from firedrake import TrialFunction, solve

from dimswe.dg_forms import cellwise_weak_d
from dimswe.differential_forms import (FormType, exterior_derivative, form_space, interior_product_adjoint,
                                       is_scalar_form, lie_derivative_expr)
from tests.legacy_operators import legacy_cv_lie_derivative, legacy_sv_lie_derivative
from dimswe.meshes import get_mesh_and_spaces
from dimswe.transport_operators import (CVLieDerivative, SVLieDerivative, TransportVelocity, VVLieDerivative,
                                        lie_derivative)

ORDER = 2


def periodic_mesh():
    """Return a small periodic unit-square quadrilateral mesh."""
    return PeriodicRectangleMesh(8, 8, 1.0, 1.0, quadrilateral=True)


def smooth_fields(mesh):
    """Return smooth, mutually non-parallel vector expressions (u, m, w) on the unit square.

    m is deliberately not parallel to u, so outer(u, m) is not symmetric and an index
    transposition in the volume terms cannot cancel out.
    """
    x, y = SpatialCoordinate(mesh)
    u = as_vector([sin(2 * pi * x) * cos(2 * pi * y) + 0.3, 0.5 * cos(2 * pi * x)])
    m = as_vector([cos(2 * pi * y) + 0.2 * sin(2 * pi * x), 1.0 + sin(2 * pi * (x + y))])
    w = as_vector([sin(2 * pi * (x - y)), cos(2 * pi * x) * sin(2 * pi * y) - 0.4])
    return u, m, w


def lie_form(u, m, w, mesh):
    """Return the CVLieDerivative form for velocity u, momentum m and test field w (alpha_s = 1)."""
    n = FacetNormal(mesh)
    return CVLieDerivative(2, 2, u, m, w, 1.0, 1.0, u, 1.0, n, ORDER, dx, dS)


def test_cv_lie_derivative_matches_strong_form():
    """For continuous fields, CVLieDerivative equals int w . L_u m dx with the correct index order.

    With continuous u, m, w all facet terms vanish, so this isolates the volume terms. On a
    periodic mesh integration by parts has no boundary terms, so the weak and strong forms must
    agree up to round-off.
    """
    mesh = periodic_mesh()
    V = VectorFunctionSpace(mesh, 'CG', ORDER)
    u_expr, m_expr, w_expr = smooth_fields(mesh)
    u = Function(V).interpolate(u_expr)
    m = Function(V).interpolate(m_expr)
    w = Function(V).interpolate(w_expr)

    weak = assemble(lie_form(u, m, w, mesh))
    # Strong form: d_j(m_i u_j) is div(outer(m, u)), and m_j d_i u_j is grad(u)^T . m.
    strong = assemble(inner(w, div(outer(m, u)) + dot(grad(u).T, m)) * dx)

    assert abs(strong) > 1e-3, 'test fields are too degenerate to detect errors'
    assert np.isclose(weak, strong, rtol=1e-10, atol=1e-12), (weak, strong)

    # The previous (buggy) implementation used outer(u, m) and outer(w, m), which corresponds to
    # d_j(u_i m_j) + m_j d_j u_i. It gives a measurably different value, so this test catches it.
    transposed = assemble(inner(w, div(outer(u, m)) + dot(grad(u), m)) * dx)
    assert not np.isclose(weak, transposed, rtol=1e-3), (weak, transposed)


def test_cv_lie_derivative_antisymmetric_for_discontinuous_fields():
    """CVLieDerivative(u, m, w) = -CVLieDerivative(w, m, u) for discontinuous DG fields.

    The upwinding of m uses sign(u . n), so the upwind velocity is fixed to u in both
    evaluations; antisymmetry then has to hold including the facet terms.
    """
    mesh = periodic_mesh()
    n = FacetNormal(mesh)
    DGV = VectorFunctionSpace(mesh, 'DG', ORDER - 1)
    rng = np.random.default_rng(1234)
    u, m, w = Function(DGV), Function(DGV), Function(DGV)
    for f in (u, m, w):
        f.dat.data[:] = rng.standard_normal(f.dat.data.shape)

    forward = assemble(CVLieDerivative(2, 2, u, m, w, 1.0, 1.0, u, 1.0, n, ORDER, dx, dS))
    swapped = assemble(CVLieDerivative(2, 2, w, m, u, 1.0, 1.0, u, 1.0, n, ORDER, dx, dS))

    assert abs(forward) > 1e-6, 'test fields are too degenerate to check antisymmetry'
    assert np.isclose(forward, -swapped, rtol=1e-10, atol=1e-12), (forward, swapped)


# ---------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------

PERIODIC_TYPES = {1: 'line-periodic', 2: 'rectangle-periodic', 3: 'box-periodic'}


def periodic_mesh_and_spaces(dim, simplicial, n=4, order=2):
    """Fully periodic unit mesh (Q on quads/intervals/extruded hexahedra, P- on simplices)."""
    parameters = {'mesh': {'type': PERIODIC_TYPES[dim], 'nx': n, 'ny': n, 'nz': max(n, 3),
                           'simplicial_cells': simplicial},
                  'spatial-discretization': {'family': 'P-' if simplicial else 'Q', 'order': order,
                                             'lump_mass': False}}
    domain = SimpleNamespace(Lx=1.0, Ly=1.0, Lz=1.0, xc=0.5, yc=0.5, zc=0.5)
    return get_mesh_and_spaces(parameters, domain)


def random_function(V, rng, shift=0.0, scale=1.0):
    """Function in V with degrees of freedom shift + scale * standard normal."""
    f = Function(V)
    f.dat.data[:] = shift + scale * rng.standard_normal(f.dat.data.shape)
    return f


def smooth_cg_field(mesh, dim, scalar, rng, degree=2):
    """Periodic trigonometric field interpolated into CG (scalar, or a dim-vector; scalar in 1D)."""
    X = SpatialCoordinate(mesh)

    def component():
        k = rng.integers(1, 3, size=dim)
        phase = float(rng.uniform(-1.0, 1.0))
        return float(rng.uniform(0.5, 1.5)) * sin(2 * pi * sum(int(k[i]) * X[i] for i in range(dim)) + phase)

    if scalar or dim == 1:
        return Function(FunctionSpace(mesh, 'CG', degree)).interpolate(component() + 0.3)
    return Function(VectorFunctionSpace(mesh, 'CG', degree)).interpolate(as_vector([component() for _ in range(dim)]))


def assert_same_vector(new_form, old_form, rtol=1e-12):
    """Assembled 1-forms (cofunctions) agree to round-off, relative to the largest entry."""
    new = assemble(new_form).dat.data_ro
    old = assemble(old_form).dat.data_ro
    scale = max(np.max(np.abs(old)), 1e-30)
    assert scale > 1e-8, 'reference vector is zero, the test is vacuous'
    assert np.max(np.abs(new - old)) < rtol * scale, np.max(np.abs(new - old)) / scale


EQUIVALENCE_CASES = [(simplicial, order, alpha_s) for simplicial in (False, True) for order in (1, 2)
                     for alpha_s in (0.0, 0.5, 1.0)]


def equivalence_id(case):
    """Readable pytest id of an equivalence case."""
    simplicial, order, alpha_s = case
    return ("tri" if simplicial else "quad") + "-order" + str(order) + "-alpha" + str(alpha_s)


# ---------------------------------------------------------------------------------------------
# Equivalence with the previous implementations
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("case", EQUIVALENCE_CASES, ids=equivalence_id)
def test_sv_wrapper_matches_legacy_lie_poisson_style(case):
    """Density transport and diamond term with the Lie-Poisson arguments (afac = 1, DG velocity)."""
    simplicial, order, alpha_s = case
    mesh, spaces = periodic_mesh_and_spaces(2, simplicial, order=order)
    n = FacetNormal(mesh)
    rng = np.random.default_rng(100 + order)
    u = random_function(spaces.DGV, rng)
    rho = random_function(spaces.DG, rng, shift=1.0, scale=0.1)
    B = random_function(spaces.DG, rng)
    rho_test, m_test = TestFunction(spaces.DG), TestFunction(spaces.DGV)
    args = (1, 1, u, alpha_s, n, order, dx, dS)
    # transport term (test function in the ahat slot)
    assert_same_vector(SVLieDerivative(2, 2, u, rho, rho_test, *args),
                       legacy_sv_lie_derivative(2, 2, u, rho, rho_test, *args))
    # diamond term (test function in the velocity slot)
    assert_same_vector(SVLieDerivative(2, 2, m_test, rho, B, *args),
                       legacy_sv_lie_derivative(2, 2, m_test, rho, B, *args))


@pytest.mark.parametrize("case", EQUIVALENCE_CASES, ids=equivalence_id)
def test_sv_wrapper_matches_legacy_curl_form_style(case):
    """Density transport and diamond term with the curl-form arguments (F / rho, Hdiv fields)."""
    simplicial, order, alpha_s = case
    mesh, spaces = periodic_mesh_and_spaces(2, simplicial, order=order)
    n = FacetNormal(mesh)
    rng = np.random.default_rng(200 + order)
    F = random_function(spaces.Hdiv, rng)
    v = random_function(spaces.Hdiv, rng)
    rho = random_function(spaces.DG, rng, shift=1.0, scale=0.1)
    S = random_function(spaces.DG, rng)
    B = random_function(spaces.DG, rng)
    rho_avg = 0.5 * (rho('+') + rho('-'))
    S_test, v_test = TestFunction(spaces.DG), TestFunction(spaces.Hdiv)
    assert_same_vector(SVLieDerivative(2, 2, F, S, S_test, rho_avg, rho, v, alpha_s, n, order, dx, dS),
                       legacy_sv_lie_derivative(2, 2, F, S, S_test, rho_avg, rho, v, alpha_s, n, order, dx, dS))
    assert_same_vector(SVLieDerivative(2, 2, v_test, S, B, rho_avg, rho, v, alpha_s, n, order, dx, dS),
                       legacy_sv_lie_derivative(2, 2, v_test, S, B, rho_avg, rho, v, alpha_s, n, order, dx, dS))


@pytest.mark.parametrize("case", EQUIVALENCE_CASES, ids=equivalence_id)
def test_cv_wrapper_matches_legacy(case):
    """Momentum transport (test function in the ahat slot and in the velocity slot), afac = 1."""
    simplicial, order, alpha_s = case
    mesh, spaces = periodic_mesh_and_spaces(2, simplicial, order=order)
    n = FacetNormal(mesh)
    rng = np.random.default_rng(300 + order)
    u = random_function(spaces.DGV, rng)
    m = random_function(spaces.DGV, rng)
    m_test = TestFunction(spaces.DGV)
    args = (1, 1, u, alpha_s, n, order, dx, dS)
    assert_same_vector(CVLieDerivative(2, 2, u, m, m_test, *args),
                       legacy_cv_lie_derivative(2, 2, u, m, m_test, *args))
    w = random_function(spaces.DGV, rng)
    assert_same_vector(CVLieDerivative(2, 2, m_test, m, w, *args),
                       legacy_cv_lie_derivative(2, 2, m_test, m, w, *args))


def test_lie_derivative_matches_wrapper():
    """lie_derivative with TransportVelocity.from_field(F, rho, v) equals the curl-form wrapper call."""
    mesh, spaces = periodic_mesh_and_spaces(2, False)
    n = FacetNormal(mesh)
    rng = np.random.default_rng(400)
    F = random_function(spaces.Hdiv, rng)
    v = random_function(spaces.Hdiv, rng)
    rho = random_function(spaces.DG, rng, shift=1.0, scale=0.1)
    S = random_function(spaces.DG, rng)
    S_test = TestFunction(spaces.DG)
    velocity = TransportVelocity.from_field(F, scale=rho, upwind=v)
    new = lie_derivative(FormType(2, 2, 'S', 'curl-div'), velocity, S, S_test, 1.0, n, dx, dS)
    old = SVLieDerivative(2, 2, F, S, S_test, avg(rho), rho, v, 1.0, n, spaces.order, dx, dS)
    assert_same_vector(new, old)


def test_transport_velocity_from_field():
    """from_field gives w / scale in cells, avg(w) / avg(scale) on facets, and upwinds with w by default."""
    mesh, spaces = periodic_mesh_and_spaces(2, False)
    rng = np.random.default_rng(500)
    w = random_function(spaces.Hdiv, rng)
    rho = random_function(spaces.DG, rng, shift=1.0, scale=0.1)
    plain = TransportVelocity.from_field(w)
    assert plain.cell is w and plain.upwind is w
    scaled = TransportVelocity.from_field(w, scale=rho)
    assert assemble(inner(scaled.cell - w / rho, scaled.cell - w / rho) * dx) < 1e-28
    diff = scaled.facet - 0.5 * (w('+') + w('-')) / (0.5 * (rho('+') + rho('-')))
    assert assemble(inner(diff, diff) * dS) < 1e-28


# ---------------------------------------------------------------------------------------------
# Consistency with the strong Lie derivative (continuous fields, periodic meshes)
# ---------------------------------------------------------------------------------------------

CONSISTENCY_MESHES = [(1, None, False), (2, 'curl-div', False), (2, 'grad-curl', False),
                      (2, 'curl-div', True), (2, 'grad-curl', True), (3, None, True), (3, None, False)]


def consistency_id(case):
    """Readable pytest id of a (dim, complex, simplicial) case."""
    dim, cx, simplicial = case
    return str(dim) + "D" + ("-" + cx if cx else "") + ("-simplex" if simplicial else "")


@pytest.mark.parametrize("case", CONSISTENCY_MESHES, ids=consistency_id)
def test_density_transport_matches_strong_lie_derivative(case):
    """For continuous a and u, lie_derivative of a density equals int ahat L_u a dx, in both complexes."""
    dim, cx, simplicial = case
    mesh, spaces = periodic_mesh_and_spaces(dim, simplicial)
    n = FacetNormal(mesh)
    rng = np.random.default_rng(600 + dim)
    u = smooth_cg_field(mesh, dim, False, rng)
    a = smooth_cg_field(mesh, dim, True, rng)
    ahat = random_function(spaces.DG, rng)
    form = FormType(dim, dim, 'S', cx)
    for alpha_s in (0.0, 1.0):
        weak = assemble(lie_derivative(form, TransportVelocity.from_field(u), a, ahat, alpha_s, n, spaces.dx, spaces.dS))
        strong = assemble(inner(lie_derivative_expr(u, a, dim, dim, cx), ahat) * dx)
        assert abs(strong) > 1e-3
        assert abs(weak - strong) < 1e-10 * max(1.0, abs(strong)), (alpha_s, weak, strong)


@pytest.mark.parametrize("case", [c for c in CONSISTENCY_MESHES if c[1] != 'grad-curl'], ids=consistency_id)
def test_momentum_transport_matches_strong_form(case):
    """For continuous m and u, lie_derivative of the momentum equals int mhat . (div(m (x) u) + grad(u)^T m)."""
    dim, cx, simplicial = case
    mesh, spaces = periodic_mesh_and_spaces(dim, simplicial)
    n = FacetNormal(mesh)
    rng = np.random.default_rng(700 + dim)
    u = smooth_cg_field(mesh, dim, False, rng)
    m = smooth_cg_field(mesh, dim, False, rng)
    mhat = random_function(spaces.DGV, rng)
    weak = assemble(lie_derivative(FormType(dim, dim, 'CV', cx), TransportVelocity.from_field(u), m, mhat,
                                   1.0, n, spaces.dx, spaces.dS))
    if dim == 1:
        strong = assemble(mhat * ((m * u).dx(0) + m * u.dx(0)) * dx)
    else:
        strong = assemble(inner(mhat, div(outer(m, u)) + dot(grad(u).T, m)) * dx)
    assert abs(strong) > 1e-3
    assert abs(weak - strong) < 1e-10 * max(1.0, abs(strong)), (weak, strong)


# ---------------------------------------------------------------------------------------------
# Not implemented cases
# ---------------------------------------------------------------------------------------------

COMPLEX_FOR_DIM = {1: [None], 2: ['grad-curl', 'curl-div'], 3: [None]}


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_vector_valued_lie_derivative_raises_for_every_degree(dim):
    """VV forms are not implemented for any degree, through lie_derivative and VVLieDerivative."""
    for cx in COMPLEX_FOR_DIM[dim]:
        for k in range(dim + 1):
            with pytest.raises(NotImplementedError):
                lie_derivative(FormType(k, dim, 'VV', cx), None, None, None, 1.0, None, dx, dS)
            with pytest.raises(NotImplementedError):
                VVLieDerivative(k, dim, None, None, None, 1, 1, None, 1.0, None, 2, dx, dS)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_lower_degree_covector_lie_derivatives_raise(dim):
    """Covector-valued forms below top degree raise NotImplementedError (no vector Hcurl/Hdiv spaces)."""
    for cx in COMPLEX_FOR_DIM[dim]:
        for k in range(dim):
            with pytest.raises(NotImplementedError):
                lie_derivative(FormType(k, dim, 'CV', cx), None, None, None, 1.0, None, dx, dS)
            with pytest.raises(NotImplementedError):
                CVLieDerivative(k, dim, None, None, None, 1, 1, None, 1.0, None, 2, dx, dS)


# ---------------------------------------------------------------------------------------------
# Scalar-valued k-forms of every degree (TODO-diff-forms step 5)
# ---------------------------------------------------------------------------------------------

# Every (dim, complex, simplicial, k): 1D and 2D on intervals/quadrilaterals, 2D also on
# triangles, 3D on tetrahedra and on the extruded hexahedral Q boxes (whose interior-facet measure
# spaces.dS is dS_h + dS_v, so these tests pass the complex's measures).
KFORM_CASES = [(dim, cx, simplicial, k) for (dim, cx, simplicial) in CONSISTENCY_MESHES for k in range(dim + 1)]


def kform_id(case):
    """Readable pytest id of a (dim, complex, simplicial, k) case."""
    dim, cx, simplicial, k = case
    return consistency_id((dim, cx, simplicial)) + "-k" + str(k)


def random_form(spaces, k, dim, cx, rng):
    """Random Function in the conforming space of k-forms."""
    return random_function(form_space(spaces, k, dim, cx), rng)


def constant_velocity(mesh, dim):
    """Piecewise-constant (DG0) velocity (1, 0.37, 0.21)[:dim] (a scalar in 1D): constant and divergence-free."""
    values = (1.0, 0.37, 0.21)[:dim]
    if dim == 1:
        return Function(FunctionSpace(mesh, 'DG', 0)).assign(values[0])
    return Function(VectorFunctionSpace(mesh, 'DG', 0)).interpolate(as_vector(values))


@pytest.mark.parametrize("case", KFORM_CASES, ids=kform_id)
def test_kform_transport_matches_strong_lie_derivative(case):
    """For continuous a and u, the weak k-form Lie derivative equals int ahat . L_u a dx (periodic).

    a and u are smooth fields interpolated into CG (so every trace is continuous and the default
    quadrature is exact), and ahat is a random function of the conforming space of k-forms.
    """
    dim, cx, simplicial, k = case
    mesh, spaces = periodic_mesh_and_spaces(dim, simplicial)
    n = FacetNormal(mesh)
    rng = np.random.default_rng(800 + 10 * dim + k + (5 if cx == 'grad-curl' else 0))
    u = smooth_cg_field(mesh, dim, False, rng)
    a = smooth_cg_field(mesh, dim, is_scalar_form(k, dim), rng)
    ahat = random_form(spaces, k, dim, cx, rng)
    form = FormType(k, dim, 'S', cx)
    strong = assemble(inner(lie_derivative_expr(u, a, k, dim, cx), ahat) * dx)
    assert abs(strong) > 1e-3
    for alpha_s in (0.0, 1.0):
        weak = assemble(lie_derivative(form, TransportVelocity.from_field(u), a, ahat, alpha_s, n, spaces.dx, spaces.dS))
        assert abs(weak - strong) < 1e-10 * max(1.0, abs(strong)), (alpha_s, weak, strong)


@pytest.mark.parametrize("case", [c for c in KFORM_CASES if c[3] < c[0]], ids=kform_id)
def test_strong_i_u_d_term_equals_cellwise_form(case):
    """For conforming a, (i_u d a, ahat) = (d a, i_u^* ahat) equals its cellwise integration by parts.

    This is the justification of the strong second term (TODO-diff-forms §1.3): the trace of a that
    enters B_k is continuous in the conforming space, so the facet value a^+ can be used, with a
    discontinuous (DG) velocity and test function.
    """
    dim, cx, simplicial, k = case
    mesh, spaces = periodic_mesh_and_spaces(dim, simplicial)
    n = FacetNormal(mesh)
    rng = np.random.default_rng(900 + 10 * dim + k + (5 if cx == 'grad-curl' else 0))
    a = random_form(spaces, k, dim, cx, rng)
    u = random_function(spaces.DGV, rng)
    ahat = random_form(spaces, k, dim, cx, rng)
    z = interior_product_adjoint(u, ahat, k + 1, dim, cx)
    strong = assemble(inner(exterior_derivative(a, k, dim, cx), z) * dx)
    cellwise = assemble(cellwise_weak_d(a, a('+'), z, k, dim, cx, n, spaces.dx, spaces.dS))
    assert abs(strong) > 1e-6
    assert abs(cellwise - strong) < 1e-10 * max(1.0, abs(strong)), (cellwise, strong)


@pytest.mark.parametrize("case", KFORM_CASES, ids=kform_id)
def test_kform_transport_energy_behaviour(case):
    """With a constant (divergence-free) velocity: upwinding never adds energy to a.

    l_h(u; a, a) = -1/2 d/dt |a|^2 must be >= 0 with alpha_s = 1: on a facet the upwinded flux
    i_u a leaves u.n |[a]|^2 / 2 >= 0 (worked out for Hcurl 1-forms; the other degrees have the same
    structure). With alpha_s = 0 it vanishes for 0-forms and densities, where centred transport
    conserves |a|^2; for the intermediate degrees only the upwind sign is asserted.
    """
    dim, cx, simplicial, k = case
    mesh, spaces = periodic_mesh_and_spaces(dim, simplicial)
    n = FacetNormal(mesh)
    rng = np.random.default_rng(1000 + 10 * dim + k)
    u = constant_velocity(mesh, dim)
    a = random_form(spaces, k, dim, cx, rng)
    form = FormType(k, dim, 'S', cx)
    scale = assemble(inner(a, a) * dx)
    upwind = assemble(lie_derivative(form, TransportVelocity.from_field(u), a, a, 1.0, n, spaces.dx, spaces.dS))
    assert upwind > -1e-12 * scale, upwind
    if k in (0, dim):
        centred = assemble(lie_derivative(form, TransportVelocity.from_field(u), a, a, 0.0, n, spaces.dx, spaces.dS))
        assert abs(centred) < 1e-11 * scale, centred


@pytest.mark.parametrize("case", KFORM_CASES, ids=kform_id)
def test_kform_transport_converges(case):
    """The discrete Lie derivative of the projected smooth field converges to L_u a under refinement.

    w_h in V^k solves (w_h, ahat) = l_h(u; P a, ahat) for a constant velocity u, and the L2 error
    of w_h against the exact L_u a is computed on 4 and 8 cells per direction (also in 3D). The
    observed rates are printed (run pytest -s) and must exceed 0.75; this checks consistency for
    every case, not optimal rates.
    """
    dim, cx, simplicial, k = case
    errors = []
    sizes = (4, 8)
    for nx in sizes:
        mesh, spaces = periodic_mesh_and_spaces(dim, simplicial, n=nx)
        n = FacetNormal(mesh)
        X = SpatialCoordinate(mesh)
        u = constant_velocity(mesh, dim)
        exact = periodic_form_field(X, k, dim)
        V = form_space(spaces, k, dim, cx)
        a_h = project_into(exact, V)
        ahat, w = TestFunction(V), TrialFunction(V)
        w_h = Function(V)
        rhs = lie_derivative(FormType(k, dim, 'S', cx), TransportVelocity.from_field(u), a_h, ahat, 1.0, n, spaces.dx, spaces.dS)
        solve(inner(w, ahat) * dx == rhs, w_h, solver_parameters={'ksp_type': 'preonly', 'pc_type': 'lu'})
        target = lie_derivative_expr(u, exact, k, dim, cx)
        errors.append(np.sqrt(assemble(inner(w_h - target, w_h - target) * dx(degree=8))))
    rate = np.log(errors[0] / errors[1]) / np.log(sizes[1] / sizes[0])
    print(kform_id(case), 'errors', errors, 'rate', rate)
    assert rate > 0.75, (errors, rate)


def periodic_form_field(X, k, dim):
    """Smooth periodic k-form proxy with one period per direction (resolved on the 4 and 8 cell meshes).

    Higher wavenumbers (2 pi sqrt(5) in an earlier version) are under-resolved on these meshes,
    especially on 3D tetrahedra, and give pre-asymptotic rates.
    """
    def component(i):
        return sin(2 * pi * X[i % dim] + 0.3 * i) + 0.5 * cos(2 * pi * X[(i + 1) % dim] + 0.7)
    if is_scalar_form(k, dim):
        return component(0)
    return as_vector([component(i) for i in range(dim)])


def project_into(expr, V):
    """L2 projection of expr into V with a direct solve (works for elements without a dual basis)."""
    f, test, trial = Function(V), TestFunction(V), TrialFunction(V)
    solve(inner(trial, test) * dx == inner(expr, test) * dx(degree=8), f,
          solver_parameters={'ksp_type': 'preonly', 'pc_type': 'lu'})
    return f
