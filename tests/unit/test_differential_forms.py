"""Unit tests for dimswe/differential_forms.py (TODO-elliptic §1.2, §1.4, §4.3, §6).

The interior product, its adjoint, lie_derivative_expr and the complex argument of
get_diff_form_space are tested against TODO-diff-forms §1.2 (step 1 of that plan).
"""
from types import SimpleNamespace

from itertools import combinations

import numpy
import pytest
from firedrake import (CellNormal, FacetNormal, Function, SpatialCoordinate, as_vector, assemble, div,
                       dot, dx, grad, inner, sin, transpose)

from dimswe.boundary_conditions import get_boundary_registry, measure_for
from dimswe.differential_forms import (FormType, boundary_pairing, codifferential, constant_form_proxy,
                                       constant_form_values, exterior_derivative, form_space,
                                       get_diff_form_space, hodge_laplacian_expr, interior_product,
                                       interior_product_adjoint, is_scalar_form, lie_derivative_expr,
                                       normalize_complex, normalize_index_set)
from dimswe.meshes import get_mesh_and_spaces

# All 12 (dim, complex, k) combinations, and the subsets with d (k < dim) and d^2 (k + 2 <= dim).
COMPLEX_FOR_DIM = {1: [None], 2: ['grad-curl', 'curl-div'], 3: [None]}
ALL_CASES = [(dim, cx, k) for dim in (1, 2, 3) for cx in COMPLEX_FOR_DIM[dim] for k in range(dim + 1)]
D_CASES = [c for c in ALL_CASES if c[2] < c[0]]
DD_CASES = [c for c in ALL_CASES if c[2] + 2 <= c[0]]
MESH_FOR_DIM = {1: 'line', 2: 'rectangle', 3: 'box'}
QDEG = 10  # quadrature degree for the trigonometric test fields


def case_id(case):
    """Readable pytest id for a (dim, complex, k) case."""
    dim, cx, k = case
    return str(dim) + "D-" + (cx + "-" if cx else "") + "k" + str(k)


def make_mesh_and_spaces(dim, n=6, order=2):
    """Bounded Q-family mesh (extruded in 3D) on an off-center, non-square domain."""
    parameters = {'mesh': {'type': MESH_FOR_DIM[dim], 'nx': n, 'ny': n, 'nz': n, 'simplicial_cells': False},
                  'spatial-discretization': {'family': 'Q', 'order': order, 'lump_mass': False}}
    domain = SimpleNamespace(Lx=1.5, Ly=1.0, Lz=0.75, xc=0.25, yc=-0.5, zc=0.0)
    return get_mesh_and_spaces(parameters, domain)


def random_field(X, j, dim, rng):
    """Smooth j-form proxy with seeded random trigonometric components."""
    def component():
        a = rng.uniform(0.5, 2.0, size=dim)
        b = rng.uniform(-1.0, 1.0)
        c = rng.uniform(0.5, 1.5)
        return c * sin(sum(float(a[i]) * X[i] for i in range(dim)) + float(b))
    if is_scalar_form(j, dim):
        return component()
    return as_vector([component() for _ in range(dim)])


def minus_laplacian(u, scalar, dim):
    """Componentwise -Laplacian of a scalar or vector proxy."""
    if scalar:
        return -div(grad(u))
    return as_vector([-div(grad(u[i])) for i in range(dim)])


def full_boundary_integral(integrand, mesh, dim):
    """Integral over the whole boundary using the face registry (handles extruded meshes)."""
    registry = get_boundary_registry(mesh, MESH_FOR_DIM[dim])
    return sum(assemble(integrand * measure_for(face, degree=QDEG)) for face in registry.values())


# ---------------------------------------------------------------------------------------------
# Pure-Python helpers and validation
# ---------------------------------------------------------------------------------------------

def test_normalize_complex():
    """2D needs a valid complex; 1D/3D ignore it."""
    assert normalize_complex(2, 'curl-div') == 'curl-div'
    assert normalize_complex(1, 'anything') is None
    assert normalize_complex(3, None) is None
    with pytest.raises(ValueError):
        normalize_complex(2, 'div-curl')
    with pytest.raises(ValueError):
        normalize_complex(4, None)


def test_degree_validation():
    """Out-of-range form degrees are rejected by every operator."""
    for func in (exterior_derivative, codifferential, hodge_laplacian_expr):
        with pytest.raises(ValueError):
            func(None, 3, 2, 'grad-curl')
        with pytest.raises(ValueError):
            func(None, -1, 1, None)


def test_normalize_index_set():
    """Index sets are sorted and accept names or axis numbers."""
    assert normalize_index_set(('z', 'x'), 2, 3) == ('x', 'z')
    assert normalize_index_set((2, 0), 2, 3) == ('x', 'z')
    assert normalize_index_set((), 0, 2) == ()
    for bad, k, dim in [(('x', 'x'), 2, 3), (('z',), 1, 2), (('x',), 2, 3), (('w',), 1, 3)]:
        with pytest.raises(ValueError):
            normalize_index_set(bad, k, dim)


@pytest.mark.parametrize("I, k, dim, cx, expected", [
    ((), 0, 2, 'grad-curl', 1.0),
    (('x', 'y'), 2, 2, 'curl-div', -1.0),  # d(x dy) = div(x (-1, 0)) = -1
    (('x', 'y'), 2, 2, 'grad-curl', 1.0),
    (('x', 'y', 'z'), 3, 3, None, 1.0),
    (('x',), 1, 1, None, 1.0),
    (('x',), 1, 2, 'grad-curl', (1.0, 0.0)),
    (('y',), 1, 2, 'grad-curl', (0.0, 1.0)),
    (('x',), 1, 2, 'curl-div', (0.0, 1.0)),
    (('y',), 1, 2, 'curl-div', (-1.0, 0.0)),
    (('z',), 1, 3, None, (0.0, 0.0, 1.0)),
    (('y', 'z'), 2, 3, None, (1.0, 0.0, 0.0)),
    (('z', 'x'), 2, 3, None, (0.0, -1.0, 0.0)),  # dx ^ dz = -(dz ^ dx)
    (('x', 'y'), 2, 3, None, (0.0, 0.0, 1.0)),
])
def test_constant_form_values(I, k, dim, cx, expected):
    """Proxy map of TODO-elliptic §1.4 (with increasing-order index sets)."""
    assert constant_form_values(I, k, dim, cx) == expected


# ---------------------------------------------------------------------------------------------
# Spaces
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("dim", [1, 2, 3])
def test_form_space(dim):
    """k-form spaces: CG, Hcurl (grad-curl, 3D 1-forms), Hdiv (curl-div, 3D 2-forms), DG."""
    _, spaces = make_mesh_and_spaces(dim, n=2, order=1)
    if dim == 1:
        expected = {None: [spaces.CG, spaces.DG]}
    elif dim == 2:
        expected = {'grad-curl': [spaces.CG, spaces.Hcurl, spaces.DG],
                    'curl-div': [spaces.CG, spaces.Hdiv, spaces.DG]}
    else:
        expected = {None: [spaces.CG, spaces.Hcurl, spaces.Hdiv, spaces.DG]}
    for cx, expected_spaces in expected.items():
        for k, V in enumerate(expected_spaces):
            assert form_space(spaces, k, dim, cx) is V


# ---------------------------------------------------------------------------------------------
# Operator identities
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("case", ALL_CASES, ids=case_id)
def test_absent_operators(case):
    """d of a top form and delta of a 0-form are None."""
    dim, cx, k = case
    if k == dim:
        assert exterior_derivative(None, k, dim, cx) is None
    if k == 0:
        assert codifferential(None, k, dim, cx) is None
        assert boundary_pairing(None, None, dim, dim, cx, None) == 0


@pytest.mark.parametrize("case", DD_CASES, ids=case_id)
def test_d_squared_is_zero(case):
    """d(d w) = 0 for smooth closed-form w and for random discrete w in V^k."""
    dim, cx, k = case
    mesh, spaces = make_mesh_and_spaces(dim, n=3)
    X = SpatialCoordinate(mesh)
    rng = numpy.random.default_rng(1234 + 10 * dim + k)
    w_smooth = random_field(X, k, dim, rng)
    w_h = Function(form_space(spaces, k, dim, cx))
    w_h.dat.data[:] = rng.standard_normal(w_h.dat.data.shape)
    for w in (w_smooth, w_h):
        dw = exterior_derivative(w, k, dim, cx)
        ddw = exterior_derivative(dw, k + 1, dim, cx)
        assert assemble(inner(dw, dw) * dx(degree=QDEG)) > 1e-6  # not vacuous
        assert assemble(inner(ddw, ddw) * dx(degree=QDEG)) < 1e-16


@pytest.mark.parametrize("case", DD_CASES, ids=case_id)
def test_delta_squared_is_zero(case):
    """delta(delta z) = 0 for a smooth (k+2)-form z."""
    dim, cx, k = case
    mesh, _ = make_mesh_and_spaces(dim, n=3)
    X = SpatialCoordinate(mesh)
    z = random_field(X, k + 2, dim, numpy.random.default_rng(99 + dim + k))
    dz = codifferential(codifferential(z, k + 2, dim, cx), k + 1, dim, cx)
    assert assemble(inner(dz, dz) * dx(degree=QDEG)) < 1e-16


@pytest.mark.parametrize("case", D_CASES, ids=case_id)
def test_integration_by_parts_identity(case):
    """int d w . z - int w . delta z - int_boundary B(w, z) = 0 for random smooth w, z.

    Verifies every sign of the §1.2 table (d, delta and B together). In 3D the boundary integral
    runs over ds_v + ds_t + ds_b of the extruded mesh.
    """
    dim, cx, k = case
    mesh, _ = make_mesh_and_spaces(dim)
    X = SpatialCoordinate(mesh)
    n = FacetNormal(mesh)
    rng = numpy.random.default_rng(4321 + 10 * dim + k + (5 if cx == 'curl-div' else 0))
    w = random_field(X, k, dim, rng)
    z = random_field(X, k + 1, dim, rng)
    volume = assemble(inner(exterior_derivative(w, k, dim, cx), z) * dx(degree=QDEG)
                      - inner(w, codifferential(z, k + 1, dim, cx)) * dx(degree=QDEG))
    boundary = full_boundary_integral(boundary_pairing(w, z, k, dim, cx, n), mesh, dim)
    assert abs(boundary) > 1e-3  # not vacuous
    assert abs(volume - boundary) < 1e-10 * max(1.0, abs(boundary))


@pytest.mark.parametrize("case", ALL_CASES, ids=case_id)
def test_hodge_laplacian_is_minus_vector_laplacian(case):
    """On flat Cartesian domains (d delta + delta d) u = -Laplacian(u) componentwise."""
    dim, cx, k = case
    mesh, _ = make_mesh_and_spaces(dim, n=3)
    X = SpatialCoordinate(mesh)
    u = random_field(X, k, dim, numpy.random.default_rng(7 + 10 * dim + k))
    diff = hodge_laplacian_expr(u, k, dim, cx) - minus_laplacian(u, is_scalar_form(k, dim), dim)
    reference = assemble(inner(u, u) * dx(degree=QDEG))
    assert assemble(inner(diff, diff) * dx(degree=QDEG)) < 1e-16 * max(1.0, reference)


@pytest.mark.parametrize("case", [c for c in ALL_CASES if c[2] >= 1], ids=case_id)
def test_constant_form_proxy_matches_d_of_coordinates(case):
    """dx^I = d(x_{i1} dx^{I'}) with I' = I minus its first index, for every increasing I.

    This ties the proxy map (including the signs of the 2D curl-div and 3D 2-form proxies) to
    the exterior derivative.
    """
    dim, cx, k = case
    mesh, _ = make_mesh_and_spaces(dim, n=2, order=1)
    X = SpatialCoordinate(mesh)
    for I in combinations(range(dim), k):
        lower = X[I[0]] * constant_form_proxy(I[1:], k - 1, dim, cx)
        diff = exterior_derivative(lower, k - 1, dim, cx) - constant_form_proxy(I, k, dim, cx)
        assert assemble(inner(diff, diff) * dx) < 1e-20


# ---------------------------------------------------------------------------------------------
# get_diff_form_space with a complex argument (TODO-diff-forms §4.1)
# ---------------------------------------------------------------------------------------------

# Stand-in for a DeRhamComplex: get_diff_form_space only reads these attributes.
FAKE_SPACES = SimpleNamespace(CG='CG', Hcurl='Hcurl', Hdiv='Hdiv', DG='DG', CGV='CGV', DGV='DGV')


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_get_diff_form_space_scalar_forms(dim):
    """Scalar k-forms map to CG, Hcurl/Hdiv and DG; the complex only matters for 2D 1-forms."""
    expected = {1: {None: ['CG', 'DG']},
                2: {'grad-curl': ['CG', 'Hcurl', 'DG'], 'curl-div': ['CG', 'Hdiv', 'DG']},
                3: {None: ['CG', 'Hcurl', 'Hdiv', 'DG']}}[dim]
    for cx, names in expected.items():
        for k, name in enumerate(names):
            assert get_diff_form_space(FAKE_SPACES, 'S', k, dim, cx) == name
    # 0- and n-forms need no complex; in 1D and 3D any complex is ignored.
    assert get_diff_form_space(FAKE_SPACES, 'S', 0, dim, None) == 'CG'
    assert get_diff_form_space(FAKE_SPACES, 'S', dim, dim, None) == 'DG'
    if dim != 2:
        for cx in ('curl-div', 'grad-curl'):
            for k, name in enumerate(expected[None]):
                assert get_diff_form_space(FAKE_SPACES, 'S', k, dim, cx) == name


def test_get_diff_form_space_2d_complex_validation():
    """2D 1-forms need a valid complex; a given complex is validated for every degree."""
    with pytest.raises(ValueError):
        get_diff_form_space(FAKE_SPACES, 'S', 1, 2, None)
    for k in (0, 1, 2):
        with pytest.raises(ValueError):
            get_diff_form_space(FAKE_SPACES, 'S', k, 2, 'div-curl')


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_get_diff_form_space_boolean_shim(dim):
    """The deprecated boolean nm1 still works (True = curl-div) and warns."""
    with pytest.warns(DeprecationWarning):
        assert get_diff_form_space(FAKE_SPACES, 'S', 0, dim, True) == 'CG'
    if dim == 2:
        with pytest.warns(DeprecationWarning):
            assert get_diff_form_space(FAKE_SPACES, 'S', 1, 2, True) == 'Hdiv'
        with pytest.warns(DeprecationWarning):
            assert get_diff_form_space(FAKE_SPACES, 'S', 1, 2, False) == 'Hcurl'


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("bundle", ['VV', 'CV'])
def test_get_diff_form_space_vector_bundles(dim, bundle):
    """Vector-/covector-valued 0- and n-forms are CGV/DGV; intermediate degrees need HdivV/HcurlV."""
    assert get_diff_form_space(FAKE_SPACES, bundle, 0, dim, None) == 'CGV'
    assert get_diff_form_space(FAKE_SPACES, bundle, dim, dim, None) == 'DGV'
    for k in range(1, dim):
        with pytest.raises(NotImplementedError):
            get_diff_form_space(FAKE_SPACES, bundle, k, dim, 'curl-div')
    # If a spaces object does provide the vector-valued spaces, they are used.
    spaces = SimpleNamespace(HdivV='HdivV', HcurlV='HcurlV', **vars(FAKE_SPACES))
    if dim == 2:
        assert get_diff_form_space(spaces, bundle, 1, 2, 'curl-div') == 'HdivV'
        assert get_diff_form_space(spaces, bundle, 1, 2, 'grad-curl') == 'HcurlV'
    if dim == 3:
        assert get_diff_form_space(spaces, bundle, 1, 3, None) == 'HcurlV'
        assert get_diff_form_space(spaces, bundle, 2, 3, None) == 'HdivV'


def test_get_diff_form_space_errors():
    """Unknown bundles and out-of-range degrees are rejected."""
    with pytest.raises(NotImplementedError):
        get_diff_form_space(FAKE_SPACES, 'T', 0, 2, 'curl-div')
    for dim in (1, 2, 3):
        for k in (-1, dim + 1):
            with pytest.raises(ValueError):
                get_diff_form_space(FAKE_SPACES, 'S', k, dim, 'curl-div')


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_get_diff_form_space_matches_form_space(dim):
    """On a real DeRhamComplex, get_diff_form_space agrees with form_space for every k and complex."""
    _, spaces = make_mesh_and_spaces(dim, n=2, order=1)
    for cx in COMPLEX_FOR_DIM[dim]:
        for k in range(dim + 1):
            assert get_diff_form_space(spaces, 'S', k, dim, cx) is form_space(spaces, k, dim, cx)


# ---------------------------------------------------------------------------------------------
# Interior product and Lie derivative (TODO-diff-forms §1.1, §1.2)
# ---------------------------------------------------------------------------------------------

POSITIVE_CASES = [c for c in ALL_CASES if c[2] >= 1]


def total(terms):
    """Sum of a non-empty list of UFL expressions (avoids adding a Python 0 to a vector)."""
    result = terms[0]
    for term in terms[1:]:
        result = result + term
    return result


def squared_norm(expr):
    """int expr . expr dx with the high quadrature degree of the trigonometric test fields."""
    return assemble(inner(expr, expr) * dx(degree=QDEG))


def classical_lie_derivative(u, a, k, dim, cx):
    """Lie derivative from the classical vector-calculus formulas, independent of Cartan's formula.

    0-forms: u . grad a. Densities: div(a u). Hcurl 1-forms (2D grad-curl, 3D):
    (u . grad) a + (grad u)^T a. 2D curl-div 1-forms: the same for the covector c = (a_1, -a_0)
    of the proxy, mapped back with a = rot c. 3D 2-forms (fluxes):
    (u . grad) a - (a . grad) u + a div u.
    """
    if dim == 1:
        return u * a.dx(0) if k == 0 else (a * u).dx(0)
    if k == 0:
        return dot(u, grad(a))
    if k == dim:
        return div(a * u)

    def covector_lie_derivative(w):
        """(L_u w)_i = u_j d_j w_i + w_j d_i u_j; UFL's grad(w)[i, j] is d_j w_i."""
        return dot(grad(w), u) + dot(transpose(grad(u)), w)

    if k == 1 and cx == 'curl-div':
        Lc = covector_lie_derivative(as_vector([a[1], -a[0]]))
        return as_vector([-Lc[1], Lc[0]])
    if k == 1:
        return covector_lie_derivative(a)
    return dot(grad(a), u) - dot(grad(u), a) + a * div(u)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_interior_product_of_zero_forms_is_absent(dim):
    """i_u and i_u^* of 0-forms are None (there are no (-1)-forms)."""
    for cx in COMPLEX_FOR_DIM[dim]:
        assert interior_product(None, None, 0, dim, cx) is None
        assert interior_product_adjoint(None, None, 0, dim, cx) is None


def test_interior_product_degree_validation():
    """Out-of-range degrees and invalid 2D complexes are rejected."""
    for func in (interior_product, interior_product_adjoint, lie_derivative_expr):
        with pytest.raises(ValueError):
            func(None, None, 3, 2, 'curl-div')
        with pytest.raises(ValueError):
            func(None, None, 1, 2, 'div-curl')


@pytest.mark.parametrize("case", POSITIVE_CASES, ids=case_id)
def test_interior_product_matches_basis_expansion(case):
    """i_u a equals the exterior-algebra rule i_u dx^I = sum_j (-1)^j u_{I_j} dx^{I - I_j}.

    a = sum_I c_I dx^I is built from constant_form_proxy (whose signs are tied to d by
    test_constant_form_proxy_matches_d_of_coordinates), so this checks every row and sign of the
    interior product table, including the 2D curl-div proxies, independently of its implementation.
    """
    dim, cx, k = case
    mesh, _ = make_mesh_and_spaces(dim, n=2, order=1)
    X = SpatialCoordinate(mesh)
    rng = numpy.random.default_rng(2024 + 10 * dim + k + (5 if cx == 'curl-div' else 0))
    u = random_field(X, 1, dim, rng)
    component = (lambda i: u) if dim == 1 else (lambda i: u[i])
    a_terms, expected_terms = [], []
    for I in combinations(range(dim), k):
        c = random_field(X, 0, dim, rng)
        a_terms.append(c * constant_form_proxy(I, k, dim, cx))
        for j, axis in enumerate(I):
            rest = I[:j] + I[j + 1:]
            expected_terms.append((-1) ** j * c * component(axis) * constant_form_proxy(rest, k - 1, dim, cx))
    a = total(a_terms)
    iua = interior_product(u, a, k, dim, cx)
    reference = squared_norm(iua)
    assert reference > 1e-6  # not vacuous
    assert squared_norm(iua - total(expected_terms)) < 1e-20 * max(1.0, reference)


@pytest.mark.parametrize("case", POSITIVE_CASES, ids=case_id)
def test_interior_product_adjoint_identity(case):
    """inner(i_u a, b) = inner(a, i_u^* b) pointwise for smooth k-form a and (k-1)-form b."""
    dim, cx, k = case
    mesh, _ = make_mesh_and_spaces(dim, n=2, order=1)
    X = SpatialCoordinate(mesh)
    rng = numpy.random.default_rng(77 + 10 * dim + k + (5 if cx == 'curl-div' else 0))
    u = random_field(X, 1, dim, rng)
    a = random_field(X, k, dim, rng)
    b = random_field(X, k - 1, dim, rng)
    lhs = inner(interior_product(u, a, k, dim, cx), b)
    rhs = inner(a, interior_product_adjoint(u, b, k, dim, cx))
    reference = assemble(lhs * lhs * dx(degree=QDEG))
    assert reference > 1e-6
    assert assemble((lhs - rhs) ** 2 * dx(degree=QDEG)) < 1e-20 * max(1.0, reference)


@pytest.mark.parametrize("case", [c for c in ALL_CASES if c[2] >= 2], ids=case_id)
def test_interior_product_squared_is_zero(case):
    """i_u (i_u a) = 0 (the interior product is antisymmetric in its vector slots)."""
    dim, cx, k = case
    mesh, _ = make_mesh_and_spaces(dim, n=2, order=1)
    X = SpatialCoordinate(mesh)
    rng = numpy.random.default_rng(5 + 10 * dim + k)
    u = random_field(X, 1, dim, rng)
    a = random_field(X, k, dim, rng)
    iua = interior_product(u, a, k, dim, cx)
    assert squared_norm(iua) > 1e-6
    assert squared_norm(interior_product(u, iua, k - 1, dim, cx)) < 1e-20


@pytest.mark.parametrize("case", ALL_CASES, ids=case_id)
def test_lie_derivative_matches_classical_formulas(case):
    """Cartan's formula d(i_u a) + i_u(d a) equals the classical Lie derivative of every case."""
    dim, cx, k = case
    mesh, _ = make_mesh_and_spaces(dim, n=3)
    X = SpatialCoordinate(mesh)
    rng = numpy.random.default_rng(31 + 10 * dim + k + (5 if cx == 'curl-div' else 0))
    u = random_field(X, 1, dim, rng)
    a = random_field(X, k, dim, rng)
    lie = lie_derivative_expr(u, a, k, dim, cx)
    reference = squared_norm(lie)
    assert reference > 1e-6
    assert squared_norm(lie - classical_lie_derivative(u, a, k, dim, cx)) < 1e-18 * max(1.0, reference)


@pytest.mark.parametrize("case", D_CASES, ids=case_id)
def test_lie_derivative_commutes_with_d(case):
    """d(L_u a) = L_u(d a) for smooth u and a."""
    dim, cx, k = case
    mesh, _ = make_mesh_and_spaces(dim, n=3)
    X = SpatialCoordinate(mesh)
    rng = numpy.random.default_rng(13 + 10 * dim + k + (5 if cx == 'curl-div' else 0))
    u = random_field(X, 1, dim, rng)
    a = random_field(X, k, dim, rng)
    d_of_lie = exterior_derivative(lie_derivative_expr(u, a, k, dim, cx), k, dim, cx)
    lie_of_d = lie_derivative_expr(u, exterior_derivative(a, k, dim, cx), k + 1, dim, cx)
    reference = squared_norm(lie_of_d)
    assert reference > 1e-6
    assert squared_norm(d_of_lie - lie_of_d) < 1e-18 * max(1.0, reference)


def test_interior_product_of_density_is_flux():
    """i_u rho = rho u (curl-div, 3D) and rho rot u (grad-curl), so d(i_u rho) = div(rho u) in 2D."""
    for dim, cx in ((2, 'curl-div'), (2, 'grad-curl'), (3, None)):
        mesh, _ = make_mesh_and_spaces(dim, n=2, order=1)
        X = SpatialCoordinate(mesh)
        rng = numpy.random.default_rng(3 + dim)
        u = random_field(X, 1, dim, rng)
        rho = random_field(X, 0, dim, rng)
        flux = interior_product(u, rho, dim, dim, cx)
        expected = rho * as_vector([-u[1], u[0]]) if cx == 'grad-curl' else rho * u
        assert squared_norm(flux - expected) < 1e-24
        assert squared_norm(exterior_derivative(flux, dim - 1, dim, cx) - div(rho * u)) < 1e-18


@pytest.mark.parametrize("cx", ['grad-curl', 'curl-div'])
@pytest.mark.parametrize("mesh_type, simplicial, family", [('icosahedral-sphere', True, 'P-'),
                                                          ('cubed-sphere', False, 'Q')])
def test_interior_product_on_sphere(mesh_type, simplicial, family, cx):
    """On an immersed sphere i_u and i_u^* are adjoint, tangential, and i_u i_u = 0 (discrete fields).

    u is a random Hdiv Function (tangential through the Piola map); the rotations use the cell
    normal (n x u), as surface_normal sets up for manifold meshes.
    """
    parameters = {'mesh': {'type': mesh_type, 'simplicial_cells': simplicial, 'refinement': 2},
                  'spatial-discretization': {'family': family, 'order': 1, 'lump_mass': False}}
    mesh, spaces = get_mesh_and_spaces(parameters, None)
    rng = numpy.random.default_rng(11)

    def random_function(V):
        """Function in V with standard normal degrees of freedom."""
        f = Function(V)
        f.dat.data[:] = rng.standard_normal(f.dat.data.shape)
        return f

    n = CellNormal(mesh)
    u = random_function(spaces.Hdiv)
    for k in (1, 2):
        a = random_function(form_space(spaces, k, 2, cx))
        b = random_function(form_space(spaces, k - 1, 2, cx))
        iua = interior_product(u, a, k, 2, cx)
        lhs = inner(iua, b)
        rhs = inner(a, interior_product_adjoint(u, b, k, 2, cx))
        reference = assemble(lhs * lhs * dx)
        assert reference > 1e-8
        assert assemble((lhs - rhs) ** 2 * dx) < 1e-20 * max(1.0, reference)
        # Vector-valued results are tangential: i_u of the 2-form, and i_u^* into the 1-forms.
        vector_result = iua if k == 2 else interior_product_adjoint(u, b, k, 2, cx)
        assert assemble(dot(vector_result, n) ** 2 * dx) < 1e-20 * assemble(inner(vector_result, vector_result) * dx)
        if k == 2:
            assert assemble(interior_product(u, iua, 1, 2, cx) ** 2 * dx) < 1e-20 * max(1.0, reference)


# ---------------------------------------------------------------------------------------------
# FormType (TODO-diff-forms step 2)
# ---------------------------------------------------------------------------------------------

def test_form_type_normalizes_and_validates():
    """FormType validates degree and bundle and stores the canonical complex."""
    assert FormType(1, 3, 'S', 'curl-div').complex is None   # ignored in 3D
    assert FormType(0, 1).complex is None
    assert FormType(1, 2, 'S', 'curl-div').complex == 'curl-div'
    assert FormType(2, 2, 'CV', 'grad-curl') == FormType(2, 2, 'CV', 'grad-curl')
    with pytest.raises(ValueError):
        FormType(3, 2, 'S', 'curl-div')
    with pytest.raises(ValueError):
        FormType(1, 2, 'S', None)                  # 2D needs a complex
    with pytest.raises(ValueError):
        FormType(0, 2, 'T', 'curl-div')            # unknown bundle
    with pytest.raises(Exception):
        FormType(0, 1).degree = 1                  # frozen


def test_form_type_space():
    """FormType.space is get_diff_form_space for its fields."""
    assert FormType(1, 2, 'S', 'curl-div').space(FAKE_SPACES) == 'Hdiv'
    assert FormType(1, 2, 'S', 'grad-curl').space(FAKE_SPACES) == 'Hcurl'
    assert FormType(2, 2, 'CV', 'curl-div').space(FAKE_SPACES) == 'DGV'
    assert FormType(2, 3).space(FAKE_SPACES) == 'Hdiv'
    with pytest.raises(NotImplementedError):
        FormType(1, 3, 'VV').space(FAKE_SPACES)
