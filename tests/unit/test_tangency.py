"""Tangential velocities on spheres: the constraint (dimswe.tangency) and the constrained mass solves (dimswe.assembly.MassSolver).

A velocity with three Cartesian components is kept tangential at the nodes by solving v = T (T^T M T)^{-1} T^T b, with two tangent vectors per node in T.
The tests check the matrix T and the nodal projection, which inverse of T^T M T is chosen for each kind of space, that all of them agree with a
factorization and give the Galerkin solution, and what is rejected. test_tangential_velocities.py runs whole models with it.
"""
import numpy as np
import pytest

pytest.importorskip("firedrake")

from firedrake import (COMM_WORLD, Cofunction, CubedSphereMesh, Function, FunctionSpace, IcosahedralSphereMesh,  # noqa: E402
                       SpatialCoordinate, TestFunction, TestFunctions, TorusMesh, TrialFunction, TrialFunctions, UnitSquareMesh,
                       VectorFunctionSpace, as_vector, assemble, dx, inner)

from dimswe.assembly import AffineSolver, MassSolver, PersistentProjector, mass_solver_key  # noqa: E402
from dimswe.meshes import gauss_lobatto_legendre_cube_rule  # noqa: E402
from dimswe.numpy_helpers import component_dats, create_flattened_numpy_arr_from_mixed_function, write_owned_values  # noqa: E402
from dimswe.tangency import TangencyConstraint, is_origin_sphere, tangent_vectors, tangential  # noqa: E402

DIRECT = {'ksp_type': 'preonly', 'pc_type': 'lu'}
RTOL = 1e-12

#: case -> (sphere, element, degree, lumped, expected inverse)
CASES = {
    'H1 lumped': ('cubed', 'CG', 3, True, 'diagonal'),
    'H1 quadrilaterals': ('cubed', 'CG', 2, False, 'ksp'),
    'H1 triangles': ('icosahedral', 'CG', 2, False, 'ksp'),
    'LP quadrilaterals': ('cubed', 'DQ', 1, False, 'cellwise'),
    'LP triangles': ('icosahedral', 'DG', 2, False, 'cellwise'),
}


def sphere(name, degree):
    """A coarse sphere with coordinates of a degree."""
    mesh = (CubedSphereMesh if name == 'cubed' else IcosahedralSphereMesh)(1.0, refinement_level=1, degree=degree)
    mesh.init_cell_orientations(SpatialCoordinate(mesh))
    return mesh


def setup_case(case):
    """(vector space, scalar space, measure, expected inverse) of a case."""
    name, element, degree, lumped, expected = CASES[case]
    mesh = sphere(name, degree)
    measure = dx(scheme=gauss_lobatto_legendre_cube_rule(dimension=2, degree=degree)) if lumped else dx(degree=3 * degree + 3)
    return VectorFunctionSpace(mesh, element, degree), FunctionSpace(mesh, element, degree), measure, expected


def mass(space, measure):
    """The mass form of a (mixed) space."""
    if len(space) == 1:
        return inner(TrialFunction(space), TestFunction(space)) * measure
    return sum(inner(u, v) * measure for u, v in zip(TrialFunctions(space), TestFunctions(space)))


def random_rhs(space, seed):
    """A random right-hand side, with normal parts."""
    rng = np.random.default_rng(seed + 100 * COMM_WORLD.rank)
    b = Cofunction(space.dual())
    for dat in component_dats(b):
        write_owned_values(dat, rng.standard_normal(dat.data_ro.shape))
    return b


def norm_of_difference(x, y):
    """|x - y| / |y| of the values of two Functions or Cofunctions."""
    with x.dat.vec_ro as a, y.dat.vec_ro as b:
        difference = a.copy()
        difference.axpy(-1.0, b)
        return difference.norm() / b.norm()


def pairing(b, x):
    """The sum of the products of the values of a right-hand side and a solution."""
    with b.dat.vec_ro as first, x.dat.vec_ro as second:
        return first.dot(second)


def check_constrained_solves(case):
    """The inverse chosen for a case is the expected one, and it gives the symmetric Galerkin solve among the tangential fields."""
    V, _, measure, expected = setup_case(case)
    form, tangency = mass(V, measure), TangencyConstraint(V)
    solver, factored = MassSolver(form, DIRECT, tangency=tangency), MassSolver(form, dict(DIRECT, mass_inverse='factor'), tangency=tangency)
    a, b, x, y, z = random_rhs(V, 1), random_rhs(V, 2), Function(V), Function(V), Function(V)
    for _ in range(2):  # the first solve sets up and checks the inverse
        solver.solve(x, a)
    factored.solve(y, a)
    solver.solve(z, b, scale=-1.0)
    assert (solver.method, factored.method) == (expected, 'ksp'), solver.inverse_notes
    assert norm_of_difference(x, y) < RTOL
    assert tangency.normal_part(x) < RTOL
    assert abs(pairing(b, x) + pairing(a, z)) < RTOL * abs(pairing(a, x))
    # Galerkin: M x and b agree on the tangential test functions, but not on the others
    image, rhs = assemble(inner(x, TestFunction(V)) * measure), a.copy(deepcopy=True)
    assert norm_of_difference(image, rhs) > 0.1
    tangency.project(image)
    tangency.project(rhs)
    assert norm_of_difference(image, rhs) < RTOL


@pytest.mark.parametrize('case', CASES)
def test_constrained_solves(case):
    """See check_constrained_solves."""
    check_constrained_solves(case)


@pytest.mark.mpi
@pytest.mark.parametrize('case', CASES)
def test_constrained_solves_in_parallel(case):
    """The same on 2 ranks: offsets of the tangent basis, cell blocks and factorization of distributed matrices."""
    if COMM_WORLD.size < 2:
        pytest.skip('run with mpiexec -n 2 pytest -m mpi')
    check_constrained_solves(case)


@pytest.mark.parametrize('case, expected', [('H1 lumped', 'diagonal'), ('LP triangles', 'fieldsplit(cellwise, cellwise, cellwise)'),
                                            ('H1 triangles', 'ksp')])
def test_mixed_space(case, expected):
    """In a mixed space only the constrained fields change, wherever they stand; the others are solved as before."""
    V, Q, measure, _ = setup_case(case)
    for W, index in ((V * Q * Q, 0), (Q * V * Q, 1)):
        form, tangency = mass(W, measure), TangencyConstraint(W, (index,))
        solver = MassSolver(form, DIRECT, tangency=tangency)
        b, x = random_rhs(W, 3), Function(W)
        solver.solve(x, b)
        assert solver.method == expected, solver.inverse_notes
        for i, part in enumerate(x.subfunctions):
            space = V if i == index else Q
            alone, rhs = Function(space), Cofunction(space.dual())
            write_owned_values(rhs.dat, b.subfunctions[i].dat.data_ro)
            MassSolver(mass(space, measure), DIRECT, tangency=TangencyConstraint(V) if i == index else None).solve(alone, rhs)
            assert np.allclose(part.dat.data_ro, alone.dat.data_ro, rtol=0, atol=RTOL * np.abs(alone.dat.data_ro).max())


def test_basis_and_projection():
    """T has orthonormal columns and T T^T is the nodal projection I - x x^T/|x|^2, on Functions and on flattened arrays."""
    V, Q, _, _ = setup_case('LP triangles')
    W = Q * V
    tangency = TangencyConstraint(W, (1,))
    basis = tangency.basis()
    assert basis.getSize() == (W.dim(), Q.dim() + 2 * V.dim() // 3)
    x = Function(W)
    for part, seed in zip(x.subfunctions, (1, 2)):
        write_owned_values(part.dat, np.random.default_rng(seed).standard_normal(part.dat.data_ro.shape))
    flat = create_flattened_numpy_arr_from_mixed_function(x)
    with x.dat.vec_ro as values:
        reduced, projected = basis.createVecRight(), values.duplicate()
        basis.multTranspose(values, reduced)
        basis.mult(reduced, projected)
        again = reduced.duplicate()
        basis.multTranspose(projected, again)
        again.axpy(-1.0, reduced)
        assert again.norm() < RTOL * reduced.norm()
    expected = tangency.project_flat(flat)
    assert tangency.normal_part(x) > 0.1
    tangency.project(x)
    assert tangency.normal_part(x) < RTOL
    assert np.allclose(create_flattened_numpy_arr_from_mixed_function(x), expected, rtol=0, atol=1e-14)
    with x.dat.vec_ro as values:
        projected.axpy(-1.0, values)
        assert projected.norm() < RTOL * values.norm()
    # the scalar field is left alone
    assert np.array_equal(expected[:Q.dim()], flat[:Q.dim()])
    assert tangency.field(0) is None and tangency.field(1).normal_part(x.subfunctions[1]) < RTOL
    vectors = tangent_vectors(np.eye(3))
    assert np.allclose(np.einsum('nki,nkj->nij', vectors, vectors), np.eye(2)) and np.allclose(np.einsum('nki,nk->ni', vectors, np.eye(3)), 0.0)


def test_tangential_expression():
    """tangential removes the radial part at every point, keeps solid-body rotation, and does nothing on a flat mesh."""
    mesh = sphere('icosahedral', 2)
    x, V = SpatialCoordinate(mesh), VectorFunctionSpace(mesh, 'CG', 2)
    v = Function(V).interpolate(as_vector([x[1], 1.0, x[0] * x[2]]))
    assert assemble(inner(tangential(v), x) ** 2 * dx) < 1e-28
    rotation = Function(V).interpolate(as_vector([-x[1], x[0], 0.0 * x[2]]))
    assert assemble(inner(tangential(rotation) - rotation, tangential(rotation) - rotation) * dx) < 1e-28
    flat = Function(VectorFunctionSpace(UnitSquareMesh(1, 1), 'CG', 1))
    assert tangential(flat) is flat


def test_constrained_projection():
    """PersistentProjector with a constraint gives the best tangential approximation, which is not the projection with the normal part removed."""
    V, _, _, _ = setup_case('H1 triangles')
    x, tangency = SpatialCoordinate(V.mesh()), TangencyConstraint(V)
    expression, target = as_vector([x[1] + 1.0, x[0] ** 2, x[2] - x[0]]), Function(V)
    PersistentProjector(target, expression, {}, DIRECT, tangency=tangency).project()
    assert tangency.normal_part(target) < RTOL
    # assembled apart, as in the projection: the estimated quadrature degree of the difference would be another one
    residual, rhs = (assemble(inner(f, TestFunction(V)) * dx) for f in (target, expression))
    write_owned_values(residual.dat, residual.dat.data_ro - rhs.dat.data_ro)
    size = np.abs(residual.dat.data_ro).max()
    tangency.project(residual)
    assert np.abs(residual.dat.data_ro).max() < 1e-12 * size
    plain = Function(V).project(expression, solver_parameters=DIRECT)
    tangency.project(plain)
    assert norm_of_difference(plain, target) > 1e-4
    with pytest.raises(ValueError, match='direct solver parameters'):
        PersistentProjector(target, expression, {}, {'ksp_type': 'cg'}, tangency=tangency)


def test_what_is_rejected():
    """Surfaces other than spheres, fields without 3 values per node, walls together with the constraint, and solves without a mass solver."""
    V, Q, measure, _ = setup_case('H1 quadrilaterals')
    tangency = TangencyConstraint(V)
    with pytest.raises(ValueError, match='3 values per node'):
        TangencyConstraint(Q)
    torus = TorusMesh(6, 4, 1.0, 0.4)
    assert is_origin_sphere(V.mesh()) and not is_origin_sphere(torus) and not is_origin_sphere(UnitSquareMesh(2, 2))
    with pytest.raises(ValueError, match='spheres around the origin'):
        TangencyConstraint(VectorFunctionSpace(torus, 'CG', 1))
    with pytest.raises(NotImplementedError, match='essential boundary conditions'):
        MassSolver(mass(V, measure), DIRECT, bcs=[object()], tangency=tangency)
    with pytest.raises(ValueError, match='need a mass solver'):
        AffineSolver(None, Function(V), None, None, tangency=tangency)


def test_shared_solvers_are_kept_apart():
    """The constraint is part of the key of a shared mass solver."""
    V, _, measure, _ = setup_case('H1 quadrilaterals')
    form = mass(V, measure)
    keys = {mass_solver_key(form, DIRECT), mass_solver_key(form, DIRECT, tangency=TangencyConstraint(V))}
    assert len(keys) == 2 and mass_solver_key(form, DIRECT, tangency=TangencyConstraint(V)) in keys
