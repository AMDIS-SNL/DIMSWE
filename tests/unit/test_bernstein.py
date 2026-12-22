"""Tests of dimswe.bernstein on every cell type (plans/dg-positivity-limiter-plan.md 2.1).

On intervals, triangles, tetrahedra, affine and bilinear quadrilaterals, the curved cubed sphere,
extruded hexahedra, prisms and extruded 2D cells, with DG degrees 0-3:

- the coefficients reconstruct the field exactly: sum_j b_j B_j(xi) = q, measured in L2 with the
  reference measure, so the bound min_j b_j <= q holds on the whole cell (B_j >= 0, sum B_j = 1,
  tests/unit/test_bernstein_basis.py);
- the projection's operator is diagonal (one solve gives the coefficients on every geometry);
- the weighted mean sum_j beta_j b_j equals the model's discrete cell mean with the given measure;
- on affine cells the mean weights are 1/M.
"""
from types import SimpleNamespace

import numpy as np
import pytest
from firedrake import (ExtrudedMesh, Function, FunctionSpace, TestFunction, TrialFunction, UnitCubeMesh,
                       CubedSphereMesh, UnitIntervalMesh, UnitSquareMesh, assemble, dx, pi, sin, solve)
import ufl

from dimswe.bernstein import BernsteinCoefficients, ufl_attribute
from dimswe.firedrake_compat import cell_node_array


def _bilinear_square():
    """A quadrilateral mesh of the unit square with interior vertices moved: bilinear, non-affine cells."""
    mesh = UnitSquareMesh(3, 3, quadrilateral=True)
    coords = mesh.coordinates.dat.data
    x, y = coords[:, 0].copy(), coords[:, 1].copy()
    coords[:, 0] = x + 0.06 * np.sin(2 * np.pi * x) * np.sin(2 * np.pi * y)
    coords[:, 1] = y + 0.04 * np.sin(2 * np.pi * x) * np.sin(4 * np.pi * y)
    return mesh


MESHES = {
    'interval': lambda: UnitIntervalMesh(4),
    'triangle': lambda: UnitSquareMesh(3, 3),
    'tetrahedron': lambda: UnitCubeMesh(2, 2, 2),
    'quadrilateral': lambda: UnitSquareMesh(3, 3, quadrilateral=True),
    'bilinear-quadrilateral': _bilinear_square,
    'cubed-sphere': lambda: CubedSphereMesh(1.0, refinement_level=1, degree=2),
    'hexahedron': lambda: ExtrudedMesh(UnitSquareMesh(2, 2, quadrilateral=True), 2),
    'prism': lambda: ExtrudedMesh(UnitSquareMesh(2, 2), 2),
    'extruded-2d': lambda: ExtrudedMesh(UnitIntervalMesh(3), 2),
}
AFFINE = {'interval', 'triangle', 'tetrahedron', 'quadrilateral', 'hexahedron', 'prism', 'extruded-2d'}


def density_space(mesh, degree):
    """The scalar DG space of a density: DG on simplices and extruded meshes, DQ on quadrilaterals."""
    cellname = mesh.ufl_cell().cellname
    cellname = cellname() if callable(cellname) else cellname
    family = 'DQ' if cellname == 'quadrilateral' else 'DG'
    return FunctionSpace(mesh, family, degree)


def random_field(space, seed):
    """A DG Function with random dof values (seeded)."""
    q = Function(space)
    q.dat.data[:] = np.random.default_rng(seed).normal(size=q.dat.data.shape)
    return q


def coefficients_of(bernstein, q):
    """Solve the (diagonal) projection for the Bernstein coefficients of q."""
    b = Function(bernstein.space)
    lhs, rhs = bernstein.coefficient_expressions(q, TestFunction(bernstein.space), TrialFunction(bernstein.space))
    solve(lhs == rhs, b, solver_parameters={'ksp_type': 'preonly', 'pc_type': 'jacobi'})
    return b


@pytest.mark.parametrize('degree', [0, 1, 2, 3])
@pytest.mark.parametrize('name', sorted(MESHES))
def test_coefficients_reconstruct_the_field(name, degree):
    """sum_j b_j B_j(xi) = q exactly, and the mean weights give the discrete cell mean."""
    if name == 'tetrahedron' and degree == 3:
        pytest.skip('M = 20 coefficients of 384 dofs: covered by degree 2')
    mesh = MESHES[name]()
    space = density_space(mesh, degree)
    measure = dx(domain=mesh, degree=3 * max(degree, 1) + 2)
    # an integer, or a (horizontal, vertical) tuple on extruded meshes
    element_degree = ufl_attribute(space.ufl_element(), 'degree')
    bernstein = BernsteinCoefficients(SimpleNamespace(mesh=mesh, dx=measure), element_degree)
    q = random_field(space, seed=degree)
    b = coefficients_of(bernstein, q)

    # reconstruction, measured with the reference measure (a polynomial of degree 2k in xi: exact)
    reconstruction = sum(b[j] * B for j, B in enumerate(bernstein.basis_functions))
    error = assemble((q - reconstruction)**2 / bernstein.jacobian * bernstein.dx)
    size = assemble(q**2 / bernstein.jacobian * bernstein.dx)
    assert error <= 1e-22 * size, (name, degree, error, size)

    # the weighted mean is the cell mean with the measure
    V0 = FunctionSpace(mesh, 'DG', 0)
    volumes = assemble(TestFunction(V0) * measure).dat.data_ro
    means = assemble(q * TestFunction(V0) * measure).dat.data_ro / volumes
    weighted = assemble(bernstein.mean(b) * TestFunction(V0) * measure).dat.data_ro / volumes
    assert np.allclose(weighted, means, rtol=1e-10, atol=1e-12 * np.abs(q.dat.data_ro).max())

    if name in AFFINE:
        assert np.allclose(bernstein.mean_weights.dat.data_ro, 1.0 / bernstein.ncoeff, rtol=1e-10)


@pytest.mark.parametrize('name', ['triangle', 'bilinear-quadrilateral', 'cubed-sphere', 'prism'])
def test_projection_operator_is_diagonal(name):
    """The lhs of the projection is |Khat| / |Khat| = 1 times the identity: diagonal on every geometry."""
    mesh = MESHES[name]()
    degree = 1 if name != 'prism' else (1, 1)
    bernstein = BernsteinCoefficients(SimpleNamespace(mesh=mesh, dx=dx(domain=mesh)), degree)
    lhs, _ = bernstein.coefficient_expressions(Function(density_space(mesh, 1)), TestFunction(bernstein.space),
                                               TrialFunction(bernstein.space))
    matrix = assemble(lhs).petscmat
    diagonal = matrix.getDiagonal().array
    assert np.allclose(diagonal, 1.0, rtol=1e-12)
    assert np.isclose(matrix.norm(), np.sqrt(np.sum(diagonal**2)), rtol=1e-12)


def test_minimum_is_the_vertex_minimum_for_degree_one():
    """For DG1 the coefficients are the vertex values, so minimum() is the exact cell minimum."""
    mesh = UnitSquareMesh(4, 4)
    space = FunctionSpace(mesh, 'DG', 1)
    x, y = ufl.SpatialCoordinate(mesh)
    q = Function(space).interpolate(sin(2 * pi * x) * sin(3 * pi * y) - 0.2)
    bernstein = BernsteinCoefficients(SimpleNamespace(mesh=mesh, dx=dx(domain=mesh)), 1)
    b = coefficients_of(bernstein, q)
    # the dofs of the default DG variant on simplices are moments, not point values: sample the vertices
    vertices = FunctionSpace(mesh, 'DG', 1, variant='equispaced')
    vertex_values = Function(vertices).interpolate(q)
    vertex_min = vertex_values.dat.data_ro[cell_node_array(vertices)].min(axis=1)
    V0 = FunctionSpace(mesh, 'DG', 0)
    minimum = Function(V0).interpolate(bernstein.minimum(b))
    assert np.allclose(minimum.dat.data_ro[cell_node_array(V0)[:, 0]], vertex_min, rtol=1e-10, atol=1e-12)
