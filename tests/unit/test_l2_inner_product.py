"""The lumped L2 inner product of field variables (TODO-optimization-backends.md section 3.7, Phase 5).

dimswe.optimize_common.lumped_l2_scaling gives per-dof factors sqrt(|Omega| / m_i), with m_i the
lumped mass; used as scaling factors they turn every backend's Euclidean inner product into the
L2 one. Checked here: the factors on the double-vortex state space (every variable's lumped
masses add up to the domain's area), DG0 on a graded mesh (the cell volumes), the rejection of a
space without positive row sums, and the point of it all: on a quadratic L2 misfit over a graded
mesh, L-BFGS (SciPy and TAO) needs one or two iterations with the L2 inner product, however
graded and fine the mesh, and more and more with the Euclidean one.
"""

import numpy as np
import pytest

pytest.importorskip("firedrake")

from firedrake import (Constant, Function, FunctionSpace, IntervalMesh, TestFunction, UnitSquareMesh,  # noqa: E402
                       assemble, dx)

from dimswe.optimize_common import INNER_PRODUCTS, ReducedProblem, lumped_l2_scaling, run_minimize  # noqa: E402
from tests.gradient_helpers import build_model  # noqa: E402


def test_inner_products():
    assert INNER_PRODUCTS == ('l2', 'auto')


def test_state_factors_follow_the_lumped_mass():
    setup = build_model()
    x, _, _ = setup.model.get_x_var("layout")
    factors = lumped_l2_scaling(x, setup.model.spaces.dx)
    assert factors.size == sum(sub.dat.data_ro.size for sub in x.subfunctions) and np.all(factors > 0)
    # sum_i m_i / |Omega| = 1 per scalar component: v (2 components), h and S give 4 on one rank
    if setup.model.mesh.comm.size == 1:
        components = sum(int(np.prod(sub.ufl_shape, dtype=int)) for sub in x.subfunctions)
        assert np.sum(1.0 / factors ** 2) == pytest.approx(components, rel=1e-10)


def graded_mesh(n, ratio):
    """An interval mesh of n cells on [0, 1] whose cell sizes grow geometrically by ratio overall."""
    mesh = IntervalMesh(n, 1.0)
    edges = np.geomspace(1.0, ratio, n)
    nodes = np.concatenate([[0.0], np.cumsum(edges)]) / np.sum(edges)
    # the coordinate array is (n,) on Firedrake releases and (n, 1) on main: rank the flat values
    coordinates = np.ravel(mesh.coordinates.dat.data_ro)
    ranks = np.argsort(np.argsort(coordinates))
    mesh.coordinates.dat.data[:] = np.reshape(nodes[ranks], mesh.coordinates.dat.data_ro.shape)
    return mesh


def test_dg0_factors_are_the_cell_volumes():
    mesh = graded_mesh(20, 30.0)
    V = FunctionSpace(mesh, "DG", 0)
    volumes = assemble(TestFunction(V) * dx).dat.data_ro
    np.testing.assert_allclose(lumped_l2_scaling(Function(V)), np.sqrt(1.0 / volumes), rtol=1e-12)


def test_spaces_without_positive_row_sums_are_rejected():
    # P2 on triangles: the row sums at the vertices are zero
    V = FunctionSpace(UnitSquareMesh(2, 2), "CG", 2)
    with pytest.raises(ValueError, match="nonpositive"):
        lumped_l2_scaling(Function(V))


def misfit_problem(n, inner_product):
    """J(x) = 0.5 int (x - f)^2 dx on a DG0 field over a graded mesh (exact: the cell volumes)."""
    mesh = graded_mesh(n, 100.0)
    V = FunctionSpace(mesh, "DG", 0)
    volumes = np.asarray(assemble(TestFunction(V) * dx).dat.data_ro)
    target = Function(V).interpolate(Constant(1.0) + 0.5 * mesh.coordinates[0] ** 2).dat.data_ro.copy()

    def fun(x):
        return 0.5 * float(np.sum(volumes * (x - target) ** 2))

    def jac(x):
        return volumes * (x - target)

    scale = lumped_l2_scaling(Function(V)) if inner_product == "auto" else None
    return ReducedProblem(fun, jac, np.zeros(n), scaling_factors=scale), target


@pytest.mark.parametrize("backend, method", [("scipy", "L-BFGS-B"), ("tao", "lmvm")])
def test_l2_inner_product_makes_lbfgs_mesh_independent(backend, method):
    if backend == "tao":
        pytest.importorskip("petsc4py")
    iterations = {}
    for inner_product in ("l2", "auto"):
        for n in (16, 64, 256):
            problem, target = misfit_problem(n, inner_product)
            x, res = run_minimize(problem, backend=backend, method=method, gtol=1e-10, ftol=0.0, maxiter=500,
                                  return_result=True, verbose=False)
            np.testing.assert_allclose(x, target, atol=1e-6)
            iterations[inner_product, n] = res.nit
    # the L2 geometry turns the Hessian (the cell volumes) into a multiple of the identity: L-BFGS
    # converges at once on every mesh; the Euclidean one sees the cell volumes' spread
    assert all(iterations["auto", n] <= 2 for n in (16, 64, 256)), iterations
    assert iterations["l2", 256] > iterations["auto", 256] + 3, iterations
