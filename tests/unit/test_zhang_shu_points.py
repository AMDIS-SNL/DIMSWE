"""Tests of the Zhang-Shu point sets (dimswe.zhang_shu_points, plans/dg-positivity-limiter-plan.md 2.6).

The construction needs only numpy, scipy, FIAT and FInAT:

- on an interval the CFL fraction is the Gauss-Lobatto endpoint weight of Zhang & Shu (2010):
  1/2, 1/6, 1/6, 1/12, 1/12 for degrees 1-5;
- on the unit square and cube (degree 1) it is that value divided by the dimension (1/4, 1/6), the
  tensor construction;
- on every cell type the weights are non-negative, decompose the reference integral exactly for the
  density space (with det J's degree on non-affine tensor cells), and every facet point is in the set;
- the FInAT facet rules DIMSWE uses on triangles are permutation-symmetric (checked by the guard).
"""
import numpy as np
import pytest

from dimswe.bernstein_basis import ReferenceBernsteinBasis, factor_degrees
from dimswe.zhang_shu_points import (SUM_RANGE, ZhangShuPointSet, is_permutation_symmetric, largest_sum_exponent,
                                    simplex_rule)

pytest.importorskip('FIAT')
pytest.importorskip('scipy')


@pytest.mark.parametrize('degree,expected', [(1, 1 / 2), (2, 1 / 6), (3, 1 / 6), (4, 1 / 12), (5, 1 / 12)])
def test_interval_reproduces_zhang_shu(degree, expected):
    """1D: t is the Gauss-Lobatto endpoint weight 1/(N(N-1)), 2N - 3 >= degree."""
    assert ZhangShuPointSet((1,), degree, ('degree', 3 * degree)).cfl_fraction == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize('factors,expected', [((1, 1), 1 / 4), ((1, 1, 1), 1 / 6)])
def test_tensor_cells_degree_one(factors, expected):
    """Unit square and cube, degree 1: the tensor construction's 1/2 divided by the dimension."""
    assert ZhangShuPointSet(factors, 1, ('degree', 6)).cfl_fraction == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize('factors', [(1,), (2,), (3,), (1, 1), (1, 1, 1), (2, 1)], ids=str)
@pytest.mark.parametrize('degree', [1, 2])
@pytest.mark.parametrize('increase', [0, 1])
def test_decomposition_is_exact_and_non_negative(factors, degree, increase):
    """w >= 0, exactness on the density space (plus det J's degree), and t > 0."""
    if increase and (len(factors) == 1):
        pytest.skip('the increase only applies to non-affine tensor cells')
    point_set = ZhangShuPointSet(factors, degree, ('degree', 3 * (degree + 1)), increase)
    basis = ReferenceBernsteinBasis(factors, degree + increase)
    coords = [point_set.points[:, i] for i in range(point_set.dimension)]
    values = np.array([np.broadcast_to(np.asarray(b, float), (len(point_set.points),)) for b in basis.functions(coords)])
    assert np.allclose(values @ point_set.weights, float(basis.volume) / basis.size, atol=1e-12)
    assert point_set.weights.min() >= 0
    facet = point_set.facet_weight_sums > 0
    assert point_set.cfl_fraction > 0
    assert np.all(point_set.weights[facet] >= point_set.cfl_fraction * point_set.facet_weight_sums[facet] * (1 - 1e-9))
    # the facet points are all in the pruned groups
    pruned = np.vstack([np.array([np.concatenate(c) for c in __import__('itertools').product(*g)])
                        for g in point_set.groups])
    for x in point_set.points[facet]:
        assert np.min(np.linalg.norm(pruned - x, axis=1)) < 1e-12


def test_gll_facet_rule_on_quadrilaterals():
    """Lumped-mass (GLL) facet rules give the same degree-1 fraction 1/4 on the unit square."""
    assert ZhangShuPointSet((1, 1), 1, ('gll', 2)).cfl_fraction == pytest.approx(1 / 4, rel=1e-9)


@pytest.mark.parametrize('degree', [3, 6, 9, 12, 15])
def test_triangle_facet_rules_are_symmetric(degree):
    """FInAT's default triangle rules (the facets of tetrahedra) are invariant under vertex permutations."""
    points, weights = simplex_rule(2, ('degree', degree))
    assert is_permutation_symmetric(points, weights)


@pytest.mark.parametrize('width', [1e-10, 1e-8, 1e-6, 1e-3, 0.2])
def test_the_point_sum_and_its_square_stay_in_range(width):
    """exponent: auto keeps (n_d / s)^p between 10^-145 and 10^145 for n_d from d / 50 to 25."""
    p, scale = largest_sum_exponent(width), np.sqrt(width / 2)
    assert (width / 50 / scale)**p >= 10.0**(-SUM_RANGE) * (1 - 1e-9)
    assert (25.0 / scale)**p <= 10.0**SUM_RANGE * (1 + 1e-9)
    assert (width / 50 / scale)**(p + 1) < 10.0**(-SUM_RANGE)


def test_factor_degrees():
    """One degree per simplex factor: a (horizontal, vertical) degree is expanded over the horizontal factors."""
    import ufl
    quadrilateral, triangle, interval = (ufl.Cell(name) for name in ('quadrilateral', 'triangle', 'interval'))
    assert factor_degrees(quadrilateral, 2) == (2, 2)
    assert factor_degrees(ufl.TensorProductCell(quadrilateral, interval), (2, 1)) == (2, 2, 1)
    assert factor_degrees(ufl.TensorProductCell(triangle, interval), (2, 1)) == (2, 1)
    assert factor_degrees(triangle, 3) == (3,)
