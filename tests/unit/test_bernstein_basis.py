"""Unit tests of dimswe.bernstein_basis: Bernstein bases on products of simplices and their exact duals.

The basis algebra is pure Python, so these tests need only numpy, UFL and FIAT (for quadrature):

- the dual basis is exactly dual (with Fractions) and numerically dual under FIAT quadrature, on every
  reference cell DIMSWE uses (S1, S2, S3, S1xS1, S1xS1xS1, S2xS1, S1xS1 extruded) and degrees 0-3;
- the basis is a non-negative partition of unity, and every basis function has the integral |K|/M,
  so the cell mean is the plain average of the coefficients on affine cells;
- the 1D Gram matrix equals the closed form of the old box implementation;
- UFL cells (including tensor-product cells) are split into the right simplex factors.
"""
from fractions import Fraction
from math import comb

import numpy as np
import pytest
import ufl

from dimswe.bernstein_basis import (ReferenceBernsteinBasis, SimplexBernsteinFactor, cell_simplex_factors,
                                    simplex_gram_matrix)

FIAT = pytest.importorskip('FIAT')

FACTORS = [(1,), (2,), (3,), (1, 1), (1, 1, 1), (2, 1)]


def reference_rule(factors, degree):
    """A tensor product of FIAT simplex rules of the given degree, exact for polynomials of that degree."""
    points, weights = None, None
    for dim in factors:
        rule = FIAT.create_quadrature(FIAT.ufc_simplex(dim), degree)
        p, w = np.array(rule.get_points()), np.array(rule.get_weights())
        if points is None:
            points, weights = p, w
        else:
            points = np.array([np.concatenate([a, b]) for a in points for b in p])
            weights = np.array([a * b for a in weights for b in w])
    return points, weights


def evaluate(expressions, shape):
    """Evaluate a list of numeric expressions (numbers or arrays) to an array of the given shape each."""
    return np.array([np.broadcast_to(np.asarray(e, dtype=float), shape) for e in expressions])


@pytest.mark.parametrize('factors', FACTORS, ids=str)
@pytest.mark.parametrize('degree', [0, 1, 2, 3])
def test_dual_basis_is_dual_under_quadrature(factors, degree):
    """int psi_i B_j = delta_ij, the basis is >= 0, sums to 1, and every B_j integrates to |K|/M."""
    basis = ReferenceBernsteinBasis(factors, degree)
    points, weights = reference_rule(factors, 2 * degree + 2)
    xi = [points[:, i] for i in range(basis.dimension)]
    B = evaluate(basis.functions(xi), weights.shape)
    psi = evaluate(basis.dual_functions(xi), weights.shape)
    assert np.allclose((psi * weights) @ B.T, np.eye(basis.size), atol=1e-9)
    assert B.min() >= -1e-14
    assert np.allclose(B.sum(axis=0), 1.0)
    assert np.allclose(B @ weights, float(basis.volume) / basis.size)
    assert basis.mean_weight() == Fraction(1, basis.size)


@pytest.mark.parametrize('dim,degree', [(1, 2), (2, 2), (3, 1)])
def test_simplex_dual_is_exact(dim, degree):
    """D G = I exactly (Fractions), and the sizes are C(degree + dim, dim)."""
    factor = SimplexBernsteinFactor(dim, degree)
    gram = simplex_gram_matrix(dim, degree)
    product = [[sum(factor.dual[i][m] * gram[m][j] for m in range(factor.size)) for j in range(factor.size)]
               for i in range(factor.size)]
    assert product == [[Fraction(int(i == j)) for j in range(factor.size)] for i in range(factor.size)]
    assert factor.size == comb(degree + dim, dim)


@pytest.mark.parametrize('p', [0, 1, 2, 3])
def test_1d_gram_matrix_matches_closed_form(p):
    """The 1D Gram matrix is int_0^1 B_m B_n = C(p,m) C(p,n) / ((2p+1) C(2p, m+n)), as before."""
    expected = [[Fraction(comb(p, m) * comb(p, n), (2 * p + 1) * comb(2 * p, m + n)) for n in range(p + 1)]
                for m in range(p + 1)]
    assert simplex_gram_matrix(1, p) == expected


def test_1d_basis_order_matches_powers_of_t():
    """Index i of the 1D basis is C(p, i) t^i (1 - t)^(p - i)."""
    t = np.linspace(0, 1, 7)
    basis = SimplexBernsteinFactor(1, 3)
    for i, value in enumerate(basis.functions([t])):
        assert np.allclose(np.broadcast_to(value, t.shape), comb(3, i) * t**i * (1 - t)**(3 - i))


@pytest.mark.parametrize('cell,factors', [
    (ufl.interval, (1,)), (ufl.triangle, (2,)), (ufl.tetrahedron, (3,)),
    (ufl.quadrilateral, (1, 1)), (ufl.hexahedron, (1, 1, 1)),
    (ufl.TensorProductCell(ufl.triangle, ufl.interval), (2, 1)),
    (ufl.TensorProductCell(ufl.quadrilateral, ufl.interval), (1, 1, 1)),
    (ufl.TensorProductCell(ufl.interval, ufl.interval), (1, 1)),
], ids=str)
def test_cell_simplex_factors(cell, factors):
    """UFL cells, including tensor-product cells, are split into their simplex factors."""
    assert cell_simplex_factors(cell) == factors


def test_tuple_degree_is_expanded_per_sub_cell():
    """A (horizontal, vertical) degree gives each factor of a sub-cell that sub-cell's degree."""
    basis = ReferenceBernsteinBasis.for_cell(ufl.TensorProductCell(ufl.quadrilateral, ufl.interval), (2, 1))
    assert [f.degree for f in basis.factors] == [2, 2, 1]
    assert basis.size == 3 * 3 * 2


def test_wrong_number_of_coordinates_raises():
    """The basis checks the number of reference coordinates."""
    with pytest.raises(ValueError):
        ReferenceBernsteinBasis((2,), 1).functions([0.1])
