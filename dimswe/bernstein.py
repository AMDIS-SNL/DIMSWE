"""Bernstein coefficients of DG fields on every cell type, written in UFL in reference coordinates.

On each cell a field q of the identity-mapped DG spaces of DIMSWE (DG, DQ, DPC; no Piola map) is a
polynomial in the reference coordinates xi of the cell, whatever the cell's shape or mapping (affine,
bilinear, curved, immersed manifold). In the Bernstein basis of the reference cell
(dimswe.bernstein_basis: products of simplex Bernstein bases),

    q = sum_j b_j B_j(xi),   B_j >= 0,   sum_j B_j = 1,

so the coefficients bound the field on the whole cell, min_j b_j <= q(x) <= max_j b_j, with equality of
the minimum for degree <= 1 (the coefficients are then the vertex values). They are linear in q:

    b_j = int_Khat q psi_j dxi = int_K q psi_j(xi) 1/abs(det J) dx,

with psi_j the exact L2 dual basis of the reference cell. As a projection onto a DG0 vector space the
operator is vol(Khat) times the identity on every cell, so the solve is diagonal. The 1/abs(det J) cancels
the measure's abs(det J) pointwise, so a quadrature rule of degree 2k in the reference coordinates
integrates the right-hand side exactly on every geometry (plans/dg-positivity-limiter-plan.md 2.1).

The cell mean in the sense of the model's own measure is q_mean = sum_j beta_j b_j, with the constant
weights beta_j = Q_K(B_j) / Q_K(1) (Q_K the cell integral with that measure), assembled once. On affine
cells beta_j = 1/M. Since q = sum_j b_j B_j exactly, q_mean is the model's discrete mean, also where the
measure is not exact (curved cells).

Used by the positivity diagnostics (dimswe.positivity) and by the positivity limiter
(dimswe.positivity_limiter).
"""
from math import comb

import numpy as np
from firedrake import Function, FunctionSpace, TestFunction, VectorFunctionSpace, as_vector, assemble, dot, inner, min_value
import ufl
# Firedrake does not re-export these geometric quantities: take them from UFL
from ufl.geometry import CellCoordinate, JacobianDeterminant

from .bernstein_basis import (ReferenceBernsteinBasis, cell_simplex_factors, invert_exact,
                              simplex_gram_matrix)

__all__ = ['BernsteinCoefficients', 'ReferenceBernsteinBasis', 'bernstein_polynomial', 'field_degree',
           'has_bernstein_coefficients', 'invert_exact', 'ufl_attribute']


def bernstein_polynomial(p, i, t):
    """Return the 1D Bernstein polynomial B_i^p(t) = C(p, i) t^i (1 - t)^(p - i) on [0, 1].

    Zero powers are left out rather than written as t**0, so UFL never sees (or differentiates)
    a power with exponent zero.
    """
    value = comb(p, i)
    if i > 0:
        value = value * t**i
    if p - i > 0:
        value = value * (1 - t)**(p - i)
    return value


def bernstein_gram_matrix(p):
    """Return the exact 1D Gram matrix G_mn = int_0^1 B_m^p B_n^p dt as Fractions."""
    return simplex_gram_matrix(1, p)


def ufl_attribute(obj, name):
    """Return obj.name, calling it if it is a method.

    UFL and Firedrake have turned several of these methods into properties (for example
    Cell.cellname), so this supports both the older and the newer versions.
    """
    value = getattr(obj, name)
    return value() if callable(value) else value


def has_bernstein_coefficients(spaces):
    """Return whether the mesh's cells are products of simplices, so Bernstein coefficients exist.

    True for every cell type DIMSWE builds (intervals, triangles, tetrahedra, quadrilaterals,
    hexahedra and the extruded cells).
    """
    try:
        cell_simplex_factors(spaces.mesh.ufl_cell())
    except NotImplementedError:
        return False
    return True


def field_degree(space):
    """Return the polynomial degree per direction of a scalar function space (max over directions)."""
    degree = ufl_attribute(space.ufl_element(), 'degree')
    return max(degree) if isinstance(degree, tuple) else degree


def _quadrature_degree(degree):
    """Quadrature degree 2k that integrates q psi_j exactly in reference coordinates (k = max degree)."""
    k = max(degree) if isinstance(degree, (tuple, list)) else degree
    return max(2 * k, 1)


class BernsteinCoefficients():
    """Bernstein coefficients of scalar DG fields of a given degree, as a DG0 vector Function.

    Args:
        spaces: the DeRhamComplex (its mesh and default cell measure are used).
        degree: the polynomial degree per direction: an integer, or a (horizontal, vertical) tuple for
            tensor-product elements on extruded meshes.
        measure: the cell measure that defines the cell mean (default: spaces.dx, the model's own
            measure, so the mean is the model's discrete mean).

    Attributes:
        basis: the ReferenceBernsteinBasis of the cell.
        ncoeff: the number of coefficients M per cell.
        space: the DG0 vector space of dimension M holding the coefficients.
        mean_weights: the DG0 vector Function beta (constant in time).

    coefficient_expressions() gives the [lhs, rhs] of the (diagonal) projection; mean() and minimum()
    give the cell mean and the whole-cell lower bound from the coefficients; values() lists them.
    """

    def __init__(self, spaces, degree, measure=None):
        self.degree = degree
        self.mesh = spaces.mesh
        self.basis = ReferenceBernsteinBasis.for_cell(self.mesh.ufl_cell(), degree)
        self.ncoeff = self.basis.size
        self.space = VectorFunctionSpace(self.mesh, 'DG', 0, dim=self.ncoeff)
        xi = CellCoordinate(self.mesh)
        coordinates = [xi[i] for i in range(self.basis.dimension)]
        self.basis_functions = self.basis.functions(coordinates)
        self.dual_functions = self.basis.dual_functions(coordinates)
        # abs(det J) (the pseudo-determinant on immersed manifolds); 1/abs(det J) turns dx into dxi.
        self.jacobian = abs(JacobianDeterminant(self.mesh))
        self.reference_volume = float(self.basis.volume)
        # q psi_j has degree 2k in each reference coordinate, so degree 2k is exact on every geometry
        self.dx = ufl.Measure('dx', domain=self.mesh, metadata={'quadrature_degree': _quadrature_degree(degree)})
        self.cell_measure = spaces.dx if measure is None else measure
        self.mean_weights = self._assemble_mean_weights()

    def _assemble_mean_weights(self):
        """Assemble beta_j = Q_K(B_j) / Q_K(1) with the cell measure, once (constant DG0 vector)."""
        weights = Function(self.space, name='bernstein_mean_weights')
        integrals = assemble(inner(TestFunction(self.space), as_vector(self.basis_functions)) * self.cell_measure)
        V0 = FunctionSpace(self.mesh, 'DG', 0)
        volumes = assemble(TestFunction(V0) * self.cell_measure)
        # DG0 vector and scalar spaces on one mesh share their node numbering; with M = 1 the vector
        # data is flat, so reshape to (cells, M) explicitly before dividing by the cell volumes
        values = np.asarray(integrals.dat.data_ro).reshape(-1, self.ncoeff)
        volumes = np.asarray(volumes.dat.data_ro).reshape(-1, 1)
        weights.dat.data[:] = (values / volumes).reshape(weights.dat.data.shape)
        return weights

    def coefficient_expressions(self, a, bhat, b):
        """Return [lhs, rhs] defining the Bernstein coefficients b of a (bhat the test function).

        lhs = (1/vol(Khat)) int_K bhat . b 1/abs(det J) dx = bhat . b (diagonal),
        rhs = int_K a (psi . bhat) 1/abs(det J) dx = bhat . (int_Khat a psi dxi).
        b may be a TrialFunction (diagnostics) or a Function (aux variables of the limiter).
        """
        moments = as_vector([a * psi for psi in self.dual_functions])
        lhs = (1.0 / self.reference_volume) * inner(bhat, b) / self.jacobian * self.dx
        rhs = inner(bhat, moments) / self.jacobian * self.dx
        return [lhs, rhs]

    def component_expressions(self, a, bhat, b, j):
        """Return [lhs, rhs] for the coefficient j alone, as a scalar DG0 unknown b (bhat its test function).

        The same diagonal equation as row j of coefficient_expressions. The limiter keeps the M
        coefficients as M scalar aux variables: a single vector-valued aux space fails to preallocate in
        the release Firedrake's mixed aux block (PyOP2, block size > 1 in a one-block mixed space).
        """
        lhs = (1.0 / self.reference_volume) * inner(bhat, b) / self.jacobian * self.dx
        rhs = inner(bhat, a * self.dual_functions[j]) / self.jacobian * self.dx
        return [lhs, rhs]

    def mean_of(self, values):
        """Return the cell mean sum_j beta_j v_j from a list of the M coefficient values."""
        return sum(self.mean_weights[j] * value for j, value in enumerate(values))

    def values(self, b):
        """Return the M coefficients of b as a list of UFL expressions."""
        return [b[k] for k in range(self.ncoeff)]

    def mean(self, b):
        """Return the cell mean of the field, sum_j beta_j b_j (the model's discrete mean)."""
        return dot(self.mean_weights, b)

    def minimum(self, b):
        """Return the smallest coefficient, a lower bound of the field on the whole cell (not smooth)."""
        values = self.values(b)
        result = values[0]
        for value in values[1:]:
            result = min_value(result, value)
        return result
