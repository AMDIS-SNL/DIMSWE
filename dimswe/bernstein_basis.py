"""Bernstein bases on reference cells that are products of simplices, with exact dual bases.

Pure Python (fractions, itertools): no Firedrake import, so the basis algebra can be tested anywhere.
dimswe.bernstein uses it to build UFL expressions in the reference coordinates of a mesh cell.

Every reference cell of DIMSWE is a product of reference simplices (plans/dg-positivity-limiter-plan.md
section 2.1):

- interval = S1, triangle = S2, tetrahedron = S3;
- quadrilateral = S1 x S1, hexahedron = S1 x S1 x S1;
- extruded cells, recursively: quadrilateral x interval = S1 x S1 x S1, interval x interval = S1 x S1,
  prism = triangle x interval = S2 x S1.

On the reference simplex S_d = {t_i >= 0, sum t_i <= 1} (Firedrake's UFC simplex, volume 1/d!) the
barycentric coordinates are l_0 = 1 - sum t_i and l_i = t_i, and the Bernstein polynomials of degree k
are B_a = k!/a! l^a for the multi-indices a = (a_0, ..., a_d) with sum(a) = k. They are non-negative and a
partition of unity. On a product cell the basis is the product of the factors' bases.

The L2 dual basis psi_i = sum_m D[i][m] B_m, with D = G^-1 and G the exact Gram matrix, satisfies
int_K psi_i B_j = delta_ij over the reference cell. So the Bernstein coefficients of a polynomial q of
the space are b_j = int_K q psi_j dxi.

Expressions are built with + - * and ** only, so the same functions return UFL expressions for UFL
coordinates and numbers or numpy arrays for numeric coordinates.
"""
from fractions import Fraction
from functools import reduce
from itertools import product
from math import factorial

# Simplex factors of the reference cells that are not tensor-product cells, by UFL cell name.
SIMPLEX_FACTORS = {
    'interval': (1,),
    'triangle': (2,),
    'tetrahedron': (3,),
    'quadrilateral': (1, 1),
    'hexahedron': (1, 1, 1),
}


def _attribute(obj, name):
    """Return obj.name, calling it if it is a method (UFL turned several methods into properties)."""
    value = getattr(obj, name)
    return value() if callable(value) else value


def cell_simplex_factors(cell):
    """Return the dimensions of the simplex factors of a UFL cell, for example (2, 1) for a prism.

    Tensor-product cells (extruded meshes) are split recursively into their sub-cells.

    Raises:
        NotImplementedError: for a cell that is not a product of simplices.
    """
    sub_cells = getattr(cell, 'sub_cells', None)
    if sub_cells is not None:
        sub_cells = _attribute(cell, 'sub_cells')
        if len(sub_cells) > 0:
            return tuple(dim for sub in sub_cells for dim in cell_simplex_factors(sub))
    name = _attribute(cell, 'cellname')
    if name not in SIMPLEX_FACTORS:
        raise NotImplementedError(f'Bernstein coefficients are not available on {name} cells')
    return SIMPLEX_FACTORS[name]


def factor_degrees(cell, degree):
    """The polynomial degree of every simplex factor of a UFL cell, as a tuple.

    A tuple degree (tensor-product elements on extruded cells, (horizontal, vertical)) is expanded to the
    factors of each sub-cell: (k, l) on quadrilateral x interval gives (k, k, l).
    """
    if not isinstance(degree, (tuple, list)):
        return (degree,) * len(cell_simplex_factors(cell))
    sub_cells = _attribute(cell, 'sub_cells')
    return tuple(k for sub, k in zip(sub_cells, degree) for _ in cell_simplex_factors(sub))


def simplex_multi_indices(dim, degree):
    """Return the multi-indices (a_0, ..., a_dim) with sum = degree, ordered by (a_1, ..., a_dim).

    For dim = 1 the order is that of the powers of t: index i is (degree - i, i), as in the 1D
    Bernstein polynomial B_i(t) = C(degree, i) t^i (1 - t)^(degree - i).
    """
    indices = []
    for tail in product(range(degree + 1), repeat=dim):
        if sum(tail) <= degree:
            indices.append((degree - sum(tail),) + tail)
    return indices


def _multi_factorial(alpha):
    """Return prod_i alpha_i! of a multi-index."""
    return reduce(lambda acc, a: acc * factorial(a), alpha, 1)


def simplex_gram_matrix(dim, degree):
    """Return the exact Gram matrix G_ab = int_{S_dim} B_a B_b of the Bernstein basis, as Fractions.

    Uses int_{S_d} l^g = g! / (sum(g) + d)! on the UFC reference simplex (volume 1/d!), so
    G_ab = (k!/a!)(k!/b!) (a + b)! / (2k + d)!.
    """
    indices = simplex_multi_indices(dim, degree)
    k_fact = factorial(degree)
    denominator = factorial(2 * degree + dim)

    def entry(a, b):
        """G_ab = (k!/a!)(k!/b!)(a+b)!/(2k+d)!, exactly."""
        numerator = k_fact * k_fact * _multi_factorial([x + y for x, y in zip(a, b)])
        return Fraction(numerator, _multi_factorial(a) * _multi_factorial(b) * denominator)

    return [[entry(a, b) for b in indices] for a in indices]


def invert_exact(matrix):
    """Return the inverse of a square matrix of Fractions by exact Gauss-Jordan elimination."""
    n = len(matrix)
    augmented = [list(row) + [Fraction(int(i == j)) for j in range(n)] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = next(r for r in range(col, n) if augmented[r][col] != 0)
        augmented[col], augmented[pivot] = augmented[pivot], augmented[col]
        scale = augmented[col][col]
        augmented[col] = [value / scale for value in augmented[col]]
        for r in range(n):
            if r != col and augmented[r][col] != 0:
                factor = augmented[r][col]
                augmented[r] = [a - factor * b for a, b in zip(augmented[r], augmented[col])]
    return [row[n:] for row in augmented]


def _power(x, n):
    """x**n without the trivial powers (UFL never sees, or differentiates, x**0 or x**1)."""
    if n == 0:
        return 1
    if n == 1:
        return x
    return x**n


def _product(factors):
    """Return the product of a list of expressions, or 1 for an empty list."""
    return reduce(lambda acc, f: f if isinstance(acc, int) and acc == 1 else acc * f, factors, 1)


class SimplexBernsteinFactor:
    """The Bernstein basis of degree `degree` on the reference simplex of dimension `dim`.

    Attributes:
        dim: the simplex dimension.
        degree: the polynomial degree.
        indices: the multi-indices, in basis order (simplex_multi_indices).
        dual: the exact dual-basis matrix D = G^-1 (Fractions).
        volume: the reference volume 1/dim! (a Fraction).
    """

    def __init__(self, dim, degree):
        if dim < 1 or degree < 0:
            raise ValueError(f'invalid simplex factor: dim={dim}, degree={degree}')
        self.dim = dim
        self.degree = degree
        self.indices = simplex_multi_indices(dim, degree)
        self.dual = invert_exact(simplex_gram_matrix(dim, degree))
        self.volume = Fraction(1, factorial(dim))

    @property
    def size(self):
        """Number of basis functions, C(degree + dim, dim)."""
        return len(self.indices)

    def barycentric(self, t):
        """Return the barycentric coordinates (l_0, ..., l_dim) of the reference coordinates t."""
        if len(t) != self.dim:
            raise ValueError(f'expected {self.dim} reference coordinates, got {len(t)}')
        return [1 - sum(t)] + list(t)

    def functions(self, t):
        """Return the basis functions B_a(t) as expressions, in basis order."""
        lam = self.barycentric(t)
        k_fact = factorial(self.degree)
        result = []
        for alpha in self.indices:
            coefficient = k_fact // _multi_factorial(alpha)
            monomial = _product([_power(l, a) for l, a in zip(lam, alpha)])
            result.append(monomial if coefficient == 1 else coefficient * monomial)
        return result

    def dual_functions(self, t, exact=False):
        """Return the dual basis functions psi_i(t) = sum_m D[i][m] B_m(t), in basis order.

        Args:
            exact: keep the Fraction coefficients (numeric checks); by default they are floats.
        """
        basis = self.functions(t)
        convert = (lambda value: value) if exact else float
        return [sum(convert(self.dual[i][m]) * basis[m] for m in range(self.size)) for i in range(self.size)]


class ReferenceBernsteinBasis:
    """The Bernstein basis on a reference cell that is a product of simplices.

    Args:
        factors: the dimensions of the simplex factors, for example (2, 1) for a prism.
        degree: the polynomial degree per factor: one integer for all factors, or one per factor.

    Attributes:
        factors: the SimplexBernsteinFactor of every factor.
        indices: the basis multi-indices, one tuple of factor indices per basis function.
        size: the number of basis functions M.
        volume: the reference volume (a Fraction).
    """

    def __init__(self, factors, degree):
        factors = tuple(factors)
        degrees = tuple(degree) if isinstance(degree, (tuple, list)) else (degree,) * len(factors)
        if len(degrees) != len(factors):
            raise ValueError(f'{len(degrees)} degrees given for {len(factors)} simplex factors')
        self.factors = [SimplexBernsteinFactor(dim, k) for dim, k in zip(factors, degrees)]
        self.indices = list(product(*[range(f.size) for f in self.factors]))
        self.volume = reduce(lambda acc, f: acc * f.volume, self.factors, Fraction(1))

    @classmethod
    def for_cell(cls, cell, degree):
        """The basis on the reference cell of a UFL cell, with one degree for every simplex factor.

        A tuple degree (tensor-product elements on extruded cells, (horizontal, vertical)) is expanded
        to the factors of each sub-cell.
        """
        return cls(cell_simplex_factors(cell), factor_degrees(cell, degree))

    @property
    def dimension(self):
        """The dimension of the reference cell (the number of reference coordinates)."""
        return sum(f.dim for f in self.factors)

    @property
    def size(self):
        """The number of basis functions M (the number of Bernstein coefficients per cell)."""
        return len(self.indices)

    def _split(self, xi):
        """Split the reference coordinates into the coordinates of each simplex factor."""
        xi = list(xi)
        if len(xi) != self.dimension:
            raise ValueError(f'expected {self.dimension} reference coordinates, got {len(xi)}')
        parts, start = [], 0
        for f in self.factors:
            parts.append(xi[start:start + f.dim])
            start += f.dim
        return parts

    def _products(self, per_factor):
        """Return the products over the factors of per-factor lists, in basis order."""
        return [_product([per_factor[f][i] for f, i in enumerate(index)]) for index in self.indices]

    def functions(self, xi):
        """Return the M basis functions at the reference coordinates xi (expressions)."""
        parts = self._split(xi)
        return self._products([f.functions(t) for f, t in zip(self.factors, parts)])

    def dual_functions(self, xi, exact=False):
        """Return the M dual basis functions at xi: int_K psi_i B_j dxi = delta_ij."""
        parts = self._split(xi)
        return self._products([f.dual_functions(t, exact=exact) for f, t in zip(self.factors, parts)])

    def mean_weight(self):
        """The weight 1/M of every coefficient in the cell mean on an affine cell (a Fraction).

        int_K B_j dxi = vol(K) / M for every j on products of simplices, so the mean of q = sum b_j B_j
        is the plain average of the coefficients on affine cells.
        """
        return Fraction(1, self.size)
