"""Zhang-Shu point sets for the positivity limiter's point-set bound (plans/dg-positivity-limiter-plan.md 2.6).

A Zhang-Shu point set S_K of a cell contains every quadrature point of the model's facet rule on every
facet, plus interior points, with weights w_x >= 0 that decompose the cell integral exactly for the
density space: int_K q = sum_x w_x q(x). If the limited density is non-negative on S_K, forward Euler
with a monotone flux keeps the cell mean non-negative under the CFL condition

    dt * lambda * rho_K / t <= 1,   t = min over facet points x of w_x / (sum of the facet weights at x),

with rho_K = max_F (vol(F) / vol(Fhat)) (vol(Khat) / vol(K)) the cell's geometry factor (1 on the reference cell) and
lambda the largest flux speed. Larger t means a larger admissible step.

Construction, the same for every cell that is a product of simplices (dimswe.bernstein_basis):

- candidates: the facet points; points on the segments from each facet point across the cell, at
  Gauss-Lobatto nodes (towards the opposite vertex of a simplex factor, which is the collapsed-coordinate
  construction of Zhang, Xia & Shu (2012) on triangles; across an interval factor, which is the
  tensor construction of Zhang & Shu (2010)); and the points of a positive interior rule;
- weights: a linear program maximizes t subject to exactness on the density space and w >= 0.

The published constructions are feasible points of the LP, so its optimum is at least as good: on an
interval it reproduces the Gauss-Lobatto endpoint weight 1/(N(N-1)) (1/2 for degree 1, 1/6 for degrees
2 and 3). The point set and the facet-weight sums are unique, and so is t; only the decomposition weights
may not be, and the limiter does not use them.

Point sets are organized in groups. A group is a tensor product of one point array per simplex factor
(one array for simplicial cells), so that every group is a valid FInAT quadrature rule on the mesh cell,
also on quadrilaterals, hexahedra and extruded cells. The limiter's aux variable sums
n_d(q(x))^p over all groups with unit weights (ZhangShuBound).

The construction (ZhangShuPointSet) needs only numpy, scipy, FIAT and FInAT; ZhangShuBound uses
Firedrake.
"""
from functools import lru_cache
from itertools import product
from math import ceil, factorial

import numpy as np

from .bernstein_basis import ReferenceBernsteinBasis
from .positivity_limiter import MAX_EXPONENT, limited_value, scaling_factor, smooth_negative_part

# A weight below this (relative to the largest) counts as zero in the LP solution.
WEIGHT_TOLERANCE = 1e-12


# ---------------------------------------------------------------------------------------------
# Reference simplices and their quadrature rules
# ---------------------------------------------------------------------------------------------

def simplex_vertices(dim):
    """The vertices of the UFC reference simplex of dimension dim: 0 and the unit vectors."""
    return np.vstack([np.zeros(dim), np.eye(dim)])


def _simplex_cell(dim):
    """The FIAT UFC reference simplex of a dimension (1, 2 or 3)."""
    import FIAT
    return FIAT.ufc_simplex(dim)


def simplex_rule(dim, spec):
    """(points, weights) of the model's rule on the reference simplex of dimension dim (dim >= 0).

    Args:
        spec: ('degree', d) for FInAT's default rule of degree d (the rule TSFC uses for an integer
            degree), or ('gll', r) for the Gauss-Lobatto-Legendre rule with r + 1 points (intervals only:
            the lumped-mass rules of the Q family).

    dim = 0 (the facet of an interval) gives the single point with weight 1.
    """
    if dim == 0:
        return np.zeros((1, 0)), np.ones(1)
    kind, value = spec
    if kind == 'gll':
        if dim != 1:
            raise ValueError('GLL rules exist only on intervals (Q family with lump_mass)')
        import FIAT
        rule = FIAT.quadrature.GaussLobattoLegendreQuadratureLineRule(_simplex_cell(1), value + 1)
        return np.array(rule.get_points(), dtype=float).reshape(-1, 1), np.array(rule.get_weights(), dtype=float)
    if kind != 'degree':
        raise ValueError(f'unknown quadrature spec {spec!r}')
    import finat
    rule = finat.quadrature.make_quadrature(_simplex_cell(dim), value)
    return np.array(rule.point_set.points, dtype=float).reshape(-1, dim), np.array(rule.weights, dtype=float)


def is_permutation_symmetric(points, weights, decimals=10):
    """True if a rule on the reference simplex is invariant under every permutation of the vertices.

    Facets shared by two simplices are seen in different vertex orders from the two sides, so the
    facet points of both cells coincide with the point set only for symmetric facet rules.
    """
    from itertools import permutations
    lam = np.column_stack([1 - points.sum(axis=1), points])
    reference = {tuple(np.round(np.append(l, w), decimals)) for l, w in zip(lam, weights)}
    return all({tuple(np.round(np.append(l[list(perm)], w), decimals)) for l, w in zip(lam, weights)} == reference
               for perm in permutations(range(lam.shape[1])))


def gauss_lobatto_nodes(npoints):
    """The Gauss-Lobatto-Legendre nodes on [0, 1] (npoints >= 2), from FIAT."""
    import FIAT
    rule = FIAT.quadrature.GaussLobattoLegendreQuadratureLineRule(_simplex_cell(1), npoints)
    return np.sort(np.array(rule.get_points(), dtype=float).ravel())


def simplex_facets(dim):
    """The facets of the reference simplex: (opposite vertex, facet vertices, facet measure) per facet."""
    vertices = simplex_vertices(dim)
    facets = []
    for j in range(dim + 1):
        others = [vertices[i] for i in range(dim + 1) if i != j]
        if dim == 1:
            measure = 1.0
        else:
            edges = np.array([v - others[0] for v in others[1:]])
            # (dim-1)-volume of the facet: sqrt(det(E E^T)) / (dim-1)!
            measure = np.sqrt(np.linalg.det(edges @ edges.T)) / factorial(dim - 1)
        facets.append((vertices[j], np.array(others), measure))
    return facets


def map_to_facet(points, facet_vertices):
    """Map points of the reference (dim-1)-simplex to a facet given by its vertices."""
    base = facet_vertices[0]
    if points.shape[1] == 0:
        return np.tile(base, (points.shape[0], 1))
    edges = facet_vertices[1:] - base
    return base + points @ edges


# ---------------------------------------------------------------------------------------------
# The point set of a reference cell
# ---------------------------------------------------------------------------------------------

class ZhangShuPointSet:
    """The Zhang-Shu point set and CFL fraction of a reference cell (a product of simplices).

    Args:
        factors: the dimensions of the simplex factors (dimswe.bernstein_basis.cell_simplex_factors).
        degree: the density's degree per factor (int or tuple).
        facet_spec: the model's facet rule: ('degree', d) or ('gll', r) (DeRhamComplex.quadrature_spec).
        exact_degree_increase: added to the degree for the exactness constraints; 1 on non-affine tensor
            cells, where the decomposition must also integrate det J (multilinear) exactly.

    Attributes:
        groups: list of tuples of per-factor point arrays; each group is a tensor product.
        points: all distinct points (n, dim), the union of the groups.
        facet_weight_sums: per point, the sum of its facet quadrature weights (0 for interior points).
        weights: one optimal decomposition (not unique; the limiter does not use it).
        cfl_fraction: t, the largest min over facet points of weight / facet weight sum.
        size: the number of points the limiter's sum runs over (with repetitions across groups).
    """

    def __init__(self, factors, degree, facet_spec, exact_degree_increase=0):
        self.factors = tuple(factors)
        self.degrees = tuple(degree) if isinstance(degree, (tuple, list)) else (degree,) * len(self.factors)
        self.facet_spec = facet_spec
        self.exact_degrees = tuple(k + exact_degree_increase for k in self.degrees)
        self.offsets = np.cumsum((0,) + self.factors)
        self.dimension = int(self.offsets[-1])
        self._build_candidates()
        self._solve()

    # -- candidates ------------------------------------------------------------------------------

    def _factor_rule(self, f):
        """The model's rule on the full simplex factor f (points, weights)."""
        return simplex_rule(self.factors[f], self.facet_spec)

    def _line_npoints(self, f):
        """Gauss-Lobatto points per segment: exact along the segment for the degree plus the collapse."""
        degree = self.exact_degrees[f] + self.factors[f] - 1
        return max(2, ceil((degree + 3) / 2))

    def _build_candidates(self):
        """Groups of candidate points: facet lines per (factor, facet), and the interior rule."""
        self.groups = []
        facet_records = []          # (group index, per-factor facet weights), for the facet points
        for f, dim_f in enumerate(self.factors):
            facet_points, facet_weights = simplex_rule(dim_f - 1, self.facet_spec)
            if dim_f - 1 >= 2 and not is_permutation_symmetric(facet_points, facet_weights):
                raise NotImplementedError(f'the facet rule {self.facet_spec} on the {dim_f - 1}-simplex is not '
                                          'symmetric, so neighbouring cells would see different facet points; '
                                          'use bound: bernstein')
            nodes = gauss_lobatto_nodes(self._line_npoints(f))
            for opposite, facet_vertices, measure in simplex_facets(dim_f):
                on_facet = map_to_facet(facet_points, facet_vertices)
                # weights in the facet's own measure: rule weights scaled from the reference (dim-1)-simplex
                scaled = facet_weights * (measure * factorial(max(dim_f - 1, 0)))
                # the segments from every facet point towards the opposite vertex, s = 0 (the facet point) .. 1
                line = np.array([(1 - s) * p + s * opposite for p in on_facet for s in nodes])
                per_factor = [self._factor_rule(g)[0] if g != f else line for g in range(len(self.factors))]
                self.groups.append(tuple(per_factor))
                # the facet points of this group are its s = 0 points, with the tensor weights
                weights_f = np.zeros(len(line))
                weights_f[::len(nodes)] = scaled
                facet_records.append((len(self.groups) - 1, f, weights_f))
        interior = tuple(simplex_rule(dim_f, ('degree', 2 * k + 2))[0] for dim_f, k in zip(self.factors, self.exact_degrees))
        self.groups.append(interior)
        self._facet_records = facet_records

    @staticmethod
    def _tensor_points(arrays):
        """The tensor product of per-factor point arrays, as an (n, dim) array (first factor slowest)."""
        return np.array([np.concatenate(combo) for combo in product(*arrays)])

    def _group_facet_weights(self, group_index, f, weights_f):
        """Facet weight of every point of a facet-line group: factor-f weight times the full rules' weights."""
        arrays = []
        for g in range(len(self.factors)):
            arrays.append(weights_f if g == f else self._factor_rule(g)[1])
        return np.array([np.prod(combo) for combo in product(*arrays)])

    # -- linear program --------------------------------------------------------------------------

    def _solve(self):
        """Merge duplicate points, then maximize t subject to exactness, w >= 0 and w_x >= t W_x."""
        from scipy.optimize import linprog
        all_points, all_facet = [], []
        for index, group in enumerate(self.groups):
            points = self._tensor_points(group)
            facet = np.zeros(len(points))
            for record_index, f, weights_f in self._facet_records:
                if record_index == index:
                    facet += self._group_facet_weights(index, f, weights_f)
            all_points.append(points)
            all_facet.append(facet)
        self.size = sum(len(p) for p in all_points)
        points = np.vstack(all_points)
        facet = np.concatenate(all_facet)
        # merge duplicates (shared facet points, corners of GLL rules): sum their facet weights
        keys = np.round(points, 12)
        _, inverse = np.unique(keys, axis=0, return_inverse=True)
        inverse = inverse.ravel()
        n = inverse.max() + 1
        merged = np.zeros((n, self.dimension))
        merged[inverse] = points
        facet_sums = np.zeros(n)
        np.add.at(facet_sums, inverse, facet)
        self.points = merged
        self.facet_weight_sums = facet_sums

        basis = ReferenceBernsteinBasis(self.factors, self.exact_degrees)
        coords = [merged[:, i] for i in range(self.dimension)]
        A = np.array([np.broadcast_to(np.asarray(b, dtype=float), (n,)) for b in basis.functions(coords)])
        b = np.full(basis.size, float(basis.volume) / basis.size)     # int_Khat B_j = vol(Khat) / M
        is_facet = facet_sums > 0
        # variables (w_1..w_n, t): minimize -t
        c = np.zeros(n + 1)
        c[-1] = -1.0
        A_ub = np.zeros((is_facet.sum(), n + 1))
        A_ub[np.arange(is_facet.sum()), np.flatnonzero(is_facet)] = -1.0
        A_ub[:, -1] = facet_sums[is_facet]
        result = linprog(c, A_ub=A_ub, b_ub=np.zeros(is_facet.sum()), A_eq=np.hstack([A, np.zeros((basis.size, 1))]),
                         b_eq=b, bounds=[(0, None)] * (n + 1), method='highs')
        if result.status != 0:
            raise RuntimeError(f'no Zhang-Shu point set found for factors {self.factors}, degree {self.degrees}: '
                               + result.message)
        weights = result.x[:n]
        weights[weights < WEIGHT_TOLERANCE * weights.max()] = 0.0
        self.weights = weights
        # the ratio the stored weights achieve (the LP's tolerances can leave the objective a hair above it)
        self.cfl_fraction = float(np.min(weights[is_facet] / facet_sums[is_facet]))
        self.reference_volume = float(basis.volume)
        self._prune(all_points, inverse, weights > 0, is_facet)

    def _prune(self, group_points, inverse, used, is_facet):
        """Drop candidates the decomposition does not use, so that the limiter's sum runs over fewer points.

        Facet points always stay (the CFL argument needs the limited density there). On simplicial cells
        a group is a plain point array, so unused points are dropped one by one; on product cells a group
        must stay a tensor product, so only a group without any used or facet point is dropped.
        """
        keep_point = used | is_facet
        groups, start = [], 0
        for group, points in zip(self.groups, group_points):
            indices = inverse[start:start + len(points)]
            start += len(points)
            mask = keep_point[indices]
            if len(self.factors) == 1:
                if mask.any():
                    groups.append((group[0][mask],))
            elif mask.any():
                groups.append(group)
        self.groups = groups
        self.size = sum(int(np.prod([len(a) for a in group])) for group in groups)


@lru_cache(maxsize=None)
def zhang_shu_point_set(factors, degree, facet_spec, exact_degree_increase=0):
    """The (cached) ZhangShuPointSet of a reference cell, degree and facet rule."""
    return ZhangShuPointSet(factors, degree, facet_spec, exact_degree_increase)


# ---------------------------------------------------------------------------------------------
# The bound (Firedrake)
# ---------------------------------------------------------------------------------------------

def _cells_are_affine(mesh, tolerance=1e-12):
    """True if det J is constant on every cell (affine cells), checked once by assembly."""
    from firedrake import Function, FunctionSpace, TestFunction, assemble, dx
    from ufl.geometry import JacobianDeterminant
    V0 = FunctionSpace(mesh, 'DG', 0)
    J = abs(JacobianDeterminant(mesh))
    measure = dx(domain=mesh, degree=4)
    volume = assemble(TestFunction(V0) * measure).dat.data_ro
    mean = Function(V0)
    mean.dat.data[:] = assemble(J * TestFunction(V0) * measure).dat.data_ro / volume
    variance = assemble((J - mean)**2 * measure)
    size = assemble(J**2 * measure)
    return bool(variance <= tolerance * size)


def _coordinate_degree(mesh):
    """The polynomial degree of the mesh's coordinate field (max over directions)."""
    from .ufl_helpers import ufl_attribute
    degree = ufl_attribute(mesh.coordinates.function_space().ufl_element(), 'degree')
    return max(degree) if isinstance(degree, tuple) else degree


def _finat_rule(group, cell):
    """A FInAT rule with unit weights on a group of points (tensor product over the cell's factors)."""
    import finat
    rules = [finat.quadrature.QuadratureRule(finat.point_set.PointSet(points), np.ones(len(points)))
             for points in group]
    if len(rules) == 1:
        return rules[0]
    # nest left to right, as dimswe.meshes.gauss_lobatto_legendre_cube_rule does for Q cells
    result = rules[0]
    for rule in rules[1:]:
        result = finat.quadrature.TensorProductQuadratureRule([result, rule])
    return result


#: The power sum of ZhangShuBound stays between 10^-SUM_RANGE and 10^SUM_RANGE, so that its square is representable.
SUM_RANGE = 145
#: Smallest value of the smooth negative part that the sum resolves, as a fraction of the width.
RESOLVED_FRACTION = 1.0 / 50.0


def largest_sum_exponent(width):
    """The largest exponent p for which (d / 50 / s)^p >= 10^-SUM_RANGE, with s = sqrt(d / 2).

    31 at the default width 1e-6. Since s^2 = d / 2, the same p allows values up to 25: (25 / s)^p <= 10^SUM_RANGE.
    """
    scale = np.sqrt(width / 2.0)
    ratio = np.log10(scale / (RESOLVED_FRACTION * width))
    # a wide smoothing (d > 1250) needs no limit
    return max(1, int(SUM_RANGE / ratio)) if ratio > 0 else MAX_EXPONENT


class ZhangShuBound:
    """The Zhang-Shu point-set bound of one density (two DG0 aux variables, plan section 2.6).

    Aux variables:
        <density>_mean<suffix>: the cell mean, the DG0 projection with the model's measure.
        <density>_npow<suffix>: sum over the point set of n_d(q(x))^p (unit weights, via 1/abs(det J)).

    The sum is of (n_d / s)^p with the fixed scale s = sqrt(d / 2), and N_K = s (npow + 10^-SUM_RANGE)^(1/p).
    The adjoint and second-order adjoint evaluate the derivatives of the root and of the powers separately, so
    the sum and its square must stay in the floating-point range:

    - small end: in cells with positive data of order 1 the powers underflow to 0, where the root has no
      derivative. The floor keeps it finite. It corresponds to n_d = f = s 10^(-SUM_RANGE / p), so N_K >= f.
    - large end: undershoots of size x give (x / s)^p.

    exponent: auto is therefore at most largest_sum_exponent(d), which gives f <= d / 50 and allows undershoots up
    to 25 model units. An explicit exponent is used as it is: a larger one raises f and lowers the allowed
    undershoot. extra_points: ['volume'] adds the model's cell quadrature points to the sum, so that Lambda(q) >= 0
    also where volume terms evaluate q.
    """
    # The sum is aggregated inside an integral, so the stable scaling is not available: s = 1.
    scaled = False

    def __init__(self, spaces, degree, density, config, suffix=''):
        import warnings
        from firedrake import FunctionSpace
        import ufl
        from .bernstein_basis import cell_simplex_factors, factor_degrees

        if config.kind != 'smooth':
            raise ValueError("spatial-discretization.positivity_limiter.kind: exact needs bound: bernstein")
        self.density = density
        self.config = config
        self.mesh = spaces.mesh
        self.cell_measure = spaces.dx
        self.width = config.width_for(density)
        factors = cell_simplex_factors(self.mesh.ufl_cell())
        spec = getattr(spaces, 'quadrature_spec', None)
        if spec is None:
            raise ValueError('bound: zhang-shu needs the model quadrature rule (DeRhamComplex.quadrature_spec)')
        coordinate_degree = _coordinate_degree(self.mesh)
        if coordinate_degree > 1:
            warnings.warn('bound: zhang-shu on curved cells: the mean decomposition holds only up to quadrature '
                          'error; bound: bernstein is rigorous on every geometry')
        tensor = any(f == 1 for f in factors) and len(factors) > 1
        increase = 0 if (not tensor or _cells_are_affine(self.mesh)) else 1
        degree_key = factor_degrees(self.mesh.ufl_cell(), degree)
        self.point_set = zhang_shu_point_set(factors, degree_key, tuple(spec), increase)
        groups = list(self.point_set.groups)
        size = self.point_set.size
        if 'volume' in config.extra_points:
            volume_group = tuple(simplex_rule(dim_f, spec if spec[0] == 'degree' or dim_f == 1 else ('degree', spec[1]))[0]
                                 for dim_f in factors)
            groups.append(volume_group)
            size += int(np.prod([len(g) for g in volume_group]))
        self.size = size
        self.scale = float(np.sqrt(self.width / 2.0))
        self.exponent = config.exponent_for_size(size)
        if config.exponent == 'auto':
            self.exponent = min(self.exponent, largest_sum_exponent(self.width))
        # the floor (f / s)^p of the sum, see the class doc
        self.sum_floor = 10.0**(-SUM_RANGE)
        if self.exponent * np.log10(1.0 / self.scale) >= 300:
            raise ValueError(f'bound: zhang-shu with exponent {self.exponent} and width {self.width}: '
                             '(n_d(0) / s)^p would underflow (p log10(sqrt(2/d)) must stay below 300); use a '
                             'larger width, a smaller exponent or bound: bernstein')
        cell = self.mesh.ufl_cell()
        # a custom scheme is passed through the measure's call, as for dx(scheme=...) in dimswe.meshes
        self.npow_measures = [ufl.Measure('dx', domain=self.mesh)(scheme=_finat_rule(group, cell)) for group in groups]
        self.reference_volume = self.point_set.reference_volume
        self.space = FunctionSpace(self.mesh, 'DG', 0)
        self.jacobian = abs(ufl.geometry.JacobianDeterminant(self.mesh))
        self.mean_name = density + '_mean' + suffix
        self.npow_name = density + '_npow' + suffix

    @property
    def aux_names(self):
        """The names of the aux variables of this bound."""
        return [self.mean_name, self.npow_name]

    @property
    def aux_spaces(self):
        """The spaces of the aux variables (both DG0)."""
        return [self.space, self.space]

    def aux_expressions(self, q, hats, aux):
        """{aux name: [lhs, rhs]}: the cell mean and the point sum; right-hand sides depend only on q."""
        from firedrake import inner
        import ufl
        mean_hat, npow_hat = hats[self.mean_name], hats[self.npow_name]
        mean_eq = [inner(mean_hat, aux[self.mean_name]) * self.cell_measure, inner(mean_hat, q) * self.cell_measure]
        # unit weights times 1/abs(det J): the integral is the plain sum over the points
        lhs = (1.0 / self.reference_volume) * inner(npow_hat, aux[self.npow_name]) / self.jacobian \
            * ufl.Measure('dx', domain=self.mesh, metadata={'quadrature_degree': 0})
        powered = (smooth_negative_part(q, self.width) / self.scale)**self.exponent
        rhs = sum(inner(npow_hat, powered) / self.jacobian * measure for measure in self.npow_measures)
        return {self.mean_name: mean_eq, self.npow_name: [lhs, rhs]}

    def mean(self, aux):
        """The cell mean qbar."""
        return aux[self.mean_name]

    def bound(self, aux):
        """N_K = s (npow + 10^-SUM_RANGE)^(1/p)."""
        return self.scale * (aux[self.npow_name] + self.sum_floor)**(1.0 / self.exponent)

    def theta(self, aux):
        """theta_K = qbar / (qbar + N_K)."""
        return scaling_factor(self.mean(aux), self.bound(aux))

    def limited(self, q, aux):
        """Lambda(q) = qbar + theta_K (q - qbar)."""
        return limited_value(q, self.mean(aux), self.theta(aux))
