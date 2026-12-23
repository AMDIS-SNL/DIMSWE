"""Quadrature rules of the triangle that contain the points of a facet rule (plans/thermoviscous-metric-plan.md, section 3.3).

The interior-penalty forms of ``dimswe.dissipative_forms`` are positive when every facet quadrature point is also a cell
quadrature point. On quadrilaterals the tensor Gauss–Lobatto rules have this property. ``facet_matched_triangle_rule`` gives
such a pair on triangles: Gauss points on the edges, a cell rule with non-negative weights that contains them and is exact
for a given polynomial degree, and the largest *facet fraction* t, for which

    (cell weight of an edge point) >= t · (weight of that point in the rule of the unit interval).

The cell weights refer to the reference triangle (area 1/2). The larger t, the smaller the penalty and the larger the stable time step.
The construction is that of the positivity limiter's point sets (dimswe.zhang_shu_points; Zhang, Xia & Shu 2012): candidate points
on the segments from the edge points to the opposite vertex and a linear program for the weights. Here the
result is also made symmetric under every permutation of the vertices, so the forms do not depend on their numbering.

Needs numpy and scipy only.
"""
import dataclasses
import functools
import itertools
import math

import numpy as np

#: vertices of the reference triangle, for the map from barycentric coordinates
_VERTICES = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])


@dataclasses.dataclass(frozen=True)
class FacetMatchedRule:
    """A cell rule of the reference triangle and the edge rule it contains.

    Attributes:
        points, weights: the cell rule, (n, 2) and (n,); the weights are positive and sum to 1/2.
        facet_points, facet_weights: the edge rule on the unit interval, (m, 1) and (m,).
        facet_fraction: t, the smallest ratio of the cell weight to the edge weight over the edge points.
    """

    points: np.ndarray
    weights: np.ndarray
    facet_points: np.ndarray
    facet_weights: np.ndarray
    facet_fraction: float


def gauss_points(count):
    """(points, weights) of the Gauss rule with ``count`` points on the unit interval."""
    points, weights = np.polynomial.legendre.leggauss(count)
    return (points + 1.0) / 2.0, weights / 2.0


def lobatto_points(count):
    """The ``count >= 2`` Gauss–Lobatto points of the unit interval, ascending."""
    series = np.zeros(count)
    series[-1] = 1.0
    interior = np.sort(np.polynomial.legendre.legroots(np.polynomial.legendre.legder(series)).real)
    return (np.concatenate([[-1.0], interior, [1.0]]) + 1.0) / 2.0


def _exactness(barycentric, degree):
    """(A, b): ``A w = b`` says that weights w integrate every polynomial of the degree over the triangle of area 1/2."""
    exponents = [(i, j, degree - i - j) for i in range(degree + 1) for j in range(degree + 1 - i)]
    matrix = np.array([np.prod(barycentric ** np.array(e), axis=1) for e in exponents])
    return matrix, np.array([math.prod(map(math.factorial, e)) / math.factorial(degree + 2) for e in exponents])


def _candidates(edge_points, edge_weights, line_points, interior_points):
    """Distinct candidate points (barycentric) and the edge weight of each (0 inside)."""
    points, weights = [], []
    for vertex in range(3):
        a, b = (np.eye(3)[(vertex + k) % 3] for k in (1, 2))
        for x, w in zip(edge_points, edge_weights):
            for s in line_points:
                points.append((1.0 - s) * ((1.0 - x) * a + x * b) + s * np.eye(3)[vertex])
                weights.append(w if s == 0 else 0.0)
    for u, v in itertools.product(interior_points, repeat=2):  # a collapsed Gauss rule, for exactness inside
        points.append([1.0 - u, u * (1.0 - v), u * v])
        weights.append(0.0)
    distinct, index = np.unique(np.round(points, 12), axis=0, return_inverse=True)
    exact, edge = np.zeros_like(distinct), np.zeros(len(distinct))
    exact[index.ravel()] = points
    edge[index.ravel()] = np.maximum(edge[index.ravel()], weights)
    return exact, edge


def _optimal_weights(points, edge, degree):
    """The linear program: non-negative weights, exact for the degree, with the largest facet fraction (None: infeasible)."""
    from scipy.optimize import linprog
    count, on_edge = len(points), np.flatnonzero(edge > 0)
    matrix, moments = _exactness(points, degree)
    bound = np.zeros((len(on_edge), count + 1))
    bound[np.arange(len(on_edge)), on_edge] = -1.0
    bound[:, -1] = edge[on_edge]
    objective = np.zeros(count + 1)
    objective[-1] = -1.0
    result = linprog(objective, A_ub=bound, b_ub=np.zeros(len(on_edge)), A_eq=np.hstack([matrix, np.zeros((len(matrix), 1))]),
                     b_eq=moments, bounds=[(0, None)] * (count + 1), method='highs')
    return result.x[:count] if result.status == 0 else None


def _symmetric_rule(points, weights, edge, degree):
    """Average a rule over the permutations of the vertices, drop unused points and make it exact to round-off."""
    totals = {}
    for permutation in map(list, itertools.permutations(range(3))):
        for point, weight, on_edge in zip(points, weights, edge):
            if weight > 1e-10 or on_edge > 0:
                entry = totals.setdefault(tuple(np.round(point[permutation], 11)), [point[permutation], 0.0, on_edge])
                entry[1] += weight / 6.0
    points, weights, edge = (np.array(column) for column in zip(*totals.values()))
    # the linear program meets the constraints up to its tolerance only: the smallest correction removes the rest
    matrix, moments = _exactness(points, degree)
    weights = weights + np.linalg.pinv(matrix) @ (moments - matrix @ weights)
    return points, weights, float(np.min(weights[edge > 0] / edge[edge > 0]))


@functools.lru_cache(maxsize=None)
def facet_matched_triangle_rule(order):
    """The pair of rules for polynomials of degree ``order``: exact for degree ``2·order − 1`` in the cell and on the edges.

    That is the exactness of the Gauss–Lobatto rules with ``order + 1`` points per direction on quadrilaterals. The
    numbers of edge points and of points per segment are those with the largest facet fraction.

    Args:
        order: polynomial degree >= 1.

    Returns:
        FacetMatchedRule.
    """
    order = int(order)
    if order < 1:
        raise ValueError('the rule needs order >= 1, got ' + repr(order))
    degree, best = 2 * order - 1, None
    for edge_count, line_count in itertools.product((order, order + 1), range(2, order + 4)):
        edge_points, edge_weights = gauss_points(edge_count)
        points, edge = _candidates(edge_points, edge_weights, lobatto_points(line_count), gauss_points(order + 1)[0])
        weights = _optimal_weights(points, edge, degree)
        if weights is None:
            continue
        points, weights, fraction = _symmetric_rule(points, weights, edge, degree)
        # fewer edge points win ties
        if weights.min() > 0 and (best is None or fraction > best.facet_fraction * (1.0 + 1e-6)):
            best = FacetMatchedRule(points @ _VERTICES, weights, edge_points[:, None], edge_weights, fraction)
    return best


# ------------------------------------------------------------------------------- mass-lumping (KMV) rules
def edge_rule_of(points, weights):
    """The FacetMatchedRule of a symmetric cell rule on the reference triangle: its points on an edge, and the edge weights.

    Args:
        points, weights: a rule on the reference triangle (area 1/2), symmetric under permutations of the vertices, with positive weights.

    Raises:
        ValueError: the interpolatory edge weights are not positive.
    """
    points, weights = np.asarray(points, dtype=float), np.asarray(weights, dtype=float)
    bottom = np.flatnonzero(np.abs(points[:, 1]) < 1e-12)
    bottom = bottom[np.argsort(points[bottom, 0])]
    x = points[bottom, 0]
    # interpolatory weights in Legendre polynomials: the integral of all but the constant one vanishes
    edge = np.linalg.solve(np.polynomial.legendre.legvander(2.0 * x - 1.0, len(x) - 1).T, np.eye(len(x))[0])
    if edge.min() <= 0 or weights.min() <= 0:
        raise ValueError('the triangle rule has no positive edge rule')
    # a vertex belongs to two edges, and its cell weight has to serve both
    facets = np.where((x < 1e-12) | (x > 1.0 - 1e-12), 2.0, 1.0)
    return FacetMatchedRule(points, weights, x[:, None], edge, float(np.min(weights[bottom] / (facets * edge))))


@functools.lru_cache(maxsize=None)
def lumped_triangle_rule(degree):
    """The rule of the mass-lumping element KMV of a degree (FIAT), whose nodes are its points, with its edge rule."""
    import FIAT
    import finat
    rule = finat.quadrature.make_quadrature(FIAT.ufc_simplex(2), int(degree), scheme='KMV')
    return edge_rule_of(np.array(rule.point_set.points).reshape(-1, 2), np.array(rule.weights))
