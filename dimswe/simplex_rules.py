"""Quadrature rules of the triangle that contain the points of a facet rule (plans/thermoviscous-metric-plan.md, sections 3.3 and 20).

The interior-penalty forms of ``dimswe.dissipative_forms`` are positive when every facet quadrature point is also a cell
quadrature point. On quadrilaterals the tensor Gauss–Lobatto rules have this property. On triangles it is the rules of
the mass-lumping elements KMV (Chin-Joe-Kong, Mulder & van Veldhuizen 1999) that have it. They are also nodal: the points
are the nodes of the element, so a network evaluated there has exact values in the cells and on the facets
(dimswe.ml.point_spaces.NodalPointSpace).

``facet_matched_triangle_rule`` adds what the forms need: the weights of the edge points for integrals over an edge, and the
largest *facet fraction* t for which, at every edge point,

    (cell weight) >= t · (sum of the point's weights in the rules of the edges it lies on; two at a vertex).

The cell weights refer to the reference triangle (area 1/2), the edge weights to the unit interval.
"""
import dataclasses
import functools

import numpy as np


@dataclasses.dataclass(frozen=True)
class FacetMatchedRule:
    """A cell rule of the reference triangle and the edge rule it contains.

    Attributes:
        points, weights: the cell rule, (n, 2) and (n,); the weights are positive and sum to 1/2.
        facet_points, facet_weights: the edge rule on the unit interval, (m, 1) and (m,), symmetric about its middle.
        facet_fraction: t, see the module docstring.
    """

    points: np.ndarray
    weights: np.ndarray
    facet_points: np.ndarray
    facet_weights: np.ndarray
    facet_fraction: float


def with_edge_rule(points, weights):
    """The FacetMatchedRule of a cell rule: its points on an edge with their interpolatory weights.

    Args:
        points, weights: a rule on the reference triangle that is symmetric under permutations of the vertices.

    Raises:
        ValueError: a cell or edge weight is not positive.
    """
    points, weights = np.asarray(points, dtype=float), np.asarray(weights, dtype=float)
    bottom = np.flatnonzero(np.abs(points[:, 1]) < 1e-12)
    bottom = bottom[np.argsort(points[bottom, 0])]
    x = points[bottom, 0]
    # exact for the polynomials through the points: of the Legendre polynomials only the constant has an integral
    edge_weights = np.linalg.solve(np.polynomial.legendre.legvander(2.0 * x - 1.0, len(x) - 1).T, np.eye(len(x))[0])
    if edge_weights.min() <= 0 or weights.min() <= 0:
        raise ValueError('the triangle rule or its edge rule has a weight that is not positive')
    edges_at = np.where((x < 1e-12) | (x > 1.0 - 1e-12), 2.0, 1.0)
    return FacetMatchedRule(points, weights, x[:, None], edge_weights, float(np.min(weights[bottom] / (edges_at * edge_weights))))


@functools.lru_cache(maxsize=None)
def facet_matched_triangle_rule(order):
    """The rule of the element KMV of degree ``order``: exact for degree ``2·order − 1`` in the cell.

    That is the exactness of the Gauss–Lobatto rules with ``order + 1`` points per direction on quadrilaterals. The edge rule has the
    same exactness at orders 1 and 2, and is exact for degree 3 at order 3 and 5 at order 4, which was found not to
    reduce the order of convergence (plan section 20).

    Args:
        order: polynomial degree, 1 to 5.

    Returns:
        FacetMatchedRule.
    """
    order = int(order)
    if not 1 <= order <= 5:
        raise ValueError('the rules of triangles exist for order 1 to 5, got ' + repr(order))
    import FIAT
    import finat
    rule = finat.quadrature.make_quadrature(FIAT.ufc_simplex(2), order, scheme='KMV')
    return with_edge_rule(np.array(rule.point_set.points).reshape(-1, 2), np.array(rule.weights))
