"""Tests of the matching cell and edge rules of triangles, dimswe.simplex_rules."""
import math

import numpy as np
import pytest

from dimswe.simplex_rules import facet_matched_triangle_rule, with_edge_rule

ORDERS = (1, 2, 3, 4, 5)
#: exactness of the edge rules
EDGE_DEGREES = {1: 1, 2: 3, 3: 3, 4: 5, 5: 5}


@pytest.fixture
def rule(order):
    """The rule of an order (its points come from FIAT)."""
    pytest.importorskip('FIAT')
    return facet_matched_triangle_rule(order)


def test_the_edge_rule_of_the_seven_point_rule():
    """Vertices, midpoints and centroid: Simpson's rule on the edges, and a vertex serves two of them."""
    points = [(0, 0), (1, 0), (0, 1), (0.5, 0), (0, 0.5), (0.5, 0.5), (1 / 3, 1 / 3)]
    weights = np.array([1 / 40] * 3 + [1 / 15] * 3 + [9 / 40])
    rule = with_edge_rule(points, weights)
    np.testing.assert_allclose(rule.facet_points[:, 0], [0, 0.5, 1])
    np.testing.assert_allclose(rule.facet_weights, [1 / 6, 2 / 3, 1 / 6])
    assert rule.facet_fraction == pytest.approx(0.075)
    weights[0] = -weights[0]
    with pytest.raises(ValueError, match='not positive'):
        with_edge_rule(points, weights)


@pytest.mark.parametrize('order', ORDERS)
def test_the_cell_rule_is_positive_and_exact(order, rule):
    x, y = rule.points.T
    assert rule.weights.min() > 0
    for i in range(2 * order):
        for j in range(2 * order - i):
            exact = math.factorial(i) * math.factorial(j) / math.factorial(i + j + 2)
            assert rule.weights @ (x ** i * y ** j) == pytest.approx(exact, rel=1e-11)


@pytest.mark.parametrize('order', ORDERS)
def test_every_edge_point_is_a_cell_point_with_enough_weight(order, rule):
    x, y = rule.points.T
    served = np.zeros(len(x))
    for distance, along in ((y, x), (x, y), (1 - x - y, y)):
        index = np.flatnonzero(np.abs(distance) < 1e-12)
        assert len(index) == len(rule.facet_points) == order + 1
        for point, weight in zip(rule.facet_points[:, 0], rule.facet_weights):
            match = index[np.argmin(np.abs(along[index] - point))]
            assert abs(along[match] - point) < 1e-12
            served[match] += weight
    ratios = rule.weights[served > 0] / served[served > 0]
    assert ratios.min() == pytest.approx(rule.facet_fraction) and rule.facet_fraction > 0.15 / order ** 2


@pytest.mark.parametrize('order', ORDERS)
def test_the_edge_rule_is_symmetric_and_exact(order, rule):
    """Symmetric, because the two cells at an edge see it in opposite directions."""
    x, w = rule.facet_points[:, 0], rule.facet_weights
    np.testing.assert_allclose(x + x[::-1], 1, atol=1e-13)
    np.testing.assert_allclose(w, w[::-1], atol=1e-13)
    for k in range(EDGE_DEGREES[order] + 1):
        assert w @ x ** k == pytest.approx(1 / (k + 1), rel=1e-12)


@pytest.mark.parametrize('order', (0, 6))
def test_other_orders_are_rejected(order):
    with pytest.raises(ValueError, match='order 1 to 5'):
        facet_matched_triangle_rule(order)
