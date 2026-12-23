"""Tests of the matching cell and edge rules of triangles, dimswe.simplex_rules (numpy and scipy only)."""
import math

import numpy as np
import pytest

from dimswe.simplex_rules import facet_matched_triangle_rule, gauss_points, lobatto_points

ORDERS = (1, 2, 3, 4)


def on_edge(rule, edge):
    """Indices of the cell points on an edge of the reference triangle, and their coordinate along it."""
    x, y = rule.points.T
    distance, along = {'x': (y, x), 'y': (x, y), 'hypotenuse': (1 - x - y, y)}[edge]
    index = np.flatnonzero(np.abs(distance) < 1e-12)
    return index, along[index]


@pytest.mark.parametrize('order', ORDERS)
def test_the_cell_rule_is_positive_and_exact(order):
    rule = facet_matched_triangle_rule(order)
    x, y = rule.points.T
    assert rule.weights.min() > 0
    for i in range(2 * order):
        for j in range(2 * order - i):
            exact = math.factorial(i) * math.factorial(j) / math.factorial(i + j + 2)
            assert rule.weights @ (x ** i * y ** j) == pytest.approx(exact, rel=1e-12)


@pytest.mark.parametrize('order', ORDERS)
def test_the_cell_rule_contains_the_edge_rule_with_enough_weight(order):
    rule = facet_matched_triangle_rule(order)
    ratios = []
    for edge in ('x', 'y', 'hypotenuse'):
        index, along = on_edge(rule, edge)
        assert len(index) == len(rule.facet_points)
        for point, weight in zip(rule.facet_points[:, 0], rule.facet_weights):
            match = index[np.argmin(np.abs(along - point))]
            assert np.abs(along - point).min() < 1e-12
            ratios.append(rule.weights[match] / weight)
    assert min(ratios) == pytest.approx(rule.facet_fraction) and rule.facet_fraction > 0.1 / order ** 2
    # exact on the edges for the same degree
    for k in range(2 * order):
        assert rule.facet_weights @ rule.facet_points[:, 0] ** k == pytest.approx(1.0 / (k + 1), rel=1e-13)


@pytest.mark.parametrize('order', ORDERS)
def test_the_cell_rule_does_not_depend_on_the_vertex_numbering(order):
    rule = facet_matched_triangle_rule(order)
    x, y = rule.points.T

    def table(a, b):
        """The rule's points (rounded) and weights in a fixed order."""
        entries = np.column_stack([np.round(a, 9) + 0.0, np.round(b, 9) + 0.0, rule.weights])
        return entries[np.lexsort((entries[:, 1], entries[:, 0]))]

    for a, b in ((y, x), (1 - x - y, y), (x, 1 - x - y)):
        np.testing.assert_allclose(table(a, b), table(x, y), rtol=0, atol=2e-9)


def test_the_second_order_rule_has_twelve_points():
    """Three points per edge and three inside; the fraction is close to 1/12, that of a square at the same order."""
    rule = facet_matched_triangle_rule(2)
    assert rule.points.shape == (12, 2) and rule.facet_fraction == pytest.approx(1 / (6 * math.sqrt(5)), rel=1e-6)


def test_the_line_rules():
    np.testing.assert_allclose(lobatto_points(4), [0, (1 - 1 / math.sqrt(5)) / 2, (1 + 1 / math.sqrt(5)) / 2, 1], atol=1e-14)
    points, weights = gauss_points(2)
    assert weights @ points ** 3 == pytest.approx(0.25)
    with pytest.raises(ValueError, match='order >= 1'):
        facet_matched_triangle_rule(0)
