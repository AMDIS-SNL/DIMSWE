"""Unit tests of the limiter core in dimswe.positivity_limiter (plans/dg-positivity-limiter-plan.md 2.2-2.3).

These tests evaluate the limiter with numpy (NUMPY_OPS) and differentiate it with UFL, so they need no
mesh:

- the exponent rule reproduces the table of the plan;
- the smooth negative part is a strict upper bound of max(0, -x), stable for x >> width;
- the smooth max bounds the largest value from above by at most the factor M^(1/p), without overflow;
- on random cells with convex mean weights: theta <= 1, qbar + N > 0, the limited bound values are
  non-negative whenever qbar >= 0, and theta is invariant under scaling (q, width) jointly;
- empty cells (all coefficients zero) give theta = 0 and finite derivatives;
- first- and second-order Taylor tests of UFL's derivatives of theta where the limiter is active;
- the configuration's defaults, resolution of densities and validation errors.
"""
import numpy as np
import pytest
import ufl

from dimswe.positivity_limiter import (DEFAULT_DENSITIES, DEFAULT_WIDTH, NUMPY_OPS, LimiterConfig, exponent_for,
                                       limiter_theta, smooth_bound, smooth_max, smooth_negative_part)


def test_exponent_table():
    """p(M) = ceil(ln M / ln 1.1): the table of plan section 2.2, and M^(1/p) <= 1.1."""
    sizes = [2, 3, 4, 6, 8, 9, 10, 16, 20, 27, 64]
    assert [exponent_for(M) for M in sizes] == [8, 12, 15, 19, 22, 24, 25, 30, 32, 35, 44]
    assert exponent_for(1) == 1
    assert all(M**(1 / exponent_for(M)) <= 1.1 + 1e-12 for M in range(2, 200))


def test_smooth_negative_part_bounds_and_stability():
    """n_d(x) >= max(0, -x) (> in exact arithmetic), n_d(0) = d/2, n_d(x) ~ d^2/(4x) (not 0) for x >> d."""
    x = np.array([-1e3, -1.0, -1e-6, 0.0, 1e-6, 1.0, 1e3])
    d = 1e-6
    n = smooth_negative_part(x, d, NUMPY_OPS)
    assert np.all(n >= np.maximum(0, -x))
    assert np.all(n[2:] > np.maximum(0, -x[2:]))
    assert n[3] == pytest.approx(d / 2)
    assert n[-1] == pytest.approx(d * d / (4 * 1e3), rel=1e-12)
    assert np.all(n > 0)


def test_smooth_max_bounds_without_overflow():
    """max v < N <= M^(1/p) max v + floor, also for huge values and p = 64."""
    values = np.array([1e6, 3.0, 2e5, 7.0])
    N = smooth_max(values, 64, 1e-18, ops=NUMPY_OPS)
    assert np.isfinite(N) and values.max() <= N <= 4**(1 / 64) * values.max() * (1 + 1e-14)


def test_random_cells_positivity_and_homogeneity():
    """Random cells: positivity of the limited bound values, theta <= 1, and joint scaling invariance."""
    rng = np.random.default_rng(0)
    for _ in range(5000):
        M = int(rng.choice([2, 4, 8, 10, 27, 64]))
        p = exponent_for(M)
        d = DEFAULT_WIDTH
        v = rng.normal(size=M) * 10**rng.uniform(-8, 2)
        weights = rng.random(M)
        weights /= weights.sum()
        qbar = float(weights @ v)        # a convex combination, as the cell mean is
        N = smooth_bound(v, d, p, ops=NUMPY_OPS)
        assert N >= max(0.0, -v.min()) * (1 - 1e-14)
        assert qbar + N > 0
        theta = limiter_theta(qbar, v, d, p, ops=NUMPY_OPS)
        assert np.isfinite(theta)
        if qbar >= 0:
            assert theta <= 1
            limited = qbar + theta * (v - qbar)
            assert limited.min() >= -1e-14 * np.abs(v).max()
        s = 10**rng.uniform(-3, 3)
        assert limiter_theta(s * qbar, s * v, s * d, p, ops=NUMPY_OPS) == pytest.approx(theta, rel=1e-12, abs=1e-14)


def test_near_identity_and_empty_cell():
    """Well-positive cells are left alone to O(d^2); an empty cell gives theta = 0."""
    v = np.array([1.0, 1.2, 0.9, 1.1])
    assert 1 - limiter_theta(v.mean(), v, 1e-6, 15, ops=NUMPY_OPS) < 1e-12
    assert limiter_theta(0.0, np.zeros(4), 1e-6, 15, ops=NUMPY_OPS) == 0.0


def test_exact_kind_is_classical_zhang_shu():
    """kind 'exact' gives min(1, qbar / (qbar - min v))."""
    v = np.array([0.5, -0.25, 1.0, 0.75])
    qbar = v.mean()
    expected = min(1.0, qbar / (qbar - v.min()))
    assert limiter_theta(qbar, v, 1e-6, 15, kind='exact', ops=NUMPY_OPS) == pytest.approx(expected)


def _ufl_theta_problem(M):
    """theta of M DG0-vector coefficients as a UFL expression, with a direction for derivatives."""
    finat_ufl = pytest.importorskip('finat.ufl')
    cell = ufl.quadrilateral
    mesh = ufl.Mesh(finat_ufl.VectorElement(finat_ufl.FiniteElement('Q', cell, 1), dim=2))
    space = ufl.FunctionSpace(mesh, finat_ufl.VectorElement(finat_ufl.FiniteElement('DQ', cell, 0), dim=M))
    b, db = ufl.Coefficient(space), ufl.Coefficient(space)
    values = [b[i] for i in range(M)]
    theta = limiter_theta(sum(values) / M, values, DEFAULT_WIDTH, exponent_for(M))
    dtheta = ufl.algorithms.expand_derivatives(ufl.derivative(theta, b, db))
    d2theta = ufl.algorithms.expand_derivatives(ufl.derivative(dtheta, b, db))
    return b, db, theta, dtheta, d2theta


@pytest.mark.parametrize('values', [[1e-6, -2e-6, 3e-6, 5e-7], [0.0, 0.0, 0.0, 0.0], [0.3, -0.01, 0.2, 0.25]],
                         ids=['near-zero', 'empty', 'negative-vertex'])
def test_ufl_derivatives_taylor(values):
    """UFL's first and second derivatives of theta pass Taylor tests (rates 2 and 3) where it is active."""
    M = len(values)
    b, db, theta, dtheta, d2theta = _ufl_theta_problem(M)
    rng = np.random.default_rng(1)
    bv = np.array(values)
    dv = rng.normal(size=M) * max(1e-6, np.abs(bv).max())

    def evaluate(expr, bvalue, dvalue):
        """The UFL expression at one point with the coefficients b, db set to the given values."""
        return float(expr((0.5, 0.5), {b: tuple(bvalue), db: tuple(dvalue)}))

    f0 = evaluate(theta, bv, 0 * dv)
    g, h = evaluate(dtheta, bv, dv), evaluate(d2theta, bv, dv)
    assert np.isfinite(g) and np.isfinite(h)
    first, second = [], []
    for eps in (1e-2, 5e-3, 2.5e-3):
        fe = evaluate(theta, bv + eps * dv, 0 * dv)
        first.append(abs(fe - f0 - eps * g))
        second.append(abs(fe - f0 - eps * g - 0.5 * eps**2 * h))
    assert min(np.log2(first[0] / first[1]), np.log2(first[1] / first[2])) > 1.9
    assert min(np.log2(second[0] / second[1]), np.log2(second[1] / second[2])) > 2.8


def test_config_defaults_and_resolution():
    """Defaults: on ('auto'), bernstein, width 1e-6, exponent from M, initial state limited; explicit
    lists and the dimensional path."""
    config = LimiterConfig.from_parameters({})
    assert DEFAULT_DENSITIES == 'auto'
    assert config.densities == 'auto' and config.bound == 'bernstein' and config.kind == 'smooth'
    assert config.flux == 'llf' and config.active_flux == 'smooth' and config.initial_condition is True
    assert config.resolve_densities(['h', 'S', 'Qc']) == ['h', 'S', 'Qc']
    assert config.exponent_for_size(4) == 15 and config.width_for('h') == DEFAULT_WIDTH
    auto = LimiterConfig.from_parameters({'positivity_limiter': {'densities': 'auto'}})
    assert auto.resolve_densities(['h', 'S', 'Qc']) == ['h', 'S', 'Qc']
    assert auto.resolve_densities(['h', 'S'], dimensional=True) == []

    config = LimiterConfig.from_parameters({'positivity_limiter': {'densities': ['Qc', 'h'], 'width': {'Qc': 1e-7},
                                                                   'exponent': 20}})
    assert config.resolve_densities(['h', 'S', 'Qc']) == ['h', 'Qc']      # model order
    assert config.width_for('Qc') == 1e-7 and config.width_for('h') == DEFAULT_WIDTH
    assert config.exponent_for_size(4) == 20
    assert LimiterConfig.from_parameters({'positivity_limiter': {'densities': []}}).resolve_densities(['h']) == []
    with pytest.raises(ValueError, match='nondimensional'):
        config.resolve_densities(['h', 'Qc'], dimensional=True)
    with pytest.raises(ValueError, match='cannot be limited'):
        config.resolve_densities(['h', 'S'])


@pytest.mark.parametrize('section', [
    {'bound': 'minmod'}, {'width': 0.0}, {'width': {'Qc': -1.0}}, {'exponent': 1}, {'exponent': 65},
    {'bound_slack': 0.0}, {'kind': 'hard'}, {'flux': 'tanh'}, {'active_flux': 'llf'},
    {'extra_points': ['volume']}, {'densities': 'all'}, {'unknown_key': 1},
    {'kind': 'exact', 'bound': 'zhang-shu'}, {'initial_condition': 'yes'}, {'initial_condition': 1},
], ids=str)
def test_config_validation(section):
    """Invalid settings raise ValueError naming the key."""
    with pytest.raises(ValueError):
        LimiterConfig.from_parameters({'positivity_limiter': section})
