"""Tests of the explicit Runge-Kutta tableaux in dimswe.rk_tableaux (pure numpy, no Firedrake solves).

Every method selectable as timestepping.method is checked against mathematical facts, not against
its own stored numbers only:

- the Butcher order conditions hold up to the recorded order and fail at the next one;
- the recorded SSP coefficients and stability limits equal the recomputed ones, and the published
  or closed-form values (Shu-Osher, Kraaijevanger, Spiteri-Ruuth, Ruuth, Ketcheson, Kinnmark-Gray,
  Isherwood-Grant-Gottlieb);
- the Kinnmark-Gray stability polynomials are the exact ones, and each SSP hybrid has the same
  polynomial as its Kinnmark-Gray method;
- every method converges at its order on nonlinear, time-dependent ODEs.
"""
from fractions import Fraction
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from dimswe.rk_tableaux import (EXPLICIT_TABLEAUX, imaginary_stability_limit, nested_tableau,
                                order_condition_residuals, real_stability_limit, shu_osher_to_butcher,
                                ssp_coefficient, ssprk_n2_3_shu_osher, stability_polynomial)

NAMES = sorted(EXPLICIT_TABLEAUX)

EXPECTED_NAMES = {'Euler', 'RK4',
                  'SSPRK22', 'SSPRK33', 'SSPRK43', 'SSPRK53', 'SSPRK63', 'SSPRK93', 'SSPRK54', 'SSPRK104',
                  'KG32', 'KG52', 'KG53', 'KG64',
                  'SSPKG32', 'SSPKG32P', 'SSPKG52', 'SSPKG52P', 'SSPKG53', 'SSPKG53P', 'SSPKG64', 'SSPKG64P'}

#: Exact Kinnmark-Gray stability polynomials (Kinnmark & Gray 1984a, 1984b), lowest degree first.
KG_POLYNOMIALS = {
    'KG32': ['1', '1', '1/2', '1/4'],
    'KG52': ['1', '1', '1/2', '3/16', '1/32', '1/128'],
    'KG53': ['1', '1', '1/2', '1/6', '1/30', '1/150'],
    'KG64': ['1', '1', '1/2', '1/6', '1/24', '1/180', '1/1080'],
}

#: The Kinnmark-Gray method whose polynomial each SSP hybrid realizes.
HYBRID_OF = {'SSPKG32': 'KG32', 'SSPKG32P': 'KG32', 'SSPKG52': 'KG52', 'SSPKG52P': 'KG52',
             'SSPKG53': 'KG53', 'SSPKG53P': 'KG53', 'SSPKG64': 'KG64', 'SSPKG64P': 'KG64'}

#: Published (or closed-form) SSP coefficients, with the absolute tolerance of the published digits.
PUBLISHED_SSP = {
    'Euler': (1.0, 1e-12), 'SSPRK22': (1.0, 1e-12), 'SSPRK33': (1.0, 1e-12), 'SSPRK43': (2.0, 1e-12),
    'SSPRK53': (2.65062919143939, 1e-12),   # Spiteri & Ruuth 2002
    'SSPRK63': (3.5184, 5e-5),               # Ruuth 2006
    'SSPRK93': (6.0, 1e-12), 'SSPRK104': (6.0, 1e-12),   # Ketcheson 2008: n^2 - n and 6
    'SSPRK54': (1.50818, 5e-6),              # Spiteri & Ruuth 2002
    'SSPKG53': (1.0000, 5e-5), 'SSPKG53P': (0.8750, 5e-5),   # Isherwood, Grant & Gottlieb 2018, table 5
    'SSPKG64': (0.9904, 5e-5), 'SSPKG64P': (0.7851, 5e-5),
    'SSPKG32': (2 / 3, 1e-8), 'SSPKG32P': (1 / 2, 1e-8),     # generated for DIMSWE
    'SSPKG52': (4 / 5, 1e-8), 'SSPKG52P': (3 / 4, 1e-8),
}

#: Closed-form imaginary-axis limits: optimal K-1 (Kinnmark & Gray 1984a), sqrt((K-1)^2 - 1)
#: (1984b), and the classical values of RK4 and SSPRK33.
CLOSED_FORM_IMAGINARY = {'Euler': 0.0, 'SSPRK22': 0.0, 'SSPRK33': math.sqrt(3), 'RK4': 2 * math.sqrt(2),
                         'KG32': 2.0, 'KG52': 4.0, 'KG53': math.sqrt(15), 'KG64': math.sqrt(24)}

#: Classical real-axis limits: forward Euler and every 2-stage 2nd-order method reach 2.
CLOSED_FORM_REAL = {'Euler': 2.0, 'SSPRK22': 2.0, 'KG32': 2.0}


def is_generated(tableau):
    """True for coefficients stored in double precision only (irrational or optimizer output)."""
    return tableau.exact_A is None


def test_registry_holds_every_method():
    """The registry holds exactly the methods selectable from a cfg."""
    assert set(EXPLICIT_TABLEAUX) == EXPECTED_NAMES
    for name, tableau in EXPLICIT_TABLEAUX.items():
        assert tableau.name == name


@pytest.mark.parametrize('name', NAMES)
def test_tableau_is_explicit_with_row_sum_abscissas(name):
    """A is strictly lower triangular and c = A e."""
    tableau = EXPLICIT_TABLEAUX[name]
    assert np.all(np.triu(tableau.A) == 0.0)
    assert tableau.A.shape == (tableau.nstages, tableau.nstages)
    np.testing.assert_allclose(tableau.c, tableau.A.sum(axis=1), rtol=0, atol=1e-15)


@pytest.mark.parametrize('name', NAMES)
def test_order_conditions_hold_up_to_the_recorded_order(name):
    """Every Butcher order condition of order <= p holds (exactly for rational tableaux)."""
    tableau = EXPLICIT_TABLEAUX[name]
    for order in range(1, tableau.order + 1):
        if tableau.exact_A is not None:
            residuals = order_condition_residuals(tableau.exact_A, tableau.exact_b, order)
            assert all(r == 0 for r in residuals), (order, residuals)
        else:
            residuals = order_condition_residuals(tableau.A, tableau.b, order)
            assert max(abs(r) for r in residuals) < 1e-14, (order, residuals)


@pytest.mark.parametrize('name', NAMES)
def test_order_conditions_fail_at_the_next_order(name):
    """The recorded order is the true order: some condition of order p + 1 is violated."""
    tableau = EXPLICIT_TABLEAUX[name]
    residuals = order_condition_residuals(tableau.A, tableau.b, tableau.order + 1)
    assert max(abs(r) for r in residuals) > 1e-4


@pytest.mark.parametrize('name', NAMES)
def test_recorded_properties_equal_the_recomputed_ones(name):
    """The documented C, beta_R and beta_I are those computed from A and b."""
    tableau = EXPLICIT_TABLEAUX[name]
    assert ssp_coefficient(tableau.A, tableau.b) == pytest.approx(tableau.ssp_coefficient, rel=1e-9, abs=1e-12)
    assert real_stability_limit(tableau.A, tableau.b) == pytest.approx(tableau.real_limit, rel=1e-9)
    assert imaginary_stability_limit(tableau.A, tableau.b) == pytest.approx(tableau.imaginary_limit, rel=1e-9,
                                                                            abs=1e-12)


@pytest.mark.parametrize('name', sorted(PUBLISHED_SSP))
def test_ssp_coefficients_match_the_published_values(name):
    """SSP coefficients agree with the literature (and the closed forms of the generated hybrids)."""
    value, tol = PUBLISHED_SSP[name]
    assert EXPLICIT_TABLEAUX[name].ssp_coefficient == pytest.approx(value, abs=tol)


@pytest.mark.parametrize('name', ['RK4', 'KG32', 'KG52', 'KG53', 'KG64'])
def test_non_ssp_methods_have_zero_ssp_coefficient(name):
    """Classical RK4 and the (sparse or minimal-error) Kinnmark-Gray realizations are not SSP."""
    tableau = EXPLICIT_TABLEAUX[name]
    assert tableau.ssp_coefficient == 0.0
    assert ssp_coefficient(tableau.A, tableau.b) == 0.0


@pytest.mark.parametrize('name', sorted(CLOSED_FORM_IMAGINARY))
def test_imaginary_limits_match_the_closed_forms(name):
    """Imaginary-axis limits: K - 1 and sqrt((K-1)^2 - 1) for Kinnmark-Gray, sqrt(8) for RK4, ..."""
    assert EXPLICIT_TABLEAUX[name].imaginary_limit == pytest.approx(CLOSED_FORM_IMAGINARY[name], rel=1e-12,
                                                                    abs=1e-14)


@pytest.mark.parametrize('name', sorted(CLOSED_FORM_REAL))
def test_real_limits_match_the_closed_forms(name):
    """Real-axis limit 2 of forward Euler and of the 2nd-order methods with |R(-2)| = 1."""
    assert EXPLICIT_TABLEAUX[name].real_limit == pytest.approx(CLOSED_FORM_REAL[name], rel=1e-12)


@pytest.mark.parametrize('name', NAMES)
def test_stability_limits_agree_with_sampling(name):
    """|R| <= 1 on a fine grid inside each recorded interval, and |R| > 1 just beyond it."""
    tableau = EXPLICIT_TABLEAUX[name]
    R = np.polynomial.Polynomial(stability_polynomial(tableau.A, tableau.b))
    for limit, point in ((tableau.real_limit, lambda x: -x), (tableau.imaginary_limit, lambda y: 1j * y)):
        if limit > 0:
            # 1e-8: evaluating a degree-10 R at |z| ~ 14 (SSPRK104, SSPRK93) cancels to about 1e-9
            inside = np.linspace(0.0, limit, 20001)
            assert np.max(np.abs(R(point(inside)))) <= 1 + 1e-8
        # beyond the limit; at least 1e-2 out, since next to a zero limit |R| - 1 grows like a high
        # power of the distance (|R(iy)|^2 = 1 + y^4/4 for SSPRK22) and is invisible closer in
        assert abs(R(point(max(limit * (1 + 1e-3), limit + 1e-2)))) > 1


@pytest.mark.parametrize('name', sorted(KG_POLYNOMIALS))
def test_kinnmark_gray_polynomials_are_exact(name):
    """KG32, KG52 and KG53 have the exact Kinnmark-Gray polynomials; KG64 to round-off."""
    tableau = EXPLICIT_TABLEAUX[name]
    expected = [Fraction(v) for v in KG_POLYNOMIALS[name]]
    if tableau.exact_A is not None:
        assert stability_polynomial(tableau.exact_A, tableau.exact_b) == expected
    else:
        np.testing.assert_allclose(stability_polynomial(tableau.A, tableau.b), [float(v) for v in expected],
                                   rtol=1e-13, atol=1e-15)


@pytest.mark.parametrize('name', sorted(HYBRID_OF))
def test_ssp_hybrids_realize_the_kinnmark_gray_polynomial(name):
    """Each hybrid has the stability polynomial, order and stability limits of its KG method."""
    hybrid = EXPLICIT_TABLEAUX[name]
    kg = EXPLICIT_TABLEAUX[HYBRID_OF[name]]
    assert hybrid.nstages == kg.nstages and hybrid.order == kg.order
    np.testing.assert_allclose(stability_polynomial(hybrid.A, hybrid.b), stability_polynomial(kg.A, kg.b),
                               rtol=1e-13, atol=1e-15)
    assert hybrid.imaginary_limit == pytest.approx(kg.imaginary_limit, rel=1e-9)
    assert hybrid.real_limit == pytest.approx(kg.real_limit, rel=1e-9)
    assert hybrid.ssp_coefficient > 0


@pytest.mark.parametrize('name', [n for n in sorted(HYBRID_OF) if n.endswith('P')])
def test_p_variants_have_non_decreasing_abscissas_in_the_step(name):
    """The 'P' hybrids evaluate time-dependent terms at non-decreasing times inside [t_n, t_{n+1}]."""
    c = EXPLICIT_TABLEAUX[name].c
    assert c[0] == 0.0
    assert np.all(np.diff(c) >= -1e-14)
    assert np.all(c <= 1 + 1e-14)


def test_p_variants_trade_ssp_coefficient_for_abscissas():
    """Restricting the abscissas to [0, 1] costs SSP coefficient for every hybrid."""
    for name in ('SSPKG32', 'SSPKG52', 'SSPKG53', 'SSPKG64'):
        assert EXPLICIT_TABLEAUX[name + 'P'].ssp_coefficient < EXPLICIT_TABLEAUX[name].ssp_coefficient


def test_existing_methods_keep_their_coefficients():
    """Euler, RK4, SSPRK33 (formerly SSPRK3) and SSPRK43 are bit-for-bit the former literals of timestepping."""
    old = {
        'Euler': ([[0.0]], [1.0], [0.0]),
        'RK4': ([[0.0, 0.0, 0.0, 0.0], [0.5, 0.0, 0.0, 0.0], [0.0, 0.5, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
                [1. / 6., 1. / 3., 1. / 3., 1. / 6.], [0.0, 0.5, 0.5, 1.0]),
        'SSPRK33': ([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.25, 0.25, 0.0]], [1. / 6., 1. / 6., 2. / 3.],
                    [0.0, 1.0, 0.5]),
        'SSPRK43': ([[0.0, 0.0, 0.0, 0.0], [0.5, 0.0, 0.0, 0.0], [0.5, 0.5, 0.0, 0.0],
                     [1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 0.0]], [1. / 6., 1. / 6., 1. / 6., 3. / 6.],
                    [0.0, 0.5, 1.0, 0.5]),
    }
    for name, (A, b, c) in old.items():
        tableau = EXPLICIT_TABLEAUX[name]
        assert np.array_equal(tableau.A, np.array(A)), name
        assert np.array_equal(tableau.b, np.array(b)), name
        assert np.array_equal(tableau.c, np.array(c)), name


def test_shu_osher_conversion_reproduces_the_classical_butcher_forms():
    """The n^2 family with n = 2 is SSPRK43; KG53's nested form is the two-weight realization."""
    A, b = shu_osher_to_butcher(*ssprk_n2_3_shu_osher(2))
    assert A == [[0, 0, 0, 0], [Fraction(1, 2), 0, 0, 0], [Fraction(1, 2), Fraction(1, 2), 0, 0],
                 [Fraction(1, 6), Fraction(1, 6), Fraction(1, 6), 0]]
    assert b == [Fraction(1, 6), Fraction(1, 6), Fraction(1, 6), Fraction(1, 2)]
    A, b = nested_tableau([Fraction(1, 5), Fraction(1, 5), Fraction(1, 3), Fraction(2, 3)],
                          [Fraction(1, 4), 0, 0, 0, Fraction(3, 4)])
    assert tuple(map(tuple, A)) == EXPLICIT_TABLEAUX['KG53'].exact_A
    assert tuple(b) == EXPLICIT_TABLEAUX['KG53'].exact_b


def test_shu_osher_conversion_rejects_inconsistent_forms():
    """Rows of alpha that do not sum to one, or implicit entries, are errors."""
    with pytest.raises(ValueError, match='sums to'):
        shu_osher_to_butcher([[0, 0], [Fraction(1, 2), 0], [Fraction(1, 2), Fraction(1, 2)]],
                             [[0, 0], [1, 0], [0, Fraction(1, 2)]])
    with pytest.raises(ValueError, match='not explicit'):
        shu_osher_to_butcher([[0, 0], [1, 0], [Fraction(1, 2), Fraction(1, 2)]],
                             [[0, 1], [1, 0], [0, Fraction(1, 2)]])


# --- nonlinear convergence --------------------------------------------------------------------

def riccati(t, y):
    """y' = -y^2 + cos t: nonlinear and explicitly time dependent (exercises the abscissas)."""
    return -y ** 2 + np.cos(t)


def pendulum(t, y):
    """Nonlinear pendulum theta'' = -sin(theta), as a first-order system (theta, omega)."""
    return np.array([y[1], -np.sin(y[0])])


def integrate(tableau, f, y0, t_end, nsteps):
    """Integrate y' = f(t, y) from t = 0 with nsteps steps of the explicit method (plain numpy)."""
    A, b, c = tableau.A, tableau.b, tableau.c
    dt = t_end / nsteps
    y = np.array(y0, dtype=float)
    for n in range(nsteps):
        t = n * dt
        k = []
        for i in range(tableau.nstages):
            stage = y + dt * sum(A[i, j] * k[j] for j in range(i)) if i > 0 else y
            k.append(np.asarray(f(t + c[i] * dt, stage), dtype=float))
        y = y + dt * sum(b[i] * k[i] for i in range(tableau.nstages))
    return y


@pytest.mark.parametrize('problem', ['riccati', 'pendulum'])
@pytest.mark.parametrize('name', NAMES)
def test_observed_order_on_nonlinear_problems(name, problem):
    """The error falls like dt^p on nonlinear (and time-dependent) problems.

    The slope is measured over four halvings rather than per halving: for some method/problem pairs
    the leading error coefficient is small, so the error first falls faster and changes sign before
    the dt^p term dominates (SSPKG32P on the Riccati problem). A tableau whose nonlinear order is
    lower than recorded gives a slope near p - 1 and fails.
    """
    tableau = EXPLICIT_TABLEAUX[name]
    f, y0, t_end = {'riccati': (riccati, [1.0], 2.0), 'pendulum': (pendulum, [1.0, 0.0], 2.0)}[problem]
    reference = solve_ivp(f, (0.0, t_end), y0, method='DOP853', rtol=3e-14, atol=1e-14).y[:, -1]
    # coarse enough that the error stays far above the reference and round-off for 4th order
    steps = [8, 16, 32, 64, 128] if tableau.order >= 3 else [32, 64, 128, 256, 512]
    errors = [np.max(np.abs(integrate(tableau, f, y0, t_end, n) - reference)) for n in steps]
    slope = math.log2(errors[0] / errors[-1]) / (len(steps) - 1)
    assert tableau.order - 0.1 <= slope <= tableau.order + 0.5, (slope, errors)


# --- documentation --------------------------------------------------------------------------

def test_docs_stability_table_is_current():
    """The table in docs/sphinx/theory/time_stepping.md is the output of the generator script.

    After adding or changing a method, regenerate it with
    ``python -m workflows.rk_methods.stability_table --write``.
    """
    from workflows.rk_methods.stability_table import DOC_PATH, current_table, render_table

    repo_root = Path(__file__).resolve().parents[2]
    assert current_table((repo_root / DOC_PATH).read_text()) == render_table()
