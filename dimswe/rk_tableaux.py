r"""Butcher tableaux of the explicit Runge–Kutta methods of :mod:`dimswe.timestepping`, and their analysis.

Every method selectable as ``timestepping.method`` (or as an entry of ``timestepper_list``) is an
explicit Runge–Kutta method

.. math::

    Y_i = x_n + \Delta t \sum_{j<i} A_{ij} F(Y_j, t_n + c_i \Delta t), \qquad
    x_{n+1} = x_n + \Delta t \sum_i b_i F(Y_i, t_n + c_i \Delta t), \qquad c = A e,

described here by a :class:`ButcherTableau`. :data:`EXPLICIT_TABLEAUX` maps each cfg name to its
tableau; ``dimswe.timestepping`` builds one integrator class per entry.

This module is pure numpy/scipy (no Firedrake), so the tableaux and their properties can be checked
anywhere. It provides:

- :func:`shu_osher_to_butcher` and :func:`nested_tableau`, which build tableaux from the forms
  in which the methods are published (exactly, with :class:`fractions.Fraction`);
- :func:`order_condition_residuals`, the Butcher order conditions up to order 5;
- :func:`stability_polynomial`, :func:`real_stability_limit` and
  :func:`imaginary_stability_limit`, the linear stability polynomial R(z) and the lengths of the
  intervals :math:`[-\beta_R, 0]` and :math:`[-i\beta_I, i\beta_I]` on which :math:`|R| \le 1`;
- :func:`ssp_coefficient`, the strong-stability-preserving (SSP) coefficient C, i.e. the radius of
  absolute monotonicity of the method (Kraaijevanger 1991; Ketcheson 2008).

Families (see ``docs/sphinx/theory/time_stepping.md`` for the stability table and the discussion):

- classical: ``Euler``, ``RK4``;
- SSP: ``SSPRK22``, ``SSPRK33``, ``SSPRK43``, ``SSPRK53``, ``SSPRK63``, ``SSPRK93``, ``SSPRK54``,
  ``SSPRK104``;
- Kinnmark–Gray (largest imaginary-axis stability interval): ``KG32``, ``KG52``, ``KG53``, ``KG64``;
- SSP Kinnmark–Gray hybrids (the Kinnmark–Gray stability polynomial with the largest SSP coefficient;
  ``P`` = abscissas non-decreasing in [0, 1]): ``SSPKG32``, ``SSPKG32P``, ``SSPKG52``, ``SSPKG52P``,
  ``SSPKG53``, ``SSPKG53P``, ``SSPKG64``, ``SSPKG64P``.

The coefficients of ``KG64`` and of the SSP Kinnmark–Gray hybrids are not published; they were
generated for DIMSWE by ``workflows/rk_methods/optimize_sspkg.py`` and are stored below as the
double-precision values that script prints.
"""
from dataclasses import dataclass
from fractions import Fraction
import math

import numpy as np
from scipy.optimize import brentq


# ---------------------------------------------------------------------------------------------
# Tableau container
# ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class ButcherTableau:
    """An explicit Runge–Kutta method together with its recorded properties.

    The recorded properties (order, SSP coefficient, stability limits) are the values printed in
    the documentation; ``tests/unit/test_rk_tableaux.py`` recomputes every one of them from A and b.

    Attributes:
        name: cfg name of the method (the key in :data:`EXPLICIT_TABLEAUX`).
        A: (s, s) float array, strictly lower triangular (explicit methods only).
        b: (s,) float array of weights.
        order: classical order of accuracy p for nonlinear problems.
        family: 'classical', 'ssp', 'kinnmark-gray' or 'ssp-kinnmark-gray'.
        ssp_coefficient: SSP coefficient C (radius of absolute monotonicity); 0.0 for methods that
            are not SSP.
        real_limit: beta_R, the largest x with abs(R(-y)) <= 1 for all y in [0, x].
        imaginary_limit: beta_I, the largest y with abs(R(i w)) <= 1 for all w in [0, y].
        description: one-line description used in docstrings and the documentation table.
        reference: literature reference (or provenance of generated coefficients).
        exact_A, exact_b: the same tableau as tuples of Fractions where it is known exactly, else
            None. The float arrays are the correctly rounded values of the Fractions.
    """

    name: str
    A: np.ndarray
    b: np.ndarray
    order: int
    family: str
    ssp_coefficient: float
    real_limit: float
    imaginary_limit: float
    description: str
    reference: str
    exact_A: tuple = None
    exact_b: tuple = None

    def __post_init__(self):
        """Check that the tableau is a consistent explicit method (shapes, strict lower triangle)."""
        A = np.asarray(self.A, dtype=float)
        b = np.asarray(self.b, dtype=float)
        s = b.shape[0]
        if A.shape != (s, s):
            raise ValueError(f"{self.name}: A has shape {A.shape}, expected {(s, s)}")
        if np.any(np.triu(A) != 0.0):
            raise ValueError(f"{self.name}: A is not strictly lower triangular (only explicit "
                             "methods are supported)")
        if self.family not in ('classical', 'ssp', 'kinnmark-gray', 'ssp-kinnmark-gray'):
            raise ValueError(f"{self.name}: unknown family {self.family!r}")
        # frozen dataclass: store the converted arrays through object.__setattr__, read-only so a
        # caller cannot change a registered method by writing into its arrays
        A.setflags(write=False)
        b.setflags(write=False)
        object.__setattr__(self, 'A', A)
        object.__setattr__(self, 'b', b)

    @property
    def nstages(self):
        """Number of stages s."""
        return self.b.shape[0]

    @property
    def c(self):
        """Abscissas c = A e (row sums of A); stage i is evaluated at time t_n + c_i dt.

        For exact tableaux the row sums are taken in exact arithmetic and then rounded, so that
        e.g. 1/6 + 1/6 + 1/6 gives exactly 0.5.
        """
        if self.exact_A is not None:
            return np.array([float(sum(row)) for row in self.exact_A])
        return self.A.sum(axis=1)


def _fractions(values):
    """Convert a nested list of ints, strings ('3/16') or Fractions into Fractions (same nesting)."""
    if isinstance(values, (list, tuple)):
        return [_fractions(v) for v in values]
    return Fraction(values)


def _to_float_array(exact):
    """Correctly rounded float array of a nested list of Fractions."""
    return np.array([[float(x) for x in row] for row in exact]) if isinstance(exact[0], list) \
        else np.array([float(x) for x in exact])


def _exact_tableau(name, A, b, **properties):
    """Build a ButcherTableau from exact (Fraction) A and b, keeping the exact values as well."""
    A = _fractions(A)
    b = _fractions(b)
    return ButcherTableau(name=name, A=_to_float_array(A), b=_to_float_array(b),
                          exact_A=tuple(tuple(row) for row in A), exact_b=tuple(b), **properties)


# ---------------------------------------------------------------------------------------------
# Constructions from published forms
# ---------------------------------------------------------------------------------------------

def shu_osher_to_butcher(alpha, beta):
    r"""Convert an explicit Shu–Osher form to a Butcher tableau, exactly for Fraction input.

    The Shu–Osher form (Shu & Osher 1988; Ketcheson 2008, eq. 2.2) of an s-stage method is

    .. math::

        Y_1 = x_n, \qquad
        Y_i = \sum_{j<i} \left(\alpha_{ij} Y_j + \Delta t\, \beta_{ij} F(Y_j)\right)
              \quad (i = 2, \dots, s+1), \qquad x_{n+1} = Y_{s+1},

    with :math:`\sum_j \alpha_{ij} = 1`. Writing the first s rows as :math:`\alpha_0, \beta_0` and
    the last row as :math:`\alpha_1, \beta_1`, the Butcher tableau is
    :math:`A = (I - \alpha_0)^{-1} \beta_0` and :math:`b^T = \beta_1 + \alpha_1 A`.

    Args:
        alpha: (s+1) x s nested list; row 0 (stage Y_1 = x_n) must be all zeros, and
            alpha[i][j] is the coefficient of Y_{j+1} in Y_{i+1}.
        beta: (s+1) x s nested list, same layout, coefficients of dt F(Y_{j+1}).

    Returns:
        (A, b): A as an s x s nested list and b as a list, of the same number type as the input
        (Fractions in, Fractions out).

    Raises:
        ValueError: if the shapes are inconsistent, the form is not explicit, or a row of alpha
            (other than row 0) does not sum to one.
    """
    s = len(alpha) - 1
    if len(beta) != s + 1 or any(len(row) != s for row in alpha) or any(len(row) != s for row in beta):
        raise ValueError("alpha and beta must both be (s+1) x s")
    for i in range(s + 1):
        for j in range(s):
            if j >= i and (alpha[i][j] != 0 or beta[i][j] != 0):
                raise ValueError(f"Shu-Osher form is not explicit: entry ({i}, {j}) is nonzero")
    for i in range(1, s + 1):
        if sum(alpha[i]) != 1:
            raise ValueError(f"row {i} of alpha sums to {sum(alpha[i])}, not 1 (inconsistent method)")

    # (I - alpha_0) is unit lower triangular, so A = (I - alpha_0)^{-1} beta_0 by forward
    # substitution: row i of A is beta_0[i] + sum_{k<i} alpha_0[i][k] A[k]
    zero = alpha[0][0] * 0
    A = [[zero] * s for _ in range(s)]
    for i in range(s):
        for j in range(s):
            A[i][j] = beta[i][j] + sum(alpha[i][k] * A[k][j] for k in range(i))
    b = [beta[s][j] + sum(alpha[s][k] * A[k][j] for k in range(s)) for j in range(s)]
    return A, b


def nested_tableau(subdiagonal, b):
    r"""Butcher tableau of a nested (Horner-form) method :math:`Y_{j+1} = x_n + \Delta t\, a_j F(Y_j)`.

    This is the form of the Kinnmark–Gray methods: stage j+1 uses only the derivative of stage j,
    so A has a single nonzero sub-diagonal (a_1, ..., a_{s-1}) and the forms that
    ``dimswe.timestepping`` builds stay small.

    Args:
        subdiagonal: the s-1 coefficients a_j = A[j, j-1] (0-based j = 1..s-1).
        b: the s weights.

    Returns:
        (A, b) as nested lists of the input number type.
    """
    s = len(b)
    if len(subdiagonal) != s - 1:
        raise ValueError(f"a nested {s}-stage tableau needs {s - 1} sub-diagonal entries, got {len(subdiagonal)}")
    zero = b[0] * 0
    A = [[zero] * s for _ in range(s)]
    for j in range(1, s):
        A[j][j - 1] = subdiagonal[j - 1]
    return A, list(b)


def ssprk_n2_3_shu_osher(n):
    r"""Shu–Osher form of Ketcheson's optimal third-order SSP method with s = n^2 stages.

    Ketcheson (2008, SIAM J. Sci. Comput. 30, section 4.2): with r = n^2 - n, every stage is a forward
    Euler step of size dt/r from the previous stage,
    :math:`Y_i = Y_{i-1} + (\Delta t/r) F(Y_{i-1})`, except stage :math:`k = n(n+1)/2 + 1`, which
    blends in stage :math:`m = (n-1)(n-2)/2 + 1`:

    .. math::

        Y_k = \frac{n}{2n-1} Y_m + \frac{n-1}{2n-1}\left(Y_{k-1} + \frac{\Delta t}{r} F(Y_{k-1})\right).

    The SSP coefficient is C = r. n = 2 gives ``SSPRK43``; n = 3 gives ``SSPRK93``.

    Args:
        n: integer >= 2.

    Returns:
        (alpha, beta), (s+1) x s nested lists of Fractions (layout of :func:`shu_osher_to_butcher`).
    """
    if n < 2:
        raise ValueError("the n^2-stage third-order SSP family needs n >= 2")
    s = n * n
    r = Fraction(n * n - n)
    k = n * (n + 1) // 2 + 1        # 1-based index of the blended stage
    m = (n - 1) * (n - 2) // 2 + 1  # 1-based index of the stage blended in
    alpha = [[Fraction(0)] * s for _ in range(s + 1)]
    beta = [[Fraction(0)] * s for _ in range(s + 1)]
    for i in range(2, s + 2):       # 1-based stage index, s+1 = x_{n+1}
        if i == k:
            alpha[i - 1][m - 1] += Fraction(n, 2 * n - 1)
            alpha[i - 1][i - 2] += Fraction(n - 1, 2 * n - 1)
            beta[i - 1][i - 2] = Fraction(n - 1, 2 * n - 1) / r
        else:
            alpha[i - 1][i - 2] = Fraction(1)
            beta[i - 1][i - 2] = 1 / r
    return alpha, beta


# ---------------------------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------------------------

def stability_polynomial(A, b):
    r"""Coefficients of the stability polynomial :math:`R(z) = 1 + \sum_{k=1}^{s} b^T A^{k-1} e\, z^k`.

    R is the amplification factor of the method for :math:`y' = \lambda y`, :math:`z = \lambda \Delta t`.
    Works with float arrays (returns floats) and with nested lists of Fractions (returns Fractions).

    Returns:
        list of s+1 coefficients, lowest degree first.
    """
    s = len(b)
    if isinstance(b[0], Fraction):
        v = [Fraction(1)] * s
        coeffs = [Fraction(1)]
        for _ in range(s):
            coeffs.append(sum(bi * vi for bi, vi in zip(b, v)))
            v = [sum(A[i][j] * v[j] for j in range(s)) for i in range(s)]
        return coeffs
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    v = np.ones(s)
    coeffs = [1.0]
    for _ in range(s):
        coeffs.append(float(b @ v))
        v = A @ v
    return coeffs


def order_condition_residuals(A, b, order):
    r"""Residuals :math:`\Phi(t) - 1/\gamma(t)` of the Butcher order conditions of the given order.

    Only the conditions of exactly this order are returned (1, 1, 2, 4 and 9 conditions for orders
    1-5, one per rooted tree; Butcher 2016, table 301(I)). A method has order p when the residuals
    of every order 1..p vanish. Float arrays give float residuals; Fractions give exact residuals.

    Args:
        A, b: the tableau (float arrays, or nested lists of Fractions).
        order: 1 to 5.

    Returns:
        list of residuals.
    """
    exact = isinstance(b[0], Fraction)
    if exact:
        s = len(b)
        A_ = [list(row) for row in A]

        def matvec(v):
            return [sum(A_[i][j] * v[j] for j in range(s)) for i in range(s)]

        def dot(u, v):
            return sum(x * y for x, y in zip(u, v))

        def mul(u, v):
            return [x * y for x, y in zip(u, v)]

        one = [Fraction(1)] * s
        q = lambda n, d: Fraction(n, d)
    else:
        A_ = np.asarray(A, dtype=float)
        b = np.asarray(b, dtype=float)
        matvec = lambda v: A_ @ v
        dot = lambda u, v: float(np.dot(u, v))
        mul = lambda u, v: u * v
        one = np.ones(len(b))
        q = lambda n, d: n / d

    c = matvec(one)
    if order == 1:
        return [dot(b, one) - 1]
    if order == 2:
        return [dot(b, c) - q(1, 2)]
    c2 = mul(c, c)
    Ac = matvec(c)
    if order == 3:
        return [dot(b, c2) - q(1, 3), dot(b, Ac) - q(1, 6)]
    c3 = mul(c2, c)
    Ac2 = matvec(c2)
    AAc = matvec(Ac)
    if order == 4:
        return [dot(b, c3) - q(1, 4), dot(b, mul(c, Ac)) - q(1, 8),
                dot(b, Ac2) - q(1, 12), dot(b, AAc) - q(1, 24)]
    if order == 5:
        return [dot(b, mul(c3, c)) - q(1, 5),
                dot(b, mul(c2, Ac)) - q(1, 10),
                dot(b, mul(c, Ac2)) - q(1, 15),
                dot(b, mul(c, AAc)) - q(1, 30),
                dot(b, mul(Ac, Ac)) - q(1, 20),
                dot(b, matvec(c3)) - q(1, 20),
                dot(b, matvec(mul(c, Ac))) - q(1, 40),
                dot(b, matvec(Ac2)) - q(1, 60),
                dot(b, matvec(AAc)) - q(1, 120)]
    raise ValueError(f"order conditions are implemented for orders 1-5, not {order}")


def _stability_interval_end(R, squared_excess, scale):
    """Right end of the interval [0, x*] on which abs(R(scale(w))) <= 1, by polynomial root finding.

    Args:
        R: numpy Polynomial in z (float coefficients).
        squared_excess: numpy Polynomial E(w) = abs(R(scale(w)))**2 - 1 in the real variable w >= 0.
        scale: callable mapping w >= 0 to the complex point z on the axis.

    The interval ends at the first positive root of E after which abs(R) exceeds 1. E vanishes to
    high order at w = 0 (the method is accurate there) and may touch zero inside the interval
    (abs(R) = 1 at isolated points, as for the Kinnmark–Gray methods), so roots are classified by
    evaluating abs(R) just beyond them, and the exit root is refined with brentq on E.
    """
    coeffs = np.array(squared_excess.coef, dtype=float)
    # E(w) = w^m F(w): drop the low-order coefficients that vanish analytically (round-off only)
    tol = 1e-12 * np.max(np.abs(coeffs))
    m = 0
    while m < len(coeffs) and abs(coeffs[m]) <= tol:
        m += 1
    if m == len(coeffs):
        raise ValueError("|R|^2 - 1 vanishes identically on the axis; no finite stability limit")
    F = np.polynomial.Polynomial(coeffs[m:])
    if F.coef[0] > 0:
        return 0.0  # |R| > 1 immediately next to the origin: no stability interval
    roots = F.roots()
    roots = np.sort(np.real(roots[(np.abs(np.imag(roots)) < 1e-8 * np.maximum(1.0, np.abs(roots)))
                                  & (np.real(roots) > 0)]))
    if len(roots) == 0:
        raise ValueError("|R| <= 1 on the whole half-axis; no finite stability limit")
    lower = 0.5 * roots[0]
    for k, root in enumerate(roots):
        nxt = roots[k + 1] if k + 1 < len(roots) else root * 1.01 + 1e-3
        probe = 0.5 * (root + nxt)
        if abs(R(scale(probe))) > 1 + 1e-10:
            return brentq(lambda w: squared_excess(w), lower, probe, xtol=1e-15, rtol=4 * np.finfo(float).eps)
        lower = probe
    raise ValueError("no exit from the stability region found on the axis")


def real_stability_limit(A, b):
    """beta_R: the largest x with abs(R(-y)) <= 1 for every y in [0, x] (negative real axis).

    Exact up to round-off in evaluating R; for long methods with beta_R ~ 14 (SSPRK104) the
    alternating sum loses about 1e-9 relative, so the limit is accurate to about that.
    """
    R = np.polynomial.Polynomial([float(x) for x in stability_polynomial(A, b)])
    Rneg = np.polynomial.Polynomial([c * (-1) ** k for k, c in enumerate(R.coef)])  # R(-x)
    return _stability_interval_end(R, Rneg * Rneg - 1, lambda x: -x)


def imaginary_stability_limit(A, b):
    """beta_I: the largest y with abs(R(i w)) <= 1 for every w in [0, y] (imaginary axis)."""
    R = np.polynomial.Polynomial([float(x) for x in stability_polynomial(A, b)])
    # R(iy) = P(y) + i Q(y) with real polynomials P (even powers) and Q (odd powers)
    P = np.zeros(len(R.coef))
    Q = np.zeros(len(R.coef))
    for k, c in enumerate(R.coef):
        unit = 1j ** k
        P[k] = c * unit.real
        Q[k] = c * unit.imag
    P = np.polynomial.Polynomial(P)
    Q = np.polynomial.Polynomial(Q)
    return _stability_interval_end(R, P * P + Q * Q - 1, lambda y: 1j * y)


def _absolutely_monotonic(A, b, r, tol):
    """True if K (I + rA)^{-1} >= 0 and r K (I + rA)^{-1} e <= 1 (entrywise, up to tol), K = [A; b^T]."""
    A = np.asarray(A, dtype=float)
    s = A.shape[0]
    K = np.vstack([A, np.asarray(b, dtype=float)])
    # K (I + rA)^{-1} = (solve((I + rA)^T, K^T))^T
    M = np.linalg.solve((np.eye(s) + r * A).T, K.T).T
    return bool(np.all(M >= -tol) and np.all(r * M.sum(axis=1) <= 1 + tol))


def ssp_coefficient(A, b, tol=1e-13):
    r"""SSP coefficient C of an explicit method: its radius of absolute monotonicity.

    C is the largest r >= 0 with :math:`K (I + rA)^{-1} \geq 0` and
    :math:`r K (I + rA)^{-1} e \leq e` entrywise, where :math:`K = [A; b^T]` (Kraaijevanger 1991;
    Ketcheson 2008, theorem 2.2). The feasible set is the interval [0, C], so C is found by
    bisection. Under the step-size restriction dt <= C dt_FE, the method preserves every convex
    functional bound that forward Euler preserves with step dt_FE. C = 0 means the method is not SSP.

    Args:
        A, b: the tableau.
        tol: tolerance on the entrywise inequalities (round-off in the solve).

    Returns:
        C as a float (accurate to about 1e-12 relative).
    """
    if not _absolutely_monotonic(A, b, 0.0, tol) or not _absolutely_monotonic(A, b, 1e-9, tol):
        return 0.0
    lo, hi = 1e-9, 1.0
    while _absolutely_monotonic(A, b, hi, tol):
        lo, hi = hi, 2 * hi
        if hi > 1e4:
            raise ValueError("SSP coefficient search diverged (C > 1e4 is impossible for an explicit method)")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _absolutely_monotonic(A, b, mid, tol):
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-14 * hi:
            break
    return lo


# ---------------------------------------------------------------------------------------------
# Method data
# ---------------------------------------------------------------------------------------------

def _shu_osher_10_4():
    """Shu–Osher form of Ketcheson's SSPRK(10,4) (Ketcheson 2008, eq. 6.1).

    Low-storage form: five forward Euler steps of dt/6 from x_n; q2 = x_n/25 + 9 q1/25;
    q1 = 15 q2 - 5 q1; four more Euler steps of dt/6; x_{n+1} = q2 + 3 q1/5 + (dt/10) F(q1). In
    stage form, Y_6 = 3/5 Y_1 + 2/5 (Y_5 + dt/6 F(Y_5)), and x_{n+1} = Y_1/25 +
    9/25 (Y_5 + dt/6 F(Y_5)) + 3/5 Y_10 + dt/10 F(Y_10).
    """
    s = 10
    alpha = [[Fraction(0)] * s for _ in range(s + 1)]
    beta = [[Fraction(0)] * s for _ in range(s + 1)]
    for i in range(2, s + 2):  # 1-based stage index; s + 1 is x_{n+1}
        if i == 6:
            alpha[5][0], alpha[5][4], beta[5][4] = Fraction(3, 5), Fraction(2, 5), Fraction(1, 15)
        elif i == s + 1:
            alpha[s][0], alpha[s][4], alpha[s][9] = Fraction(1, 25), Fraction(9, 25), Fraction(3, 5)
            beta[s][4], beta[s][9] = Fraction(3, 50), Fraction(1, 10)
        else:
            alpha[i - 1][i - 2], beta[i - 1][i - 2] = Fraction(1), Fraction(1, 6)
    return alpha, beta


#: Shu–Osher forms (alpha, beta) of the rational SSP methods, as published.
_SHU_OSHER = {
    # Heun's method: Y2 = x + dt F(x); x_{n+1} = x/2 + (Y2 + dt F(Y2))/2
    'SSPRK22': ([[0, 0], [1, 0], ['1/2', '1/2']],
                [[0, 0], [1, 0], [0, '1/2']]),
    # Shu & Osher (1988): Y2 = x + dt F(x); Y3 = 3x/4 + (Y2 + dt F(Y2))/4; x_{n+1} = x/3 + 2(Y3 + dt F(Y3))/3
    'SSPRK33': ([[0, 0, 0], [1, 0, 0], ['3/4', '1/4', 0], ['1/3', 0, '2/3']],
                [[0, 0, 0], [1, 0, 0], [0, '1/4', 0], [0, 0, '2/3']]),
}

#: Published methods with irrational coefficients, as double-precision Butcher tableaux. The
#: values are those of nodepy (``nodepy.runge_kutta_method.loadRKM``, keys 'SSP53', 'SSP63' and
#: 'SSP54'), which reproduce the published methods; their order conditions hold to 2e-15.
_IRRATIONAL = {
    'SSPRK53': (
        [[0.0, 0.0, 0.0, 0.0, 0.0],
         [0.3772689153313683, 0.0, 0.0, 0.0, 0.0],
         [0.3772689153313683, 0.3772689153313683, 0.0, 0.0, 0.0],
         [0.162751482366679, 0.162751482366679, 0.162751482366679, 0.0, 0.0],
         [0.14830259152015393, 0.14830259152015393, 0.14830259152015393, 0.34377541162779846, 0.0]],
        [0.19648092634346626, 0.1170972518418438, 0.1170972518418438, 0.27143932914310037, 0.2978852408297459]),
    'SSPRK63': (
        [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
         [0.284220721334261, 0.0, 0.0, 0.0, 0.0, 0.0],
         [0.284220721334261, 0.284220721334261, 0.0, 0.0, 0.0, 0.0],
         [0.284220721334261, 0.284220721334261, 0.284220721334261, 0.0, 0.0, 0.0],
         [0.1487128616603831, 0.12071378576592967, 0.12071378576592967, 0.12071378576593, 0.0, 0.0],
         [0.1487128616603831, 0.12071378576592967, 0.12071378576592967, 0.12071378576593, 0.284220721334261, 0.0]],
        [0.16974662234923632, 0.14609361068522916, 0.10197638641686799, 0.10197638641686826,
         0.24010349706589984, 0.2401034970659]),
    'SSPRK54': (
        [[0.0, 0.0, 0.0, 0.0, 0.0],
         [0.39175222657188913, 0.0, 0.0, 0.0, 0.0],
         [0.21766909626116923, 0.368410593050372, 0.0, 0.0, 0.0],
         [0.08269208665781076, 0.13995850219189573, 0.2518917742716927, 0.0, 0.0],
         [0.06796628363711497, 0.115034698504632, 0.20703489859738475, 0.5449747502285199, 0.0]],
        [0.1468118760847865, 0.24848290944497617, 0.1042588303319803, 0.2744389009013495, 0.22600748323690767]),
}

#: Tableaux generated for DIMSWE by workflows/rk_methods/optimize_sspkg.py (see its docstring):
#: KG64 and the SSP Kinnmark–Gray hybrids. Entries given as strings are exact rationals (the
#: generator accepted them only after checking every condition exactly); floats are the polished
#: double-precision optimum.
_GENERATED = {
    # SSPKG32: C = 0.666666666666732, principal error = 0.424918 (exact rationals)
    'SSPKG32': (
        [['0', '0', '0'],
         ['3/2', '0', '0'],
         ['3/4', '3/4', '0']],
        ['2/3', '1/9', '2/9']),
    # SSPKG32P: C = 0.500000000000147, principal error = 0.186339 (exact rationals)
    'SSPKG32P': (
        [['0', '0', '0'],
         ['1', '0', '0'],
         ['1/3', '2/3', '0']],
        ['1/2', '1/8', '3/8']),
    # SSPKG52: C = 0.799999999360129, principal error = 0.29241 (double precision)
    'SSPKG52': (
        [[0.0, 0.0, 0.0, 0.0, 0.0],
         [1.2499999960000279, 0.0, 0.0, 0.0, 0.0],
         [0.6249999967500228, 0.6249999992500053, 0.0, 0.0, 0.0],
         [0.6879527238884607, 0.18734909045405848, 0.374698181657509, 0.0, 0.0],
         [0.4960655774170271, 0.07794991482082977, 0.15589982625205834, 0.520084677510113, 0.0]],
        [0.5999999987200089, 0.16843551511857469, 0.15889896595828, 0.02135051735082121, 0.05131500285231517]),
    # SSPKG52P: C = 0.749999999500186, principal error = 0.167964 (double precision)
    'SSPKG52P': (
        [[0.0, 0.0, 0.0, 0.0, 0.0],
         [0.999999998000043, 0.0, 0.0, 0.0, 0.0],
         [0.4285714270612568, 0.5714285709387856, 0.0, 0.0, 0.0],
         [0.6908252962538316, 0.0927524104249294, 0.21642229132128135, 0.0, 0.0],
         [0.5013142963410769, 0.27733972586070177, 0.030910811012675395, 0.19043516478558833, 0.0]],
        [0.4999999990000213, 0.1079019345876611, 0.01299334105594222, 0.047379159558191754, 0.33172556579818374]),
    # SSPKG53: C = 0.999999999250356, principal error = 0.0609618 (double precision)
    'SSPKG53': (
        [[0.0, 0.0, 0.0, 0.0, 0.0],
         [0.9999999970000353, 0.0, 0.0, 0.0, 0.0],
         [0.2855334919101219, 0.2855334929808599, 0.0, 0.0, 0.0],
         [0.07639889184636353, 0.07637238605831598, 0.26747260126402794, 0.0, 0.0],
         [0.18863853090421878, 0.023459299843867628, 0.0820780220098798, 0.30686515808928233, 0.0]],
        [0.20073951979794655, 0.11239012173794696, 0.31511641735901913, 0.0872915856206987, 0.2844623554843888]),
    # SSPKG53P: C = 0.875000000000349, principal error = 0.0424918 (double precision)
    'SSPKG53P': (
        [[0.0, 0.0, 0.0, 0.0, 0.0],
         [0.6666666666666666, 0.0, 0.0, 0.0, 0.0],
         [0.2456140350877193, 0.4210526315789474, 0.0, 0.0, 0.0],
         [0.23712265987958342, 0.11564646336575286, 0.3138975434213296, 0.0, 0.0],
         [0.12536516120929217, 0.13348971454149866, 0.08787417713669596, 0.31993761377918, 0.0]],
        [0.25, 0.22512419810464837, 0.22218317408356372, 0.06620392684025031, 0.23648870097153762]),
    # SSPKG64: C = 0.990406447215557, principal error = 0.010868 (double precision)
    'SSPKG64': (
        [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
         [0.9542278249619784, 0.0, 0.0, 0.0, 0.0, 0.0],
         [0.04114399147987346, 0.0435352343185324, 0.0, 0.0, 0.0, 0.0],
         [0.015186415819719743, 0.016069028532585006, 0.3726793049089878, 0.0, 0.0, 0.0],
         [0.01616002602811778, 0.017099226530816327, 0.13652658146263133, 0.36988649952491665, 0.0, 0.0],
         [0.009227889073910736, 0.009764202446302663, 0.07796102249330254, 0.21121696072337204, 0.5765631078144332, 0.0]],
        [0.054013099261396996, 0.007565460866382585, 0.13421765580477643, 0.36363100967598344, 0.16013747766132358, 0.28043529673013695]),
    # SSPKG64P: C = 0.785085612698271, principal error = 0.0150037 (double precision)
    'SSPKG64P': (
        [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
         [0.4820271509512009, 0.0, 0.0, 0.0, 0.0, 0.0],
         [0.1323349298401419, 0.3496922211110588, 0.0, 0.0, 0.0, 0.0],
         [0.09818924683764717, 0.08267952026828618, 0.30115838384526755, 0.0, 0.0, 0.0],
         [0.10161373171577384, 0.24874523951431235, 0.033673734637240896, 0.14242273080674986, 0.0, 0.0],
         [0.05526508942076475, 0.13528612970728518, 0.018314550943863885, 0.07746001068452968, 0.6927574824026468, 0.0]],
        [0.16261386546457085, 0.22481727782686076, 0.14986992214404105, 0.17728503822617506, 0.10054524202282064, 0.1848686543155317]),
    # KG64: C = 0, principal error = 0.00277778 (double precision)
    'KG64': (
        [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
         [0.3619360480599187, 0.0, 0.0, 0.0, 0.0, 0.0],
         [0.17584637855974694, 0.12520776048678894, 0.0, 0.0, 0.0, 0.0],
         [-0.1051882321063166, -0.486686602754475, 1.2006735635992283, 0.0, 0.0, 0.0],
         [0.23719023746821127, 0.8957720733514839, -0.6743315397777225, 0.38386258251010297, 0.0, 0.0],
         [0.18193861985430282, 0.31898305006319544, -0.028328476452936426, 0.27060548203953644, 0.12845177235620375, 0.0]],
        [0.09795022744138712, 3.4728693826877255e-06, 0.4063688832425782, 0.21398852230184331, -0.06343285319714095, 0.3451217473419497]),
}

_REF_SHU_OSHER = "Shu & Osher, J. Comput. Phys. 77 (1988) 439-471"
_REF_KRAAIJEVANGER = "Kraaijevanger, BIT 31 (1991) 482-528"
_REF_SPITERI_RUUTH = "Spiteri & Ruuth, SIAM J. Numer. Anal. 40 (2002) 469-491"
_REF_RUUTH = "Ruuth, Math. Comp. 75 (2006) 183-207"
_REF_KETCHESON = "Ketcheson, SIAM J. Sci. Comput. 30 (2008) 2113-2136"
_REF_KG_2 = "Kinnmark & Gray, Math. Comput. Simul. 26 (1984) 87-92"
_REF_KG_34 = "Kinnmark & Gray, Math. Comput. Simul. 26 (1984) 181-188"
_REF_IGG = "Isherwood, Grant & Gottlieb, SIAM J. Numer. Anal. 56 (2018), arXiv:1708.02595"
_REF_GENERATED = "coefficients generated for DIMSWE by workflows/rk_methods/optimize_sspkg.py"

#: Per method: (family, order, description, reference). The recorded SSP coefficients and stability
#: limits are in _PROPERTIES; the coefficients in the constructions of _build_registry.
_METHODS = {
    'Euler': ('classical', 1, "forward Euler", "Euler (1768)"),
    'RK4': ('classical', 4, "classic 4-stage, 4th-order Runge-Kutta method", "Kutta (1901)"),
    'SSPRK22': ('ssp', 2, "SSP(2,2), Heun's method; no imaginary-axis stability", _REF_SHU_OSHER),
    'SSPRK33': ('ssp', 3, "SSP(3,3) of Shu and Osher (formerly SSPRK3)", _REF_SHU_OSHER),
    'SSPRK43': ('ssp', 3, "optimal 4-stage, 3rd-order SSP method",
                _REF_KRAAIJEVANGER + "; " + _REF_SPITERI_RUUTH),
    'SSPRK53': ('ssp', 3, "optimal 5-stage, 3rd-order SSP method", _REF_SPITERI_RUUTH + "; " + _REF_RUUTH),
    'SSPRK63': ('ssp', 3, "optimal 6-stage, 3rd-order SSP method", _REF_RUUTH),
    'SSPRK93': ('ssp', 3, "optimal 9-stage, 3rd-order SSP method (n^2 family, n = 3)", _REF_KETCHESON),
    'SSPRK54': ('ssp', 4, "optimal 5-stage, 4th-order SSP method",
                _REF_KRAAIJEVANGER + "; " + _REF_SPITERI_RUUTH),
    'SSPRK104': ('ssp', 4, "optimal 10-stage, 4th-order SSP method (low storage)", _REF_KETCHESON),
    'KG32': ('kinnmark-gray', 2, "Kinnmark-Gray, 3 stages, 2nd order, optimal imaginary-axis limit 2",
             _REF_KG_2 + " (polynomial); nested realization"),
    'KG52': ('kinnmark-gray', 2, "Kinnmark-Gray, 5 stages, 2nd order, optimal imaginary-axis limit 4",
             _REF_KG_2 + " (polynomial); nested realization"),
    'KG53': ('kinnmark-gray', 3, "Kinnmark-Gray, 5 stages, 3rd order, imaginary-axis limit sqrt(15)",
             _REF_KG_34 + " (polynomial); two-weight nested realization"),
    'KG64': ('kinnmark-gray', 4, "Kinnmark-Gray polynomial, 6 stages, 4th order, imaginary-axis limit sqrt(24)",
             _REF_KG_34 + " (polynomial); " + _REF_GENERATED + " (smallest principal error)"),
    'SSPKG32': ('ssp-kinnmark-gray', 2, "KG32 polynomial with the largest SSP coefficient (abscissas up to 3/2)",
                _REF_GENERATED + ", construction of " + _REF_IGG),
    'SSPKG32P': ('ssp-kinnmark-gray', 2, "KG32 polynomial, largest SSP coefficient with abscissas in [0, 1]",
                 _REF_GENERATED + ", construction of " + _REF_IGG),
    'SSPKG52': ('ssp-kinnmark-gray', 2, "KG52 polynomial with the largest SSP coefficient (abscissas up to 5/4)",
                _REF_GENERATED + ", construction of " + _REF_IGG),
    'SSPKG52P': ('ssp-kinnmark-gray', 2, "KG52 polynomial, largest SSP coefficient with abscissas in [0, 1]",
                 _REF_GENERATED + ", construction of " + _REF_IGG),
    'SSPKG53': ('ssp-kinnmark-gray', 3, "eSSPKG(5,3): KG53 polynomial with the largest SSP coefficient",
                _REF_IGG + "; " + _REF_GENERATED),
    'SSPKG53P': ('ssp-kinnmark-gray', 3, "eSSPKG+(5,3): KG53 polynomial, largest SSP coefficient with abscissas in [0, 1]",
                 _REF_IGG + "; " + _REF_GENERATED),
    'SSPKG64': ('ssp-kinnmark-gray', 4, "eSSPKG(6,4): KG64 polynomial with the largest SSP coefficient",
                _REF_IGG + "; " + _REF_GENERATED),
    'SSPKG64P': ('ssp-kinnmark-gray', 4, "eSSPKG+(6,4): KG64 polynomial, largest SSP coefficient with abscissas in [0, 1]",
                 _REF_IGG + "; " + _REF_GENERATED),
}

#: Recorded properties per method: (SSP coefficient C, real-axis limit beta_R, imaginary-axis
#: limit beta_I), computed with ssp_coefficient, real_stability_limit and imaginary_stability_limit
#: and checked by tests/unit/test_rk_tableaux.py.
_PROPERTIES = {
    'Euler': (1.0, 2.0, 0.0),
    'RK4': (0.0, 2.785293563405285, math.sqrt(8)),
    'SSPRK22': (1.0, 2.0, 0.0),
    'SSPRK33': (1.0, 2.512745326618329, math.sqrt(3)),
    'SSPRK43': (2.0, 5.149486147774085, 2.156179640167655),
    'SSPRK53': (2.650629191439649, 6.213611831667381, 2.695172827369667),
    'SSPRK63': (3.518392308997193, 7.213033671892219, 3.067085628961467),
    'SSPRK93': (6.0, 13.28975950819945, 4.117648025618835),
    'SSPRK54': (1.508180049190528, 5.331472640416556, 3.278355597642479),
    'SSPRK104': (6.0, 13.91704745995827, 4.921453070732032),
    'KG32': (0.0, 2.0, 2.0),
    'KG52': (0.0, 2.591195485044169, 4.0),
    'KG53': (0.0, 3.048503264546287, math.sqrt(15)),
    'KG64': (0.0, 3.227698372436802, math.sqrt(24)),
    # the generated hybrids reach their optimal C to about 1e-9 (the rational ones exactly)
    'SSPKG32': (2 / 3, 2.0, 2.0),
    'SSPKG32P': (1 / 2, 2.0, 2.0),
    'SSPKG52': (0.7999999993601288, 2.591195485044169, 4.0),
    'SSPKG52P': (0.7499999995001856, 2.591195485044169, 4.0),
    'SSPKG53': (0.9999999992503561, 3.048503264546287, math.sqrt(15)),
    'SSPKG53P': (0.8750000000003495, 3.048503264546287, math.sqrt(15)),
    'SSPKG64': (0.9904064472155567, 3.227698372436802, math.sqrt(24)),
    'SSPKG64P': (0.7850856126982713, 3.227698372436802, math.sqrt(24)),
}


def _coefficients(name):
    """Exact (Fraction) or float (A, b) of a method, from its published or generated form."""
    if name == 'Euler':
        return [[Fraction(0)]], [Fraction(1)]
    if name == 'RK4':
        return (_fractions([[0, 0, 0, 0], ['1/2', 0, 0, 0], [0, '1/2', 0, 0], [0, 0, 1, 0]]),
                _fractions(['1/6', '1/3', '1/3', '1/6']))
    if name in _SHU_OSHER:
        alpha, beta = _SHU_OSHER[name]
        return shu_osher_to_butcher(_fractions(alpha), _fractions(beta))
    if name == 'SSPRK43':
        return shu_osher_to_butcher(*ssprk_n2_3_shu_osher(2))
    if name == 'SSPRK93':
        return shu_osher_to_butcher(*ssprk_n2_3_shu_osher(3))
    if name == 'SSPRK104':
        return shu_osher_to_butcher(*_shu_osher_10_4())
    if name == 'KG32':
        # Horner form of R = 1 + z + z^2/2 + z^3/4: sub-diagonal = ratios of consecutive coefficients
        return nested_tableau(_fractions(['1/2', '1/2']), _fractions([0, 0, 1]))
    if name == 'KG52':
        # R = 1 + z + z^2/2 + 3z^3/16 + z^4/32 + z^5/128
        return nested_tableau(_fractions(['1/4', '1/6', '3/8', '1/2']), _fractions([0, 0, 0, 0, 1]))
    if name == 'KG53':
        # x_{n+1} = x_n + dt (F(Y_1)/4 + 3 F(Y_5)/4): third order forces c_5 = 2/3 and c_4 = 1/3;
        # the first two sub-diagonal entries fit R = 1 + z + z^2/2 + z^3/6 + z^4/30 + z^5/150
        return nested_tableau(_fractions(['1/5', '1/5', '1/3', '2/3']), _fractions(['1/4', 0, 0, 0, '3/4']))
    if name in _IRRATIONAL:
        A, b = _IRRATIONAL[name]
        return np.array(A), np.array(b)
    if name in _GENERATED:
        A, b = _GENERATED[name]
        if isinstance(b[0], str):
            return _fractions(A), _fractions(b)
        return np.array(A), np.array(b)
    raise KeyError(name)


def _build_registry():
    """Assemble EXPLICIT_TABLEAUX from _METHODS, _coefficients and _PROPERTIES."""
    registry = {}
    for name, (family, order, description, reference) in _METHODS.items():
        A, b = _coefficients(name)
        C, beta_R, beta_I = _PROPERTIES[name]
        properties = dict(order=order, family=family, ssp_coefficient=C, real_limit=beta_R,
                          imaginary_limit=beta_I, description=description, reference=reference)
        if isinstance(b[0], Fraction):
            registry[name] = _exact_tableau(name, A, b, **properties)
        else:
            registry[name] = ButcherTableau(name=name, A=A, b=b, **properties)
    return registry


#: Every explicit Runge–Kutta method of DIMSWE, keyed by its cfg name.
EXPLICIT_TABLEAUX = _build_registry()
