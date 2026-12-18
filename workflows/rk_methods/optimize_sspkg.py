r"""Generate the coefficients of KG64 and of the SSP Kinnmark–Gray hybrids stored in dimswe/rk_tableaux.py.

These methods have no published tableaux, so this script is their provenance record. It is not run
by the test suite (it takes minutes); ``tests/unit/test_rk_tableaux.py`` checks the stored values.

Every generated method is an explicit s-stage Runge–Kutta method of order p whose linear stability
polynomial is a prescribed Kinnmark–Gray polynomial (exact coefficients r_{p+1}, ..., r_s below):

- **SSP hybrids** (``SSPKG..``; Isherwood, Grant & Gottlieb 2018, section 5.1, for (5,3) and (6,4);
  the second-order ones are built the same way for DIMSWE): the realization with the largest SSP
  coefficient C. Constraints: order conditions up to p; b^T A^{k-1} e = r_k for k > p; absolute
  monotonicity K (I + rA)^{-1} >= 0 and r K (I + rA)^{-1} e <= 1 with K = [A; b^T] (Ketcheson 2008,
  theorem 2.2); for the ``P`` variants, 0 <= c_1 <= ... <= c_s <= 1.
- **KG64**: the realization with the smallest principal error (2-norm of the order-5 residuals).

Procedure for an SSP hybrid (all solves are SLSQP from scipy, all random starts from one seeded
generator, so the output is reproducible):

1. maximize r from ``--starts`` random starting points; keep the best feasible C*;
2. among realizations with r >= C* (1 - 1e-9), minimize max_i c_i (the optimum is not unique; the
   smallest abscissas keep the stage times of time-dependent terms closest to the step); for the
   non-``P`` second-order hybrids, also require non-decreasing c, which costs nothing;
3. with max c fixed (+1e-9), minimize the principal error;
4. polish the equality constraints (order and polynomial conditions) to round-off with a
   Gauss-Newton least-squares projection, and try to recognize the entries as small rationals
   (accepted only if the rational tableau satisfies every condition exactly).

The printed literals are pasted into ``_GENERATED`` in ``dimswe/rk_tableaux.py``.

Usage (from the repository root)::

    python -m workflows.rk_methods.optimize_sspkg                 # all methods
    python -m workflows.rk_methods.optimize_sspkg SSPKG53 KG64    # some
"""
import argparse
from fractions import Fraction

import numpy as np
from scipy.optimize import minimize, least_squares

from dimswe.rk_tableaux import (imaginary_stability_limit, order_condition_residuals, real_stability_limit,
                                ssp_coefficient, stability_polynomial)

#: Kinnmark–Gray polynomial coefficients r_{p+1..s} (the coefficients up to degree p are 1/k!).
KG_POLYNOMIALS = {
    (3, 2): ['1/4'],
    (5, 2): ['3/16', '1/32', '1/128'],
    (5, 3): ['1/30', '1/150'],
    (6, 4): ['1/180', '1/1080'],
}

#: name -> (stages, order, objective, abscissa constraint)
#: objective 'ssp' = SSP hybrid, 'error' = smallest principal error (KG64);
#: abscissas 'P' = non-decreasing in [0, 1], 'monotone' = non-decreasing only, None = free.
METHODS = {
    'SSPKG32': (3, 2, 'ssp', 'monotone'),
    'SSPKG32P': (3, 2, 'ssp', 'P'),
    'SSPKG52': (5, 2, 'ssp', 'monotone'),
    'SSPKG52P': (5, 2, 'ssp', 'P'),
    'SSPKG53': (5, 3, 'ssp', None),
    'SSPKG53P': (5, 3, 'ssp', 'P'),
    'SSPKG64': (6, 4, 'ssp', None),
    'SSPKG64P': (6, 4, 'ssp', 'P'),
    'KG64': (6, 4, 'error', None),
}

#: Seed of the random starting points (fixed for reproducibility).
SEED = 20261210


class Problem:
    """Variables, constraints and objectives of one method's optimization.

    The optimization vector is x = (strict lower triangle of A, b, r); for the 'error' objective r
    is present but unused.
    """

    def __init__(self, s, p, objective, abscissas):
        """Store the method shape and the target polynomial coefficients."""
        self.s, self.p, self.objective, self.abscissas = s, p, objective, abscissas
        self.target_exact = KG_POLYNOMIALS[(s, p)]
        self.target = [float(Fraction(x)) for x in self.target_exact]
        self.lower = np.tril_indices(s, -1)
        self.nA = len(self.lower[0])

    def unpack(self, x):
        """Split x into (A, b, r)."""
        A = np.zeros((self.s, self.s))
        A[self.lower] = x[:self.nA]
        return A, x[self.nA:self.nA + self.s], x[self.nA + self.s]

    def pack(self, A, b, r):
        """Inverse of unpack."""
        return np.concatenate([A[self.lower], b, [r]])

    def equalities(self, x):
        """Order conditions up to p and the polynomial conditions b^T A^{k-1} e = r_k, k > p."""
        A, b, _ = self.unpack(x)
        res = [v for order in range(1, self.p + 1) for v in order_condition_residuals(A, b, order)]
        poly = stability_polynomial(A, b)
        res += [poly[k] - self.target[k - self.p - 1] for k in range(self.p + 1, self.s + 1)]
        return np.array(res)

    def abscissa_inequalities(self, x):
        """Non-decreasing c (and c <= 1 for 'P'); empty for free abscissas."""
        if self.abscissas is None:
            return np.zeros(0)
        A, _, _ = self.unpack(x)
        c = A.sum(axis=1)
        ineq = list(np.diff(c))
        if self.abscissas == 'P':
            ineq += list(1.0 - c)
        return np.array(ineq)

    def monotonicity_inequalities(self, x):
        """Absolute monotonicity at radius r: entries of K(I+rA)^{-1} and 1 - r K(I+rA)^{-1} e, all >= 0."""
        A, b, r = self.unpack(x)
        K = np.vstack([A, b])
        M = np.linalg.solve((np.eye(self.s) + r * A).T, K.T).T
        return np.concatenate([M.ravel(), 1.0 - r * M.sum(axis=1)])

    def principal_error(self, x):
        """2-norm of the order-(p+1) residuals (the leading local error coefficients)."""
        A, b, _ = self.unpack(x)
        return float(np.linalg.norm(order_condition_residuals(A, b, self.p + 1)))

    def constraints(self, extra=()):
        """SLSQP constraint list: equalities, abscissa conditions, SSP conditions, extras."""
        cons = [{'type': 'eq', 'fun': self.equalities}]
        if self.abscissas is not None:
            cons.append({'type': 'ineq', 'fun': self.abscissa_inequalities})
        if self.objective == 'ssp':
            cons.append({'type': 'ineq', 'fun': self.monotonicity_inequalities})
        return cons + list(extra)

    def feasible(self, x, tol=1e-10):
        """True if every constraint holds to tol."""
        ok = np.max(np.abs(self.equalities(x))) < tol
        if self.abscissas is not None:
            ok = ok and np.min(self.abscissa_inequalities(x)) > -tol
        if self.objective == 'ssp':
            ok = ok and np.min(self.monotonicity_inequalities(x)) > -tol
        return bool(ok)


def slsqp(fun, x0, constraints):
    """One SLSQP solve with tight tolerances; returns the result object."""
    return minimize(fun, x0, method='SLSQP', constraints=constraints, options={'maxiter': 3000, 'ftol': 1e-15})


def best_of_starts(problem, rng, starts):
    """Stage 1: the best feasible point over random starts (max r for 'ssp', min error for 'error')."""
    fun = (lambda x: -x[-1]) if problem.objective == 'ssp' else problem.principal_error
    best = None
    for _ in range(starts):
        x0 = np.concatenate([rng.uniform(0.0, 0.5, problem.nA), rng.uniform(0.0, 0.4, problem.s),
                             [rng.uniform(0.1, 1.5)]])
        res = slsqp(fun, x0, problem.constraints())
        if res.success and problem.feasible(res.x) and (best is None or fun(res.x) < fun(best)):
            best = res.x
    if best is None:
        raise RuntimeError("no feasible point found; increase --starts")
    return best


def refine(problem, x):
    """Stages 2 and 3 for SSP hybrids: min max c at (almost) optimal r, then min principal error."""
    if problem.objective != 'ssp':
        return x
    r_min = x[-1] * (1 - 1e-9)
    keep_r = {'type': 'ineq', 'fun': lambda y: y[-1] - r_min}
    # stage 2: minimize t subject to c_i <= t (t appended to the vector)
    lift = lambda y: y[:-1]
    cons2 = [{'type': con['type'], 'fun': (lambda f: (lambda y: f(lift(y))))(con['fun'])}
             for con in problem.constraints([keep_r])]
    cons2.append({'type': 'ineq', 'fun': lambda y: y[-1] - problem.unpack(lift(y))[0].sum(axis=1)})
    y0 = np.concatenate([x, [problem.unpack(x)[0].sum(axis=1).max()]])
    res = slsqp(lambda y: y[-1], y0, cons2)
    if res.success and problem.feasible(lift(res.x)):
        x = lift(res.x)
    # stage 3: minimize the principal error with max c (and r) kept
    c_max = problem.unpack(x)[0].sum(axis=1).max() + 1e-9
    keep_c = {'type': 'ineq', 'fun': lambda y: c_max - problem.unpack(y)[0].sum(axis=1)}
    res = slsqp(problem.principal_error, x, problem.constraints([keep_r, keep_c]))
    if res.success and problem.feasible(res.x):
        x = res.x
    # stage 4: stages 2-3 ran at r >= C*(1 - 1e-9); maximize r again locally from the chosen point,
    # keeping max c, so the stored method has the optimal C to round-off rather than to 1e-9
    res = slsqp(lambda y: -y[-1], x, problem.constraints([keep_c]))
    if res.success and problem.feasible(res.x) and res.x[-1] >= x[-1]:
        x = res.x
    return x


def polish(problem, x):
    """Project onto the equality constraints to round-off (Gauss-Newton), keeping A strictly lower."""
    res = least_squares(problem.equalities, x, xtol=1e-15, ftol=1e-15, gtol=1e-15, method='trf')
    return res.x


def as_rationals(problem, x, max_denominator=1000):
    """Exact (A, b) as Fractions if every entry is a small rational and the rational method is valid.

    The rational candidate is accepted only if it satisfies every order and polynomial condition
    exactly, its abscissa constraints hold, and (for SSP hybrids) its SSP coefficient is at least
    that of the floating-point solution: rounding to rationals must never produce a worse method.
    """
    A, b, _ = problem.unpack(x)
    to_frac = lambda v: Fraction(float(v)).limit_denominator(max_denominator)
    Ae = [[to_frac(A[i, j]) if j < i else Fraction(0) for j in range(problem.s)] for i in range(problem.s)]
    be = [to_frac(v) for v in b]
    if max(abs(float(Ae[i][j]) - A[i, j]) for i in range(problem.s) for j in range(problem.s)) > 1e-6:
        return None
    if max(abs(float(v) - w) for v, w in zip(be, b)) > 1e-6:
        return None
    if any(v != 0 for order in range(1, problem.p + 1) for v in order_condition_residuals(Ae, be, order)):
        return None
    poly = stability_polynomial(Ae, be)
    if any(poly[k] != Fraction(problem.target_exact[k - problem.p - 1]) for k in range(problem.p + 1, problem.s + 1)):
        return None
    Af = np.array([[float(v) for v in row] for row in Ae])
    bf = np.array([float(v) for v in be])
    xf = problem.pack(Af, bf, 0.0)
    if problem.abscissas is not None and np.min(problem.abscissa_inequalities(xf)) < 0:
        return None
    if problem.objective == 'ssp' and ssp_coefficient(Af, bf) < ssp_coefficient(A, b) * (1 - 1e-12):
        return None
    return Ae, be


def generate(name, starts):
    """Run the full procedure for one method; returns a dict with the tableau and its properties."""
    s, p, objective, abscissas = METHODS[name]
    problem = Problem(s, p, objective, abscissas)
    rng = np.random.default_rng([SEED, s, p, list(METHODS).index(name)])
    x = best_of_starts(problem, rng, starts)
    x = refine(problem, x)
    x = polish(problem, x)
    A, b, _ = problem.unpack(x)
    exact = as_rationals(problem, x)
    if exact is not None:
        A = np.array([[float(v) for v in row] for row in exact[0]])
        b = np.array([float(v) for v in exact[1]])
    C = ssp_coefficient(A, b)
    # the polish only enforces equalities: report the remaining inequality slack honestly
    return {'name': name, 'A': A, 'b': b, 'exact': exact, 'order': p, 'C': C,
            'c': A.sum(axis=1), 'beta_R': real_stability_limit(A, b), 'beta_I': imaginary_stability_limit(A, b),
            'max_equality_residual': float(np.max(np.abs(problem.equalities(problem.pack(A, b, 0.0))))),
            'min_abscissa_slack': float(np.min(problem.abscissa_inequalities(problem.pack(A, b, 0.0)), initial=np.inf)),
            'principal_error': problem.principal_error(problem.pack(A, b, 0.0))}


def literal(result):
    """Python literal of the tableau for _GENERATED in dimswe/rk_tableaux.py."""
    if result['exact'] is not None:
        Ae, be = result['exact']
        A_txt = ',\n        '.join('[' + ', '.join(f"'{v}'" for v in row) + ']' for row in Ae)
        b_txt = ', '.join(f"'{v}'" for v in be)
        return f"    '{result['name']}': (\n        [{A_txt}],\n        [{b_txt}]),"
    A_txt = ',\n        '.join('[' + ', '.join(repr(float(v)) for v in row) + ']' for row in result['A'])
    b_txt = ', '.join(repr(float(v)) for v in result['b'])
    return f"    '{result['name']}': (\n        [{A_txt}],\n        [{b_txt}]),"


def main():
    """Command-line entry point: generate the named methods (default all) and print them."""
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('methods', nargs='*', default=list(METHODS), help='method names (default: all)')
    parser.add_argument('--starts', type=int, default=None,
                        help='random starts per method (default 300 for s <= 5, 80 for s = 6)')
    args = parser.parse_args()
    for name in args.methods:
        s = METHODS[name][0]
        starts = args.starts if args.starts is not None else (300 if s <= 5 else 80)
        result = generate(name, starts)
        print(f"# {name}: C = {result['C']:.15g}, c = [{', '.join(f'{v:.6g}' for v in result['c'])}], "
              f"beta_R = {result['beta_R']:.15g}, beta_I = {result['beta_I']:.15g}, "
              f"max equality residual = {result['max_equality_residual']:.2e}, "
              f"min abscissa slack = {result['min_abscissa_slack']:.2e}, "
              f"principal error = {result['principal_error']:.6g}, "
              f"{'exact rationals' if result['exact'] is not None else 'double precision'}")
        print(literal(result), flush=True)


if __name__ == '__main__':
    main()
