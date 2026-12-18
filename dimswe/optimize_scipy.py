"""SciPy optimizer backend: ``scipy.optimize.minimize`` on a ``ReducedProblem``.

This module holds only the translation to SciPy: the method tables (which methods consume
Hessian-vector products or accept bounds), ``resolve_hessp_use``, ``scipy_options``,
``scipy_bounds`` and ``run_scipy_minimize``. The problem layer it drives (``ReducedProblem`` and
the time-dependent and steady-state drivers) is in ``dimswe.optimize_common``.
"""
import numpy as np
import scipy as sp


# scipy.optimize.minimize methods that consume Hessian-vector products (hessp)
HESSP_METHODS = ('NEWTON-CG', 'TRUST-NCG', 'TRUST-KRYLOV', 'TRUST-CONSTR')
# hessp methods that cannot run without second-order information (scipy raises otherwise);
# Newton-CG falls back to finite differences of jac, trust-constr to a quasi-Newton update
HESSP_REQUIRED_METHODS = ('TRUST-NCG', 'TRUST-KRYLOV')
# methods that honour bounds; scipy only warns for the others and then ignores the bounds
BOUNDED_METHODS = ('L-BFGS-B', 'TNC', 'SLSQP', 'TRUST-CONSTR', 'NELDER-MEAD', 'POWELL', 'COBYLA', 'COBYQA')
# methods for which scipy requires an explicit gradient (CG, BFGS, ... fall back to finite differences)
GRADIENT_METHODS = ('NEWTON-CG', 'TRUST-NCG', 'TRUST-KRYLOV', 'DOGLEG', 'TRUST-EXACT')


def method_uses_hessp(method):
    """Return True if a scipy.optimize.minimize method consumes Hessian-vector products."""
    return method.upper() in HESSP_METHODS


def method_supports_bounds(method):
    """Return True if a scipy.optimize.minimize method honours bounds."""
    return method.upper() in BOUNDED_METHODS


def resolve_hessp_use(method, use_hessp, use_jacobian, has_hessp, has_bounds):
    """Validate a method choice and decide whether Hessian-vector products are passed to scipy.

    use_hessp is True (require HVPs), False (never pass them) or None (pass them whenever the
    method consumes them and the problem provides them). has_hessp says whether the problem can
    compute HVPs, and has_bounds whether bounds would be passed to scipy. Raises ValueError for
    combinations scipy would reject or silently mishandle:

    - HVPs requested for a method that does not use them, or for a problem without them,
    - HVPs (or a gradient-based method) without a gradient,
    - trust-ncg / trust-krylov without HVPs,
    - bounds with an HVP-enabled method that ignores them (Newton-CG, trust-ncg, trust-krylov).

    First-order methods keep their previous behaviour: scipy warns about, and ignores, bounds it
    cannot handle (for example CG or BFGS), so existing configurations keep running unchanged.
    Returns True if hessp should be passed to scipy.
    """
    name = method.upper()
    if use_hessp and not method_uses_hessp(method):
        raise ValueError('method ' + method + ' does not use Hessian-vector products; HVP-enabled methods are ' + ', '.join(HESSP_METHODS))
    if use_hessp and not has_hessp:
        raise ValueError('Hessian-vector products were requested, but this problem does not provide them')
    if not use_jacobian and (use_hessp or name in GRADIENT_METHODS):
        raise ValueError('method ' + method + ' needs the gradient; do not set use_jacobian=False')
    hessp = method_uses_hessp(method) and has_hessp and use_hessp is not False
    if name in HESSP_REQUIRED_METHODS and not hessp:
        raise ValueError('method ' + method + ' requires Hessian-vector products')
    if has_bounds and method_uses_hessp(method) and not method_supports_bounds(method):
        raise ValueError('method ' + method + ' cannot handle bounds (scipy would ignore them); use a bounded method such as '
            'L-BFGS-B or, for Hessian-vector products, trust-constr, or optimize without bounds (use_bounds=False)')
    return hessp


def _lbfgsb_accepts_disp():
    """True if scipy's L-BFGS-B still has the 'disp' option.

    scipy deprecated L-BFGS-B's disp (and iprint) options and later removed them; passing disp to
    a version without it makes minimize emit "OptimizeWarning: Unknown solver options: disp". The
    option list is read from the minimizer's signature, so no version number has to be guessed;
    if that private function cannot be inspected, disp is assumed to be accepted (old behaviour).
    """
    import inspect
    try:
        from scipy.optimize._lbfgsb_py import _minimize_lbfgsb
    except ImportError:
        return True
    return 'disp' in inspect.signature(_minimize_lbfgsb).parameters


def scipy_options(method, maxiter, gtol, ftol, disp, xtol=None):
    """Return the scipy.optimize.minimize options understood by a method.

    Passing options a method does not understand makes scipy warn, so only the relevant tolerances
    and iteration limits are included (disp for L-BFGS-B only where scipy still has it, see
    _lbfgsb_accepts_disp). xtol is only used by Newton-CG (its only convergence
    tolerance; scipy's default applies if None) and trust-constr.
    """
    method = method.upper()
    if method == 'L-BFGS-B':
        options = {'maxiter': maxiter, 'maxfun': maxiter, 'gtol': gtol, 'ftol': ftol}
        if _lbfgsb_accepts_disp():
            options['disp'] = disp
        return options
    if method == 'TNC':
        return {'disp': disp, 'maxfun': maxiter, 'gtol': gtol, 'ftol': ftol}
    if method in ('CG', 'BFGS', 'TRUST-NCG', 'TRUST-KRYLOV'):
        return {'disp': disp, 'maxiter': maxiter, 'gtol': gtol}
    if method == 'NEWTON-CG':
        options = {'disp': disp, 'maxiter': maxiter}
        if xtol is not None:
            options['xtol'] = xtol
        return options
    if method == 'TRUST-CONSTR':
        options = {'disp': disp, 'maxiter': maxiter, 'gtol': gtol}
        if xtol is not None:
            options['xtol'] = xtol
        return options
    if method == 'SLSQP':
        return {'disp': disp, 'maxiter': maxiter, 'ftol': ftol}
    return {'disp': disp, 'maxiter': maxiter}


def scipy_bounds(problem):
    """Return the problem's bounds as scipy Bounds in reduced variables, or None if unbounded.

    Wraps ReducedProblem.reduced_bounds; keep_feasible=True keeps the iterates of methods that
    honour it (trust-constr) inside the bounds.
    """
    bounds = problem.reduced_bounds()
    if bounds is None:
        return None
    lb, ub = bounds
    return sp.optimize.Bounds(lb=lb, ub=ub, keep_feasible=True)


def run_scipy_minimize(problem, method='L-BFGS-B', use_jacobian=True, gtol=1e-5, ftol=1e-5, maxiter=200000,
                       callback=None, return_result=False, verbose=True, use_hessp=None, use_bounds=True,
                       xtol=None):
    """Minimize a ReducedProblem with scipy.optimize.minimize; return the optimal full parameter vector.

    Shared by the time-dependent (_ODEConstrainedOptimization.optimize) and steady-state
    (SteadyStateConstrainedOptimization) drivers.

    callback, if given, is called as callback(iteration, x_full, fun_value, grad_norm) for the
    initial point (iteration 0) and after every optimizer iteration; fun_value/grad_norm are None
    when not available without extra model evaluations, and grad_norm is the 2-norm of the gradient
    in the reduced, scaled optimizer variables. If return_result is True, returns
    (x_full, scipy OptimizeResult). use_hessp/use_bounds/xtol: see _ODEConstrainedOptimization.optimize
    (Hessian-vector products are passed only if the problem provides them, see resolve_hessp_use).
    The OptimizeResult additionally carries problem_nfev, problem_njev, problem_nhvp and hessp_used.
    """
    bounds = scipy_bounds(problem) if use_bounds else None
    pass_hessp = resolve_hessp_use(method, use_hessp, use_jacobian, problem.has_hessp(), bounds is not None)

    iteration = [0]
    def report(zk):
        if callback is None:
            return
        f = problem.cached_fun(zk)
        g = problem.cached_jac(zk)
        gnorm = None if g is None else float(np.linalg.norm(g))
        callback(iteration[0], problem.to_full(zk), f, gnorm)

    # trust-constr calls legacy callbacks as callback(xk, state), the other methods as callback(xk)
    def scipy_callback(zk, *args):
        iteration[0] += 1
        report(zk)

    # evaluate the starting point up front (memoized, so this costs nothing extra)
    if callback is not None:
        problem.fun(problem.z0)
        if use_jacobian:
            problem.jac(problem.z0)
        report(problem.z0)

    options = scipy_options(method, maxiter, gtol, ftol, verbose, xtol=xtol)
    kwargs = {}
    if use_jacobian:
        kwargs['jac'] = problem.jac
    if pass_hessp:
        kwargs['hessp'] = problem.hessp
    res = sp.optimize.minimize(problem.fun, problem.z0,
        method=method, bounds=bounds,
        options=options, callback=scipy_callback, **kwargs)

    # scipy's counters differ between methods (and some lack njev/nhev), so also record the
    # problem's counts of actual model evaluations
    res.problem_nfev = problem.nfev
    res.problem_njev = problem.njev
    res.problem_nhvp = problem.nhvp
    # whether hessp was actually passed to scipy (use_hessp=None resolves per method)
    res.hessp_used = bool(pass_hessp)
    if verbose:
        print('optimizer success', res.success, res.status, res.message)
        print('optimizer nits', getattr(res, 'nit', None))
        print('optimizer num func evals', problem.nfev)
        if use_jacobian:
            print('optimizer num jac evals', problem.njev)
        if pass_hessp:
            print('optimizer num hessp evals', problem.nhvp)
    x_opt = problem.to_full(res.x)
    if return_result:
        return x_opt, res
    return x_opt
