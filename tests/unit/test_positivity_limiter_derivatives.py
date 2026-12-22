"""Gradient and Hessian Taylor tests with the positivity limiter active (plan Phase 0(c), section 7).

The limiter is smooth (bound: bernstein or zhang-shu, kind: smooth, flux: llf). Its aux equations are
linear in the aux variables, with right-hand sides that are nonlinear in the state. So the existing
adjoint and second-order adjoint machinery must differentiate it exactly. Tested through the reduced
problem of a final-state L2 misfit with respect to the initial state (as in test_advection_velocity),
which exercises the forward, adjoint, tangent-linear and second-order adjoint steps:

- the adjoint gradient passes the Taylor test (rate 2);
- the Hessian-vector product passes the Hessian Taylor test (rate 2).

The model transports a slotted cylinder. The evaluation point adds noise with negative values, so
that the limiter acts in some cells. The width is 0.2 (the field is of order 1), so the Taylor
perturbations resolve the limiter's smoothness scale and the first rates are already asymptotic. Two time steppers: the LieSplit
[SSPRK33(model), Euler(positivitylimiter)] (both parts of the limiter), and SSPKG53 on the transport.
"""
import numpy as np
import pytest

from dimswe.optimize_common import taylor_test
from tests.conftest import make_advection_parameters
from tests.gradient_helpers import (assert_repeatable, assert_taylor_convergence, flat, reduced_hessian_taylor_test,
                                    setup_problem)

CYLINDER = {'width': 0.3, 'profiles': {'rho': 'slotted-cylinder'}, 'background': 0.0}  # densities default to background 1


def limited_parameters(bound, stepper):
    """Advection of a slotted cylinder with a limited density and the given time stepper."""
    parameters = make_advection_parameters(2, [{'name': 'rho'}], ic='advection-translation', n=4, order=2,
                                           ics=CYLINDER)
    parameters['spatial-discretization']['positivity_limiter'] = {'densities': ['rho'], 'bound': bound,
                                                                  'width': 0.2}
    parameters['timestepping']['dt'] = 0.02
    if stepper == 'liesplit':
        parameters['model']['forcing_terms'] = ['positivitylimiter']
        parameters['timestepping'].update({'method': 'LieSplit', 'timestepper_list': ['SSPRK33', 'Euler'],
                                           'termlist': [['model'], ['positivitylimiter']], 'subcycle_list': [1, 1]})
    else:
        parameters['timestepping']['method'] = 'SSPKG53'
    return parameters


def problem_maker(bound, stepper):
    """A two-step final-state problem and a noisy evaluation point with negative values."""
    setup = setup_problem(2, parameters=limited_parameters(bound, stepper))
    x0 = flat(setup.x0[0])
    noisy = x0 + 0.3 * np.max(np.abs(x0)) * np.random.default_rng(5).standard_normal(x0.size)
    assert noisy.min() < 0, 'the evaluation point must make the limiter act'
    make_problem = lambda: setup.optimizer.reduced_problem(noisy, opt_type='ics', coeffs0=None,
                                                           scaling_factors=np.abs(x0) + 1.0)
    return make_problem, x0.size


# The HVP perturbations start 4x below the helper's default 1e-2: at 1e-2 the limiter's smooth
# max is still pre-asymptotic (first rates 1.64 or 2.24, converging monotonically to 2).
HESSP_EPS = list(2.5e-3 * 0.5 ** np.arange(0, 6))


@pytest.mark.parametrize('stepper', ['liesplit', 'sspkg53'])
@pytest.mark.parametrize('bound', ['bernstein', 'zhang-shu'])
def test_gradient_taylor_with_limiter(bound, stepper):
    """The adjoint gradient through the limiter passes the Taylor test."""
    make_problem, size = problem_maker(bound, stepper)
    direction = np.random.default_rng(50).standard_normal(size)
    _, remainders, rates = assert_repeatable(lambda: taylor_test(make_problem(), direction))
    print(bound, stepper, remainders, rates)
    assert_taylor_convergence(rates)


@pytest.mark.parametrize('stepper', ['liesplit', 'sspkg53'])
@pytest.mark.parametrize('bound', ['bernstein', 'zhang-shu'])
def test_hessp_taylor_with_limiter(bound, stepper):
    """The Hessian-vector product through the limiter passes the Hessian Taylor test."""
    make_problem, size = problem_maker(bound, stepper)
    direction = np.random.default_rng(51).standard_normal(size)
    _, remainders, rates, change = assert_repeatable(lambda: reduced_hessian_taylor_test(make_problem, direction, eps_list=HESSP_EPS))
    print(bound, stepper, remainders, rates)
    assert_taylor_convergence(rates, remainders=remainders, change=change)


@pytest.mark.parametrize('bound', ['bernstein', 'zhang-shu'])
def test_derivatives_at_the_default_width_with_positive_data(bound):
    """Positive data of order 1 at width 1e-6: gradient and HVP are finite and match differences.

    The powers of the point sum (zhang-shu) underflow to zero here, where the root has no derivative without the
    sum's floor: the gradient was NaN.
    """
    parameters = limited_parameters(bound, 'liesplit')
    parameters['spatial-discretization']['positivity_limiter']['width'] = 1e-6
    parameters['initial-conditions']['background'] = 1.0
    setup = setup_problem(2, parameters=parameters)
    x0 = flat(setup.x0[0])
    assert x0.min() > 0.1
    # a base point off the minimum, still positive
    base = x0 * (1.0 + 0.05 * np.random.default_rng(5).uniform(-1, 1, x0.size))
    problem = setup.optimizer.reduced_problem(base, opt_type='ics', coeffs0=None, scaling_factors=np.abs(x0) + 1.0)
    direction = np.random.default_rng(6).standard_normal(x0.size)
    eps = 1e-4
    slope = problem.jac(problem.z0) @ direction
    curvature = problem.hessp(problem.z0, direction)
    assert np.isfinite(slope) and np.all(np.isfinite(curvature))
    plus, minus = problem.z0 + eps * direction, problem.z0 - eps * direction
    assert np.isclose(slope, (problem.fun(plus) - problem.fun(minus)) / (2 * eps), rtol=1e-5)
    difference = (problem.jac(plus) - problem.jac(minus)) / (2 * eps)
    assert np.allclose(curvature, difference, rtol=0, atol=1e-5 * np.abs(difference).max())


@pytest.mark.parametrize('method', ['L-BFGS-B', 'Newton-CG'])
def test_initial_state_optimization_through_the_limiter(method):
    """Fitting the initial state through the limiter (the ic-field target) reduces the loss with either optimizer."""
    from scipy.optimize import minimize
    make_problem, _ = problem_maker('bernstein', 'liesplit')
    problem = make_problem()
    start = problem.fun(problem.z0)
    options = {'hessp': problem.hessp} if method == 'Newton-CG' else {}
    result = minimize(problem.fun, problem.z0, jac=problem.jac, method=method, options={'maxiter': 5}, **options)
    print(method, 'loss', start, '->', result.fun)
    assert np.isfinite(result.fun) and result.fun < 0.1 * start
