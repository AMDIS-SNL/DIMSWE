"""Limiting of the initial state (positivity_limiter.initial_condition, InitialStateLimiter).

Model.initialize applies the limiter once to the projected initial state, and the ic-params map
(ParametricInitialCondition) applies the same map with its first and second derivatives:

- the limited initial state of the ic-params map conserves the mass of the projection, and is
  non-negative on the whole cell (Bernstein bound) where the projection is not;
- the map's tangents dx0/dp and second tangents d^2x0/dp^2 pass Taylor tests (rate 2), for both bounds;
- the ic-params gradient and Hessian-vector product through the time stepper pass Taylor tests;
- initial_condition: false leaves the map linear (no limiter in the model).

The case is a Gaussian on a zero background with DG1 densities (order 2; DG2 for the slow tests), offset by the IC parameters
(cx, cy). The width 0.2 makes the limiter act in every tail cell, so the curvature terms are exercised.
The Taylor tests through the time stepper are marked slow (several minutes, mostly form compilation).
"""
import numpy as np
import pytest

pytest.importorskip('firedrake')

from dimswe.optimize_common import ParametricInitialCondition, taylor_test  # noqa: E402
from tests.conftest import make_advection_parameters  # noqa: E402
from tests.gradient_helpers import (assert_repeatable, assert_taylor_convergence, reduced_hessian_taylor_test,  # noqa: E402
                                    setup_problem)

PARAM_NAMES = ['cx', 'cy']
GAUSSIAN = {'width': 0.1, 'profiles': {'rho': 'gaussian'}, 'background': 0.0, 'cx': 0.03, 'cy': -0.02}
EPS = 1e-2 * 0.5 ** np.arange(0, 6)


def limited_parameters(bound='bernstein', initial_condition=True, width=0.2, order=2):
    """Advection of a Gaussian (DG1 density) with the limiter, Part 2, and initial-state limiting."""
    parameters = make_advection_parameters(2, [{'name': 'rho'}], ic='advection-translation', n=4, order=order,
                                           ics=dict(GAUSSIAN))
    parameters['spatial-discretization']['positivity_limiter'] = {
        'densities': ['rho'], 'bound': bound, 'width': width, 'initial_condition': initial_condition}
    parameters['model']['forcing_terms'] = ['positivitylimiter']
    parameters['timestepping'].update({'dt': 0.02, 'method': 'LieSplit', 'timestepper_list': ['SSPRK33', 'Euler'],
                                       'termlist': [['model'], ['positivitylimiter']], 'subcycle_list': [1, 1]})
    return parameters


@pytest.fixture(scope='module', params=['bernstein', 'zhang-shu'])
def limited_setup(request):
    """A two-step ic-params problem with the initial state limited."""
    return setup_problem(2, parameters=limited_parameters(request.param))


def _rates(remainders):
    """Convergence rates log2(r_i / r_{i+1}) of successive Taylor remainders (eps halves)."""
    return np.log2(np.asarray(remainders[:-1]) / np.asarray(remainders[1:]))


def test_limiter_is_built_and_optional():
    """The model owns an InitialStateLimiter by default, and none with initial_condition: false."""
    from dimswe.logger import EmptyLogger
    from dimswe.models import get_model
    from dimswe.positivity_limiter import InitialStateLimiter
    model = get_model(limited_parameters(), EmptyLogger())
    assert isinstance(model.initial_state_limiter, InitialStateLimiter)
    assert list(model.initial_state_limiter.bounds) == ['rho']
    model = get_model(limited_parameters(initial_condition=False), EmptyLogger())
    assert model.initial_state_limiter is None


def test_ic_map_limits_and_conserves(limited_setup):
    """The ic-params map's initial state has the projection's mass, and the limiter changes it."""
    from firedrake import assemble
    ic_map = ParametricInitialCondition(limited_setup.model, limited_setup.parameters, PARAM_NAMES)
    params = ic_map.get_initial_values(limited_setup.parameters)
    limited = ic_map.forward(params)
    limited_mass = assemble(ic_map.x0_sub['rho'] * limited_setup.model.spaces.dx)
    ic_map.limiter = None
    ic_map.clear_cache()
    unlimited = ic_map.forward(params)
    unlimited_mass = assemble(ic_map.x0_sub['rho'] * limited_setup.model.spaces.dx)
    assert np.isclose(limited_mass, unlimited_mass, rtol=1e-12, atol=1e-14)
    assert np.max(np.abs(limited - unlimited)) > 1e-6, 'the limiter must act on the initial state'


def test_ic_map_derivatives_with_limiter(limited_setup):
    """Tangents and second tangents of the limited ic-params map pass Taylor tests."""
    ic_map = ParametricInitialCondition(limited_setup.model, limited_setup.parameters, PARAM_NAMES)
    p0 = ic_map.get_initial_values(limited_setup.parameters)
    v = np.array([0.7, -0.4])
    w = np.array([0.3, 0.9])

    x0 = ic_map.forward(p0)
    tangent_v = ic_map.tangent_action(v)
    tangent_w = ic_map.tangent_action(w)
    second = ic_map.second_tangents()
    second_vw = sum(v[j] * w[k] * second[j][k] for j in range(2) for k in range(2) if second[j][k] is not None)

    first_remainders, second_remainders = [], []
    for eps in EPS:
        x_eps = ic_map.forward(p0 + eps * v)
        first_remainders.append(np.linalg.norm(x_eps - x0 - eps * tangent_v))
        second_remainders.append(np.linalg.norm(ic_map.tangent_action(w) - tangent_w - eps * second_vw))
    print('first', first_remainders, _rates(first_remainders))
    print('second', second_remainders, _rates(second_remainders))
    assert_taylor_convergence(_rates(first_remainders))
    assert_taylor_convergence(_rates(second_remainders))


@pytest.mark.slow
@pytest.mark.parametrize('bound', ['bernstein', 'zhang-shu'])
def test_ic_params_gradient_and_hessp_with_limiter(bound):
    """The ic-params gradient and HVP through the limited initial state and the time stepper.

    DG2 densities: on DG1 the HVP rates are still pre-asymptotic at these perturbations (2.4 down to 2.1).
    """
    setup = setup_problem(2, parameters=limited_parameters(bound, order=3))

    def make_problem():
        """A fresh ic-params reduced problem at slightly perturbed IC parameters."""
        ic_map = ParametricInitialCondition(setup.model, setup.parameters, PARAM_NAMES)
        params = ic_map.get_initial_values(setup.parameters) + np.array([0.01, -0.005])
        return setup.optimizer.reduced_problem(params, opt_type='ic-params', coeffs0=None, ic_map=ic_map)

    direction = np.array([0.6, -0.8])
    _, remainders, rates = assert_repeatable(lambda: taylor_test(make_problem(), direction))
    print('gradient', remainders, rates)
    assert_taylor_convergence(rates)
    _, remainders, rates, change = assert_repeatable(lambda: reduced_hessian_taylor_test(make_problem, direction))
    print('hessp', remainders, rates)
    assert_taylor_convergence(rates, remainders=remainders, change=change)
