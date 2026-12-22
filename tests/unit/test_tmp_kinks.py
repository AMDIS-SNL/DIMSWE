"""Temporary: the Hessian Taylor test of the limited cases, with the limiter off and the cfgs' narrow upwind width."""
import numpy as np
import pytest

from tests.gradient_helpers import assert_taylor_convergence, flat, reduced_hessian_taylor_test, setup_problem
from tests.unit.test_shallow_water_positivity_limiter import DERIVATIVE_EPS, derivative_parameters


@pytest.mark.parametrize('width', [1.17e-4, 0.5])
@pytest.mark.parametrize('case', ['cf', 'lp', 'h1'])
def test_control(case, width):
    parameters = derivative_parameters(case)
    parameters['spatial-discretization']['upwind_width'] = width
    parameters['spatial-discretization']['positivity_limiter'] = {'densities': []}
    if case == 'h1':
        parameters['model']['forcing_terms'].remove('positivitylimiter')
        ts = parameters['timestepping']
        for key in ('timestepper_list', 'termlist', 'subcycle_list'):
            ts[key] = ts[key][:-1]
    setup = setup_problem(1, parameters=parameters)
    x0 = flat(setup.x0[0])
    point = x0 + 0.05 * np.random.default_rng(3).standard_normal(x0.size)
    direction = np.random.default_rng(23).standard_normal(x0.size)
    make = lambda: setup.optimizer.reduced_problem(point, opt_type='ics', coeffs0=None, scaling_factors=np.abs(x0) + 0.1)
    _, remainders, rates, change = reduced_hessian_taylor_test(make, direction, eps_list=DERIVATIVE_EPS)
    raise AssertionError('CONTROL ' + case + ' ' + str(width) + ' ' + ' '.join('%.3g' % r for r in remainders)
                         + ' rates ' + ' '.join('%.3f' % r for r in rates))
