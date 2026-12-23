"""Defaults, optimizer scales and gradients that depend on the units of the shallow-water models.

A wrong value here would not fail, it would be a different model or a badly scaled optimization, so the values themselves are
checked: against the units of the double vortex on a 5000 km box, for which the physical values are known.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from dimswe.dg_forms import shallow_water_upwind_switch
from dimswe.dissipation import Hyperviscosity
from dimswe.metric_brackets import THREEWAYMETRIC_COEFFS, ThreeWayMetricBracket, parse_threewaymetric_config
from dimswe.neural_physics import NeuralThreeWayPhysics
from dimswe.nondimensional import Units
from dimswe.parameters import get_parameters
from dimswe.physics import ThreeWayPhysics

CFG = 'tests/mtswe-cf-threewaymetric.cfg'
MOIST = SimpleNamespace(moist=True)
VARS = SimpleNamespace(entropy_name='S')
UNITS = Units(length=5.0e6, depth=750.0, gravity=9.80616, humidity=0.002)
# rates in 1/s and humidities in kg/kg, divided by their units
PHYSICAL = {'k_cv': UNITS.time / 600.0, 'k_rv': UNITS.time / 3600.0, 'k_r': 2.5e-6 * UNITS.time, 'q_p': 1.0e-4 / UNITS.humidity,
            'switch_scale': 1.0e-7 / UNITS.humidity}


def test_defaults_of_threewaymetric():
    """The defaults are the physical values of the double vortex, rounded (within 5 %)."""
    defaults = parse_threewaymetric_config({})
    assert defaults.k_rv == 0.0 and defaults.switch_relative == 1.0
    for name in ('k_cv', 'k_r', 'q_p', 'switch_scale'):
        assert getattr(defaults, name) == pytest.approx(PHYSICAL[name], rel=0.05), name
    config = parse_threewaymetric_config({'threewaymetric': {'k_cv': 1.0, 'q_p': 0.2}})
    assert (config.k_cv, config.k_r, config.q_p, config.switch_scale) == (1.0, 0.15, 0.2, 5e-5)


def test_default_upwind_width():
    """1e-4 of the gravity-wave speed, unless the cfg gives a width."""
    parameters = get_parameters(CFG)
    assert shallow_water_upwind_switch(parameters).width == 1e-4
    parameters['spatial-discretization']['upwind_width'] = 1e-3
    assert shallow_water_upwind_switch(parameters).width == 1e-3


def test_hyperviscosity_scale_and_bounds():
    """The optimizer's scale and bounds of [s, c0]: 0.07 in [0.01, 2] in SI units at s = 3.2, rounded."""
    term = Hyperviscosity(get_parameters('tests/tswe_small.cfg'), SimpleNamespace(active_density_names=['h', 'S']), None)
    factor = UNITS.length ** 0.2 / UNITS.velocity
    (s_scale, scale), (lower, upper) = term.get_coeff_scaling_factors(), term.get_coeff_bounds()
    assert s_scale == 3.2 and (lower[0], upper[0]) == (2.0, 4.0)
    assert (scale, lower[1], upper[1]) == pytest.approx((0.07 * factor, 0.01 * factor, 2.0 * factor), rel=0.03)


@pytest.mark.parametrize('block', ['threewaymetric', 'threewayphysics', 'neuralthreewayphysics'])
def test_optimizer_scales(block):
    """Each scale is the physical value of the double vortex within 5 %, coefficient by coefficient."""
    parameters = get_parameters(CFG)
    if block == 'threewaymetric':
        parameters[block] = {'treat_as_coeffs': True}
        term = ThreeWayMetricBracket(parameters, None, VARS, None, MOIST, None)
    else:
        parameters[block] = {'k_r': 0.146, 'q_p': 0.05, 'treat_as_coeffs': True}
        term = (ThreeWayPhysics(parameters, VARS, None, thermodynamics=MOIST) if block == 'threewayphysics' else
                NeuralThreeWayPhysics(parameters, VARS, None, SimpleNamespace(g=1.0, q0=1.0, H0=1.0), thermodynamics=MOIST))
    assert set(term.coeff_names) == set(THREEWAYMETRIC_COEFFS if block == 'threewaymetric' else ('k_r', 'q_p'))
    for name, scale in zip(term.coeff_names, term.get_coeff_scaling_factors()):
        assert scale == pytest.approx(PHYSICAL[name], rel=0.05), name


def test_gradient_in_the_moist_coefficients():
    """Taylor test in [L, alpha, k_cv, k_rv, k_r, q_p] through three steps, with the model's own scales."""
    pytest.importorskip('firedrake')
    from tests.gradient_helpers import (assert_repeatable, assert_taylor_convergence, flat, reduced_taylor_test,
                                        setup_problem)

    def away_from_kinks(setup):
        """Supersaturated vapour and cloud far above q_p, so that every max/min is strict."""
        x, dynamics = setup.x0_sub, setup.model.dynamics
        h, S = x['h'], x['S']
        q_sat = dynamics.thermodynamics.entropy.qsat(S / h, h / 2. + dynamics.hamiltonian.bottom_topography)
        x['Qv'].interpolate(1.2 * h * q_sat)
        x['Qc'].interpolate(1.0 * h)
        x['Qr'].interpolate(0.025 * h)

    parameters = get_parameters(CFG)
    parameters['thermodynamics']['treat_as_coeffs'] = True
    parameters['threewaymetric'].update(treat_as_coeffs=True, k_rv=16.0)
    setup = setup_problem(3, obs_steps=[1, 3], parameters=parameters, prepare=away_from_kinks)
    assert setup.model.get_coeff_list() == ['L', 'alpha', 'k_cv', 'k_rv', 'k_r', 'q_p']
    x = flat(setup.coeff) * 1.05
    scale = setup.model.get_coeff_scaling_factors()
    # the scales are the sizes of the values, so the scaled problem is well conditioned
    np.testing.assert_allclose(x / scale, 1.05, rtol=0.05)
    direction = np.random.default_rng(12).standard_normal(x.size)
    eps_list = list(2.5e-3 * 0.5 ** np.arange(6))

    def run_test():
        """Remainders and rates of the first-order Taylor expansion."""
        make_problem = lambda: setup.optimizer.reduced_problem(x, opt_type='coeffs', scaling_factors=scale)
        return reduced_taylor_test(make_problem, direction, eps_list=eps_list)

    _, remainders, rates = assert_repeatable(run_test)
    print(remainders, rates)
    assert_taylor_convergence(rates)
