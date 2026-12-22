"""Defaults, optimizer scales and gradients of the moist physics in the nondimensional form.

The values that the code itself supplies (defaults of ``threewaymetric``, scales of the optimizable coefficients)
have units, so the nondimensional form has its own. A missing one would not fail, it would be a wrong value;
these tests check all of them against the conversion of the dimensional ones (plans/nondimensional-tswe-plan.md, section 3.2).
"""
import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

from dimswe.metric_brackets import THREEWAYMETRIC_COEFFS, ThreeWayMetricBracket, ThreeWayMetricConfig, parse_threewaymetric_config
from dimswe.neural_physics import NeuralThreeWayPhysics
from dimswe.parameters import get_parameters
from dimswe.physics import ThreeWayPhysics
from workflows.nondimensionalize_cfg import convert_parameters

CFG = 'tests/mtswe-cf-threewaymetric.cfg'
MOIST = SimpleNamespace(moist=True)
VARS = SimpleNamespace(entropy_name='S')


def test_every_default_of_threewaymetric_follows_the_form():
    """The nondimensional defaults are the dimensional ones of the double vortex, rounded (within 5 %)."""
    parameters = get_parameters(CFG)
    parameters['threewaymetric'] = {field.name: field.default for field in dataclasses.fields(ThreeWayMetricConfig)
                                    if isinstance(field.default, float)}
    converted = convert_parameters(parameters)[0]['threewaymetric']
    defaults = parse_threewaymetric_config({'nondimensional': True})
    assert {'k_cv', 'k_rv', 'k_r', 'q_p', 'switch_scale', 'switch_relative'} <= set(converted)
    for name, value in converted.items():
        assert getattr(defaults, name) == pytest.approx(value, rel=0.05), name


def physics(parameters, block):
    """The threewayphysics or neuralthreewayphysics term without spaces, with optimizable coefficients."""
    parameters[block] = {'k_r': 2.5e-6, 'q_p': 1e-4, 'treat_as_coeffs': True}
    if block == 'threewayphysics':
        return ThreeWayPhysics(parameters, VARS, None, thermodynamics=MOIST)
    return NeuralThreeWayPhysics(parameters, VARS, None, SimpleNamespace(g=1.0, q0=1.0, H0=1.0), thermodynamics=MOIST)


@pytest.mark.parametrize('block', ['threewaymetric', 'threewayphysics', 'neuralthreewayphysics'])
def test_optimizer_scales_follow_the_form(block):
    """Each scale equals the converted dimensional scale within 5 %, coefficient by coefficient."""
    def scales(parameters):
        """{coefficient: scale} of the block's term."""
        if block == 'threewaymetric':
            parameters[block] = {'treat_as_coeffs': True}
            term = ThreeWayMetricBracket(parameters, None, VARS, None, MOIST, None)
        else:
            term = physics(parameters, block)
        return dict(zip(term.coeff_names, term.get_coeff_scaling_factors()))

    parameters = get_parameters(CFG)
    dimensional = scales(parameters)
    assert set(dimensional) == set(THREEWAYMETRIC_COEFFS if block == 'threewaymetric' else ('k_r', 'q_p'))
    parameters[block] = {**dimensional}
    converted = convert_parameters(parameters)[0][block]
    nondimensional = scales({**parameters, 'nondimensional': True})
    for name, value in nondimensional.items():
        assert value == pytest.approx(converted[name], rel=0.05), name


def test_gradient_in_the_moist_coefficients():
    """Taylor test in [L, alpha, k_cv, k_rv, k_r, q_p] through three nondimensional steps, with the model's own scales."""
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

    parameters, _ = convert_parameters(get_parameters(CFG))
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
