"""Firedrake tests of ``threewaymetric`` on the H1 model and of the entropy-production statistic (plan
``metriplectic-moist-tswe-plan.md`` phase 4).

- H1 (``ThreeWayMetricPhysics``, buoyancy form): the energy direction (``B_S = h/2 + b`` in the CG ``S`` space,
  ``−L`` for ``Qv``) and water are annihilated to round-off; the entropy production is positive and equals its
  form; one stage step conserves water and the moist energy, with ``lump_mass`` true (the test cfg) and false;
- the ``entropy_production`` statistic equals ``(S, S)`` of the bracket at the state, on CF and on H1;
- the gradient in [L, alpha, k_cv, k_r, q_p] passes a Taylor test on H1;
- H1 ``threewayphysics``: evaporation into dry air empties the cloud without making it negative.
"""

import numpy as np
import pytest

pytest.importorskip("firedrake")

from firedrake import Function, assemble  # noqa: E402

from dimswe.logger import EmptyLogger  # noqa: E402
from dimswe.models import get_model  # noqa: E402
from dimswe.parameters import get_parameters  # noqa: E402
from tests.gradient_helpers import (  # noqa: E402
    assert_repeatable,
    assert_taylor_convergence,
    build_model,
    flat,
    reduced_taylor_test,
    setup_problem,
)
from tests.moist_helpers import (  # noqa: E402
    bracket_of,
    direction,
    fill_moist_state,
    physics_integrator,
    state_with_aux,
)

H1_CFG = 'tests/mtswe-h1-threewaymetric.cfg'
CF_CFG = 'tests/mtswe-cf-threewaymetric.cfg'


def h1_parameters(lump_mass=None, coefficients=False, **block):
    """The H1 threewaymetric test cfg, with lump_mass, the coefficient flags and block entries changed."""
    parameters = get_parameters(H1_CFG)
    if lump_mass is not None:
        parameters['spatial-discretization']['lump_mass'] = lump_mass
    parameters['thermodynamics']['treat_as_coeffs'] = coefficients
    parameters['threewaymetric']['treat_as_coeffs'] = coefficients
    parameters['threewaymetric'].update(block)
    return parameters


def energy_direction(model, full_sub):
    """(S: B_S = h/2 + b interpolated into the CG S space, Qv: −L)."""
    B_S = Function(full_sub['S'].function_space())
    B_S.interpolate(full_sub['h'] / 2. + model.dynamics.hamiltonian.bottom_topography)
    return direction(model, {'S': B_S, 'Qv': -model.dynamics.thermodynamics.latent_energy()})


@pytest.mark.parametrize('lump_mass', [True, False])
def test_h1_bracket_conserves_energy_and_water_and_produces_entropy(lump_mass):
    """(H, ·) = 0 and water to round-off; (S, S) > 0 equals the entropy-production form."""
    setup = build_model(parameters=h1_parameters(lump_mass, k_rv=1.0 / 3600.0))
    model = setup.model
    full, full_sub, full_split, xhats = state_with_aux(setup, ['threewaymetric'])
    metric = bracket_of(model)
    rhs = flat(assemble(model.rhs(full_split, setup.t0, setup.coeff_sub, xhats, terms=['threewaymetric'])))
    energy = energy_direction(model, full_sub)
    water = direction(model, {'Qv': 1.0, 'Qc': 1.0, 'Qr': 1.0})
    for name, f in (('energy', energy), ('water', water)):
        scale = float(np.sum(np.abs(rhs * f)))
        assert scale > 0
        assert abs(float(rhs @ f)) <= 1e-12 * scale, (name, float(rhs @ f), scale)
    entropy = direction(model, {'S': full_sub['dSdS'], 'Qv': full_sub['dSdQv']})
    production = -float(rhs @ entropy)
    assert production > 0
    expected = float(assemble(metric.entropy_production(full_split, setup.coeff_sub) * metric.physics_dx))
    assert production == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize('lump_mass', [True, False])
def test_h1_stage_step_conserves_water_and_moist_energy(lump_mass):
    """One SSPRK33 step of the [threewaymetric] stage on H1: water and ∫ (h/2 + b) S − L Qv to round-off."""
    setup = build_model(parameters=h1_parameters(lump_mass))
    model = setup.model
    state, state_sub, _ = model.get_x_var('state')
    fill_moist_state(model, state_sub)
    integrator = physics_integrator(setup.timestepper, 'threewaymetric')
    x1, x1_sub, _ = model.get_full_var('x1', split_x_and_aux=True)
    integrator.take_forward_step(x1, x1_sub, [state, setup.x0[1]], setup.t0, setup.dt / 2)
    dx = model.spaces.dx
    water = lambda sub: float(assemble((sub['Qv'] + sub['Qc'] + sub['Qr']) * dx))
    assert water(x1_sub) == pytest.approx(water(state_sub), rel=1e-12)
    L = model.dynamics.thermodynamics.latent_energy()
    varpi = state_sub['h'] / 2. + model.dynamics.hamiltonian.bottom_topography
    change = float(assemble((varpi * (x1_sub['S'] - state_sub['S']) - L * (x1_sub['Qv'] - state_sub['Qv'])) * dx))
    exchanged = L * float(assemble(abs(x1_sub['Qv'] - state_sub['Qv']) * dx))
    assert exchanged > 0
    assert abs(change) <= 1e-11 * exchanged, (change, exchanged)


# ---------------------------------------------------------------------------------------------
# the entropy-production statistic
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize('cfg', [CF_CFG, H1_CFG])
def test_entropy_production_statistic_is_the_bracket_production(cfg):
    """statistics['entropy_production'] at a state equals −rhs(dS/dx) of the bracket there (> 0)."""
    parameters = get_parameters(cfg)
    parameters['thermodynamics']['treat_as_coeffs'] = False
    # the statistics arrays need a run length (the H1 test cfg has none)
    parameters['timestepping'].setdefault('num_steps', 1)
    parameters.setdefault('output', {}).setdefault('stat_freq', 1)
    setup = build_model(parameters=parameters)
    model = setup.model
    full, full_sub, full_split, xhats = state_with_aux(setup, ['threewaymetric'])
    rhs = flat(assemble(model.rhs(full_split, setup.t0, setup.coeff_sub, xhats, terms=['threewaymetric'])))
    production = -float(rhs @ direction(model, {'S': full_sub['dSdS'], 'Qv': full_sub['dSdQv']}))

    with_statistics = get_model(parameters, EmptyLogger(), has_dynamics_statistics=True, mesh=model.mesh)
    assert 'entropy_production' in with_statistics.get_statistics_list()
    state, state_sub, _ = with_statistics.get_x_var('state')
    for name, sub in state_sub.items():
        sub.dat.data[:] = full_sub[name].dat.data_ro
    t = with_statistics.get_t_var()
    with_statistics.create_statistics(state_sub, t, {})
    with_statistics.compute_statistics(0, 0)
    statistic = float(with_statistics.get_statistics()['entropy_production'][0])
    assert production > 0
    assert statistic == pytest.approx(production, rel=1e-8)


def test_models_without_a_metric_bracket_have_no_production_statistic():
    """The statistic exists only with threewaymetric."""
    parameters = get_parameters('tests/mtswe-cf-physics.cfg')
    model = get_model(parameters, EmptyLogger(), has_dynamics_statistics=True)
    names = model.get_statistics_list()
    assert 'total_entropy' in names and 'entropy_production' not in names


# ---------------------------------------------------------------------------------------------
# coefficients
# ---------------------------------------------------------------------------------------------

def away_from_kinks(setup):
    """Supersaturated vapour (1.2 q_sat), cloud far above q_p, some rain: every switch is constant."""
    x = setup.x0_sub
    model = setup.model
    entropy = model.dynamics.thermodynamics.entropy
    h, S = x['h'], x['S']
    x['Qv'].interpolate(1.2 * h * entropy.qsat(S / h, h / 2. + model.dynamics.hamiltonian.bottom_topography))
    x['Qc'].interpolate(2.0e-3 * h)
    x['Qr'].interpolate(5.0e-5 * h)


def test_h1_gradient_in_thermodynamics_and_rates():
    """Taylor test of the gradient in [L, alpha, k_cv, k_r, q_p] through three steps of model + threewaymetric.

    The hyperviscosity and dg1limiter stages are left out (the limiter is not differentiable).
    """
    parameters = h1_parameters(coefficients=True, coeffs=['k_cv', 'k_r', 'q_p'])
    parameters['model']['forcing_terms'] = []
    stepping = parameters['timestepping']
    stepping['termlist'], stepping['timestepper_list'], stepping['subcycle_list'] = (
        [['model'], ['threewaymetric']], ['RK4', 'SSPRK33'], [2, 2])
    setup = setup_problem(3, obs_steps=[1, 3], parameters=parameters, prepare=away_from_kinks)
    assert setup.model.get_coeff_list() == ['L', 'alpha', 'k_cv', 'k_r', 'q_p']
    x = flat(setup.coeff) * 1.05
    scale = np.abs(x)
    direction_ = np.random.default_rng(13).standard_normal(x.size)
    eps_list = list(2.5e-3 * 0.5 ** np.arange(6))

    def run_test():
        make_problem = lambda: setup.optimizer.reduced_problem(x, opt_type='coeffs', scaling_factors=scale)
        return reduced_taylor_test(make_problem, direction_, eps_list=eps_list)

    _, remainders, rates = assert_repeatable(run_test)
    print(remainders, rates)
    assert_taylor_convergence(rates)


# ---------------------------------------------------------------------------------------------
# threewayphysics on H1
# ---------------------------------------------------------------------------------------------

def test_h1_threewayphysics_empties_the_cloud_without_negative_values():
    """Dry air (q_v = q_sat/2) and cloud 5e-4: one physics step evaporates all cloud; every DG1 dof stays >= 0."""
    parameters = get_parameters('tests/mtswe.cfg')
    parameters['thermodynamics']['treat_as_coeffs'] = False
    parameters['threewayphysics']['treat_as_coeffs'] = False
    setup = build_model(parameters=parameters)
    model = setup.model
    state, state_sub, _ = model.get_x_var('state')
    h0, g, q0 = model.initcond.H0, model.initcond.g, model.initcond.q0
    state_sub['h'].assign(h0)
    state_sub['S'].assign(h0 * g)
    for name, q in (('Qv', 0.5 * q0), ('Qc', 5.0e-4), ('Qr', 1.0e-4)):
        state_sub[name].assign(h0 * q)
    integrator = physics_integrator(setup.timestepper, 'threewayphysics')
    x1, x1_sub, _ = model.get_full_var('x1', split_x_and_aux=True)
    integrator.take_forward_step(x1, x1_sub, [state, setup.x0[1]], setup.t0, setup.dt)
    qc = x1_sub['Qc'].dat.data_ro
    assert np.min(qc) >= -1e-12 * h0 * 5.0e-4
    assert np.max(np.abs(qc)) <= 1e-12 * h0 * 5.0e-4
    assert np.allclose(x1_sub['Qr'].dat.data_ro, h0 * 1.0e-4, rtol=1e-12)
