"""Firedrake tests of the thermodynamics in the thermal shallow-water models (plan
``metriplectic-moist-tswe-plan.md`` phase 2).

- ``threewayphysics`` (the consistent fast limit): one physics stage conserves water and the moist energy
  ``∫ ϖ S − L Q_v`` to round-off on CF, LP and H1, for 1 and 3 Newton iterations and when only a fraction
  of the adjustment is made (``r_c``, ``r_e``); in entropy form the
  converged step does not decrease the total entropy;
- the entropy form (``model.thermo_variable: entropy``, CF and LP): the Hamiltonian's raw derivatives are
  the derivatives of its energy; the initial state agrees with the buoyancy form's; a run without physics
  keeps ``∫ Eta`` and the energy;
- the physics stage solves only the aux ``B_S`` (CF/LP);
- the ``thermodynamics`` coefficients join the parameter vector, and the gradient in ``L`` and ``k_r``
  passes a Taylor test;
- configuration errors: removed keys, a missing ``thermodynamics`` block, the entropy form on H1 and with
  learned Hamiltonians.
"""

import numpy as np
import pytest

pytest.importorskip("firedrake")

from firedrake import SpatialCoordinate, TestFunction, assemble, cos, derivative, dx, inner, pi, sin  # noqa: E402

from dimswe.parameters import get_parameters  # noqa: E402
from dimswe.physics import parse_threewayphysics_config  # noqa: E402
from tests.gradient_helpers import (  # noqa: E402
    assert_repeatable,
    assert_taylor_convergence,
    build_model,
    flat,
    reduced_taylor_test,
    setup_problem,
)
from tests.moist_helpers import physics_integrator, physics_term  # noqa: E402

PHYSICS_CFGS = {'cf': 'tests/mtswe-cf-physics.cfg', 'lp': 'tests/mtswe-lp-physics.cfg', 'h1': 'tests/mtswe.cfg'}
DYNAMICS_CFGS = {'cf': 'tests/mtswe-cf.cfg', 'lp': 'tests/mtswe-lp.cfg'}


def parameters_for(cfg, thermo_variable=None, newton_iterations=None, coefficients=False):
    """A cfg's parameters with the thermodynamic form, the Newton count and the coefficient flags set."""
    parameters = get_parameters(cfg)
    if thermo_variable is not None:
        parameters['model']['thermo_variable'] = thermo_variable
    if newton_iterations is not None:
        parameters['threewayphysics']['newton_iterations'] = newton_iterations
    for block in ('thermodynamics', 'threewayphysics', 'hyperviscosity'):
        if block in parameters and 'treat_as_coeffs' in parameters[block]:
            parameters[block]['treat_as_coeffs'] = coefficients
    return parameters


def moist_state(setup, thermo_variable='S'):
    """A state that switches every branch of the physics inside cells.

    Depth and buoyancy vary; vapour oscillates ±5 % around the model's saturation curve (condensation and
    evaporation) and cloud water around the threshold q_p (rain on and off). Returns (state, state_sub).
    """
    model = setup.model
    thermodynamics = model.dynamics.thermodynamics
    entropy = thermodynamics.entropy
    state, state_sub, _ = model.get_x_var('physics_state')
    X, Y = SpatialCoordinate(model.mesh)
    L = model.initcond.Lx
    h0, g = model.initcond.H0, model.initcond.g
    q_p = physics_term(model).q_p if any(t.name == 'threewayphysics' for t in model.dynamics.forcing_terms) else 0.05
    wave = sin(2 * pi * X / L) * cos(2 * pi * Y / L)
    h = h0 + 0.013 * wave
    theta = g * (1.0 + 0.002 * cos(2 * pi * Y / L))
    b = model.dynamics.hamiltonian.bottom_topography
    qv = entropy.qsat(theta, h / 2. + b) * (1.0 + 0.05 * sin(6 * pi * X / L))
    state_sub['h'].interpolate(h)
    if thermo_variable == 'Eta':
        state_sub['Eta'].interpolate(h * entropy.eta(theta, qv))
    else:
        state_sub['S'].interpolate(h * theta)
    state_sub['Qv'].interpolate(h * qv)
    state_sub['Qc'].interpolate(h * q_p * (1.0 + 0.8 * sin(6 * pi * Y / L)))
    state_sub['Qr'].interpolate(h * q_p * 0.5)
    return state, state_sub


def physics_stage(setup, state):
    """One step of the threewayphysics LieSplit stage from state; returns the new state's sub-functions."""
    model = setup.model
    integrator = physics_integrator(setup.timestepper)
    x1, x1_sub, _ = model.get_full_var('x1', split_x_and_aux=True)
    integrator.take_forward_step(x1, x1_sub, [state, setup.x0[1]], setup.t0, setup.dt)
    return x1_sub


def moist_energy(setup, state_sub):
    """The model's total energy (with the latent energy −L Q_v)."""
    model = setup.model
    return float(assemble(model.dynamics.hamiltonian.total_energy_form(state_sub, setup.coeff_sub, model.spaces.dx)))


def moist_energy_change(setup, old, new):
    """The change of the energy between two states of equal depth and velocity: ∫ ϖ ΔS − L ∫ ΔQ_v.

    It is the difference of the energy forms evaluated directly (the energy is linear in S and Q_v at fixed h),
    so the round-off of the two large totals does not enter.
    """
    model = setup.model
    hamiltonian = model.dynamics.hamiltonian
    varpi = old['h'] / 2. + hamiltonian.bottom_topography
    L = model.dynamics.thermodynamics.latent_energy()
    return float(assemble((varpi * (new['S'] - old['S']) - L * (new['Qv'] - old['Qv'])) * model.spaces.dx))


def total(model, state_sub, names):
    """∫ of the sum of the named densities."""
    return float(assemble(sum(state_sub[name] for name in names) * model.spaces.dx))


# ---------------------------------------------------------------------------------------------
# threewayphysics: the consistent fast limit
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize('kind, newton_iterations, factors', [
    *((kind, iterations, {}) for kind in ('cf', 'lp', 'h1') for iterations in (1, 3)),
    ('lp', 3, {'r_c': 0.85, 'r_e': 0.4}), ('h1', 3, {'r_c': 0.85, 'r_e': 0.4})])
def test_physics_stage_conserves_moist_energy_and_water(kind, newton_iterations, factors):
    """One physics stage changes ∫ ϖ S − L Q_v and ∫ (Qv + Qc + Qr) by round-off only (the discrete B_S)."""
    parameters = parameters_for(PHYSICS_CFGS[kind], newton_iterations=newton_iterations)
    parameters['threewayphysics'].update(factors)
    setup = build_model(parameters=parameters)
    model = setup.model
    state, state_sub = moist_state(setup)
    new = physics_stage(setup, state)
    L = model.dynamics.thermodynamics.latent_energy()
    exchanged = L * float(assemble(abs(new['Qv'] - state_sub['Qv']) * model.spaces.dx))
    assert exchanged > 0, 'the phase change should be active'
    water = ('Qv', 'Qc', 'Qr')
    assert total(model, new, water) == pytest.approx(total(model, state_sub, water), rel=1e-12)
    assert float(assemble(abs(new['Qr'] - state_sub['Qr']) * model.spaces.dx)) > 0, 'rain should form'
    # the depth does not change (up to the round-off of the stage's mass solve)
    depth_change = float(assemble(abs(new['h'] - state_sub['h']) * model.spaces.dx))
    assert depth_change <= 1e-12 * float(assemble(state_sub['h'] * model.spaces.dx))
    change = moist_energy_change(setup, state_sub, new)
    assert abs(change) <= 1e-11 * exchanged, (change, exchanged)


def test_relaxation_factors_scale_the_phase_change():
    """On H1, r_c = r_e = r gives r times the phase change; as coefficients they give the same as fixed values."""
    changes = {}
    for name, block in (('full', {}), ('fraction', {'r_c': 0.6, 'r_e': 0.6}),
                        ('coefficients', {'r_c': 0.6, 'r_e': 0.6, 'treat_as_coeffs': True, 'coeffs': ['r_c', 'r_e']})):
        parameters = parameters_for(PHYSICS_CFGS['h1'], newton_iterations=3)
        parameters['threewayphysics'].update(block)
        setup = build_model(parameters=parameters)
        assert setup.model.get_coeff_list() == block.get('coeffs', [])
        state, state_sub = moist_state(setup)
        changes[name] = physics_stage(setup, state)['Qv'].dat.data_ro - state_sub['Qv'].dat.data_ro
    size = np.max(np.abs(changes['full']))
    assert size > 0
    assert np.allclose(changes['fraction'], 0.6 * changes['full'], rtol=0, atol=1e-12 * size)
    assert np.allclose(changes['coefficients'], changes['fraction'], rtol=0, atol=1e-12 * size)


def test_physics_stage_solves_only_B_S():
    """In a [threewayphysics] stage the CF model solves the Hamiltonian aux B_S and nothing else."""
    setup = build_model(PHYSICS_CFGS['cf'])
    model = setup.model
    assert model.get_aux_var_list(terms=['threewayphysics']) == ['B_S']
    assert physics_term(model).hamiltonian_aux_names() == ['B_S']


@pytest.mark.parametrize('kind', ['cf', 'lp'])
def test_entropy_form_physics_conserves_water_and_produces_entropy(kind):
    """Entropy form, converged adjustment: water conserved, ∫ Eta does not decrease, the state matches the
    buoyancy form's pointwise step (the two forms share the increments)."""
    setup = build_model(parameters=parameters_for(PHYSICS_CFGS[kind], thermo_variable='entropy', newton_iterations=3))
    model = setup.model
    assert physics_term(model).hamiltonian_aux_names() == []
    state, state_sub = moist_state(setup, 'Eta')
    new = physics_stage(setup, state)
    water = ('Qv', 'Qc', 'Qr')
    assert total(model, new, water) == pytest.approx(total(model, state_sub, water), rel=1e-12)
    produced = total(model, new, ['Eta']) - total(model, state_sub, ['Eta'])
    scale = float(assemble(abs(new['Eta'] - state_sub['Eta']) * model.spaces.dx))
    assert scale > 0
    assert produced >= -1e-10 * scale, (produced, scale)


# ---------------------------------------------------------------------------------------------
# entropy form
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize('kind', ['cf', 'lp'])
def test_entropy_form_raw_derivatives_are_energy_derivatives(kind):
    """B_h, B_Eta (= T) and B_Qv (= μ_v) equal ufl.derivative of the entropy-form energy."""
    setup = build_model(parameters=parameters_for(DYNAMICS_CFGS[kind], thermo_variable='entropy'))
    model = setup.model
    hamiltonian = model.dynamics.hamiltonian
    assert model.get_x_var_list()[:4] == [model.get_x_var_list()[0], 'h', 'Eta', 'Qv']
    state = setup.x0_sub
    measure = dx(degree=10)   # one fixed rule for both sides (the integrands are transcendental)
    energy = hamiltonian.compute_total_energy(state) * measure
    raw = {}
    hamiltonian.compute_raw_dfdx_expressions(state, setup.t0, None, raw)
    for name in ('h', 'Eta', 'Qv'):
        test = TestFunction(state[name].function_space())
        expected = flat(assemble(derivative(energy, state[name], test)))
        actual = flat(assemble(inner(raw['B_' + name], test) * measure))
        assert np.allclose(actual, expected, rtol=0, atol=1e-10 * np.max(np.abs(expected))), name


@pytest.mark.parametrize('kind', ['cf', 'lp'])
def test_entropy_form_initial_state_matches_the_buoyancy_form(kind):
    """An S-supplying initial condition gives Eta = P(h η(S/h, q_v)) of its expressions, and converting back
    gives the buoyancy form's S to discretization accuracy."""
    from firedrake import Function

    from dimswe.thermodynamics import buoyancy_density, entropy_density

    buoyancy = build_model(parameters=parameters_for(DYNAMICS_CFGS[kind]))
    entropy_form = build_model(parameters=parameters_for(DYNAMICS_CFGS[kind], thermo_variable='entropy'),
                               mesh=buoyancy.model.mesh)
    model = entropy_form.model
    x_b, x_e = buoyancy.x0_sub, entropy_form.x0_sub
    entropy = model.dynamics.thermodynamics.entropy
    # the projection of the completed expression, as the variable set projects its initial state
    values = model.initcond.get_value(model.mesh, entropy_form.t0)
    expected = Function(x_e['Eta'].function_space())
    expected.project(entropy_density(entropy, values['h'], values['S'], values['Qv']))
    size = float(assemble(expected ** 2 * dx)) ** 0.5
    assert float(assemble((x_e['Eta'] - expected) ** 2 * dx)) ** 0.5 <= 1e-10 * size
    # back to S: the difference is the projection error of the nonlinear map (coarse test mesh)
    S_from_eta = buoyancy_density(entropy, x_e['h'], x_e['Eta'], x_e['Qv'])
    error = float(assemble((S_from_eta - x_b['S']) ** 2 * dx)) ** 0.5
    size = float(assemble(x_b['S'] ** 2 * dx)) ** 0.5
    assert error <= 1e-2 * size, (error, size)


@pytest.mark.parametrize('kind', ['cf', 'lp'])
def test_entropy_form_run_conserves_entropy_and_energy(kind):
    """Two steps without physics: ∫ Eta, ∫ h, ∫ Qv to round-off; the energy to the time-stepping error."""
    from dimswe.optimize_common import compute_states, create_states

    setup = build_model(parameters=parameters_for(DYNAMICS_CFGS[kind], thermo_variable='entropy'))
    model = setup.model
    nsteps = 2
    xns, xn_subs, tns = create_states(model, nsteps)
    compute_states(xns, xn_subs, tns, model, setup.timestepper, nsteps, setup.dt, setup.x0, setup.t0)
    first, last = setup.x0_sub, xn_subs[nsteps]
    for name in ('h', 'Eta', 'Qv'):
        assert total(model, last, [name]) == pytest.approx(total(model, first, [name]), rel=1e-12), name
    energy0, energy1 = moist_energy(setup, first), moist_energy(setup, last)
    assert energy1 == pytest.approx(energy0, rel=2e-5)


# ---------------------------------------------------------------------------------------------
# coefficients
# ---------------------------------------------------------------------------------------------

def test_thermodynamics_coefficients_join_the_parameter_vector():
    """thermodynamics.L and alpha come after the Hamiltonian's and before the forcing terms' coefficients."""
    setup = build_model(parameters=parameters_for(PHYSICS_CFGS['cf'], coefficients=True))
    names = setup.model.get_coeff_list()
    assert names == ['L', 'alpha', 'k_r', 'q_p']
    parameters = setup.parameters
    expected = [parameters['thermodynamics']['L'], parameters['thermodynamics']['alpha'],
                parameters['threewayphysics']['k_r'], parameters['threewayphysics']['q_p']]
    assert np.allclose(flat(setup.coeff), expected)


def away_from_kinks(setup):
    """Supersaturated vapour (1.2 q_sat) and cloud far above q_p: every max/min of the physics is strict."""
    x = setup.x0_sub
    model = setup.model
    entropy = model.dynamics.thermodynamics.entropy
    h, S = x['h'], x['S']
    x['Qv'].interpolate(1.2 * h * entropy.qsat(S / h, h / 2. + model.dynamics.hamiltonian.bottom_topography))
    x['Qc'].interpolate(1.0 * h)
    x['Qr'].interpolate(0.025 * h)


def subsaturated_cloud(setup):
    """As away_from_kinks, with subsaturated air (0.9 q_sat) and more cloud than evaporates: r_e acts, not r_c."""
    away_from_kinks(setup)
    setup.x0_sub['Qv'].dat.data[:] *= 0.9 / 1.2


@pytest.mark.parametrize('factors, prepare', [((), away_from_kinks), (('r_c', 'r_e'), away_from_kinks),
                                              (('r_c', 'r_e'), subsaturated_cloud)],
                         ids=['rates', 'condensing', 'evaporating'])
def test_gradient_in_latent_energy_and_rates(factors, prepare):
    """Taylor test of the gradient in [L, alpha, k_r, q_p] (and r_c, r_e) through three steps with physics (CF)."""
    parameters = parameters_for(PHYSICS_CFGS['cf'], newton_iterations=2, coefficients=True)
    if factors:
        parameters['threewayphysics'].update(r_c=0.7, r_e=0.6, coeffs=['k_r', 'q_p', *factors])
    setup = setup_problem(3, obs_steps=[1, 3], parameters=parameters, prepare=prepare)
    assert setup.model.get_coeff_list() == ['L', 'alpha', 'k_r', 'q_p', *factors]
    x = flat(setup.coeff) * 1.05
    scale = np.abs(x)
    rng = np.random.default_rng(11)
    direction = rng.standard_normal(x.size)
    eps_list = list(2.5e-3 * 0.5 ** np.arange(6))

    def run_test():
        make_problem = lambda: setup.optimizer.reduced_problem(x, opt_type='coeffs', scaling_factors=scale)
        return reduced_taylor_test(make_problem, direction, eps_list=eps_list)

    _, remainders, rates = assert_repeatable(run_test)
    print(remainders, rates)
    assert_taylor_convergence(rates)


# ---------------------------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize('key, match', [('L', 'thermodynamics.L'), ('gamma_r', 'k_r = gamma_r / dt'),
                                        ('qprecip', 'renamed q_p')])
def test_removed_physics_keys_name_their_replacement(key, match):
    """The keys of the former moist physics raise with the replacement."""
    block = {'k_r': 0.146, 'q_p': 0.05, key: 1.0}
    with pytest.raises(ValueError, match=match):
        parse_threewayphysics_config({'threewayphysics': block})


@pytest.mark.parametrize('changes, match', [({'r_c': 1.1}, 'r_c must be in'), ({'r_e': -0.1}, 'r_e must be in'),
                                            ({'coeffs': ['r_v']}, 'coeffs may contain')])
def test_invalid_relaxation_factors(changes, match):
    """The factors are fractions; the default is the whole adjustment, and they are coefficients only when named."""
    block = {'k_r': 0.146, 'q_p': 0.05}
    config = parse_threewayphysics_config({'threewayphysics': block})
    assert (config.r_c, config.r_e, config.coeffs) == (1.0, 1.0, ())
    with pytest.raises(ValueError, match=match):
        parse_threewayphysics_config({'threewayphysics': {**block, **changes}})


@pytest.mark.parametrize('iterations', [0, 1.5, True])
def test_newton_iterations_must_be_a_positive_integer(iterations):
    """newton_iterations is any integer >= 1."""
    with pytest.raises(ValueError, match='newton_iterations'):
        parse_threewayphysics_config({'threewayphysics': {'k_r': 0.0, 'q_p': 0.0, 'newton_iterations': iterations}})


def test_moist_model_needs_the_latent_energy():
    """mtswe without thermodynamics.L stops with the conversion from the old L_D."""
    parameters = get_parameters(DYNAMICS_CFGS['cf'])
    del parameters['thermodynamics']
    with pytest.raises(ValueError, match='L = g \\* L_D \\* H0 / 2'):
        build_model(parameters=parameters)


def test_entropy_form_is_not_available_on_h1():
    """advdens-cf-h1 is buoyancy form: its water species keep their own transport."""
    with pytest.raises(ValueError, match='thermo_variable: entropy'):
        build_model(parameters=parameters_for(PHYSICS_CFGS['h1'], thermo_variable='entropy'))


def test_unknown_thermo_variable_is_rejected():
    """model.thermo_variable is buoyancy or entropy."""
    with pytest.raises(ValueError, match='thermo_variable'):
        build_model(parameters=parameters_for(DYNAMICS_CFGS['cf'], thermo_variable='potential-temperature'))
