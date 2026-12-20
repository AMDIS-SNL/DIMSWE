"""Firedrake tests of the metric bracket ``threewaymetric`` (plan ``metriplectic-moist-tswe-plan.md`` phase 3).

- structure, assembled at a state with its aux variables solved as the dynamics solves them (CF, LP; buoyancy
  and entropy forms): the energy direction is annihilated to round-off, total water too, and the entropy
  production ``(S, S) = Σ ∫ Λ A²`` is positive and equals its own form;
- one stage step conserves water and the moist energy (buoyancy form);
- terms and aux variables are selected by name;
- with a large rate, the relaxation reaches the fast limit (``threewayphysics``, converged);
- coefficients: their place in the parameter vector and a gradient Taylor test;
- the entropy-form run does not decrease ``∫ Eta``;
- configuration errors and the time-step warning.
"""

import numpy as np
import pytest

pytest.importorskip("firedrake")

from firedrake import SpatialCoordinate, assemble, cos, inner, pi, sin, solve  # noqa: E402

from dimswe.metric_brackets import parse_threewaymetric_config  # noqa: E402
from dimswe.parameters import get_parameters  # noqa: E402
from tests.gradient_helpers import (  # noqa: E402
    assert_repeatable,
    assert_taylor_convergence,
    build_model,
    flat,
    reduced_taylor_test,
    setup_problem,
)
from tests.moist_helpers import physics_integrator  # noqa: E402

METRIC_CFG = 'tests/mtswe-cf-threewaymetric.cfg'
PHYSICS_CFG = 'tests/mtswe-cf-physics.cfg'
LU = {'snes_type': 'ksponly', 'ksp_type': 'preonly', 'pc_type': 'lu', 'mat_type': 'aij'}


def metric_parameters(bracket='cf', thermo_variable=None, **block):
    """The threewaymetric test cfg on CF or LP, with the thermodynamic form and block entries changed."""
    parameters = get_parameters(METRIC_CFG)
    parameters['model']['poisson_bracket'] = bracket
    if thermo_variable is not None:
        parameters['model']['thermo_variable'] = thermo_variable
    parameters['threewaymetric'].update(block)
    return parameters


def bracket_of(model):
    """The model's threewaymetric bracket."""
    return next(b for b in model.dynamics.metric_brackets if b.name == 'threewaymetric')


def fill_moist_state(model, sub, thermo_variable='S'):
    """Vapour ±5 % around saturation, cloud around q_p and some rain, on a varying depth (as phase 2's tests)."""
    entropy = model.dynamics.thermodynamics.entropy
    X, Y = SpatialCoordinate(model.mesh)
    L = model.initcond.Lx
    h0, g = model.initcond.H0, model.initcond.g
    q_p = bracket_of(model).q_p if model.dynamics.metric_brackets else 1e-4
    h = h0 + 10.0 * sin(2 * pi * X / L) * cos(2 * pi * Y / L)
    theta = g * (1.0 + 0.002 * cos(2 * pi * Y / L))
    b = model.dynamics.hamiltonian.bottom_topography
    qv = entropy.qsat(theta, h / 2. + b) * (1.0 + 0.05 * sin(6 * pi * X / L))
    sub['h'].interpolate(h)
    if thermo_variable == 'Eta':
        sub['Eta'].interpolate(h * entropy.eta(theta, qv))
    else:
        sub['S'].interpolate(h * theta)
    sub['Qv'].interpolate(h * qv)
    sub['Qc'].interpolate(h * q_p * (1.0 + 0.8 * sin(6 * pi * Y / L)))
    sub['Qr'].interpolate(h * q_p * 0.5)


def state_with_aux(setup, terms, thermo_variable='S'):
    """A moist state and the aux variables of terms, solved from the dynamics' own aux equations.

    Returns (full, full_sub, full_split, xhat_subs): x and aux Functions, their sub-functions and split
    components, and the state's test functions.
    """
    model = setup.model
    full, full_sub, full_split = model.get_full_var('aux_state', split_x_and_aux=True)
    fill_moist_state(model, full_sub, thermo_variable)
    _, xhat_subs = model.get_full_test_vars(split_x_and_aux=True)
    coeff = setup.coeff_sub
    names = model.get_aux_var_list(terms=terms)
    expressions = model.compute_aux_expressions(full_split, setup.t0, coeff, xhat_subs, terms=terms)
    residual = 0
    for var in model.get_aux_var_list():
        if var in names:
            residual = residual + expressions[var][0] - expressions[var][1]
        else:
            residual = residual + inner(xhat_subs[var], full_split[var]) * model.spaces.dx
    solve(residual == 0, full[1], solver_parameters=LU)
    return full, full_sub, full_split, xhat_subs


def direction(model, values):
    """A Function of the state space with the given components (Functions, numbers) and 0 elsewhere."""
    f, f_sub, _ = model.get_x_var('direction')
    for name, value in values.items():
        if isinstance(value, (int, float)):
            f_sub[name].assign(value)
        else:
            f_sub[name].dat.data[:] = value.dat.data_ro
    return flat(f)


# ---------------------------------------------------------------------------------------------
# structure
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize('bracket, form', [('cf', 'S'), ('lp', 'S'), ('cf', 'Eta'), ('lp', 'Eta')])
def test_bracket_conserves_energy_and_water_and_produces_entropy(bracket, form):
    """(H, ·) = 0 and water to round-off; (S, S) = Σ ∫ Λ A² > 0 equals the entropy-production form."""
    thermo = 'entropy' if form == 'Eta' else None
    setup = build_model(parameters=metric_parameters(bracket, thermo, k_rv=1.0 / 3600.0))
    model = setup.model
    full, full_sub, full_split, xhats = state_with_aux(setup, ['threewaymetric'], form)
    metric = bracket_of(model)
    rhs = flat(assemble(model.rhs(full_split, setup.t0, setup.coeff_sub, xhats, terms=['threewaymetric'])))
    L = model.dynamics.thermodynamics.latent_energy()
    if form == 'S':
        energy = direction(model, {'S': full_sub['B_S'], 'Qv': -L})
        entropy = direction(model, {'S': full_sub['dSdS'], 'Qv': full_sub['dSdQv']})
    else:
        energy = direction(model, {'Eta': full_sub['B_Eta'], 'Qv': full_sub['B_Qv']})
        entropy = direction(model, {'Eta': 1.0})
    water = direction(model, {'Qv': 1.0, 'Qc': 1.0, 'Qr': 1.0})
    for name, f in (('energy', energy), ('water', water)):
        scale = float(np.sum(np.abs(rhs * f)))
        assert scale > 0
        assert abs(float(rhs @ f)) <= 1e-12 * scale, (name, float(rhs @ f), scale)
    production = -float(rhs @ entropy)
    assert production > 0
    expected = float(assemble(metric.entropy_production(full_split, setup.coeff_sub) * metric.physics_dx))
    assert production == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize('bracket', ['cf', 'lp'])
def test_stage_step_conserves_water_and_moist_energy(bracket):
    """One SSPRK33 step of the [threewaymetric] stage: ∫ (Qv + Qc + Qr) and ∫ B_S S − L Qv to round-off."""
    setup = build_model(parameters=metric_parameters(bracket))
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
# selection by name
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize('form, expected', [('S', ['B_S', 'dSdS', 'dSdQv']), ('Eta', ['B_Eta', 'B_Qv'])])
def test_terms_and_aux_are_selected_by_name(form, expected):
    """A [threewaymetric] stage solves the derivatives it reads; 'model' does not include the bracket."""
    setup = build_model(parameters=metric_parameters('cf', 'entropy' if form == 'Eta' else None))
    model = setup.model
    assert sorted(model.get_aux_var_list(terms=['threewaymetric'])) == sorted(expected)
    model_aux = model.get_aux_var_list(terms=['model'])
    assert 'dSdS' not in model_aux and 'dSdQv' not in model_aux
    assert set(model.get_aux_var_list()) == set(model.dynamics.auxvarlist)
    full, full_sub, full_split, xhats = state_with_aux(setup, 'all', form)
    with_bracket = flat(assemble(model.rhs(full_split, setup.t0, setup.coeff_sub, xhats, terms=['model', 'threewaymetric'])))
    without = flat(assemble(model.rhs(full_split, setup.t0, setup.coeff_sub, xhats, terms=['model'])))
    bracket_only = flat(assemble(model.rhs(full_split, setup.t0, setup.coeff_sub, xhats, terms=['threewaymetric'])))
    assert np.allclose(with_bracket, without + bracket_only, rtol=0, atol=1e-12 * np.max(np.abs(with_bracket)))
    assert np.max(np.abs(bracket_only)) > 0


# ---------------------------------------------------------------------------------------------
# the fast-relaxation limit
# ---------------------------------------------------------------------------------------------

def test_large_rate_reaches_the_converged_fast_limit():
    """k_cv t = 8 (40 SSPRK33 substeps of 10 s) relaxes to the saturation adjustment of threewayphysics
    (3 Newton steps), up to the projection error of the discrete affinity (autoconversion off in both)."""
    metric_parameters_ = metric_parameters('cf', k_cv=1.0 / 50.0, k_r=0.0)
    metric_parameters_['timestepping']['subcycle_list'] = [2, 40]   # the substeps taken below
    metric_setup = build_model(parameters=metric_parameters_)
    physics_parameters = get_parameters(PHYSICS_CFG)
    physics_parameters['threewayphysics'].update({'newton_iterations': 3, 'k_r': 0.0})
    physics_setup = build_model(parameters=physics_parameters, mesh=metric_setup.model.mesh)
    increments = []
    for setup, name, substeps in ((metric_setup, 'threewaymetric', 40), (physics_setup, 'threewayphysics', 1)):
        model = setup.model
        state, state_sub, _ = model.get_x_var('state')
        fill_moist_state(model, state_sub)
        old = {key: state_sub[key].dat.data_ro.copy() for key in ('S', 'Qv', 'Qc')}
        integrator = physics_integrator(setup.timestepper, name)
        x1, x1_sub, _ = model.get_full_var('x1', split_x_and_aux=True)
        for _ in range(substeps):
            integrator.take_forward_step(x1, x1_sub, [state, setup.x0[1]], setup.t0, setup.dt / substeps)
            state.assign(x1[0])
        increments.append({key: state_sub[key].dat.data_ro - old[key] for key in old})
    for key in ('S', 'Qv', 'Qc'):
        metric, fast = increments[0][key], increments[1][key]
        assert np.linalg.norm(fast) > 0
        assert np.linalg.norm(metric - fast) <= 3e-2 * np.linalg.norm(fast), key


# ---------------------------------------------------------------------------------------------
# coefficients
# ---------------------------------------------------------------------------------------------

def test_coefficients_follow_the_thermodynamics():
    """thermodynamics (L, alpha), then threewaymetric (k_cv, k_rv, k_r, q_p) in the parameter vector."""
    parameters = metric_parameters('cf', treat_as_coeffs=True, k_rv=1.0 / 3600.0)
    parameters['thermodynamics']['treat_as_coeffs'] = True
    setup = build_model(parameters=parameters)
    assert setup.model.get_coeff_list() == ['L', 'alpha', 'k_cv', 'k_rv', 'k_r', 'q_p']
    block = parameters['threewaymetric']
    assert np.allclose(flat(setup.coeff)[2:], [block['k_cv'], block['k_rv'], block['k_r'], block['q_p']])


def away_from_kinks(setup):
    """Supersaturated vapour (1.2 q_sat), cloud far above q_p and rain: every switch is constant."""
    x = setup.x0_sub
    model = setup.model
    entropy = model.dynamics.thermodynamics.entropy
    h, S = x['h'], x['S']
    x['Qv'].interpolate(1.2 * h * entropy.qsat(S / h, h / 2. + model.dynamics.hamiltonian.bottom_topography))
    x['Qc'].interpolate(2.0e-3 * h)
    x['Qr'].interpolate(5.0e-5 * h)


def test_gradient_in_rates_and_threshold():
    """Taylor test of the gradient in [k_cv, k_rv, k_r, q_p] through three steps (CF, buoyancy form)."""
    parameters = metric_parameters('cf', treat_as_coeffs=True, k_rv=1.0 / 3600.0)
    setup = setup_problem(3, obs_steps=[1, 3], parameters=parameters, prepare=away_from_kinks)
    x = flat(setup.coeff) * 1.05
    scale = np.abs(x)
    direction_ = np.random.default_rng(12).standard_normal(x.size)
    eps_list = list(2.5e-3 * 0.5 ** np.arange(6))

    def run_test():
        make_problem = lambda: setup.optimizer.reduced_problem(x, opt_type='coeffs', scaling_factors=scale)
        return reduced_taylor_test(make_problem, direction_, eps_list=eps_list)

    _, remainders, rates = assert_repeatable(run_test)
    print(remainders, rates)
    assert_taylor_convergence(rates)


# ---------------------------------------------------------------------------------------------
# entropy form run
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize('bracket', ['cf', 'lp'])
def test_entropy_form_run_does_not_decrease_total_entropy(bracket):
    """Two steps of model + threewaymetric in entropy form: ∫ Eta grows (transport conserves it), water kept."""
    from dimswe.optimize_common import compute_states, create_states

    setup = build_model(parameters=metric_parameters(bracket, 'entropy'))
    model = setup.model
    fill_moist_state(model, setup.x0_sub, 'Eta')
    nsteps = 2
    xns, xn_subs, tns = create_states(model, nsteps)
    compute_states(xns, xn_subs, tns, model, setup.timestepper, nsteps, setup.dt, setup.x0, setup.t0)
    dx = model.spaces.dx
    totals = [float(assemble(sub['Eta'] * dx)) for sub in xn_subs]
    water = [float(assemble((sub['Qv'] + sub['Qc'] + sub['Qr']) * dx)) for sub in xn_subs]
    scale = abs(totals[0])
    for before, after in zip(totals, totals[1:]):
        assert after >= before - 1e-12 * scale, totals
    assert totals[-1] > totals[0]
    assert water[-1] == pytest.approx(water[0], rel=1e-12)


# ---------------------------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------------------------

def test_threewaymetric_and_threewayphysics_are_exclusive():
    """The phase change must not be counted twice."""
    parameters = metric_parameters('cf')
    parameters['model']['forcing_terms'] = ['threewayphysics']
    parameters['threewayphysics'] = {'k_r': 2.5e-6, 'q_p': 1e-4}
    with pytest.raises(ValueError, match='already carries the phase change'):
        build_model(parameters=parameters)


def test_threewaymetric_needs_the_moist_model():
    """tswe has no water species."""
    parameters = metric_parameters('cf')
    parameters['model']['hamiltonian'] = 'tswe'
    with pytest.raises(ValueError, match='hamiltonian mtswe'):
        build_model(parameters=parameters)


def test_threewaymetric_is_not_on_h1_yet():
    """advdens-cf-h1 gets the bracket in phase 4."""
    parameters = get_parameters('tests/mtswe.cfg')
    parameters['model']['metric_bracket'] = 'threewaymetric'
    parameters['model']['forcing_terms'] = ['hyperviscosity', 'dg1limiter']
    with pytest.raises(ValueError, match='advdens-cf-h1'):
        build_model(parameters=parameters)


@pytest.mark.parametrize('block, match', [({'tau_cv': 600.0}, 'unknown'), ({'k_cv': -1.0}, '>= 0'),
                                          ({'switch': 'step'}, 'switch'), ({'networks': {'mobility': {}}}, 'phase 5'),
                                          ({'coeffs': ['L']}, 'coeffs')])
def test_config_errors(block, match):
    """Invalid threewaymetric blocks are rejected."""
    with pytest.raises(ValueError, match=match):
        parse_threewaymetric_config({'threewaymetric': block})


def test_too_large_substep_warns():
    """k_cv dt_sub max(16/(9 gamma), 1/kappa) above the method's limit warns, naming the subcycles needed."""
    parameters = metric_parameters('cf', k_cv=1.0 / 60.0)
    parameters['timestepping']['subcycle_list'] = [2, 1]
    with pytest.warns(UserWarning, match='subcycles'):
        build_model(parameters=parameters)
