"""Firedrake tests of the metric bracket ``threewaymetric`` (plan ``metriplectic-moist-tswe-plan.md`` phase 3).

- structure, assembled at a state with its aux variables solved as the dynamics solves them (CF, LP; buoyancy
  and entropy forms): the energy direction is annihilated to round-off, total water too, and the entropy
  production ``(S, S) = Σ ∫ Λ A²`` is positive and equals its own form;
- one stage step conserves water and the moist energy (buoyancy form);
- terms and aux variables are selected by name;
- saturated air without cloud: the bracket evaporates nothing, and cloud keeps non-negative cell means (CF, LP, H1);
- with a large rate, the relaxation reaches the fast limit (``threewayphysics``, converged);
- coefficients: their place in the parameter vector and a gradient Taylor test;
- the entropy-form run does not decrease ``∫ Eta``;
- configuration errors and the time-step warning; on H1 the bracket is a forcing term (tested further in
  test_threewaymetric_h1.py).
"""

import numpy as np
import pytest

pytest.importorskip("firedrake")

from firedrake import (  # noqa: E402
    FunctionSpace,
    SpatialCoordinate,
    TestFunction,
    assemble,
    conditional,
    cos,
    gt,
    max_value,
    pi,
    sin,
)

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
from tests.moist_helpers import (  # noqa: E402
    bracket_of,
    direction,
    fill_moist_state,
    physics_integrator,
    solve_dependent_aux,
    state_with_aux,
)

METRIC_CFG = 'tests/mtswe-cf-threewaymetric.cfg'
PHYSICS_CFG = 'tests/mtswe-cf-physics.cfg'
#: couplings between the reactions
SLOPES = {'s_rv_cv': 0.6, 's_cr_cv': -2.0, 's_cr_rv': 1.5}
H1_CFG = 'tests/mtswe-h1-threewaymetric.cfg'


def metric_parameters(bracket='cf', thermo_variable=None, **block):
    """The threewaymetric test cfg on CF or LP, with the thermodynamic form and block entries changed."""
    parameters = get_parameters(METRIC_CFG)
    parameters['model']['poisson_bracket'] = bracket
    if thermo_variable is not None:
        parameters['model']['thermo_variable'] = thermo_variable
    parameters['threewaymetric'].update(block)
    return parameters


# ---------------------------------------------------------------------------------------------
# structure
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize('slopes', [{}, SLOPES], ids=['diagonal', 'coupled'])
@pytest.mark.parametrize('bracket, form', [('cf', 'S'), ('lp', 'S'), ('cf', 'Eta'), ('lp', 'Eta')])
def test_bracket_conserves_energy_and_water_and_produces_entropy(bracket, form, slopes):
    """(H, ·) = 0 and water to round-off; (S, S) = Σ ∫ Λ Z² > 0 equals the entropy-production form."""
    thermo = 'entropy' if form == 'Eta' else None
    setup = build_model(parameters=metric_parameters(bracket, thermo, k_rv=16.0, **slopes))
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


@pytest.mark.parametrize('bracket, form', [('cf', 'S'), ('lp', 'Eta')])
def test_coupled_reactions_run_in_the_ratio_of_the_slopes(bracket, form):
    """With k_rv = k_r = 0 the rates are ``j_rv/j_cv = s χ_r χ_v`` and ``j_cr/j_cv = s χ_c χ_r``; without rain nothing is coupled.

    A slope can reverse the force of cv. Then supersaturated air would evaporate cloud, and without cloud nothing may happen.
    """
    from dimswe.thermodynamics import condensate_factor
    thermo = 'entropy' if form == 'Eta' else None
    q = {'v': 1.02, 'c': 0.3, 'r': 0.1}

    def fill(rain, cloud):
        """A uniform supersaturated state (q_sat = 1), with the given rain and cloud."""
        def fill_state(model, sub, thermo_variable):
            """h = θ = 1 without topography."""
            model.dynamics.hamiltonian.bottom_topography.assign(0.0)
            entropy = model.dynamics.thermodynamics.entropy
            for name, value in (('h', 1.0), ('S', 1.0), ('Eta', float(entropy.eta(1.0, q['v']))), ('Qv', q['v']), ('Qc', cloud), ('Qr', rain)):
                if name in sub:
                    sub[name].assign(value)
        return fill_state

    def totals(rain, cloud=q['c'], **slopes):
        """The integrated tendencies of vapour, cloud and rain."""
        setup = build_model(parameters=metric_parameters(bracket, thermo, k_rv=0.0, k_r=0.0, **slopes))
        full, _, full_split, xhats = state_with_aux(setup, ['threewaymetric'], form, fill(rain, cloud))
        rhs = flat(assemble(setup.model.rhs(full_split, setup.t0, setup.coeff_sub, xhats, terms=['threewaymetric'])))
        return [-float(rhs @ direction(setup.model, {name: 1.0})) for name in ('Qv', 'Qc', 'Qr')]

    slopes = {'s_rv_cv': 0.6, 's_cr_cv': -2.0}
    factor = {a: condensate_factor(value, 0.01) for a, value in q.items()}
    ratio = {'rv': 0.6 * factor['r'] * factor['v'], 'cr': -2.0 * factor['c'] * factor['r']}
    vapour, cloud, rain = totals(q['r'], **slopes)
    condensing = vapour / (1 + ratio['rv'])  # the rate of cv, negative here
    assert condensing < 0
    assert cloud == pytest.approx(-condensing * (1 + ratio['cr']), rel=1e-9)
    assert rain == pytest.approx(condensing * (ratio['cr'] - ratio['rv']), rel=1e-9)
    np.testing.assert_allclose(totals(0.0, **slopes), totals(0.0), rtol=1e-12, atol=1e-18)
    assert totals(q['r'], s_rv_cv=-3.0)[1] < 0  # evaporates cloud
    assert totals(q['r'], cloud=0.0, s_rv_cv=-3.0) == [0.0, 0.0, 0.0]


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


def fill_saturated_state(model, sub, thermo_variable='S'):
    """Saturated air without cloud or rain, with a buoyancy so steep that projections move the saturation curve."""
    entropy = model.dynamics.thermodynamics.entropy
    X, Y = SpatialCoordinate(model.mesh)
    h = 1.0 + 0.05 * sin(2 * pi * X) * cos(2 * pi * Y)
    theta = 1.0 + 0.05 * cos(2 * pi * Y) * sin(2 * pi * X)
    qv = entropy.qsat(theta, h / 2. + model.dynamics.hamiltonian.bottom_topography)
    sub['h'].interpolate(h)
    if thermo_variable == 'Eta':
        sub['Eta'].interpolate(h * entropy.eta(theta, qv))
    else:
        sub['S'].interpolate(h * theta)
    sub['Qv'].interpolate(h * qv)
    sub['Qc'].assign(0.0)
    sub['Qr'].assign(0.0)


@pytest.mark.parametrize('bracket, form', [('cf', 'S'), ('lp', 'S'), ('lp', 'Eta'), ('h1', 'S')])
def test_no_evaporation_without_cloud(bracket, form):
    """Cloud-free saturated air: no evaporation at any point, and one stage step leaves cell means of cloud >= 0.

    The test needs points that are supersaturated pointwise but not in the discrete affinity (checked): there, a
    switch on the pointwise supersaturation evaporated cloud that was not there.
    """
    if bracket == 'h1':
        parameters = get_parameters(H1_CFG)
        parameters['threewaymetric']['k_rv'] = 16.0
        # with lumped mass the entropy derivatives are almost pointwise, and nothing is left to test
        parameters['spatial-discretization']['lump_mass'] = False
    else:
        parameters = metric_parameters(bracket, 'entropy' if form == 'Eta' else None, k_rv=16.0)
    setup = build_model(parameters=parameters)
    model = setup.model
    _, _, full_split, _ = state_with_aux(setup, ['threewaymetric'], form, fill=fill_saturated_state)
    metric, coeff = bracket_of(model), setup.coeff_sub
    fluxes, _ = metric.terms(full_split, coeff)
    entropy, _, theta, varpi, qv, _, _ = metric.state(full_split, coeff)
    affinity = metric.force(full_split, coeff, 'cv', 'Qc', metric.entropy_test(full_split))
    mismatch = conditional(gt(qv, entropy.qsat(theta, varpi) + metric.config.switch_scale), max_value(affinity, 0.0), 0.0)
    assert float(assemble(mismatch * metric.physics_dx)) > 0
    condensed = 0.0
    for flux, _, _ in fluxes:
        assert float(assemble(max_value(flux, 0.0) * metric.physics_dx)) == 0.0
        condensed -= float(assemble(flux * metric.physics_dx))
    assert condensed > 0

    state, state_sub, _ = model.get_x_var('state')
    fill_saturated_state(model, state_sub, form)
    integrator = physics_integrator(setup.timestepper, 'threewaymetric')
    x1, x1_sub, _ = model.get_full_var('x1', split_x_and_aux=True)
    integrator.take_forward_step(x1, x1_sub, [state, setup.x0[1]], setup.t0, setup.dt / 2)
    one = TestFunction(FunctionSpace(model.mesh, 'DG', 0))
    for name in ('Qc', 'Qr'):
        means = assemble(x1_sub[name] * one * model.spaces.dx).dat.data_ro
        assert means.min() >= -1e-15, name
    assert float(assemble(x1_sub['Qc'] * model.spaces.dx)) > 0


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
    full_split = {**full_split, **solve_dependent_aux(model, full_split, setup.t0, setup.coeff_sub, 'all')}
    with_bracket = flat(assemble(model.rhs(full_split, setup.t0, setup.coeff_sub, xhats, terms=['model', 'threewaymetric'])))
    without = flat(assemble(model.rhs(full_split, setup.t0, setup.coeff_sub, xhats, terms=['model'])))
    bracket_only = flat(assemble(model.rhs(full_split, setup.t0, setup.coeff_sub, xhats, terms=['threewaymetric'])))
    assert np.allclose(with_bracket, without + bracket_only, rtol=0, atol=1e-12 * np.max(np.abs(with_bracket)))
    assert np.max(np.abs(bracket_only)) > 0


# ---------------------------------------------------------------------------------------------
# the fast-relaxation limit
# ---------------------------------------------------------------------------------------------

def test_large_rate_reaches_the_converged_fast_limit():
    """k_cv t = 8 (40 SSPRK33 substeps of one step) relaxes to the saturation adjustment of threewayphysics
    (3 Newton steps), up to the projection error of the discrete affinity (autoconversion off in both)."""
    metric_parameters_ = metric_parameters('cf', k_cv=8.0 / 6.86e-3, k_r=0.0)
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
    parameters = metric_parameters('cf', treat_as_coeffs=True, k_rv=16.0)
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
    x['Qc'].interpolate(1.0 * h)
    x['Qr'].interpolate(0.025 * h)


@pytest.mark.parametrize('slopes', [{}, SLOPES], ids=['diagonal', 'coupled'])
def test_gradient_in_rates_and_threshold(slopes):
    """Taylor test of the gradient in [k_cv, k_rv, k_r, q_p] and nonzero slopes through three steps (CF, buoyancy form)."""
    parameters = metric_parameters('cf', treat_as_coeffs=True, k_rv=16.0, **slopes)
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
    parameters['threewayphysics'] = {'k_r': 0.146, 'q_p': 0.05}
    with pytest.raises(ValueError, match='already carries the phase change'):
        build_model(parameters=parameters)


def test_threewaymetric_needs_the_moist_model():
    """tswe has no water species."""
    parameters = metric_parameters('cf')
    parameters['model']['hamiltonian'] = 'tswe'
    with pytest.raises(ValueError, match='hamiltonian mtswe'):
        build_model(parameters=parameters)


def test_threewaymetric_on_h1_is_a_forcing_term_with_its_entropy_aux():
    """advdens-cf-h1: threewaymetric is a forcing term that owns dSdS (CG) and dSdQv (DG1); no B_S aux."""
    setup = build_model('tests/mtswe-h1-threewaymetric.cfg')
    model = setup.model
    term = bracket_of(model)
    assert term in model.dynamics.forcing_terms
    assert model.get_aux_var_list(terms=['threewaymetric']) == ['dSdS', 'dSdQv']


@pytest.mark.parametrize('block, match', [({'tau_cv': 0.01}, 'unknown'), ({'k_cv': -1.0}, '>= 0'),
                                          ({'switch': 'step'}, 'switch'), ({'networks': {'mobility': {'mode': 'x'}}}, 'residual or rates'),
                                          ({'coeffs': ['L']}, 'coeffs'), ({'s_cr_rv': 'large'}, 'could not convert'),
                                          ({'s_rv_cv': float('inf')}, 'finite'), ({'coupling_scale': 0.0}, 'positive'),
                                          ({'treat_as_coeffs': True, 'coeffs': ['s_cr_rv']}, 'k_rv = 0')])
def test_config_errors(block, match):
    """Invalid threewaymetric blocks are rejected."""
    with pytest.raises(ValueError, match=match):
        parse_threewaymetric_config({'threewaymetric': block})


def test_too_large_substep_warns():
    """k_cv dt_sub max(16/(9 gamma), 1/kappa) above the method's limit warns, naming the subcycles needed."""
    parameters = metric_parameters('cf', k_cv=1000.0)
    parameters['timestepping']['subcycle_list'] = [2, 1]
    with pytest.warns(UserWarning, match='subcycles'):
        build_model(parameters=parameters)
