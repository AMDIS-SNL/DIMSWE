"""Tests of the learned mobility of ``threewaymetric`` (plan ``metriplectic-moist-tswe-plan.md`` phase 5).

- configuration (any Firedrake): ``networks.mobility`` is parsed, and bad entries are rejected;
- learned mobility (Firedrake main, JAX; skipped elsewhere with the reason):
  - the residual mode with its zero last layer gives exactly the analytic bracket (CF buoyancy, LP entropy
    form, H1);
  - with random weights (both modes) the bracket still annihilates the energy direction and water to
    round-off, and its entropy production is positive and equals its form: the structure holds for any
    weights;
  - the phase-change stage on arrays (dimswe.ml.metric_stage), which the offline fit runs, equals the model's own;
  - the network weights follow the scalar coefficients in the parameter vector, and a weights file round-trips;
  - the gradient in [coefficients, weights] passes a Taylor test (CF residual mode; H1 rates mode, weights
    only).
"""

import numpy as np
import pytest

pytest.importorskip("firedrake")

from firedrake import Function, assemble  # noqa: E402

from dimswe.metric_brackets import parse_threewaymetric_config  # noqa: E402
from dimswe.ml.compat import incompatibility_message, learned_components_problems  # noqa: E402
from dimswe.parameters import get_parameters  # noqa: E402
from tests.gradient_helpers import (  # noqa: E402
    assert_repeatable,
    assert_taylor_convergence,
    build_model,
    flat,
    reduced_taylor_test,
    setup_problem,
)
from tests.moist_helpers import bracket_of, direction, state_with_aux  # noqa: E402

_PROBLEMS = learned_components_problems()
needs_learned_components = pytest.mark.skipif(
    bool(_PROBLEMS), reason="learned components unsupported here: "
    + (incompatibility_message(_PROBLEMS) if _PROBLEMS else ""))

CFGS = {'cf': 'tests/mtswe-cf-threewaymetric.cfg', 'lp': 'tests/mtswe-cf-threewaymetric.cfg',
        'h1': 'tests/mtswe-h1-threewaymetric.cfg'}


def mobility(**changes):
    """A small mobility network entry (hidden [8], seed 3), with changes."""
    values = {'mode': 'residual', 'hidden': [8], 'seed': 3}
    values.update(changes)
    return values


def learned_parameters(bracket='cf', form='S', network=None, coefficients=False, **block):
    """The threewaymetric test cfg (CF, LP or H1) with a mobility network (None: analytic), form and flags."""
    parameters = get_parameters(CFGS[bracket])
    if bracket != 'h1':
        parameters['model']['poisson_bracket'] = bracket
    if form == 'Eta':
        parameters['model']['thermo_variable'] = 'entropy'
    parameters['thermodynamics']['treat_as_coeffs'] = coefficients
    parameters['threewaymetric']['treat_as_coeffs'] = coefficients
    parameters['threewaymetric'].update(block)
    if network is not None:
        parameters['threewaymetric']['networks'] = {'mobility': network}
    return parameters


def randomize_weights(metric, seed=0, scale=0.3):
    """Give every mobility weight a random value."""
    from dimswe.ml.weights import set_weights
    values = scale * np.random.default_rng(seed).standard_normal(metric.network.n_params)
    set_weights(metric.weights, values)
    return values


def energy_direction(model, full_sub, form, bracket):
    """The energy direction of the bracket's structure test, flattened (as test_threewaymetric and its H1 variant)."""
    if form == 'Eta':
        return direction(model, {'Eta': full_sub['B_Eta'], 'Qv': full_sub['B_Qv']})
    L = model.dynamics.thermodynamics.latent_energy()
    if bracket == 'h1':
        B_S = Function(full_sub['S'].function_space())
        B_S.interpolate(full_sub['h'] / 2. + model.dynamics.hamiltonian.bottom_topography)
        return direction(model, {'S': B_S, 'Qv': -L})
    return direction(model, {'S': full_sub['B_S'], 'Qv': -L})


def entropy_direction(model, full_sub, form):
    """The entropy's derivatives: (dSdS, dSdQv) in buoyancy form, (1, 0) in entropy form."""
    if form == 'Eta':
        return direction(model, {'Eta': 1.0})
    return direction(model, {'S': full_sub['dSdS'], 'Qv': full_sub['dSdQv']})


def bracket_rhs(setup, form):
    """The bracket's assembled rhs at the moist test state, with the state and its aux."""
    model = setup.model
    full, full_sub, full_split, xhats = state_with_aux(setup, ['threewaymetric'], form)
    rhs = flat(assemble(model.rhs(full_split, setup.t0, setup.coeff_sub, xhats, terms=['threewaymetric'])))
    return rhs, full_sub, full_split


# ---------------------------------------------------------------------------------------------
# configuration (any Firedrake)
# ---------------------------------------------------------------------------------------------

def test_mobility_network_config():
    """networks.mobility is parsed with its defaults; no networks entry means analytic mobilities."""
    assert parse_threewaymetric_config({'threewaymetric': {}}).mobility is None
    config = parse_threewaymetric_config({'threewaymetric': {'networks': {'mobility': {'hidden': [4, 4]}}}}).mobility
    assert config.mode == 'residual' and config.hidden == (4, 4) and config.weights_file is None
    config = parse_threewaymetric_config({'threewaymetric': {'networks': {'mobility': {'mode': 'rates'}}}}).mobility
    assert config.mode == 'rates' and config.hidden == (16, 16)


@pytest.mark.parametrize('networks, match', [
    ({'physics': {}}, 'unknown entries'),
    ({'mobility': {'mode': 'direct'}}, 'residual or rates'),
    ({'mobility': {'width': 8}}, 'unknown'),
    ({'mobility': {'hidden': []}}, 'nonempty'),
])
def test_mobility_network_config_errors(networks, match):
    """Bad networks entries are rejected before anything is built."""
    with pytest.raises(ValueError, match=match):
        parse_threewaymetric_config({'threewaymetric': {'networks': networks}})


# ---------------------------------------------------------------------------------------------
# learned mobility (Firedrake main)
# ---------------------------------------------------------------------------------------------

@needs_learned_components
@pytest.mark.jax
@pytest.mark.parametrize('bracket, form', [('cf', 'S'), ('lp', 'Eta'), ('h1', 'S')])
def test_residual_starts_at_the_analytic_bracket(bracket, form):
    """Zero last layer: the learned bracket's rhs equals the analytic one (same mesh, same state)."""
    analytic = build_model(parameters=learned_parameters(bracket, form, k_rv=16.0))
    learned = build_model(parameters=learned_parameters(bracket, form, mobility(), k_rv=16.0),
                          mesh=analytic.model.mesh)
    assert bracket_of(learned.model).network is not None
    expected, _, _ = bracket_rhs(analytic, form)
    actual, _, _ = bracket_rhs(learned, form)
    scale = np.max(np.abs(expected))
    assert scale > 0
    assert np.allclose(actual, expected, rtol=0, atol=1e-11 * scale)


@needs_learned_components
@pytest.mark.jax
@pytest.mark.parametrize('bracket, form, mode', [('cf', 'S', 'residual'), ('lp', 'Eta', 'rates'),
                                                 ('h1', 'S', 'residual')])
def test_random_weights_keep_the_structure(bracket, form, mode):
    """Random weights: (H, ·) = 0 and water to round-off; (S, S) > 0 equals the entropy-production form."""
    setup = build_model(parameters=learned_parameters(bracket, form, mobility(mode=mode), k_rv=16.0))
    model = setup.model
    metric = bracket_of(model)
    randomize_weights(metric, seed=7)
    rhs, full_sub, full_split = bracket_rhs(setup, form)
    energy = energy_direction(model, full_sub, form, bracket)
    water = direction(model, {'Qv': 1.0, 'Qc': 1.0, 'Qr': 1.0})
    for name, f in (('energy', energy), ('water', water)):
        scale = float(np.sum(np.abs(rhs * f)))
        assert scale > 0
        assert abs(float(rhs @ f)) <= 1e-12 * scale, (name, float(rhs @ f), scale)
    production = -float(rhs @ entropy_direction(model, full_sub, form))
    assert production > 0
    expected = float(assemble(metric.entropy_production(full_split, setup.coeff_sub) * metric.physics_dx))
    assert production == pytest.approx(expected, rel=1e-10)


@needs_learned_components
@pytest.mark.jax
@pytest.mark.parametrize('bracket', ['cf', 'h1'])
def test_parameters_and_weights_file(tmp_path, bracket):
    """Coefficients first, then the mobility weights; save_weights and weights_file round-trip."""
    from dimswe.ml.weights import get_weights
    setup = build_model(parameters=learned_parameters(bracket, 'S', mobility(), coefficients=True))
    model = setup.model
    metric = bracket_of(model)
    assert model.get_coeff_list() == ['L', 'alpha', 'k_cv', 'k_rv', 'k_r', 'q_p']
    assert model.get_network_weight_names() == ['threewaymetric.mobility']
    assert model.get_parameter_size() == 6 + metric.network.n_params
    values = randomize_weights(metric, seed=4)
    path = str(tmp_path / 'mobility.npz')
    metric.save_weights(path)
    loaded = build_model(parameters=learned_parameters(bracket, 'S', mobility(weights_file=path)))
    assert np.array_equal(get_weights(bracket_of(loaded.model).weights), values)


@needs_learned_components
@pytest.mark.jax
@pytest.mark.parametrize('bracket, tolerance', [('h1', 1e-20), ('lp', 1e-10)])
def test_stage_on_arrays_equals_the_models(bracket, tolerance):
    """The offline fit has no misfit if the truth is the model itself, with random weights, rain evaporation and coupling.

    On H1 up to round-off: the averages of S at shared nodes, the projections of the water variables and of the entropy
    derivatives, and the substeps are those of the model. On LP the model projects the entropy derivatives with another
    quadrature rule. The terms are squared relative errors.
    """
    from dimswe.ml.weights import get_weights
    from tests.moist_helpers import fill_moist_state
    from workflows.opt_helpers import build_model as build_workflow_model
    from workflows.physics_stage import physics_stage_states
    from workflows.pretrain_nn import mobility_loss, physics_stage_points

    parameters = learned_parameters(bracket, 'S', mobility(mode='rates'), k_rv=16.0, s_rv_cv=0.3)
    parameters.setdefault('output', {}).setdefault('output_freq', 1)
    setup = build_model(parameters=parameters)
    fill_moist_state(setup.model, setup.x0_sub)
    pairs = physics_stage_states(parameters, setup.model.mesh, {0: setup.x0[0]})
    model = build_workflow_model(parameters, setup.model.mesh)
    metric = bracket_of(model)
    data = physics_stage_points(model, metric, pairs, parameters['timestepping']['dt'])
    theta = np.array(get_weights(metric.weights))

    def misfits(substeps):
        """The terms of the fit with this number of substeps."""
        stepping = parameters['timestepping']
        changed = {**parameters, 'timestepping': {**stepping, 'subcycle_list': [*stepping['subcycle_list'][:-1], substeps]}}
        return {name: float(value) for name, value in mobility_loss(metric, data, changed)[1](theta).items()}

    same, other = misfits(parameters['timestepping']['subcycle_list'][-1]), misfits(1)
    print(bracket, same, other)
    assert max(same.values()) < tolerance
    assert other['phase_change'] > 100 * same['phase_change']


def away_from_kinks(setup):
    """Supersaturated vapour (1.2 q_sat), cloud far above q_p and rain: every switch is constant."""
    x = setup.x0_sub
    model = setup.model
    entropy = model.dynamics.thermodynamics.entropy
    h, S = x['h'], x['S']
    x['Qv'].interpolate(1.2 * h * entropy.qsat(S / h, h / 2. + model.dynamics.hamiltonian.bottom_topography))
    x['Qc'].interpolate(1.0 * h)
    x['Qr'].interpolate(0.025 * h)


@needs_learned_components
@pytest.mark.jax
@pytest.mark.parametrize('bracket, mode, which', [('cf', 'residual', 'all'), ('h1', 'rates', 'weights')])
def test_gradient_in_coefficients_and_weights(bracket, mode, which):
    """Taylor test of the gradient in [coefficients, weights] (or the weights alone) through three steps."""
    parameters = learned_parameters(bracket, 'S', mobility(mode=mode), coefficients=(which == 'all'),
                                    k_rv=16.0)
    setup = setup_problem(3, obs_steps=[1, 3], parameters=parameters, prepare=away_from_kinks)
    model = setup.model
    ncoeff = model.get_coeff_size()
    rng = np.random.default_rng(6)
    weights = model.get_numpy_weights() + 0.05 * rng.standard_normal(model.get_weights_size())
    coefficients = flat(setup.coeff) * 1.05 if ncoeff else np.zeros(0)
    x = np.concatenate([coefficients, weights])
    scale = np.abs(x)
    scale[ncoeff:] += 1.0e-2
    direction_ = rng.standard_normal(x.size)
    eps_list = list(2.5e-3 * 0.5 ** np.arange(6))

    def run_test():
        make_problem = lambda: setup.optimizer.reduced_problem(x, opt_type='coeffs', scaling_factors=scale)
        return reduced_taylor_test(make_problem, direction_, eps_list=eps_list)

    _, remainders, rates = assert_repeatable(run_test)
    print(remainders, rates)
    assert_taylor_convergence(rates)
