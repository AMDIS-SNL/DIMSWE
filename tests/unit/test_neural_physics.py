"""Tests for the learned three-way moist physics (plans/jax-nn-plan.md section 5).

- Configuration (any Firedrake).
- NeuralThreeWayPhysics (Firedrake main; skipped elsewhere with the reason):
  - the residual mode with a zero last layer gives exactly the ThreeWayPhysics sources
    (``newton_iterations: 1``), in a state that switches every branch;
  - a JAX copy of the analytic rates, evaluated by the rates-mode operators, gives the
    ThreeWayPhysics sources too (both brackets), and the same trajectory;
  - in entropy form (CF, LP) and on H1, the residual mode with a zero last layer gives the
    ThreeWayPhysics sources too; with random weights the sources conserve water, and on H1 they
    annihilate the moist-energy direction ``(h/2 + b, −L)``;
  - total water is conserved with random weights, in both modes;
  - one Euler physics step keeps vapour and cloud water nonnegative with large learned rates;
  - coefficients (per mode) and network weights in the parameter vector, and weights files (which belong to one
    set of features);
  - Taylor tests of the gradient and of the Hessian-vector product (with symmetry) in
    [coefficients, weights], from a state away from the kinks of the physics (supersaturated
    vapour, cloud water above the rain threshold); the weights live in the second LieSplit
    sub-integrator only.
"""

import numpy as np
import pytest
import yaml

pytest.importorskip("firedrake")

from firedrake import SpatialCoordinate, assemble, cos, pi, sin  # noqa: E402

from dimswe.ml.compat import incompatibility_message, learned_components_problems  # noqa: E402
from dimswe.neural_physics import parse_neural_physics_config  # noqa: E402
from dimswe.physics import ThreeWayPhysics, qsat  # noqa: E402
from tests.moist_helpers import fill_moist_state, with_discrete_B_S  # noqa: E402
from tests.gradient_helpers import (  # noqa: E402
    assert_repeatable,
    assert_taylor_convergence,
    build_model,
    flat,
    hessian_taylor_test,
    reduced_taylor_test,
    setup_problem,
)

_PROBLEMS = learned_components_problems()
needs_learned_components = pytest.mark.skipif(
    bool(_PROBLEMS), reason="learned components unsupported here: "
    + (incompatibility_message(_PROBLEMS) if _PROBLEMS else ""))

BASE_CFGS = {'cf': 'tests/mtswe-cf-physics.cfg', 'lp': 'tests/mtswe-lp-physics.cfg', 'h1': 'tests/mtswe-h1.cfg'}
NAME = 'neuralthreewayphysics'
DT = 6.86e-3  # the physics step of the CF and LP cfgs


def block(**changes):
    """A small neuralthreewayphysics block (hidden [8]) with the threewayphysics values, with changes."""
    values = {'mode': 'residual', 'hidden': [8], 'seed': 3, 'treat_as_coeffs': True,
              'k_r': 0.146, 'q_p': 0.05}
    values.update(changes)
    return values


def write_cfg(tmp_path, bracket='cf', name=None, thermo_variable=None, **changes):
    """Write tests/mtswe-{cf,lp}-physics.cfg with neuralthreewayphysics in place of threewayphysics.

    The threewayphysics block is kept (treat_as_coeffs false), so a ThreeWayPhysics with the same
    values can be built from the same parameters for comparison. bracket 'h1' takes tests/mtswe-h1.cfg
    (lump_mass) and appends neuralthreewayphysics to its forcing terms and LieSplit stages.
    """
    with open(BASE_CFGS[bracket]) as handle:
        parameters = yaml.safe_load(handle)
    if bracket == 'h1':
        parameters['model']['forcing_terms'] = list(parameters['model']['forcing_terms']) + [NAME]
        stepping = parameters['timestepping']
        stepping['termlist'] = list(stepping['termlist']) + [[NAME]]
        stepping['timestepper_list'] = list(stepping['timestepper_list']) + ['Euler']
        stepping['subcycle_list'] = list(stepping['subcycle_list']) + [1]
    else:
        parameters['model']['forcing_terms'] = [NAME]
        parameters['timestepping']['termlist'] = [['model'], [NAME]]
    if thermo_variable is not None:
        parameters['model']['thermo_variable'] = thermo_variable
    parameters[NAME] = block(**changes)
    path = tmp_path / (name or f"neural-physics-{bracket}.cfg")
    path.write_text(yaml.safe_dump(parameters), encoding="utf-8")
    return str(path)


def physics_term(model, name=NAME):
    """The forcing term of that name."""
    return next(term for term in model.dynamics.forcing_terms if term.name == name)


def randomize_weights(physics, seed=0, scale=0.3):
    """Give every weight a random value (a residual network then no longer starts at zero)."""
    from dimswe.ml.weights import set_weights
    values = scale * np.random.default_rng(seed).standard_normal(physics.network.n_params)
    set_weights(physics.weights, values)
    return values


def branch_switching_state(model, qprecip=0.05):
    """A state switching every branch inside cells (as test_physics_water_conservation).

    Vapour oscillates around saturation (condensation and evaporation) and cloud water around
    the threshold q_p (rain on and off). Returns (x_split with the projected B_S, xhats).
    """
    x, x_sub, x_split = model.get_x_var('physics_state')
    _, xhats = model.get_x_test_vars()
    X, Y = SpatialCoordinate(model.mesh)
    L = model.initcond.Lx
    h0, g, q0 = model.initcond.H0, model.initcond.g, model.initcond.q0
    wave = sin(2 * pi * X / L) * cos(2 * pi * Y / L)
    x_sub['h'].interpolate(h0 + 0.013 * wave)
    x_sub['S'].interpolate((h0 + 0.013 * wave) * g)
    x_sub['Qv'].interpolate(h0 * q0 * (1.0 + 0.05 * sin(6 * pi * X / L)))
    x_sub['Qc'].interpolate(h0 * qprecip * (1.0 + 0.8 * sin(6 * pi * Y / L)))
    x_sub['Qr'].interpolate(h0 * qprecip * 0.5)
    return with_discrete_B_S(model, x_split), xhats


# ---------------------------------------------------------------------------------------------
# Configuration (any Firedrake)
# ---------------------------------------------------------------------------------------------

def test_config_modes_and_coefficients():
    """Residual mode uses k_r and q_p; rates mode has no scalar coefficients (L is thermodynamics.L)."""
    config = parse_neural_physics_config({NAME: block()})
    assert config.mode == 'residual' and config.coeff_names == ('k_r', 'q_p')
    config = parse_neural_physics_config({NAME: {'mode': 'rates', 'hidden': [4]}})
    assert config.coeff_names == () and config.hidden == (4,)
    assert config.features == 'plain'
    assert parse_neural_physics_config({NAME: {'mode': 'rates', 'features': 'scaled'}}).features == 'scaled'


@pytest.mark.parametrize("parameters, match", [
    ({}, "needs a 'neuralthreewayphysics' block"),
    ({NAME: block(inputs=['v'])}, "unknown"),
    ({NAME: block(features='raw')}, "features must be one of"),
    ({NAME: block(mode='direct')}, "mode"),
    ({NAME: {'mode': 'residual', 'q_p': 1e-4}}, "k_r"),
    ({NAME: block(L=10.0)}, "thermodynamics.L"),
    ({NAME: block(gamma_r=0.001)}, "k_r = gamma_r / dt"),
    ({NAME: block(qprecip=0.0001)}, "renamed q_p"),
    ({NAME: block(mode='rates', rate_scale=-1.0)}, "rate_scale must be positive"),
])
def test_config_errors(parameters, match):
    """Invalid blocks are rejected before anything is built."""
    with pytest.raises(ValueError, match=match):
        parse_neural_physics_config(parameters)


# ---------------------------------------------------------------------------------------------
# Learned physics (Firedrake main)
# ---------------------------------------------------------------------------------------------

@needs_learned_components
@pytest.mark.jax
@pytest.mark.parametrize("bracket", ["cf", "lp"])
def test_residual_starts_at_analytic_physics(tmp_path, bracket):
    """With the zero last layer, the assembled sources equal ThreeWayPhysics' in every branch."""
    setup = build_model(write_cfg(tmp_path, bracket, treat_as_coeffs=False))
    model = setup.model
    learned = physics_term(model)
    analytic = analytic_physics(setup)
    x_split, xhats = branch_switching_state(model)
    learned_sources = flat(assemble(learned.rhs(x_split, setup.t0, None, xhats)))
    analytic_sources = flat(assemble(analytic.rhs(x_split, setup.t0, None, xhats)))
    scale = np.max(np.abs(analytic_sources))
    assert scale > 0
    assert np.allclose(learned_sources, analytic_sources, rtol=0, atol=1e-12 * scale)


@needs_learned_components
@pytest.mark.jax
@pytest.mark.parametrize("bracket, form", [("cf", "Eta"), ("lp", "Eta"), ("h1", "S")])
def test_residual_starts_at_analytic_physics_in_entropy_form_and_on_h1(tmp_path, bracket, form):
    """Zero last layer: the sources equal ThreeWayPhysics' (one Newton step), in entropy form and on H1."""
    thermo = 'entropy' if form == 'Eta' else None
    setup = build_model(write_cfg(tmp_path, bracket, thermo_variable=thermo, treat_as_coeffs=False))
    model = setup.model
    learned = physics_term(model)
    analytic = analytic_physics(setup)
    x, x_sub, x_split = model.get_x_var('physics_state')
    fill_moist_state(model, x_sub, form)
    _, xhats = model.get_x_test_vars()
    learned_sources = flat(assemble(learned.rhs(x_split, setup.t0, None, xhats)))
    analytic_sources = flat(assemble(analytic.rhs(x_split, setup.t0, None, xhats)))
    scale = np.max(np.abs(analytic_sources))
    assert scale > 0
    assert np.allclose(learned_sources, analytic_sources, rtol=0, atol=1e-11 * scale)


@needs_learned_components
@pytest.mark.jax
@pytest.mark.parametrize("bracket, form", [("cf", "Eta"), ("h1", "S")])
def test_random_weights_conserve_water_and_h1_moist_energy(tmp_path, bracket, form):
    """Random weights: the assembled sources annihilate water, and on H1 the moist-energy direction.

    On H1 (buoyancy form, lump_mass: the GLL physics measure) the energy direction is (h/2 + b interpolated
    into the CG S space, −L), exact on the physics measure. In entropy form the energy is conserved by the
    step (the Eta source is the increment of η over a step that conserves ϖθ − L q_v), not by the linearized
    pairing, so only water is checked here.
    """
    from firedrake import Function

    from tests.moist_helpers import direction

    thermo = 'entropy' if form == 'Eta' else None
    setup = build_model(write_cfg(tmp_path, bracket, thermo_variable=thermo, treat_as_coeffs=False))
    model = setup.model
    physics = physics_term(model)
    randomize_weights(physics, seed=5)
    x, x_sub, x_split = model.get_x_var('physics_state')
    fill_moist_state(model, x_sub, form)
    _, xhats = model.get_x_test_vars()
    rhs = flat(assemble(physics.rhs(x_split, setup.t0, None, xhats)))
    directions = {'water': direction(model, {'Qv': 1.0, 'Qc': 1.0, 'Qr': 1.0})}
    if form == 'S':
        B_S = Function(x_sub['S'].function_space())
        B_S.interpolate(x_sub['h'] / 2. + model.dynamics.hamiltonian.bottom_topography)
        directions['energy'] = direction(model, {'S': B_S, 'Qv': -model.dynamics.thermodynamics.latent_energy()})
    for name, f in directions.items():
        scale = float(np.sum(np.abs(rhs * f)))
        assert scale > 0, name
        assert abs(float(rhs @ f)) <= 1e-11 * scale, (name, float(rhs @ f), scale)


def analytic_physics(setup):
    """A ThreeWayPhysics (one Newton step) on the same model, from the cfg's threewayphysics block."""
    model = setup.model
    assert setup.parameters['threewayphysics'].get('newton_iterations', 1) == 1
    # the learned term's variable set (H1 dynamics do not keep one)
    return ThreeWayPhysics(setup.parameters, physics_term(model).vars, model.spaces, model.initcond,
                           hamiltonian=model.dynamics.hamiltonian, thermodynamics=model.dynamics.thermodynamics,
                           derivatives=physics_term(model).derivatives)


def jax_analytic_rates(monkeypatch, parameters):
    """Make the rates-mode network rates the analytic ThreeWayPhysics rates, in JAX (call before building).

    Condensation, evaporation and autoconversion of one threewayphysics Newton step, from the features
    (qv, qc, qr, s, h, q_sat, b), with k_r, q_p from the neuralthreewayphysics block, L and alpha from
    the thermodynamics block, and ``ϖ = h/2 + b`` (the projected B_S equals it here: b = 0 and h is in
    the B_S space); the network and its weights are ignored. Autoconversion acts on the cloud after the
    phase change, ``max(q_c + γ (q_v − q_sat), 0)``. The caps, sources and measure of
    NeuralThreeWayPhysics then run unchanged on these rates, so the term must reproduce ThreeWayPhysics.
    """
    import jax.numpy as jnp

    from dimswe.ml.rates import PhysicsRate

    block_values = parameters[NAME]
    dt = float(parameters['timestepping']['dt'])
    k_r, q_p = (float(block_values[name]) for name in ('k_r', 'q_p'))
    L = float(parameters['thermodynamics']['L'])
    alpha = float(parameters['thermodynamics'].get('alpha', 20.0))

    def analytic(self, z, theta):
        """The analytic rate of this component at one point."""
        qv, qc, h, q_sat, b = z[0], z[1], z[4], z[5], z[6]
        gamma = 1. / (1. + alpha * L * q_sat / (self.g * (h / 2. + b)))
        cloud = jnp.maximum(qc + gamma * (qv - q_sat), 0.0)
        rates = (jnp.maximum(0.0, gamma * (qv - q_sat) / dt), jnp.maximum(0.0, gamma * (q_sat - qv) / dt),
                 k_r * jnp.maximum(0.0, cloud - q_p))
        return rates[self.component]

    monkeypatch.setattr(PhysicsRate, '__call__', analytic)


@needs_learned_components
@pytest.mark.jax
@pytest.mark.parametrize("bracket", ["cf", "lp"])
def test_jax_analytic_rates_reproduce_three_way_physics(tmp_path, monkeypatch, bracket):
    """JAX analytic rates through the rates-mode operators give the ThreeWayPhysics sources."""
    cfg = write_cfg(tmp_path, bracket, mode='rates', treat_as_coeffs=False)
    with open(cfg) as handle:
        jax_analytic_rates(monkeypatch, yaml.safe_load(handle))
    setup = build_model(cfg)
    model = setup.model
    learned = physics_term(model)
    analytic = analytic_physics(setup)
    x_split, xhats = branch_switching_state(model)
    learned_sources = flat(assemble(learned.rhs(x_split, setup.t0, None, xhats)))
    analytic_sources = flat(assemble(analytic.rhs(x_split, setup.t0, None, xhats)))
    scale = np.max(np.abs(analytic_sources))
    assert scale > 0
    assert np.allclose(learned_sources, analytic_sources, rtol=0, atol=1e-12 * scale)


@needs_learned_components
@pytest.mark.jax
def test_jax_analytic_rates_reproduce_three_way_physics_trajectory(tmp_path, monkeypatch):
    """The JAX-analytic rates model integrates like the threewayphysics model (LieSplit, two steps)."""
    from dimswe.optimize_common import compute_states, create_states

    cfg = write_cfg(tmp_path, 'cf', mode='rates', treat_as_coeffs=False)
    with open(cfg) as handle:
        jax_analytic_rates(monkeypatch, yaml.safe_load(handle))
    nsteps = 2
    finals = []
    for path in (BASE_CFGS['cf'], cfg):
        setup = build_model(path)
        xns, xn_subs, tns = create_states(setup.model, nsteps)
        compute_states(xns, xn_subs, tns, setup.model, setup.timestepper, nsteps, setup.dt, setup.x0, setup.t0)
        finals.append(flat(xns[nsteps][0]))
    assert np.allclose(finals[1], finals[0], rtol=0, atol=1e-11 * np.max(np.abs(finals[0])))


@needs_learned_components
@pytest.mark.jax
@pytest.mark.parametrize("mode, features", [("residual", "plain"), ("rates", "plain"), ("rates", "scaled")])
def test_learned_sources_conserve_total_water(tmp_path, mode, features):
    """With random weights, the Qv, Qc and Qr sources still sum to zero (one integrand, one measure).

    In rates mode the rates are scaled to 1e-3 q0/dt: at the default q0/dt, evaporation exceeds the
    cloud water of this state (qc ~ qprecip), its cap takes all of it and rain is correctly zero.
    The capped regime is covered by test_one_step_keeps_vapour_and_cloud_nonnegative.
    """
    extra = {'rate_scale': 1.0e-3 / DT} if mode == 'rates' else {}
    setup = build_model(write_cfg(tmp_path, 'cf', mode=mode, treat_as_coeffs=False, features=features, **extra))
    model = setup.model
    physics = physics_term(model)
    randomize_weights(physics, seed=1)
    x_split, xhats = branch_switching_state(model)
    sources = assemble(physics.rhs(x_split, setup.t0, None, xhats))
    names = model.get_x_var_list()
    blocks = [sources.subfunctions[names.index(name)].dat.data_ro for name in ('Qv', 'Qc', 'Qr')]
    total = sum(float(np.sum(block)) for block in blocks)
    scale = sum(float(np.sum(np.abs(block))) for block in blocks)
    assert float(np.sum(np.abs(blocks[2]))) > 0.0, 'rain source should be active in this state'
    assert abs(total) <= 1e-12 * scale, (total, scale)


@needs_learned_components
@pytest.mark.jax
def test_one_step_keeps_vapour_and_cloud_nonnegative(tmp_path):
    """Large learned rates are capped: one Euler physics step keeps Qv, Qc >= 0 and conserves water."""
    q0, dt = 1.0, DT
    setup = build_model(write_cfg(tmp_path, 'cf', mode='rates', treat_as_coeffs=False, rate_scale=100 * q0 / dt))
    model = setup.model
    physics = physics_term(model)
    randomize_weights(physics, seed=2, scale=1.0)
    integrator = setup.timestepper.time_integrators[1]
    assert integrator.terms == [NAME]

    state, state_sub, _ = model.get_x_var('physics_state')
    h0, g = model.initcond.H0, model.initcond.g
    state_sub['h'].assign(h0)
    state_sub['S'].assign(h0 * g)
    for name, q in (('Qv', 0.5 * q0), ('Qc', 0.25), ('Qr', 0.05)):
        state_sub[name].assign(h0 * q)
    x1, x1_sub, _ = model.get_full_var('x1', split_x_and_aux=True)
    integrator.take_forward_step(x1, x1_sub, [state, setup.x0[1]], setup.t0, setup.dt)

    old = {name: float(np.mean(state_sub[name].dat.data_ro)) for name in ('Qv', 'Qc', 'Qr')}
    new = {name: x1_sub[name].dat.data_ro.copy() for name in ('Qv', 'Qc', 'Qr')}
    scale = sum(old.values())
    assert np.min(new['Qv']) >= -1e-12 * scale, np.min(new['Qv'])
    assert np.min(new['Qc']) >= -1e-12 * scale, np.min(new['Qc'])
    assert sum(float(np.mean(values)) for values in new.values()) == pytest.approx(scale, rel=1e-12)


@needs_learned_components
@pytest.mark.jax
@pytest.mark.parametrize("mode, coefficients", [
    ("residual", ['k_r', 'q_p']), ("rates", []),
])
def test_parameters(tmp_path, mode, coefficients):
    """The mode's coefficients and the network weights make up the parameter vector."""
    setup = build_model(write_cfg(tmp_path, 'lp', mode=mode))
    model = setup.model
    assert model.get_coeff_list() == coefficients
    assert model.get_network_weight_names() == [NAME + '.weights']
    assert model.get_parameter_size() == len(coefficients) + physics_term(model).network.n_params
    expected = {'k_r': 0.146, 'q_p': 0.05}
    if coefficients:
        assert np.allclose(flat(setup.coeff), [expected[name] for name in coefficients])


@needs_learned_components
@pytest.mark.jax
def test_weights_file(tmp_path):
    """weights_file loads saved weights instead of the seeded initialization."""
    from dimswe.ml.weights import get_weights
    setup = build_model(write_cfg(tmp_path, 'cf', name="save.cfg"))
    values = randomize_weights(physics_term(setup.model), seed=4)
    path = str(tmp_path / 'physics_weights.npz')
    physics_term(setup.model).save_weights(path)
    loaded = build_model(write_cfg(tmp_path, 'cf', name="load.cfg", weights_file=path))
    assert np.array_equal(get_weights(physics_term(loaded.model).weights), values)
    # the same weights on other features would be a different model
    with pytest.raises(ValueError, match="different network"):
        build_model(write_cfg(tmp_path, 'cf', name="other.cfg", weights_file=path, features='scaled'))


def coefficients_of(setup):
    """The scalar coefficients as an array (empty in rates mode, which has none)."""
    return flat(setup.coeff) if setup.coeff is not None else np.zeros(0)


def away_from_kinks(setup):
    """Replace the moist initial state by one where every max/min of the physics is strict.

    Supersaturated vapour (qv = 1.2 q_sat: condensation on, evaporation off, below the
    condensation cap) and cloud water qc = 1, far above qprecip (rain on, below its caps).
    """
    x = setup.x0_sub
    ic = setup.model.initcond
    h, S = x['h'], x['S']
    x['Qv'].interpolate(1.2 * h * qsat(h, S / h, 0.0, ic.q0, ic.H0, ic.g))
    x['Qc'].interpolate(1.0 * h)
    x['Qr'].interpolate(0.025 * h)


def slightly_supersaturated(setup):
    """As away_from_kinks, with a supersaturation and cloud of the size the scaled features are made for.

    The inputs of the network are then of order 1. At the 20 % supersaturation of away_from_kinks they are
    about 200, where tanh is flat and a gradient test would test nothing. With rates of about 0.005/dt, all caps
    stay strict: they need the rates below q_c/dt = 0.02/dt.
    """
    away_from_kinks(setup)
    x = setup.x0_sub
    ic = setup.model.initcond
    h, S = x['h'], x['S']
    x['Qv'].interpolate(1.002 * h * qsat(h, S / h, 0.0, ic.q0, ic.H0, ic.g))
    x['Qc'].interpolate(0.02 * h)
    x['Qr'].interpolate(0.005 * h)


@needs_learned_components
@pytest.mark.jax
@pytest.mark.parametrize("bracket, mode, which", [
    ("cf", "residual", "all"), ("lp", "rates", "all"), ("cf", "residual", "weights"),
])
def test_gradient_in_coefficients_and_weights(tmp_path, bracket, mode, which):
    """Taylor test of the gradient in [coefficients, weights] (or the weights alone).

    In rates mode the rates are scaled to 0.05/dt, so they stay below their caps.
    """
    extra = {'rate_scale': 0.05 / DT} if mode == 'rates' else {}
    setup = setup_problem(3, obs_steps=[1, 3], cfg=write_cfg(tmp_path, bracket, mode=mode, **extra),
                          prepare=away_from_kinks)
    model = setup.model
    ncoeff = model.get_coeff_size()
    rng = np.random.default_rng(6)
    weights = model.get_numpy_weights() + 0.05 * rng.standard_normal(model.get_weights_size())
    x = np.concatenate([coefficients_of(setup) * 1.05, weights])
    free = np.ones(x.size, dtype=bool)
    if which == "weights":
        free[:ncoeff] = False
    scale = np.abs(x)
    scale[ncoeff:] += 1.0e-2
    direction = rng.standard_normal(int(np.count_nonzero(free)))
    eps_list = list(2.5e-3 * 0.5 ** np.arange(6))

    def run_test():
        make_problem = lambda: setup.optimizer.reduced_problem(x, opt_type='coeffs', scaling_factors=scale,
                                                               free_mask=free)
        return reduced_taylor_test(make_problem, direction, eps_list=eps_list)

    _, remainders, rates = assert_repeatable(run_test)
    print(remainders, rates)
    assert_taylor_convergence(rates)


@needs_learned_components
@pytest.mark.jax
def test_gradient_with_scaled_features(tmp_path):
    """Taylor test of the gradient in the weights with features: scaled (rates mode), and that it is not zero."""
    setup = setup_problem(3, obs_steps=[1, 3], prepare=slightly_supersaturated,
                          cfg=write_cfg(tmp_path, 'cf', mode='rates', features='scaled', rate_scale=0.005 / DT))
    rng = np.random.default_rng(6)
    x = setup.model.get_numpy_weights() + 0.05 * rng.standard_normal(setup.model.get_weights_size())
    scale = np.abs(x) + 1.0e-2
    assert np.linalg.norm(setup.optimizer.reduced_problem(x, opt_type='coeffs').full_jac(x)) > 0
    direction = rng.standard_normal(x.size)

    def run_test():
        make_problem = lambda: setup.optimizer.reduced_problem(x, opt_type='coeffs', scaling_factors=scale)
        return reduced_taylor_test(make_problem, direction, eps_list=list(2.5e-3 * 0.5 ** np.arange(6)))

    _, remainders, rates = assert_repeatable(run_test)
    print(remainders, rates)
    assert_taylor_convergence(rates)


@needs_learned_components
@pytest.mark.jax
@pytest.mark.parametrize("bracket, mode", [("cf", "residual"), ("lp", "rates")])
def test_hessp_in_coefficients_and_weights(tmp_path, bracket, mode):
    """Taylor test of the HVP against gradient differences, with symmetry, away from the kinks."""
    extra = {'rate_scale': 0.05 / DT} if mode == 'rates' else {}
    setup = setup_problem(3, obs_steps=[1, 3], cfg=write_cfg(tmp_path, bracket, mode=mode, **extra),
                          prepare=away_from_kinks)
    model = setup.model
    rng = np.random.default_rng(7)
    weights = model.get_numpy_weights() + 0.05 * rng.standard_normal(model.get_weights_size())
    x = np.concatenate([coefficients_of(setup) * 1.05, weights])
    scale = np.abs(x)
    scale[model.get_coeff_size():] += 1.0e-2
    full_jac = setup.optimizer.reduced_problem(x, opt_type='coeffs').full_jac
    full_hessp = setup.optimizer.full_hessp('coeffs')
    directions = [0.1 * scale * np.random.default_rng(seed).standard_normal(x.size) for seed in (8, 9, 10)]
    eps_list = list(2.5e-3 * 0.5 ** np.arange(6))
    _, remainders, rates, change = assert_repeatable(
        lambda: hessian_taylor_test(full_jac, full_hessp, x, directions[0], eps_list=eps_list))
    print(remainders, rates)
    assert_taylor_convergence(rates, remainders=remainders, change=change)
    u, v = directions[1], directions[2]
    u_hv, v_hu = float(np.dot(u, full_hessp(x, v))), float(np.dot(v, full_hessp(x, u)))
    assert u_hv != 0 and np.isclose(u_hv, v_hu, rtol=1e-6, atol=0.0), (u_hv, v_hu)
