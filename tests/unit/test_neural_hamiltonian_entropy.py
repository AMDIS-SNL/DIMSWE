"""Learned Hamiltonians in entropy form, CF and LP (plan ``metriplectic-moist-tswe-plan.md`` section 8.1, phase 6a).

- configuration (any Firedrake): the energy parts per form (``equation_of_state`` is the entropy-form default,
  ``internal`` is rejected there, ``equation_of_state`` is rejected in buoyancy form);
- learned entropy-form Hamiltonians (Firedrake main; skipped elsewhere with the reason):
  - the residual architecture at zero correction reproduces the analytic entropy-form trajectory;
  - the projected flux, ``B_h``, ``B_Eta`` and ``B_Qv`` are the discrete variational derivatives of the discrete energy
    (learned parts on the point-space measure), for every architecture and both energy parts;
  - a "JAX-analytic" equation of state (the DIMSWE ``ϑ`` written in JAX, ``mlp``) reproduces the analytic model;
  - the Poisson bracket conserves the learned energy semi-discretely (one Euler step, dH/dt to round-off);
  - ``threewaymetric`` reads the learned ``B_Eta``, ``B_Qv``: energy and water annihilated, entropy produced; the fast
    limit ``threewayphysics`` is rejected (it uses the analytic equation of state);
  - Taylor tests of the gradient and of the Hessian-vector product in [residual_scale, weights].
"""

import numpy as np
import pytest

pytest.importorskip("firedrake")

from firedrake import Function, TestFunction, assemble, derivative, split  # noqa: E402

from dimswe.meshes import quadrature_degree  # noqa: E402
from dimswe.ml.compat import incompatibility_message, learned_components_problems  # noqa: E402
from dimswe.neural_hamiltonians import parse_neural_hamiltonian_config  # noqa: E402
from dimswe.numpy_helpers import copy_function_values  # noqa: E402
from dimswe.optimize_common import compute_states, create_states  # noqa: E402
from dimswe.parameters import get_parameters  # noqa: E402
from tests.gradient_helpers import (  # noqa: E402
    assert_repeatable,
    assert_taylor_convergence,
    build_model,
    flat,
    hessian_taylor_test,
    reduced_taylor_test,
    setup_problem,
)
from tests.moist_helpers import bracket_of, direction, state_with_aux  # noqa: E402

_PROBLEMS = learned_components_problems()
needs_learned_components = pytest.mark.skipif(
    bool(_PROBLEMS), reason="learned components unsupported here: "
    + (incompatibility_message(_PROBLEMS) if _PROBLEMS else ""))
learned = [needs_learned_components, pytest.mark.jax]

BASE_CFGS = {'cf': 'tests/mtswe-cf.cfg', 'lp': 'tests/mtswe-lp.cfg'}
METRIC_CFG = 'tests/mtswe-cf-threewaymetric.cfg'
SCALES = {'H0': 1.3, 'g': 0.8}  # not 1, so that the tests of the scaling see them


def block(**changes):
    """A small entropy-form neural_hamiltonian block (hidden [8]) with changes."""
    values = {'energy_part': 'equation_of_state', 'architecture': 'residual', 'hidden': [8], 'seed': 3,
              'residual_scale': 0.05, 'treat_as_coeffs': True}
    values.update(changes)
    return values


def entropy_parameters(bracket='cf', learned_block=None, hamiltonian='mtswe', cfg=None, **stepping):
    """tests/mtswe-{cf,lp}.cfg (or cfg) in entropy form, with the learned block (None: analytic)."""
    parameters = get_parameters(cfg or BASE_CFGS[bracket])
    parameters['model']['poisson_bracket'] = bracket
    parameters['model']['thermo_variable'] = 'entropy'
    parameters['model']['hamiltonian'] = hamiltonian + ('-nn' if learned_block is not None else '')
    if learned_block is not None:
        parameters['neural_hamiltonian'] = dict(learned_block)
    parameters['timestepping'].update(stepping)
    return parameters


def randomize_weights(hamiltonian, seed=0, scale=0.1):
    """Give every weight a random value (a residual network then no longer starts at zero)."""
    from dimswe.ml.weights import set_weights
    values = scale * np.random.default_rng(seed).standard_normal(hamiltonian.network.n_params)
    set_weights(hamiltonian.weights, values)
    return values


# ---------------------------------------------------------------------------------------------
# configuration (any Firedrake)
# ---------------------------------------------------------------------------------------------

def test_energy_parts_per_form():
    """equation_of_state is the entropy-form default; internal only in buoyancy form, equation_of_state only in entropy."""
    from types import SimpleNamespace
    initcond = SimpleNamespace(**SCALES)
    config = parse_neural_hamiltonian_config({'neural_hamiltonian': {}}, initcond, thermo_variable='Eta')
    assert config.energy_part == 'equation_of_state' and config.entropy_form and not config.learns_topography
    config = parse_neural_hamiltonian_config({'neural_hamiltonian': {'energy_part': 'potential'}}, initcond,
                                             thermo_variable='Eta')
    assert config.learns_topography
    with pytest.raises(ValueError, match="not available in entropy form"):
        parse_neural_hamiltonian_config({'neural_hamiltonian': {'energy_part': 'internal'}}, initcond,
                                        thermo_variable='Eta')
    with pytest.raises(ValueError, match="not available in buoyancy form"):
        parse_neural_hamiltonian_config({'neural_hamiltonian': {'energy_part': 'equation_of_state'}}, initcond)
    # the form follows model.thermo_variable
    parameters = {'model': {'thermo_variable': 'entropy'}, 'neural_hamiltonian': {}}
    assert parse_neural_hamiltonian_config(parameters, initcond).energy_part == 'equation_of_state'


# ---------------------------------------------------------------------------------------------
# learned entropy-form Hamiltonians (Firedrake main)
# ---------------------------------------------------------------------------------------------

def final_state(parameters, nsteps=2, mesh=None):
    """The state after nsteps (flattened) and the model's mesh."""
    setup = build_model(parameters=parameters, mesh=mesh)
    xns, xn_subs, tns = create_states(setup.model, nsteps)
    compute_states(xns, xn_subs, tns, setup.model, setup.timestepper, nsteps, setup.dt, setup.x0, setup.t0)
    return flat(xns[nsteps][0]), setup.model.mesh


@pytest.mark.jax
@needs_learned_components
@pytest.mark.parametrize('bracket, energy_part', [('cf', 'equation_of_state'), ('lp', 'potential')])
def test_residual_starts_at_analytic_entropy_model(bracket, energy_part):
    """Zero last layer: the trajectory is the analytic entropy-form one to round-off."""
    expected, mesh = final_state(entropy_parameters(bracket))
    got, _ = final_state(entropy_parameters(bracket, block(energy_part=energy_part)), mesh=mesh)
    assert np.allclose(got, expected, rtol=0, atol=1e-12 * np.max(np.abs(expected)))


def standalone_state(setup):
    """Copies of the initial state in separate Functions, and test functions of the state and aux spaces."""
    dynamics = setup.model.dynamics
    hamiltonian = dynamics.hamiltonian
    spaces = dict(zip(dynamics.vars.get_varlist(), dynamics.vars.get_spacelist()))
    spaces.update(zip(hamiltonian.get_aux_vars_list(), hamiltonian.get_spacelist()))
    state, xhats = {}, {}
    for name, space in spaces.items():
        state[name] = Function(space, name=name)
        if name in setup.x0_sub:
            copy_function_values(setup.x0_sub[name], state[name])
        xhats[name] = TestFunction(space)
    return state, xhats


@pytest.mark.parametrize('bracket, energy_part, architecture, hamiltonian', [
    pytest.param('cf', 'equation_of_state', 'residual', 'mtswe', marks=learned),
    pytest.param('lp', 'equation_of_state', 'icnn', 'mtswe', marks=learned),
    pytest.param('cf', 'potential', 'mlp', 'mtswe', marks=learned),
    pytest.param('lp', 'potential', 'residual', 'tswe', marks=learned),
])
def test_projections_are_discrete_variational_derivatives(bracket, energy_part, architecture, hamiltonian):
    """rhs of each projection = derivative of the discrete total energy in that variable (random weights).

    The flux has no network in it; B_Qv has the latent part −L in every architecture.
    """
    setup = build_model(parameters=entropy_parameters(bracket, block(energy_part=energy_part,
                                                                     architecture=architecture),
                                                      hamiltonian=hamiltonian))
    learned_hamiltonian = setup.model.dynamics.hamiltonian
    assert type(learned_hamiltonian).__name__.startswith('NeuralThermalShallowWaterEntropy_Hamiltonian')
    randomize_weights(learned_hamiltonian, seed=1)
    state, xhats = standalone_state(setup)
    coeff = setup.coeff_sub
    expressions = {}
    learned_hamiltonian.compute_dfdx_expressions(state, None, coeff, xhats, expressions)
    energy = learned_hamiltonian.total_energy_form(state, coeff, setup.model.spaces.dx)
    flux, momentum = ('F', 'v') if bracket == 'cf' else ('u', 'm')
    pairs = [(flux, momentum), ('B_h', 'h'), ('B_Eta', 'Eta')] + ([('B_Qv', 'Qv')] if hamiltonian == 'mtswe' else [])
    assert set(expressions) == {name for name, _ in pairs}
    for aux, variable in pairs:
        projected = assemble(expressions[aux][1]).dat.data_ro
        variational = assemble(derivative(energy, state[variable], xhats[aux])).dat.data_ro
        scale = np.max(np.abs(variational))
        assert scale > 0
        assert np.allclose(projected, variational, rtol=0, atol=1e-10 * scale), aux


def jax_analytic_equation_of_state(monkeypatch, L, alpha):
    """Make the learned equation_of_state density the analytic ϖ h ϑ(η, q_v) of the DIMSWE entropy, in JAX.

    ``ϑ = g − (g/α) ln(1 − α(η − η_m)/g)``, ``η_m = −L q_v²/(q0 H0)`` (entropy_scale 1); the network is ignored.
    """
    import jax.numpy as jnp

    from dimswe.ml.energies import LearnedEntropyEnergyDensity

    def analytic(self, z, theta):
        """ϖ h ϑ at one point."""
        h, Eta, Qv, b = z[0], z[1], z[2], z[3]
        g, q0, H0 = self.reference_buoyancy, self.moisture_scale, self.reference_depth
        eta_m = -L * (Qv / h) ** 2 / (q0 * H0)
        vartheta = g - (g / alpha) * jnp.log(1. - alpha * (Eta / h - eta_m) / g)
        return (h / 2. + b) * h * vartheta

    monkeypatch.setattr(LearnedEntropyEnergyDensity, '__call__', analytic)


@pytest.mark.jax
@needs_learned_components
@pytest.mark.parametrize('bracket', ['cf', 'lp'])
def test_jax_analytic_equation_of_state_reproduces_analytic_model(monkeypatch, bracket):
    """mlp equation_of_state with the JAX DIMSWE ϑ: same trajectory as the analytic entropy form.

    The point space uses the spaces' quadrature degree, so both energies are integrated with one rule.
    """
    analytic_parameters = entropy_parameters(bracket)
    thermo = analytic_parameters['thermodynamics']
    jax_analytic_equation_of_state(monkeypatch, float(thermo['L']), float(thermo.get('alpha', 20.0)))
    expected, mesh = final_state(analytic_parameters)
    degree = quadrature_degree(analytic_parameters)
    learned_block = block(architecture='mlp', treat_as_coeffs=False, quadrature_degree=degree)
    got, _ = final_state(entropy_parameters(bracket, learned_block), mesh=mesh)
    assert np.allclose(got, expected, rtol=0, atol=1e-10 * np.max(np.abs(expected)))


@pytest.mark.jax
@needs_learned_components
@pytest.mark.parametrize('bracket, energy_part', [('cf', 'equation_of_state'), ('lp', 'potential')])
def test_poisson_bracket_conserves_the_learned_energy(bracket, energy_part):
    """dH/dt of one explicit Euler step vanishes to round-off relative to its contributions per variable."""
    parameters = entropy_parameters(bracket, block(energy_part=energy_part, treat_as_coeffs=False), method='Euler')
    setup = build_model(parameters=parameters)
    model = setup.model
    hamiltonian = model.dynamics.hamiltonian
    randomize_weights(hamiltonian, seed=11, scale=0.3)
    x0 = setup.x0[0]
    x1, x1_sub, _ = model.get_full_var('x1', split_x_and_aux=True)
    setup.timestepper.take_forward_step(x1, x1_sub, setup.x0, setup.t0, setup.dt)
    xdot = Function(x0.function_space())
    xdot.assign((x1[0] - x0) / float(setup.dt))
    names = model.get_x_var_list()
    energy = hamiltonian.total_energy_form(dict(zip(names, split(x0))), None, model.spaces.dx)
    contributions = {}
    for k, name in enumerate(names):
        direction_ = Function(x0.function_space())
        direction_.subfunctions[k].assign(xdot.subfunctions[k])
        contributions[name] = float(assemble(derivative(energy, x0, direction_)))
    rate = float(assemble(derivative(energy, x0, xdot)))
    scale = sum(abs(value) for value in contributions.values())
    assert scale > 0
    assert abs(rate) <= 1e-10 * scale, (rate, contributions)


@pytest.mark.jax
@needs_learned_components
@pytest.mark.parametrize('bracket', ['cf', 'lp'])
def test_threewaymetric_reads_the_learned_temperature_and_potential(bracket):
    """(H, ·) = 0 with the learned (B_Eta, B_Qv), water too; (S, S) = Σ ∫ Λ A² > 0 equals its form."""
    parameters = entropy_parameters(bracket, block(), cfg=METRIC_CFG)
    parameters['threewaymetric']['k_rv'] = 1.0 / 3600.0
    setup = build_model(parameters=parameters)
    model = setup.model
    randomize_weights(model.dynamics.hamiltonian, seed=2)
    full, full_sub, full_split, xhats = state_with_aux(setup, ['threewaymetric'], 'Eta')
    rhs = flat(assemble(model.rhs(full_split, setup.t0, setup.coeff_sub, xhats, terms=['threewaymetric'])))
    energy = direction(model, {'Eta': full_sub['B_Eta'], 'Qv': full_sub['B_Qv']})
    water = direction(model, {'Qv': 1.0, 'Qc': 1.0, 'Qr': 1.0})
    for name, f in (('energy', energy), ('water', water)):
        scale = float(np.sum(np.abs(rhs * f)))
        assert scale > 0
        assert abs(float(rhs @ f)) <= 1e-12 * scale, (name, float(rhs @ f), scale)
    production = -float(rhs @ direction(model, {'Eta': 1.0}))
    metric = bracket_of(model)
    expected = float(assemble(metric.entropy_production(full_split, setup.coeff_sub) * metric.physics_dx))
    assert production > 0
    assert production == pytest.approx(expected, rel=1e-10)


@pytest.mark.jax
@needs_learned_components
def test_fast_limit_physics_is_rejected():
    """threewayphysics converts with the analytic equation of state: not with a learned entropy-form energy."""
    parameters = entropy_parameters('cf', block(), cfg='tests/mtswe-cf-physics.cfg')
    with pytest.raises(ValueError, match="threewaymetric"):
        build_model(parameters=parameters)


EPS = list(2.5e-3 * 0.5 ** np.arange(6))


def parameter_point(setup, seed):
    """[residual_scale * 1.05, weights with a random last layer] and the parameter scales."""
    model = setup.model
    rng = np.random.default_rng(seed)
    weights = model.get_numpy_weights() + 0.05 * rng.standard_normal(model.get_weights_size())
    ncoeff = model.get_coeff_size()
    coefficients = flat(setup.coeff) * 1.05 if ncoeff else np.zeros(0)
    x = np.concatenate([coefficients, weights])
    return x, np.abs(x) + 1.0e-2


@pytest.mark.jax
@needs_learned_components
@pytest.mark.parametrize('bracket, energy_part', [('cf', 'equation_of_state'), ('lp', 'potential')])
def test_gradient_in_residual_scale_and_weights(bracket, energy_part):
    """Taylor test of the gradient in [residual_scale, weights] (entropy form)."""
    setup = setup_problem(3, obs_steps=[1, 3], parameters=entropy_parameters(bracket, block(energy_part=energy_part)))
    x, scale = parameter_point(setup, 5)
    direction_ = np.random.default_rng(6).standard_normal(x.size)

    def run_test():
        make_problem = lambda: setup.optimizer.reduced_problem(x, opt_type='coeffs', scaling_factors=scale)
        return reduced_taylor_test(make_problem, direction_, eps_list=EPS)

    _, remainders, rates = assert_repeatable(run_test)
    print(remainders, rates)
    assert_taylor_convergence(rates)


@pytest.mark.jax
@needs_learned_components
def test_hessp_in_residual_scale_and_weights():
    """Taylor test of the HVP against gradient differences (entropy form, CF), with symmetry."""
    setup = setup_problem(3, obs_steps=[1, 3], parameters=entropy_parameters('cf', block()))
    x, scale = parameter_point(setup, 12)
    full_jac = setup.optimizer.reduced_problem(x, opt_type='coeffs').full_jac
    full_hessp = setup.optimizer.full_hessp('coeffs')
    directions = [0.1 * scale * np.random.default_rng(seed).standard_normal(x.size) for seed in (13, 14, 15)]
    _, remainders, rates, change = assert_repeatable(
        lambda: hessian_taylor_test(full_jac, full_hessp, x, directions[0], eps_list=EPS))
    print(remainders, rates)
    assert_taylor_convergence(rates, remainders=remainders, change=change)
    u, v = directions[1], directions[2]
    u_hv, v_hu = float(np.dot(u, full_hessp(x, v))), float(np.dot(v, full_hessp(x, u)))
    assert u_hv != 0 and np.isclose(u_hv, v_hu, rtol=1e-6, atol=0.0), (u_hv, v_hu)
