"""Learned Hamiltonians on the H1 model (plan ``metriplectic-moist-tswe-plan.md`` section 8.2, phase 6b).

On ``advdens-cf-h1`` the analytic parts of ``B_h``, ``B_S`` stay pointwise and the learned parts are projected
into the CG spaces of h and S (aux ``dB_h``, ``dB_S``). Tests (Firedrake main; skipped elsewhere with the reason):

- the residual architecture at zero correction reproduces the analytic H1 trajectory to round-off, with and without
  ``lump_mass``;
- a "JAX-analytic" energy (hS/2, or hS/2 + S b, written in JAX) with the ``mlp`` architecture reproduces it too:
  ``h/2``, ``S/2`` lie in the CG spaces, so their projections are exact;
- the projection right-hand sides are the derivatives of the discrete learned energy in the CG directions;
- with ``threewayphysics`` or ``threewaymetric`` the moist physics heats with the learned ``B_S`` (analytic part plus
  ``dB_S``): its sources annihilate the moist-energy direction to round-off;
- weights trained on CF load and run on H1;
- Taylor tests of the gradient and of the Hessian-vector product in [residual_scale, weights].
"""

import numpy as np
import pytest

pytest.importorskip("firedrake")

from firedrake import Function, TestFunction, assemble, derivative  # noqa: E402

from dimswe.hamiltonians import pointwise_B_S  # noqa: E402
from dimswe.ml.compat import incompatibility_message, learned_components_problems  # noqa: E402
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
from tests.moist_helpers import direction, state_with_aux  # noqa: E402

_PROBLEMS = learned_components_problems()
needs_learned_components = pytest.mark.skipif(
    bool(_PROBLEMS), reason="learned components unsupported here: "
    + (incompatibility_message(_PROBLEMS) if _PROBLEMS else ""))

pytestmark = [needs_learned_components, pytest.mark.jax]

DRY_CFG = 'tests/tswe_small.cfg'          # advdens-cf-h1, tswe, lump_mass
MOIST_CFG = 'tests/mtswe-h1.cfg'          # advdens-cf-h1, mtswe, lump_mass
METRIC_CFG = 'tests/mtswe-h1-threewaymetric.cfg'
CF_CFG = 'tests/mtswe-cf.cfg'


def block(**changes):
    """A small neural_hamiltonian block (hidden [8]) with changes."""
    values = {'energy_part': 'internal', 'architecture': 'residual', 'hidden': [8], 'seed': 3,
              'residual_scale': 0.05, 'treat_as_coeffs': True}
    values.update(changes)
    return values


def h1_parameters(cfg=DRY_CFG, learned=None, lump_mass=None, physics=None):
    """An H1 cfg with the learned Hamiltonian block (None: analytic), lump_mass and a moist physics term.

    physics: None, 'threewayphysics' (appended as a LieSplit Euler stage) or 'threewaymetric' (METRIC_CFG's).
    """
    parameters = get_parameters(cfg)
    if learned is not None:
        parameters['model']['hamiltonian'] += '-nn'
        parameters['neural_hamiltonian'] = dict(learned)
    if lump_mass is not None:
        parameters['spatial-discretization']['lump_mass'] = lump_mass
    if physics == 'threewayphysics':
        parameters['model']['forcing_terms'] = list(parameters['model']['forcing_terms']) + ['threewayphysics']
        stepping = parameters['timestepping']
        stepping['termlist'] = list(stepping['termlist']) + [['threewayphysics']]
        stepping['timestepper_list'] = list(stepping['timestepper_list']) + ['Euler']
        stepping['subcycle_list'] = list(stepping['subcycle_list']) + [1]
    return parameters


def randomize_weights(hamiltonian, seed=0, scale=0.1):
    """Give every weight a random value (a residual network then no longer starts at zero)."""
    from dimswe.ml.weights import set_weights
    values = scale * np.random.default_rng(seed).standard_normal(hamiltonian.network.n_params)
    set_weights(hamiltonian.weights, values)
    return values


def final_state(parameters, nsteps=2, mesh=None):
    """The state after nsteps of the model built from parameters (flattened), and the model's mesh."""
    setup = build_model(parameters=parameters, mesh=mesh)
    xns, xn_subs, tns = create_states(setup.model, nsteps)
    compute_states(xns, xn_subs, tns, setup.model, setup.timestepper, nsteps, setup.dt, setup.x0, setup.t0)
    return flat(xns[nsteps][0]), setup.model.mesh


# ---------------------------------------------------------------------------------------------
# reproduction of the analytic H1 model
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize('cfg, energy_part, lump_mass', [(DRY_CFG, 'internal', True), (DRY_CFG, 'potential', False),
                                                         (MOIST_CFG, 'internal', True)])
def test_residual_starts_at_analytic_h1(cfg, energy_part, lump_mass):
    """Zero last layer: dB_h = dB_S = 0 and the trajectory is the analytic H1 one to round-off."""
    expected, mesh = final_state(h1_parameters(cfg, lump_mass=lump_mass))
    got, _ = final_state(h1_parameters(cfg, block(energy_part=energy_part), lump_mass=lump_mass), mesh=mesh)
    assert np.allclose(got, expected, rtol=0, atol=1e-12 * np.max(np.abs(expected)))


def jax_analytic_energy(monkeypatch):
    """Make every learned energy density the analytic one, written in JAX (call before building).

    hS/2 for (h, S) features (internal) and hS/2 + S b for (h, S, b) (potential); network and weights ignored.
    """
    from dimswe.ml.energies import LearnedEnergyDensity

    def analytic(self, z, theta):
        """hS/2 (+ S b) at one point."""
        density = z[0] * z[1] / 2.
        return density + z[1] * z[2] if self.n_features == 3 else density

    monkeypatch.setattr(LearnedEnergyDensity, '__call__', analytic)


@pytest.mark.parametrize('energy_part, lump_mass', [('internal', True), ('potential', False)])
def test_jax_analytic_energy_reproduces_analytic_h1(monkeypatch, energy_part, lump_mass):
    """mlp with the JAX hS/2 (+ S b): the CG projections of S/2, h/2 (+ b) are exact, so H1 is reproduced."""
    jax_analytic_energy(monkeypatch)
    expected, mesh = final_state(h1_parameters(DRY_CFG, lump_mass=lump_mass))
    learned = block(energy_part=energy_part, architecture='mlp', treat_as_coeffs=False)
    got, _ = final_state(h1_parameters(DRY_CFG, learned, lump_mass=lump_mass), mesh=mesh)
    assert np.allclose(got, expected, rtol=0, atol=1e-11 * np.max(np.abs(expected)))


@pytest.mark.parametrize('energy_part, architecture, lump_mass', [('internal', 'residual', True),
                                                                  ('potential', 'mlp', False)])
def test_projections_are_derivatives_of_the_learned_energy(energy_part, architecture, lump_mass):
    """(q, dB_a)_dx = d/da [∫ eps e dx_P][q] for every q in the CG space of a (a = h, S), random weights."""
    setup = build_model(parameters=h1_parameters(DRY_CFG, block(energy_part=energy_part, architecture=architecture),
                                                 lump_mass=lump_mass))
    model = setup.model
    hamiltonian = model.dynamics.hamiltonian
    randomize_weights(hamiltonian, seed=1)
    projections = hamiltonian.h1_derivatives
    names, spaces = projections.get_aux_vars_list(), projections.get_spacelist()
    # standalone copies of the state (derivatives are taken with respect to them)
    state = {}
    for name in ('h', 'S'):
        state[name] = Function(setup.x0_sub[name].function_space(), name=name)
        copy_function_values(setup.x0_sub[name], state[name])
    tests = {}
    for name, space in zip(names, spaces):
        state[name] = Function(space, name=name)
        tests[name] = TestFunction(space)
    coeff = setup.coeff_sub if hamiltonian.has_coeff() else None
    expressions = {}
    projections.compute_dfdx_expressions(state, None, coeff, tests, expressions)
    energy = hamiltonian.learned_density(state, coeff) * hamiltonian.point_space.measure
    for name, variable in (('dB_h', 'h'), ('dB_S', 'S')):
        projected = assemble(expressions[name][1]).dat.data_ro
        variational = assemble(derivative(energy, state[variable], tests[name])).dat.data_ro
        scale = np.max(np.abs(variational))
        assert scale > 0
        assert np.allclose(projected, variational, rtol=0, atol=1e-11 * scale), name


# ---------------------------------------------------------------------------------------------
# moist physics with the learned energy
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize('physics', ['threewayphysics', 'threewaymetric'])
def test_moist_physics_heats_with_the_learned_B_S(physics):
    """The physics sources annihilate (B_S = analytic part + dB_S, −L) and water to round-off; it reads dB_S."""
    cfg = METRIC_CFG if physics == 'threewaymetric' else MOIST_CFG
    parameters = h1_parameters(cfg, block(), physics=physics if physics == 'threewayphysics' else None)
    if physics == 'threewaymetric':
        parameters['threewaymetric']['k_rv'] = 1.0 / 3600.0
    setup = build_model(parameters=parameters)
    model = setup.model
    hamiltonian = model.dynamics.hamiltonian
    randomize_weights(hamiltonian, seed=2)
    assert 'dB_S' in model.get_aux_var_list(terms=[physics])
    assert 'dB_h' not in model.get_aux_var_list(terms=[physics])
    full, full_sub, full_split, xhats = state_with_aux(setup, [physics])
    assert float(np.max(np.abs(full_sub['dB_S'].dat.data_ro))) > 0
    rhs = flat(assemble(model.rhs(full_split, setup.t0, setup.coeff_sub, xhats, terms=[physics])))
    B_S = Function(full_sub['S'].function_space())
    B_S.interpolate(pointwise_B_S(hamiltonian, full_split))
    energy = direction(model, {'S': B_S, 'Qv': -model.dynamics.thermodynamics.latent_energy()})
    water = direction(model, {'Qv': 1.0, 'Qc': 1.0, 'Qr': 1.0})
    for name, f in (('energy', energy), ('water', water)):
        scale = float(np.sum(np.abs(rhs * f)))
        assert scale > 0, name
        assert abs(float(rhs @ f)) <= 1e-11 * scale, (name, float(rhs @ f), scale)


def test_cf_weights_load_on_h1(tmp_path):
    """The same block on CF and H1 has the same network: weights saved on CF load and run on H1."""
    from dimswe.ml.weights import get_weights
    cf = get_parameters(CF_CFG)
    cf['model']['hamiltonian'] = 'mtswe-nn'
    cf['neural_hamiltonian'] = block()
    cf_setup = build_model(parameters=cf)
    values = randomize_weights(cf_setup.model.dynamics.hamiltonian, seed=4)
    path = str(tmp_path / 'energy.npz')
    cf_setup.model.dynamics.hamiltonian.save_weights(path)
    setup = build_model(parameters=h1_parameters(MOIST_CFG, block(weights_file=path)))
    assert np.array_equal(get_weights(setup.model.dynamics.hamiltonian.weights), values)
    x1, x1_sub, _ = setup.model.get_full_var('x1', split_x_and_aux=True)
    setup.timestepper.take_forward_step(x1, x1_sub, setup.x0, setup.t0, setup.dt)
    assert np.all(np.isfinite(flat(x1[0])))


# ---------------------------------------------------------------------------------------------
# gradients and Hessian-vector products
# ---------------------------------------------------------------------------------------------

EPS = list(2.5e-3 * 0.5 ** np.arange(6))


def parameter_point(setup, seed):
    """[residual_scale * 1.05, weights with a random last layer], and the parameter scales."""
    model = setup.model
    rng = np.random.default_rng(seed)
    weights = model.get_numpy_weights() + 0.05 * rng.standard_normal(model.get_weights_size())
    x = np.concatenate([flat(setup.coeff) * 1.05, weights])
    return x, np.abs(x) + 1.0e-2


@pytest.mark.parametrize('energy_part', ['internal', 'potential'])
def test_gradient_in_residual_scale_and_weights(energy_part):
    """Taylor test of the gradient in [residual_scale, weights] on H1."""
    setup = setup_problem(3, obs_steps=[1, 3], parameters=h1_parameters(DRY_CFG, block(energy_part=energy_part)))
    x, scale = parameter_point(setup, 5)
    direction_ = np.random.default_rng(6).standard_normal(x.size)

    def run_test():
        make_problem = lambda: setup.optimizer.reduced_problem(x, opt_type='coeffs', scaling_factors=scale)
        return reduced_taylor_test(make_problem, direction_, eps_list=EPS)

    _, remainders, rates = assert_repeatable(run_test)
    print(remainders, rates)
    assert_taylor_convergence(rates)


def test_hessp_in_residual_scale_and_weights():
    """Taylor test of the HVP against gradient differences on H1, with symmetry."""
    setup = setup_problem(3, obs_steps=[1, 3], parameters=h1_parameters(DRY_CFG, block()))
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
