"""Tests for the learned thermal shallow-water Hamiltonians (TODO-jax-nn.md section 4).

- Configuration, name handling and model wiring (any Firedrake).
- An analytic metriplectic baseline: the initial-state gradient of the metriplectic CF and LP
  models, which the learned Hamiltonians are built on (any Firedrake).
- The learned Hamiltonians (Firedrake main; skipped elsewhere with the reason):
  - the residual architecture starts exactly at the analytic model;
  - the projected B_h, B_S and the flux are the discrete variational derivatives of the discrete
    energy (the learned parts on the point-space measure), which is what keeps energy conserved
    by the brackets;
  - the flux (F or u) never contains a network: the kinetic energy is not learned;
  - the energy statistics (total energy and the modelled energy part);
  - weights files;
  - Taylor tests of the gradient in [residual_scale, weights].
- ICNN densities are convex in (h, S) (JAX only).
"""

from types import SimpleNamespace

import numpy as np
import pytest
import yaml

pytest.importorskip("firedrake")

from firedrake import Function, TestFunction, assemble, derivative  # noqa: E402
from ufl.algorithms.analysis import extract_type  # noqa: E402
from ufl.core.external_operator import ExternalOperator  # noqa: E402

from dimswe.logger import EmptyLogger  # noqa: E402
from dimswe.ml.compat import incompatibility_message, learned_components_problems  # noqa: E402
from dimswe.models import AdvDensH1Model, split_hamiltonian_name  # noqa: E402
from dimswe.neural_hamiltonians import parse_neural_hamiltonian_config  # noqa: E402
from dimswe.numpy_helpers import copy_function_values  # noqa: E402
from dimswe.optimize import create_states, compute_states, taylor_test  # noqa: E402
from dimswe.parameters import get_parameters  # noqa: E402
from dimswe.statistics import AdvDensStatistics  # noqa: E402
from tests.gradient_helpers import (  # noqa: E402
    assert_repeatable,
    assert_taylor_convergence,
    build_model,
    flat,
    reduced_taylor_test,
    setup_problem,
)

_PROBLEMS = learned_components_problems()
needs_learned_components = pytest.mark.skipif(
    bool(_PROBLEMS), reason="learned components unsupported here: "
    + (incompatibility_message(_PROBLEMS) if _PROBLEMS else ""))

BASE_CFGS = {'cf': 'tests/mtswe-cf.cfg', 'lp': 'tests/mtswe-lp.cfg'}
H0, G = 750.0, 9.80616  # DoubleVortex


def write_cfg(tmp_path, bracket='cf', hamiltonian='tswe-nn', block=None, num_steps=3, name=None):
    """Write a metriplectic double-vortex cfg (from tests/mtswe-{cf,lp}.cfg) and return its path.

    Args:
        bracket: 'cf' or 'lp'.
        hamiltonian: model.hamiltonian ('tswe', 'tswe-nn', 'mtswe-nn', ...).
        block: the neural_hamiltonian block (omitted when None).
        num_steps: timestepping.num_steps.
        name: file name (default from the other arguments).
    """
    with open(BASE_CFGS[bracket]) as handle:
        parameters = yaml.safe_load(handle)
    parameters['model']['hamiltonian'] = hamiltonian
    parameters['timestepping']['num_steps'] = num_steps
    if block is not None:
        parameters['neural_hamiltonian'] = dict(block)
    path = tmp_path / (name or f"{hamiltonian}-{bracket}.cfg")
    path.write_text(yaml.safe_dump(parameters), encoding="utf-8")
    return str(path)


def block(**changes):
    """A small neural_hamiltonian block (hidden [8]) with changes."""
    values = {'energy_part': 'internal', 'architecture': 'residual', 'hidden': [8], 'seed': 3,
              'residual_scale': 0.05, 'treat_as_coeffs': True}
    values.update(changes)
    return values


# ---------------------------------------------------------------------------------------------
# Configuration and wiring (any Firedrake)
# ---------------------------------------------------------------------------------------------

def test_hamiltonian_names():
    """'-nn' selects a learned energy for the same variables."""
    assert split_hamiltonian_name('tswe-nn') == ('tswe', True)
    assert split_hamiltonian_name('mtswe-nn') == ('mtswe', True)
    assert split_hamiltonian_name('tswe') == ('tswe', False)


def test_config_defaults_and_reference_scales():
    """Defaults, and H0 and g taken from the initial condition when not given."""
    config = parse_neural_hamiltonian_config({'neural_hamiltonian': {}}, SimpleNamespace(H0=H0, g=G))
    assert (config.energy_part, config.architecture) == ('internal', 'residual')
    assert config.has_coeff and config.is_residual and not config.learns_topography
    assert (config.reference_depth, config.reference_buoyancy) == (H0, G)
    config = parse_neural_hamiltonian_config({'neural_hamiltonian': {
        'energy_part': 'potential', 'architecture': 'icnn', 'reference_depth': 10, 'reference_buoyancy': 1,
        'hidden': [4, 4]}})
    assert config.learns_topography and not config.has_coeff and config.hidden == (4, 4)


@pytest.mark.parametrize("parameters, initcond, match", [
    ({}, None, "needs a 'neural_hamiltonian' block"),
    ({'neural_hamiltonian': {'features': ['h', 'v']}}, SimpleNamespace(H0=H0, g=G), "kinetic energy is never learned"),
    ({'neural_hamiltonian': {'energy_part': 'kinetic'}}, SimpleNamespace(H0=H0, g=G), "energy_part"),
    ({'neural_hamiltonian': {'architecture': 'cnn'}}, SimpleNamespace(H0=H0, g=G), "architecture"),
    ({'neural_hamiltonian': {}}, SimpleNamespace(), "reference_depth is needed"),
    ({'neural_hamiltonian': {'reference_depth': -1.0}}, SimpleNamespace(H0=H0, g=G), "must be positive"),
])
def test_config_errors(parameters, initcond, match):
    """Invalid blocks are rejected before anything is built (no velocity features exist)."""
    with pytest.raises(ValueError, match=match):
        parse_neural_hamiltonian_config(parameters, initcond)


def test_h1_model_rejects_learned_hamiltonian(tmp_path):
    """The H1 model differentiates raw B expressions, which a learned energy cannot provide."""
    with open('tests/tswe_small.cfg') as handle:
        parameters = yaml.safe_load(handle)
    parameters['model']['hamiltonian'] = 'tswe-nn'
    path = tmp_path / 'h1.cfg'
    path.write_text(yaml.safe_dump(parameters), encoding="utf-8")
    with pytest.raises(ValueError, match="metriplectic"):
        AdvDensH1Model(get_parameters(str(path)), EmptyLogger(), has_dynamics_statistics=False)


@pytest.mark.parametrize("bracket", ["cf", "lp"])
def test_metriplectic_initial_state_gradient(tmp_path, bracket):
    """Baseline for the learned Hamiltonians: the analytic metriplectic TSWE initial-state gradient."""
    setup = setup_problem(3, obs_steps=[1, 3], cfg=write_cfg(tmp_path, bracket, hamiltonian='tswe'))
    x0 = flat(setup.x0[0])
    direction = np.random.default_rng(40).standard_normal(x0.size)
    make_problem = lambda: setup.optimizer.reduced_problem(x0 * 1.01, opt_type="ics", coeffs0=None,
                                                           scaling_factors=np.abs(x0) + 1.0)
    _, remainders, rates = assert_repeatable(lambda: taylor_test(make_problem(), direction))
    print(remainders, rates)
    assert_taylor_convergence(rates)


# ---------------------------------------------------------------------------------------------
# Learned Hamiltonians (Firedrake main)
# ---------------------------------------------------------------------------------------------

def randomize_weights(hamiltonian, seed=0, scale=0.3):
    """Give every weight a random value (a residual network then no longer starts at zero)."""
    from dimswe.ml.weights import set_weights
    values = scale * np.random.default_rng(seed).standard_normal(hamiltonian.network.n_params)
    set_weights(hamiltonian.weights, values)
    return values


def standalone_state(setup):
    """Copies of the initial state in separate Functions, and test functions of the aux spaces.

    Returns (state, xhats) dicts for the Hamiltonian's variables and functional derivatives.
    """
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


@needs_learned_components
@pytest.mark.jax
@pytest.mark.parametrize("bracket, energy_part", [("cf", "internal"), ("lp", "potential")])
def test_residual_starts_at_analytic_model(tmp_path, bracket, energy_part):
    """With the zero last layer, the learned model's trajectory equals the analytic one."""
    nsteps = 2
    finals = []
    for hamiltonian, extra in (('tswe', None), ('tswe-nn', block(energy_part=energy_part))):
        setup = build_model(write_cfg(tmp_path, bracket, hamiltonian=hamiltonian, block=extra))
        xns, xn_subs, tns = create_states(setup.model, nsteps)
        compute_states(xns, xn_subs, tns, setup.model, setup.timestepper, nsteps, setup.dt, setup.x0, setup.t0)
        finals.append(flat(xns[nsteps][0]))
    assert np.allclose(finals[1], finals[0], rtol=1e-12, atol=1e-12 * np.max(np.abs(finals[0])))


@needs_learned_components
@pytest.mark.jax
@pytest.mark.parametrize("bracket, energy_part, architecture", [
    ("cf", "internal", "residual"), ("cf", "potential", "mlp"),
    ("lp", "internal", "icnn"), ("lp", "potential", "residual"),
])
def test_projections_are_discrete_variational_derivatives(tmp_path, bracket, energy_part, architecture):
    """The projection right-hand sides equal the derivatives of the discrete total energy.

    For a test function q, rhs_B_h[q] = dH/dh[q] and rhs_B_S[q] = dH/dS[q] (learned parts on the
    point-space measure in both), and the flux rhs is dH/dv (CF) or dH/dm (LP) with no network in
    it: the kinetic energy is analytic.
    """
    extra = block(energy_part=energy_part, architecture=architecture)
    setup = build_model(write_cfg(tmp_path, bracket, block=extra, name="projection.cfg"))
    hamiltonian = setup.model.dynamics.hamiltonian
    randomize_weights(hamiltonian, seed=1, scale=0.1)
    state, xhats = standalone_state(setup)
    coeff = setup.coeff_sub if hamiltonian.has_coeff() else None
    expressions = {}
    hamiltonian.compute_dfdx_expressions(state, None, coeff, xhats, expressions)
    energy = hamiltonian.total_energy_form(state, coeff, setup.model.spaces.dx)

    flux, momentum = ('F', 'v') if bracket == 'cf' else ('u', 'm')
    assert not extract_type(expressions[flux][1], ExternalOperator), "the flux must not depend on the network"
    for aux, variable in ((flux, momentum), ('B_h', 'h'), ('B_S', 'S')):
        projected = assemble(expressions[aux][1]).dat.data_ro
        variational = assemble(derivative(energy, state[variable], xhats[aux])).dat.data_ro
        scale = np.max(np.abs(variational))
        assert scale > 0
        assert np.allclose(projected, variational, rtol=0, atol=1e-11 * scale), aux


@needs_learned_components
@pytest.mark.jax
def test_energy_statistics(tmp_path):
    """Total energy = kinetic + modelled part + S b, and the statistics class records the part."""
    setup = build_model(write_cfg(tmp_path, 'cf', block=block()))
    hamiltonian = setup.model.dynamics.hamiltonian
    randomize_weights(hamiltonian, seed=2, scale=0.1)
    state, coeff, dx = setup.x0_sub, setup.coeff_sub, setup.model.spaces.dx
    assert hamiltonian.energy_statistic_names() == ['internal_energy']
    internal = hamiltonian.energy_statistic_forms(state, coeff, dx)['internal_energy']
    total = assemble(hamiltonian.total_energy_form(state, coeff, dx))
    kinetic = assemble(state['h'] * (state['v'][0] ** 2 + state['v'][1] ** 2) / 2. * dx)
    topographic = assemble(state['S'] * hamiltonian.bottom_topography * dx)
    assert np.isclose(total, kinetic + assemble(internal) + topographic, rtol=1e-12)

    statistics = AdvDensStatistics(setup.model.spaces, hamiltonian, setup.model.dynamics.vars, setup.model.initcond, 2)
    assert 'internal_energy' in statistics.get_statistics_list()
    statistics.create_statistics(state, setup.t0, coeff)
    statistics.compute_statistics(0, 0)
    assert np.isclose(statistics.get_statistics()['total_energy'][0], total, rtol=1e-12)
    assert np.isclose(statistics.get_statistics()['internal_energy'][0], assemble(internal), rtol=1e-12)


@needs_learned_components
@pytest.mark.jax
def test_moist_learned_hamiltonian_builds(tmp_path):
    """mtswe-nn reuses the moist variables with the learned Hamiltonian, and takes a step."""
    setup = build_model(write_cfg(tmp_path, 'lp', hamiltonian='mtswe-nn', block=block()))
    model = setup.model
    assert type(model.dynamics.hamiltonian).__name__ == 'NeuralThermalShallowWater_Hamiltonian_LP'
    assert model.get_network_weight_names() == ['neural_hamiltonian.weights']
    assert model.get_coeff_list()[0] == 'residual_scale'
    x1, x1_sub, _ = model.get_full_var('x1', split_x_and_aux=True)
    setup.timestepper.take_forward_step(x1, x1_sub, setup.x0, setup.t0, setup.dt)
    assert np.all(np.isfinite(flat(x1[0])))


@needs_learned_components
@pytest.mark.jax
def test_weights_file(tmp_path):
    """weights_file loads saved weights instead of the seeded initialization."""
    from dimswe.ml.weights import get_weights
    setup = build_model(write_cfg(tmp_path, 'cf', block=block(), name="save.cfg"))
    values = randomize_weights(setup.model.dynamics.hamiltonian, seed=4)
    path = str(tmp_path / 'energy_weights.npz')
    setup.model.dynamics.hamiltonian.save_weights(path)
    loaded = build_model(write_cfg(tmp_path, 'cf', block=block(weights_file=path), name="load.cfg"))
    assert np.array_equal(get_weights(loaded.model.dynamics.hamiltonian.weights), values)
    with pytest.raises(ValueError):
        build_model(write_cfg(tmp_path, 'cf', block=block(weights_file=path, hidden=[5]), name="wrong.cfg"))


@needs_learned_components
@pytest.mark.jax
@pytest.mark.parametrize("bracket, energy_part, which", [
    ("cf", "internal", "all"), ("lp", "potential", "all"), ("cf", "internal", "weights"),
])
def test_gradient_in_residual_scale_and_weights(tmp_path, bracket, energy_part, which):
    """Taylor test of the gradient in [residual_scale, energy-network weights] (or the weights alone)."""
    setup = setup_problem(3, obs_steps=[1, 3], cfg=write_cfg(tmp_path, bracket, block=block(energy_part=energy_part)))
    model = setup.model
    rng = np.random.default_rng(5)
    # move off the truth: residual_scale up by 5 %, and nonzero last-layer weights
    weights = model.get_numpy_weights() + 0.05 * rng.standard_normal(model.get_weights_size())
    x = np.concatenate([flat(setup.coeff) * 1.05, weights])
    free = np.ones(x.size, dtype=bool)
    if which == "weights":
        free[:model.get_coeff_size()] = False
    scale = np.abs(x) + 1.0e-2
    direction = rng.standard_normal(int(np.count_nonzero(free)))

    # the energy is more nonlinear in the weights than the analytic coefficients are in theirs
    # (LP potential reached rate 2 only from eps ~ 5e-3: 1.64, 1.85, 1.93, ...), so the Taylor
    # sequence starts below the default 1e-2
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
def test_gradient_in_weights_without_coefficients(tmp_path):
    """Network weights as the only parameters (treat_as_coeffs false), as the workflow allows."""
    setup = setup_problem(3, obs_steps=[1, 3], cfg=write_cfg(tmp_path, 'cf', block=block(treat_as_coeffs=False)))
    model = setup.model
    assert not model.has_coeff() and model.get_coeff_size() == 0 and setup.coeff is None
    rng = np.random.default_rng(9)
    x = model.get_numpy_weights() + 0.05 * rng.standard_normal(model.get_weights_size())
    assert model.get_parameter_size() == x.size
    scale = np.abs(x) + 1.0e-2
    direction = rng.standard_normal(x.size)
    eps_list = list(2.5e-3 * 0.5 ** np.arange(6))

    def run_test():
        make_problem = lambda: setup.optimizer.reduced_problem(x, opt_type='coeffs', scaling_factors=scale)
        return reduced_taylor_test(make_problem, direction, eps_list=eps_list)

    _, remainders, rates = assert_repeatable(run_test)
    print(remainders, rates)
    assert_taylor_convergence(rates)


# ---------------------------------------------------------------------------------------------
# Convexity of ICNN energies (JAX only)
# ---------------------------------------------------------------------------------------------

@pytest.mark.jax
@pytest.mark.parametrize("with_topography", [False, True])
def test_icnn_energy_is_convex_in_h_and_S(with_topography):
    """The ICNN density's (h, S) Hessian is positive semidefinite (b is only conditioning)."""
    pytest.importorskip("jax")
    import jax
    from dimswe.ml.energies import LearnedEnergyDensity, energy_network

    network, affine = energy_network('icnn', with_topography, hidden=(8, 8))
    density = LearnedEnergyDensity(network, H0, G, affine_features=affine)
    theta = network.init_params(7)
    rng = np.random.default_rng(8)
    for _ in range(20):
        h = H0 * (1 + 0.2 * rng.standard_normal())
        S = G * h * (1 + 0.2 * rng.standard_normal())
        z = np.array([h, S, 30.0 * rng.standard_normal()][:network.n_inputs])
        hessian = np.asarray(jax.hessian(lambda hs: density(jax.numpy.concatenate([hs, z[2:]]), theta))(z[:2]))
        # nondimensionalize, so the eigenvalues are comparable
        units = np.array([H0, G * H0])
        hessian = hessian * np.outer(units, units) / density.energy_scale
        assert np.min(np.linalg.eigvalsh(hessian)) > -1e-10
