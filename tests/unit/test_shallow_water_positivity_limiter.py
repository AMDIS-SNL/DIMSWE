"""The positivity limiter in the thermal shallow-water models (plans/dg-positivity-limiter-plan.md Phases 2, 4).

The limiter settings are nondimensional, so it only runs on the nondimensional path: these tests convert
the test cfgs with workflows/nondimensionalize_cfg.py (which switches the limiter off, for equivalence
with the dimensional run) and switch it back on.

- Resolution: on the dimensional path 'auto' limits nothing and an explicit list raises; on the
  nondimensional path 'auto' limits the DG tracers (H1) or every density but Eta (CF/LP).
- Validation: RK4 for limited densities, llf as the global switch of CF/LP, h without S, unequal widths.
- CF/LP brackets with limited active and inactive densities conserve energy and mass exactly (random
  states, both active fluxes, both bounds), and leave the unlimited forms unchanged with densities: [].
- Runs: a block tracer on a zero background stays non-negative on the whole cell at every step (the
  initial state included) and keeps its mass, in H1 (dg1limiter + positivitylimiter) and in CF and LP
  (SSPKG64 + positivitylimiter).
- Gradient Taylor tests through the limited CF and LP time steppers (slow), and gradient and Hessian tests with
  the active densities limited (CF, LP) and through the limited H1 tracer transport (slow).

The runs limit only the tracer (fast); with every density limited they are marked slow.
"""
import copy
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('firedrake')

from firedrake import (Function, MixedFunctionSpace, SpatialCoordinate, TestFunction, TestFunctions,  # noqa: E402
                       TrialFunction, assemble, pi, sin, solve)

from dimswe.logger import EmptyLogger  # noqa: E402
from dimswe.meshes import get_mesh_and_spaces  # noqa: E402
from dimswe.models import get_model  # noqa: E402
from dimswe.parameters import get_parameters  # noqa: E402
from dimswe.poisson_brackets import CurlForm_AdvectedQuantities_Bracket, LiePoisson_AdvectedQuantities_Bracket  # noqa: E402
from dimswe.positivity_limiter import BernsteinBound, LimiterConfig, density_degree  # noqa: E402
from dimswe.variables import AdvDensVariables_CF, AdvDensVariables_LP  # noqa: E402
from workflows.nondimensionalize_cfg import convert_parameters  # noqa: E402

BRACKETS = {'cf': (CurlForm_AdvectedQuantities_Bracket, AdvDensVariables_CF),
            'lp': (LiePoisson_AdvectedQuantities_Bracket, AdvDensVariables_LP)}


def nondimensional(cfg, limiter=None):
    """The nondimensional form of a test cfg, with the limiter section limiter (default: on, defaults)."""
    parameters, _ = convert_parameters(get_parameters(cfg))
    parameters['spatial-discretization']['positivity_limiter'] = dict(limiter or {'densities': 'auto'})
    return parameters


def add_block_tracer(parameters, dg):
    """A block tracer (0.1 h in the middle ninth, 0 outside): a DG tracer (H1) or a tracer density (CF/LP)."""
    key = 'dg_tracer' if dg else 'tracer'
    parameters['model'][key + '_names'] = ['T1']
    parameters['initial-conditions'][key + '_init_conds'] = ['block']
    if dg:
        parameters['spatial-discretization']['use_split_form']['T1'] = False


def add_state_limiter(parameters):
    """Append the positivitylimiter step (Euler, one substep) to model.forcing_terms and the LieSplit."""
    timestepping = parameters['timestepping']
    if timestepping['method'] != 'LieSplit':
        timestepping.update({'method': 'LieSplit', 'timestepper_list': [timestepping['method']],
                             'termlist': [['model']], 'subcycle_list': [1]})
    parameters['model']['forcing_terms'] = list(parameters['model']['forcing_terms']) + ['positivitylimiter']
    timestepping['timestepper_list'] = list(timestepping['timestepper_list']) + ['Euler']
    timestepping['termlist'] = list(timestepping['termlist']) + [['positivitylimiter']]
    timestepping['subcycle_list'] = list(timestepping['subcycle_list']) + [1]


def h1_parameters(limiter=None):
    """Nondimensional H1 (mtswe) with a DG block tracer, dg1limiter (SSPRK43) and positivitylimiter."""
    parameters = nondimensional('tests/mtswe-h1.cfg', limiter)
    add_block_tracer(parameters, dg=True)
    add_state_limiter(parameters)
    return parameters


def metriplectic_parameters(cfg, limiter=None, method='SSPKG64'):
    """Nondimensional CF or LP (mtswe) with a block tracer, an SSP model integrator and positivitylimiter."""
    parameters = nondimensional(cfg, limiter)
    add_block_tracer(parameters, dg=False)
    parameters['timestepping']['method'] = method
    add_state_limiter(parameters)
    return parameters


def whole_cell_minima(field, space, spaces):
    """The whole-cell minimum of field on every cell (minimum of its Bernstein coefficients)."""
    bound = BernsteinBound(spaces, density_degree(space), 'q', LimiterConfig())
    hats = {name: TestFunction(V) for name, V in zip(bound.aux_names, bound.aux_spaces)}
    trials = {name: TrialFunction(V) for name, V in zip(bound.aux_names, bound.aux_spaces)}
    equations = bound.aux_expressions(field, hats, trials)
    values = []
    for name, V in zip(bound.aux_names, bound.aux_spaces):
        coefficient = Function(V)
        solve(equations[name][0] == equations[name][1], coefficient)
        values.append(np.array(coefficient.dat.data_ro))
    return np.min(values, axis=0)


def run_states(parameters, nsteps):
    """Build the model, integrate nsteps steps; return (model, list of state dicts)."""
    from dimswe.optimize_common import compute_states, create_states
    from tests.gradient_helpers import build_model
    setup = build_model(parameters=parameters)
    xns, xn_subs, tns = create_states(setup.model, nsteps)
    compute_states(xns, xn_subs, tns, setup.model, setup.timestepper, nsteps, setup.dt, setup.x0, setup.t0)
    return setup.model, xn_subs


# ------------------------------------------------------------------------------------ resolution
def test_dimensional_path_has_no_limiter():
    """Dimensional cfgs: auto limits nothing (RK4 stays allowed); an explicit list raises."""
    for cfg in ('tests/mtswe-cf.cfg', 'tests/mtswe-h1.cfg'):
        parameters = get_parameters(cfg)
        model = get_model(copy.deepcopy(parameters), EmptyLogger(), has_dynamics_statistics=False)
        assert model.initial_state_limiter is None
        parameters['spatial-discretization']['positivity_limiter'] = {'densities': ['Qv']}
        with pytest.raises(ValueError, match='nondimensional'):
            get_model(parameters, EmptyLogger(), has_dynamics_statistics=False)


def test_auto_resolution_and_validation():
    """auto: the DG tracers (H1), every density but Eta (CF/LP); RK4 and the global llf switch are rejected."""
    model = get_model(h1_parameters(), EmptyLogger(), has_dynamics_statistics=False)
    transport = [term for term in model.dynamics.forcing_terms if term.name == 'dg1limiter'][0]
    assert sorted(transport.limited) == ['Qc', 'Qr', 'Qv', 'T1']
    assert model.initial_state_limiter is not None

    parameters = metriplectic_parameters('tests/mtswe-cf.cfg')
    model = get_model(copy.deepcopy(parameters), EmptyLogger(), has_dynamics_statistics=False)
    bracket = model.dynamics.poisson_brackets[0]
    assert sorted(bracket.limited) == ['Qc', 'Qr', 'Qv', 'S', 'T1', 'h']
    state = [term for term in model.dynamics.forcing_terms if term.name == 'positivitylimiter'][0]
    assert sorted(state.densities) == ['Qc', 'Qr', 'Qv', 'T1']        # inactive only
    assert 'h_bern0' in model.get_aux_var_list(terms=['model'])

    rk4 = metriplectic_parameters('tests/mtswe-cf.cfg', method='RK4')
    with pytest.raises(ValueError, match='SSPKG64'):
        get_model(rk4, EmptyLogger(), has_dynamics_statistics=False)
    llf = copy.deepcopy(parameters)
    llf['spatial-discretization']['upwind_switch'] = 'llf'
    with pytest.raises(ValueError, match='llf'):
        get_model(llf, EmptyLogger(), has_dynamics_statistics=False)
    h_only = copy.deepcopy(parameters)
    h_only['spatial-discretization']['positivity_limiter']['densities'] = ['h', 'T1']
    with pytest.raises(ValueError, match='together'):
        get_model(h_only, EmptyLogger(), has_dynamics_statistics=False)
    widths = copy.deepcopy(parameters)
    widths['spatial-discretization']['positivity_limiter']['width'] = {'h': 1e-6, 'S': 1e-5}
    with pytest.raises(ValueError, match='one width'):
        get_model(widths, EmptyLogger(), has_dynamics_statistics=False)


# ------------------------------------------------------------------------------- bracket identities
def bracket_setup(bracket_name, simplicial, limiter):
    """A nondimensional CF/LP bracket (h, S active, T inactive), a random state with consistent bound aux."""
    parameters = {'nondimensional': True,
                  'mesh': {'type': 'rectangle-periodic', 'nx': 4, 'ny': 4, 'simplicial_cells': simplicial, 'dim': 2},
                  'spatial-discretization': {'family': 'P-' if simplicial else 'Q', 'order': 2, 'lump_mass': False,
                                             'alpha_s': 1.0, 'upwind_v': True, 'upwind_switch': 'tanh',
                                             'upwind_width': 0.5, 'positivity_limiter': limiter}}
    domain = SimpleNamespace(Lx=1.0, Ly=1.0, Lz=1.0, xc=0.5, yc=0.5, zc=0.5)
    mesh, spaces = get_mesh_and_spaces(parameters, domain)
    bracket_cls, vars_cls = BRACKETS[bracket_name]
    variables = vars_cls(spaces, ['h', 'S'], ['T'], 2)
    variables.get_total_density_expr = lambda xvars: xvars['h']
    bracket = bracket_cls(spaces, variables, parameters)
    X = SpatialCoordinate(mesh)
    bracket.initialize({'coriolis': 1.0 + 0.5 * sin(2 * pi * X[0])})
    rng = np.random.default_rng(31)
    xvars = {}
    for name, V in zip(variables.varlist, variables.spacelist):
        f = Function(V)
        # densities of order 1 that dip below zero in places, so the limiter acts
        f.dat.data[:] = (1.0 if name == 'h' else 0.3) + (0.1 if name == 'h' else 0.5) * rng.standard_normal(f.dat.data.shape)
        xvars[name] = f
    for name, V in zip(variables.dhdx_var_list, variables.dfdx_spacelist()):
        f = Function(V)
        f.dat.data[:] = rng.standard_normal(f.dat.data.shape)
        xvars[name] = f
    for name, bound in bracket.bounds.items():
        hats = {n: TestFunction(W) for n, W in zip(bound.aux_names, bound.aux_spaces)}
        trials = {n: TrialFunction(W) for n, W in zip(bound.aux_names, bound.aux_spaces)}
        equations = bound.aux_expressions(xvars[name], hats, trials)
        for aux_name, W in zip(bound.aux_names, bound.aux_spaces):
            xvars[aux_name] = Function(W)
            solve(equations[aux_name][0] == equations[aux_name][1], xvars[aux_name])
    return bracket, variables, spaces, xvars


ENERGY_CASES = [(bracket, simplicial, bound, active_flux) for bracket in ('cf', 'lp') for simplicial in (False, True)
                for bound in ('bernstein', 'zhang-shu') for active_flux in ('smooth', 'sign')
                if not (simplicial and bound == 'zhang-shu')]


@pytest.mark.parametrize('case', ENERGY_CASES, ids=lambda c: '-'.join(str(v) for v in c))
def test_limited_brackets_conserve_energy_and_mass(case):
    """<dH/dx, rhs> = 0 and the mass of h is conserved with limited active and inactive densities."""
    bracket_name, simplicial, bound, active_flux = case
    limiter = {'densities': 'auto', 'bound': bound, 'width': 0.05, 'active_flux': active_flux}
    bracket, variables, spaces, xvars = bracket_setup(bracket_name, simplicial, limiter)
    assert bracket.limited == ['h', 'S', 'T']
    momentum = variables.momentum
    energy_tests = {name: Function(V) for name, V in zip(variables.varlist, variables.spacelist)}
    energy_tests[momentum.name] = xvars[momentum.dfdx_name]
    for name, dfdx in zip(variables.advected_quantity_names, variables.dhdx_var_list[1:]):
        energy_tests[name] = xvars[dfdx]
    mass_tests = {name: Function(V) for name, V in zip(variables.varlist, variables.spacelist)}
    mass_tests['h'] = Function(spaces.DG).assign(1.0)
    mass_tests['T'] = Function(spaces.DG).assign(1.0)
    scale = abs(assemble(bracket.rhs(xvars, None, None, {**energy_tests, momentum.name: xvars[momentum.name]})))
    assert scale > 1e-6
    assert abs(assemble(bracket.rhs(xvars, None, None, energy_tests))) < 1e-11 * scale
    assert abs(assemble(bracket.rhs(xvars, None, None, mass_tests))) < 1e-12 * scale


@pytest.mark.parametrize('bracket_name', ['cf', 'lp'])
def test_unlimited_bracket_is_unchanged(bracket_name):
    """densities: [] on the nondimensional path assembles the same vector as the dimensional bracket."""
    bracket, variables, spaces, xvars = bracket_setup(bracket_name, False, {'densities': []})
    assert bracket.limited == [] and bracket.get_aux_vars_list() == []
    xhats = dict(zip(variables.varlist, TestFunctions(MixedFunctionSpace(variables.spacelist))))
    reference_parameters = {'mesh': {'dim': 2}, 'spatial-discretization': {
        'alpha_s': 1.0, 'upwind_v': True, 'upwind_switch': 'tanh', 'upwind_width': 0.5}}
    reference = BRACKETS[bracket_name][0](spaces, variables, reference_parameters)
    if reference.has_coriolis:
        reference.coriolis.assign(bracket.coriolis)
    new = assemble(bracket.rhs(xvars, None, None, xhats)).dat.data_ro
    old = assemble(reference.rhs(xvars, None, None, xhats)).dat.data_ro
    for a, b in zip(new, old):
        assert np.array_equal(a, b)


# ------------------------------------------------------------------------------------------ runs
def check_block_tracer(model, states, name='T1'):
    """The tracer's whole-cell minimum is >= 0 (round-off) at every step, and its mass is conserved."""
    spaces = model.spaces
    variables = model.dynamics.variableset if hasattr(model.dynamics, 'variableset') else model.dynamics.vars
    space = variables.get_spacelist()[variables.get_varlist().index(name)]
    scale = np.max(np.abs(states[0][name].dat.data_ro))
    assert scale > 0
    masses = []
    for step, state in enumerate(states):
        minimum = np.min(whole_cell_minima(state[name], space, spaces))
        assert minimum >= -1e-12 * scale, (step, minimum, scale)
        masses.append(assemble(state[name] * spaces.dx))
    np.testing.assert_allclose(masses, masses[0], rtol=1e-10)


# Limiting only the tracer keeps the forms small (each limited density adds M bound aux to every stage solve
# and to the compiled kernels); the runs with every density limited ('auto') are marked slow.
RUN_LIMITERS = [pytest.param({'densities': ['T1']}, id='tracer'),
                pytest.param({'densities': 'auto'}, id='auto', marks=pytest.mark.slow)]


@pytest.mark.parametrize('limiter', RUN_LIMITERS)
def test_h1_block_tracer_stays_positive(limiter):
    """H1: dg1limiter (SSPRK43, LLF on Lambda(q)) and positivitylimiter keep the DG block tracer >= 0."""
    model, states = run_states(h1_parameters(limiter), 2)
    check_block_tracer(model, states)
    if limiter['densities'] == 'auto':
        for name in ('Qc', 'Qr'):
            assert np.min(states[-1][name].dat.data_ro) >= -1e-12


@pytest.mark.parametrize('limiter', RUN_LIMITERS)
@pytest.mark.parametrize('cfg', ['tests/mtswe-cf.cfg', 'tests/mtswe-lp.cfg'])
def test_metriplectic_block_tracer_stays_positive(cfg, limiter):
    """CF and LP: SSPKG64 with the limited bracket and positivitylimiter keep the block tracer >= 0."""
    model, states = run_states(metriplectic_parameters(cfg, limiter), 2)
    check_block_tracer(model, states)


# ------------------------------------------------------------------------------------ derivatives
@pytest.mark.slow
@pytest.mark.parametrize('cfg', ['tests/mtswe-cf.cfg', 'tests/mtswe-lp.cfg'])
def test_gradient_taylor_through_limited_brackets(cfg):
    """The adjoint gradient with respect to the initial state, through the limited CF/LP time steppers."""
    from dimswe.optimize_common import taylor_test
    from tests.gradient_helpers import assert_taylor_convergence, flat, setup_problem
    parameters = metriplectic_parameters(cfg, limiter={'densities': ['T1'], 'width': 0.05})
    setup = setup_problem(2, parameters=parameters)
    x0 = flat(setup.x0[0])
    problem = setup.optimizer.reduced_problem(x0, opt_type='ics', coeffs0=None, scaling_factors=np.abs(x0) + 1.0)
    direction = np.random.default_rng(17).standard_normal(x0.size)
    _, remainders, rates = taylor_test(problem, direction)
    print(cfg, remainders, rates)
    assert_taylor_convergence(rates)


# At larger steps the smooth max is pre-asymptotic (see test_positivity_limiter_derivatives.HESSP_EPS).
DERIVATIVE_EPS = list(2.5e-3 * 0.5 ** np.arange(0, 6))


def derivative_parameters(case):
    """Cases whose derivatives pass through every kind of limited density.

    cf, lp: the active densities h and S are limited (Lambda in the transport and the diamond terms). h1: the DG
    tracer of dg1limiter and the positivitylimiter step. Every integrator is forward Euler: each stage has its own
    second-order forms, and with two stages the release Firedrake took over an hour to compile them. The coupling of
    the stages is tested with advection (test_positivity_limiter_derivatives.py).

    The Taylor test needs a smooth model besides the limiter. So the model is dry (the H1 mtswe model has a kink
    within reach of the perturbations, also without the limiter), and the upwind width is large (the cfgs' width is 1e-4
    in model units, far below the perturbations).
    """
    if case == 'h1':
        parameters = h1_parameters({'densities': ['T1'], 'width': 0.05})
        timestepping = parameters['timestepping']
        timestepping['timestepper_list'] = ['Euler'] * len(timestepping['timestepper_list'])
        timestepping['subcycle_list'] = [1] * len(timestepping['subcycle_list'])
    else:
        parameters = nondimensional('tests/mtswe-' + case + '.cfg', {'densities': 'auto', 'width': 0.2})
        parameters['timestepping']['method'] = 'Euler'
    parameters['model']['hamiltonian'] = 'tswe'
    parameters['spatial-discretization']['upwind_width'] = 0.5
    return parameters


@pytest.mark.slow
@pytest.mark.parametrize('case', ['cf', 'lp', 'h1'])
def test_gradient_and_hessp_with_limited_densities(case):
    """Gradient and Hessian-vector product with respect to the initial state, through the limited time steppers."""
    from dimswe.optimize_common import taylor_test
    from tests.gradient_helpers import assert_taylor_convergence, flat, reduced_hessian_taylor_test, setup_problem
    setup = setup_problem(1, parameters=derivative_parameters(case))
    dynamics = setup.model.dynamics
    if case == 'h1':
        assert [term.limited for term in dynamics.forcing_terms if term.name == 'dg1limiter'] == [['T1']]
    else:
        assert sorted(dynamics.poisson_brackets[0].limited) == ['S', 'h']
    x0 = flat(setup.x0[0])
    # away from the truth (where the loss has no first-order part), with within-cell noise so that the limiter acts
    point = x0 + 0.05 * np.random.default_rng(3).standard_normal(x0.size)

    def make_problem():
        """A fresh reduced problem at the noisy point."""
        return setup.optimizer.reduced_problem(point, opt_type='ics', coeffs0=None, scaling_factors=np.abs(x0) + 0.1)
    direction = np.random.default_rng(23).standard_normal(x0.size)
    _, remainders, rates = taylor_test(make_problem(), direction, eps_list=DERIVATIVE_EPS)
    print(case, 'gradient', remainders, rates)
    assert_taylor_convergence(rates)
    _, remainders, rates, change = reduced_hessian_taylor_test(make_problem, direction, eps_list=DERIVATIVE_EPS)
    print(case, 'hessp', remainders, rates)
    assert_taylor_convergence(rates, remainders=remainders, change=change)
