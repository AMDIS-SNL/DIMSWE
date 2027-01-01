"""The metric bracket ``hyperthermoviscousmetric`` (dimswe.hyperthermoviscous): fourth-order viscosity and conduction on CF, LP and H1.

- structure at a rough state, with the aux variables solved as the dynamics solves them: energy and (LP) momentum to round-off, no tendency of depth
  and water, entropy production positive in both processes and equal to its forms (both thermodynamic forms, triangles, walls);
- the operator alone converges at full order, for rotational and divergent flow; the nonlinear tendencies converge to the strong form;
- a lake over topography stays at rest with the viscosity;
- the stage step: energy, and cheap inverses of the auxiliary mass matrix; the statistics; next to thermoviscousmetric on H1;
- the largest eigenvalues behind the time-step rule, and its warning;
- learnable coefficients: gradients and a Hessian-vector product; learned strengths (Firedrake main): structure, starting point, gradient;
- configuration errors.
"""
import numpy as np
import pytest

pytest.importorskip('firedrake')

import scipy.linalg  # noqa: E402
from firedrake import (Function, MixedFunctionSpace, SpatialCoordinate, TestFunction, TestFunctions, TrialFunction, TrialFunctions,  # noqa: E402
                       as_vector, assemble, cos, div, dx, grad, inner, pi, sin, solve)

from dimswe.hyperthermoviscous import (HYPERTHERMOVISCOUSMETRIC, hyperdiffusive_constants, parse_hyperthermoviscous_config)  # noqa: E402
from dimswe.logger import EmptyLogger  # noqa: E402
from dimswe.ml.compat import incompatibility_message, learned_components_problems  # noqa: E402
from dimswe.models import get_model  # noqa: E402
from tests.dissipative_helpers import matrix  # noqa: E402
from tests.gradient_helpers import (assert_repeatable, assert_taylor_convergence, build_model, flat, hessian_taylor_test,  # noqa: E402
                                    reduced_taylor_test, setup_problem)
from tests.moist_helpers import LU, direction, physics_integrator, solve_dependent_aux, state_with_aux  # noqa: E402
from tests.unit import test_thermoviscous_metric as second_order  # noqa: E402
from tests.unit.test_thermoviscous_metric import SmoothState, assert_annihilated, fill_lake, fill_rough, fill_smooth  # noqa: E402
from tests.unit.test_walls_lp_h1 import walled  # noqa: E402

TERMS = [HYPERTHERMOVISCOUSMETRIC]
#: strengths as they are used, with some extra damping of the divergence
BLOCK = {'c_nu4': 0.02, 'c_kappa4': 0.01, 'divergence': 0.5}

_PROBLEMS = learned_components_problems()
needs_networks = pytest.mark.skipif(bool(_PROBLEMS), reason='learned components unsupported here: '
                                    + (incompatibility_message(_PROBLEMS) if _PROBLEMS else ''))


def parameters_for(bracket='lp', form='S', moist=True, n=6, family='Q', order=None, only_stage=False, **block):
    """The cfg of the thermoviscous tests with hyperthermoviscousmetric as its only metric bracket.

    Args:
        bracket: 'lp', 'cf' or 'h1' (order 3 with lumped mass on squares).
        form: 'S' or 'Eta'.
        moist: ``mtswe`` instead of ``tswe``.
        n: cells per direction.
        family: 'Q', 'P-' or 'P+'.
        order: another order than that of the helper.
        only_stage: leave the 'model' stage out.
        block: the bracket's block (default BLOCK).
    """
    parameters = second_order.parameters_for(bracket, form, moist, n=n, family=family)
    parameters['model']['metric_bracket'] = HYPERTHERMOVISCOUSMETRIC
    parameters.pop(second_order.THERMOVISCOUSMETRIC)
    parameters[HYPERTHERMOVISCOUSMETRIC] = block or dict(BLOCK)
    parameters['timestepping'].update(termlist=[['model'], TERMS], timestepper_list=['SSPKG64', 'SSPRK33'], subcycle_list=[1, 1])
    if only_stage:
        parameters['timestepping'].update(termlist=[TERMS], timestepper_list=['SSPRK33'], subcycle_list=[1])
    if order is not None:
        parameters['spatial-discretization']['order'] = order
    return parameters


def metric_term(model):
    """The model's bracket: a metric bracket on CF and LP, a forcing term on H1."""
    terms = getattr(model.dynamics, 'metric_brackets', None) or model.dynamics.forcing_terms
    return next(term for term in terms if term.name == HYPERTHERMOVISCOUSMETRIC)


def assembled(setup, form='S', fill=fill_rough, bcs=()):
    """(rhs vector, state and aux Functions, their split components with the bracket's own variables) of the bracket at a state."""
    _, full_sub, full_split, xhats = state_with_aux(setup, TERMS, form, fill, bcs)
    model = setup.model
    full_split = {**full_split, **solve_dependent_aux(model, full_split, setup.t0, setup.coeff_sub, TERMS)}
    return flat(assemble(model.rhs(full_split, setup.t0, setup.coeff_sub, xhats, terms=TERMS))), full_sub, full_split


def functional_derivatives(model, state, form):
    """The discrete derivatives of the energy and of the entropy in the velocity and the thermodynamic density, as vectors of the state space."""
    dynamics = model.dynamics
    if not hasattr(dynamics, 'vars'):  # H1: B_S is pointwise, and a member of the S space
        B_S = Function(state['S'].function_space()).interpolate(state['h'] / 2 + dynamics.hamiltonian.bottom_topography)
        return direction(model, {'v': state['F_v'], 'S': B_S}), direction(model, {'S': state['dSdS']})
    momentum = dynamics.vars.momentum
    energy = {momentum.name: state[momentum.dfdx_name], form: state['B_' + form]}
    return direction(model, energy), direction(model, {form: state['dSdS'] if form == 'S' else 1.0})


def check_structure(setup, bracket, form):
    """Energy, momentum, depth, water and the entropy production of the bracket at a rough state."""
    model, metric = setup.model, metric_term(setup.model)
    rhs, state, split_ = assembled(setup, form)
    energy, entropy = functional_derivatives(model, state, form)
    assert_annihilated(rhs, energy, 'energy')
    if bracket == 'lp':
        for component in (0, 1):
            uniform, uniform_sub, _ = model.get_x_var('uniform')
            uniform_sub['m'].dat.data[:, component] = 1.0
            assert_annihilated(rhs, flat(uniform), 'momentum')
    for name in set(model.get_x_var_list()) - {'v', 'm', form}:
        assert np.all(rhs[direction(model, {name: 1.0}) != 0] == 0), name
    production = {name: float(assemble(value)) for name, value in metric.entropy_production_forms(split_, setup.coeff_sub).items()}
    print(bracket, form, production)
    assert set(production) == set(metric.production_processes()) == {'hyperviscosity', 'hyperconduction'}
    assert min(production.values()) > 0
    assert -float(rhs @ entropy) == pytest.approx(sum(production.values()), rel=1e-9)


# ------------------------------------------------------------------------------------------ structure
@pytest.mark.parametrize('bracket, form, moist, family', [
    ('lp', 'S', True, 'Q'), ('cf', 'S', True, 'Q'), ('h1', 'S', True, 'Q'), ('lp', 'Eta', True, 'Q'), ('cf', 'Eta', False, 'Q'), ('h1', 'S', False, 'P-'),
    ('lp', 'S', False, 'P-'), ('cf', 'S', False, 'P+'), pytest.param('cf', 'Eta', True, 'P-', marks=pytest.mark.slow),
    pytest.param('lp', 'Eta', False, 'P+', marks=pytest.mark.slow)])
def test_energy_is_exact_and_entropy_grows(bracket, form, moist, family):
    """``(H, ·) = 0`` and momentum to round-off, ``(S, S) > 0`` in both processes and equal to the forms; depth and water do not change."""
    check_structure(build_model(parameters=parameters_for(bracket, form, moist, family=family)), bracket, form)


@pytest.mark.parametrize('kind', ['cf', 'lp', 'h1'])
def test_walls_keep_energy_exact(kind):
    """Between two walls. The rows of the essential condition carry no energy."""
    parameters = walled(kind, nu=1e-3)
    parameters['model']['metric_bracket'] = HYPERTHERMOVISCOUSMETRIC
    parameters[HYPERTHERMOVISCOUSMETRIC] = dict(BLOCK)
    parameters['timestepping']['termlist'] = [['model'], TERMS]
    setup = build_model(parameters=parameters)
    model = setup.model
    rhs, state, split_ = assembled(setup, bcs=model.get_essential_aux_bcs())
    energy, entropy = functional_derivatives(model, state, 'S')
    free, _, _ = model.get_x_var('free')
    for part in free.subfunctions:
        part.dat.data[...] = 1.0
    for bc in model.get_essential_bcs():
        bc.zero(free)
    rhs = rhs * flat(free)
    assert_annihilated(rhs, energy, 'energy with walls')
    production = sum(float(assemble(value)) for value in metric_term(model).entropy_production_forms(split_, {}).values())
    assert 0 < production == pytest.approx(-float(rhs @ entropy), rel=1e-9)


@pytest.mark.parametrize('kind', ['lp', 'cf', 'h1'])
def test_viscosity_leaves_a_lake_at_rest(kind):
    """Without velocity there is no tendency, whatever the depth and the topography are; conduction moves the lake (its temperature contains the depth)."""
    for block, moves in (({'c_nu4': 0.02}, False), ({'c_kappa4': 0.02}, True)):
        rhs, *_ = assembled(build_model(parameters=parameters_for(kind, moist=False, **block)), fill=fill_lake)
        assert (np.abs(rhs).max() > 1e-12) == moves, (block, np.abs(rhs).max())


# ------------------------------------------------------------------------------------------ accuracy
@pytest.mark.parametrize('bracket, family, order', [('lp', 'Q', 2), ('cf', 'Q', 2), ('h1', 'Q', 3), ('cf', 'Q', 3), ('lp', 'P-', 2), ('cf', 'P-', 2), ('cf', 'P+', 3),
                                                    ('h1', 'P-', 2)])
def test_the_operator_has_full_order(bracket, family, order):
    """``u + τ A u = f`` for the velocity and a scalar, with the bracket's forms at uniform weights, against exact solutions.

    With the divergence weight β the exact operator multiplies rotational waves by ``k⁴`` and divergent ones by ``(1 + β)² k⁴``. (The tendency of a projected
    field does not converge at order 2, because its high modes are damped at once. The solution does.)
    """
    tau, beta, errors = 1e-3, 0.5, []
    # linear functions on triangles need finer meshes for their rate
    for n in (12, 24) if family != 'Q' and bracket != 'h1' else (6, 12):
        setup = build_model(parameters=parameters_for(bracket, moist=False, n=n, family=family, order=order, c_nu4=0.02, c_kappa4=0.02, divergence=beta))
        model, metric = setup.model, metric_term(setup.model)
        spaces = dict(zip(model.get_x_var_list(), model.get_x_spaces()))
        x, y = SpatialCoordinate(model.mesh)
        phase, k4 = (2 * pi * x, 2 * pi * y), (8 * pi ** 2) ** 2
        potential = sin(phase[0]) * cos(phase[1])
        rotational, divergent = as_vector([-potential.dx(1), potential.dx(0)]) / (2 * pi), grad(cos(phase[0] - phase[1])) / (2 * pi)
        row = []
        for space, form, exact, source in (
                (spaces['m' if bracket == 'lp' else 'v'], lambda a, b: metric._velocity_form(a, b, {}),
                 rotational + divergent, (1 + tau * k4) * rotational + (1 + tau * (1 + beta) ** 2 * k4) * divergent),
                (spaces['S'], metric._heat_form, potential, (1 + tau * k4) * potential)):
            mixed = MixedFunctionSpace([space, space])
            (u, Y), (z, Z), solution = TrialFunctions(mixed), TestFunctions(mixed), Function(mixed)
            left = inner(z, u) * dx - tau * form(Y, z) + inner(Z, Y) * metric.measures.dx + form(Z, u)
            solve(left == inner(z, source) * dx(degree=10), solution, solver_parameters={'ksp_type': 'preonly', 'pc_type': 'lu', 'mat_type': 'aij'})
            difference = solution.subfunctions[0] - exact
            row.append(float(assemble(inner(difference, difference) * dx(degree=10))) ** 0.5)
        errors.append(row)
    rates = np.log2(np.array(errors[0]) / np.array(errors[1]))
    # the degree of the complete polynomials, plus 1: the BDM velocity of family P+ has one more than its densities
    expected = np.array([order if bracket != 'h1' else order + 1] * 2) - np.array([0, family == 'P+'])
    print(bracket, family, order, errors, rates)
    assert np.all(rates > expected - 0.2)


@pytest.mark.parametrize('bracket, form', [('lp', 'S'), ('h1', 'S'), ('cf', 'Eta')])
def test_tendencies_converge_to_the_strong_form(bracket, form):
    """``∂t m = −ν₄ L(h L u)`` and ``B_S ∂t S = ν₄ h |L u|² + κ₄ Δ(W Δ(1/T))`` with ``L = Δ + β ∇(∇·)``, tested with smooth functions at order 3."""
    block, errors = {'c_nu4': 1e-4, 'c_kappa4': 1e-4, 'divergence': 0.5, 'exponent': 0.0}, []
    names = ['m' if bracket == 'lp' else 'v', form]

    def laplacian(u):
        """``L u``."""
        return div(grad(u)) + block['divergence'] * grad(div(u))

    for n in (5, 10):
        setup = build_model(parameters=parameters_for(bracket, form, n=n, order=3, **block))
        model = setup.model
        rhs, *_ = assembled(setup, form, fill_smooth)
        state = SmoothState(model.mesh, model.dynamics.thermodynamics.entropy)
        entropy, h, varpi = state.entropy, state.h, state.varpi
        eta_theta, Lu = entropy.eta_theta(state.theta), laplacian(state.u)
        weight = h * varpi ** 2 / (-entropy.eta_thetatheta(state.theta))
        exact = {'m': -block['c_nu4'] * laplacian(h * Lu),
                 'S': (block['c_nu4'] * h * inner(Lu, Lu) + block['c_kappa4'] * div(grad(weight * div(grad(eta_theta / varpi))))) / varpi}
        exact.update(v=exact['m'] / h, Eta=eta_theta * exact['S'])
        x, y = (2 * pi * X for X in SpatialCoordinate(model.mesh))
        scalar, row = cos(x + 0.3) * sin(y - 0.4) + 0.4 * cos(y + 0.2) + 0.3 * sin(x), []
        for name in names:
            smooth = as_vector([scalar, sin(x - 0.5) + 0.7 * cos(x + y + 0.1)]) if name in 'mv' else scalar
            test, test_sub, _ = model.get_x_var('test')
            test_sub[name].project(smooth, solver_parameters={'ksp_type': 'preonly', 'pc_type': 'lu'})
            value, size = (float(assemble(expression * dx(degree=12))) for expression in (inner(smooth, exact[name]), abs(inner(smooth, exact[name]))))
            row.append(abs(-float(rhs @ flat(test)) - value) / size)
        errors.append(row)
    errors = np.array(errors)
    print(bracket, form, errors)
    assert np.all(errors[1] < 0.1)
    assert np.log2(np.linalg.norm(errors[0]) / np.linalg.norm(errors[1])) > 1.5


# ------------------------------------------------------------------------------------------ stage, statistics, other brackets
@pytest.mark.parametrize('bracket', ['lp', 'cf', 'h1'])
def test_a_stage_step(bracket):
    """Conduction conserves the energy, which is linear in S, to round-off in a step of the stage. The auxiliary mass matrix is
    constant and diagonal on squares, so its solve is a division."""
    setup = build_model(parameters=parameters_for(bracket, **BLOCK))
    model = setup.model
    integrator = physics_integrator(setup.timestepper, HYPERTHERMOVISCOUSMETRIC)
    state, state_sub, _ = model.get_x_var('state')
    fill_smooth(model, state_sub, 'S')
    for part in ('v', 'm'):
        if part in state_sub:
            state_sub[part].assign(0.0)
    x1, x1_sub, _ = model.get_full_var('x1', split_x_and_aux=True)
    integrator.take_forward_step(x1, x1_sub, [state, setup.x0[1]], setup.t0, setup.dt)
    varpi, change = state_sub['h'] / 2. + model.dynamics.hamiltonian.bottom_topography, x1_sub['S'] - state_sub['S']
    exchanged = float(assemble(varpi * abs(change) * model.spaces.dx))
    assert exchanged > 1e-9
    assert abs(float(assemble(varpi * change * model.spaces.dx))) < 1e-10 * exchanged
    method = integrator.dependentsolvers[0].mass_solver.method
    print(bracket, method)
    assert method == 'diagonal'


@pytest.mark.parametrize('bracket', ['cf', 'h1'])
def test_statistics_record_the_production_by_process(bracket):
    """The statistics equal the bracket's production at the state, in total and by process."""
    setup = build_model(parameters=parameters_for(bracket))
    rhs, full_sub, _ = assembled(setup)
    _, entropy = functional_derivatives(setup.model, full_sub, 'S')
    model = get_model(setup.parameters, EmptyLogger(), has_dynamics_statistics=True, mesh=setup.model.mesh)
    state, state_sub, _ = model.get_x_var('state')
    for name, sub in state_sub.items():
        sub.dat.data[:] = full_sub[name].dat.data_ro
    model.dynamics.hamiltonian.bottom_topography.assign(setup.model.dynamics.hamiltonian.bottom_topography)
    model.create_statistics(state_sub, model.get_t_var(), {})
    model.compute_statistics(0, 0)
    values = {name: float(array[0]) for name, array in model.get_statistics().items()}
    parts = [values['entropy_production_' + process] for process in ('hyperviscosity', 'hyperconduction')]
    assert min(parts) > 0 and values['entropy_production'] == pytest.approx(sum(parts), rel=1e-12)
    assert values['entropy_production'] == pytest.approx(-float(rhs @ entropy), rel=1e-8)
    assert values['dSdS_min'] > 0


def test_h1_shares_aux_variables_with_the_second_order_bracket():
    """With both brackets F_v and dSdS exist once, and the tendencies of this one do not change."""
    alone = build_model(parameters=parameters_for('h1'))
    parameters = parameters_for('h1')
    parameters['model']['metric_bracket'] = [second_order.THERMOVISCOUSMETRIC, HYPERTHERMOVISCOUSMETRIC]
    parameters[second_order.THERMOVISCOUSMETRIC] = {'nu': 1e-4, 'kappa': 1e-4}
    parameters['timestepping'].update(termlist=[second_order.TERMS, TERMS], timestepper_list=['SSPRK33', 'SSPRK33'])
    both = build_model(parameters=parameters)
    assert sorted(both.model.dynamics.auxvarlist) == ['B_h', 'F', 'F_v', 'dSdS']
    np.testing.assert_allclose(assembled(both)[0], assembled(alone)[0], rtol=0, atol=1e-14)


# ------------------------------------------------------------------------------------------ time step
@pytest.mark.parametrize('bracket, family, order, lumped', [
    ('lp', 'Q', 2, False), ('cf', 'Q', 2, False), ('h1', 'Q', 2, True), ('h1', 'Q', 3, True), ('h1', 'Q', 2, False), ('h1', 'Q', 3, False),
    ('lp', 'P-', 2, False), ('cf', 'P-', 2, False), ('cf', 'P+', 3, False), ('h1', 'P-', 2, False),
    pytest.param('lp', 'Q', 3, False, marks=pytest.mark.slow), pytest.param('cf', 'Q', 3, False, marks=pytest.mark.slow)])
@pytest.mark.parametrize('divergence', [0.0, 1.0, 2.0])
def test_time_step_constants_are_the_largest_eigenvalues(bracket, family, order, lumped, divergence):
    """``λ_max Δx⁴`` of the fourth-order operators on a uniform mesh, against hyperdiffusive_constants: 2 % for the heat and for ``divergence`` 0 and 1,
    a bound above. On triangles they are bounds for two ways to cut the squares, of which this is one, and within a factor of 2."""
    n = 4
    parameters = parameters_for(bracket, moist=False, n=n, family=family, order=order, c_nu4=0.02, c_kappa4=0.02, divergence=divergence)
    parameters['spatial-discretization']['lump_mass'] = lumped
    model = build_model(parameters=parameters).model
    metric, spaces = metric_term(model), dict(zip(model.get_x_var_list(), model.get_x_spaces()))
    found = []
    for space, form in ((spaces['m' if bracket == 'lp' else 'v'], lambda a, b: metric._velocity_form(a, b, {})), (spaces['S'], metric._heat_form)):
        B = matrix(form(TestFunction(space), TrialFunction(space)))
        inner_mass = matrix(inner(TestFunction(space), TrialFunction(space)) * metric.measures.dx)
        mass = matrix(inner(TestFunction(space), TrialFunction(space)) * model.spaces.dx)
        operator = B.T @ np.linalg.solve(inner_mass, B)
        found.append(scipy.linalg.eigh((operator + operator.T) / 2, mass, eigvals_only=True)[-1] / n ** 4)
    expected = hyperdiffusive_constants(metric.stiffness_key, metric.degree, divergence)
    print(bracket, family, order, lumped, divergence, found, expected)
    for value, bound, sharp in zip(found, expected, (divergence <= 1, True)):
        assert value <= bound * (1 + 1e-9)
        if family != 'Q':
            assert value > 0.5 * bound
        elif sharp:
            assert value == pytest.approx(bound, rel=0.02)


def test_time_step_beyond_the_limit_warns():
    """The model warns, and says how many substeps the stage needs."""
    with pytest.warns(UserWarning, match='too large for the fourth-order terms.*substeps'):
        model = get_model(parameters_for('lp', c_nu4=5.0), EmptyLogger(), has_dynamics_statistics=False)
    metric = metric_term(model)
    assert metric.time_step.ratio > 1 and any('dt_sub lambda_max' in line for line in model.term_reports())
    assert any('nu4 = ' in line and 'node spacing 0.0833' in line for line in model.term_reports())


# ------------------------------------------------------------------------------------------ learnable parameters
@pytest.mark.parametrize('bracket, form', [('lp', 'S'), ('h1', 'S'), pytest.param('cf', 'Eta', marks=pytest.mark.slow)])
def test_gradient_in_the_coefficients(bracket, form):
    """Taylor test of the gradient in all four coefficients, through three steps of the stage."""
    parameters = parameters_for(bracket, form, only_stage=True, treat_as_coeffs=True, coeffs=['c_nu4', 'c_kappa4', 'divergence', 'exponent'], **BLOCK)
    setup = setup_problem(3, obs_steps=[1, 3], parameters=parameters, prepare=lambda setup: fill_smooth(setup.model, setup.x0_sub, form))
    model = setup.model
    assert model.get_coeff_list() == ['c_nu4', 'c_kappa4', 'divergence', 'exponent']
    lower, upper = model.get_coeff_bounds()
    np.testing.assert_array_equal(lower, [0, 0, 0, 2])
    np.testing.assert_array_equal(upper, [np.inf, np.inf, np.inf, 4])
    x, scale = 1.1 * flat(setup.coeff), model.get_coeff_scaling_factors()
    np.testing.assert_allclose(x / scale, 1.1)
    vector = np.array([0.7, 0.9, 0.8, -0.3])

    def run_test():
        """Remainders and rates of the first-order Taylor expansion."""
        return reduced_taylor_test(lambda: setup.optimizer.reduced_problem(x, opt_type='coeffs', scaling_factors=scale), vector,
                                   eps_list=list(5e-3 * 0.5 ** np.arange(5)))

    _, remainders, rates = assert_repeatable(run_test)
    print(remainders, rates)
    assert_taylor_convergence(rates)


@pytest.mark.slow
@pytest.mark.parametrize('bracket', ['lp', 'h1'])
def test_hessian_vector_product_in_the_coefficients(bracket):
    """The second-order adjoint through the bracket's stage, against gradient differences."""
    parameters = parameters_for(bracket, only_stage=True, treat_as_coeffs=True, coeffs=['c_nu4', 'c_kappa4'], **BLOCK)
    setup = setup_problem(2, parameters=parameters, prepare=lambda setup: fill_smooth(setup.model, setup.x0_sub, 'S'))
    x = 1.2 * flat(setup.coeff)
    vector, scale = x * np.array([0.8, -0.6]), np.ones(x.size)
    make = lambda: setup.optimizer.reduced_problem(x, opt_type='coeffs', scaling_factors=scale)
    _, remainders, rates, change = assert_repeatable(lambda: hessian_taylor_test(make().full_jac, setup.optimizer.full_hessp('coeffs'), x, vector,
                                                                                 eps_list=list(5e-2 * 0.5 ** np.arange(5))))
    print(remainders, rates)
    assert_taylor_convergence(rates, remainders=remainders, change=change)


def networks(**changes):
    """The ``networks`` entry of a small network."""
    return {'transport': {'hidden': [6], 'seed': 3, **changes}}


@pytest.mark.jax
@needs_networks
@pytest.mark.parametrize('bracket, form, family, network', [('lp', 'S', 'Q', {}), ('cf', 'Eta', 'Q', {'mode': 'rates'}), ('h1', 'S', 'Q', {}),
                                                            ('cf', 'S', 'P-', {'outputs': ['c_nu4']})])
def test_learned_strengths_keep_the_structure(bracket, form, family, network):
    """Any weights give exact energy and positive production, although the factors differ between the cells and are differentiated."""
    from dimswe.ml.weights import set_weights
    setup = build_model(parameters=parameters_for(bracket, form, family=family, networks=networks(**network), **BLOCK))
    metric = metric_term(setup.model)
    before = assembled(setup, form)[0]
    if network.get('mode') != 'rates':
        # a zero last layer: training starts at the scalar strengths
        scalar = build_model(parameters=parameters_for(bracket, form, family=family, **BLOCK), mesh=setup.model.mesh)
        np.testing.assert_allclose(before, assembled(scalar, form)[0], rtol=0, atol=1e-10 * np.abs(before).max())
    set_weights(metric.weights, 0.4 * np.random.default_rng(5).standard_normal(metric.network.n_params))
    assert np.abs(assembled(setup, form)[0] - before).max() > 1e-2 * np.abs(before).max()
    check_structure(setup, bracket, form)


@pytest.mark.jax
@needs_networks
@pytest.mark.slow
@pytest.mark.parametrize('bracket', ['lp', 'h1'])
def test_gradient_in_coefficients_and_weights(bracket):
    """Taylor test through two steps of the stage in the scalar strengths and the weights of the network."""
    parameters = parameters_for(bracket, only_stage=True, treat_as_coeffs=True, networks=networks(), **BLOCK)
    setup = setup_problem(2, parameters=parameters, prepare=lambda setup: fill_smooth(setup.model, setup.x0_sub, 'S'))
    model, rng = setup.model, np.random.default_rng(6)
    count = model.get_coeff_size()
    x = np.concatenate([1.1 * flat(setup.coeff), model.get_numpy_weights() + 0.1 * rng.standard_normal(model.get_weights_size())])
    scale = np.concatenate([model.get_coeff_scaling_factors(), np.ones(x.size - count)])
    _, remainders, rates = reduced_taylor_test(lambda: setup.optimizer.reduced_problem(x, opt_type='coeffs', scaling_factors=scale),
                                               rng.standard_normal(x.size), eps_list=list(2e-2 * 0.5 ** np.arange(6)))
    print(remainders, rates)
    assert_taylor_convergence(rates)


# ------------------------------------------------------------------------------------------ configuration
def test_config():
    """Defaults, the coefficients that an empty list selects, and the outputs of a network."""
    parse = lambda **block: parse_hyperthermoviscous_config({HYPERTHERMOVISCOUSMETRIC: block})
    assert parse().values == {'c_nu4': 0.0, 'c_kappa4': 0.0, 'divergence': 0.0, 'exponent': 3.2}
    assert parse(c_nu4=0.02, treat_as_coeffs=True).coeffs == ('c_nu4',)
    assert parse(c_nu4=0.02, treat_as_coeffs=True, coeffs=['exponent', 'c_kappa4']).coeffs == ('c_kappa4', 'exponent')
    assert parse(c_nu4=0.02, c_kappa4=0.01, networks={'transport': {}}).network.outputs == ('c_nu4', 'c_kappa4')


@pytest.mark.parametrize('block, message', [
    ({'nu4': 1.0}, 'unknown'), ({'c_nu4': -1.0}, '>= 0'), ({'c_nu4': True}, 'must be a number'), ({'penalty': 0.5}, 'penalty'),
    ({'treat_as_coeffs': True}, 'every coefficient is 0'), ({'treat_as_coeffs': True, 'coeffs': ['nu']}, 'may contain'),
    ({'treat_as_coeffs': True, 'coeffs': ['divergence']}, 'no effect'), ({'networks': {'transport': {}}}, 'nothing to learn'),
    ({'c_nu4': 1.0, 'networks': {'transport': {'outputs': ['c_kappa4']}}}, 'must be positive'),
    ({'c_nu4': 1.0, 'networks': {'transport': {'strain_features': True}}}, 'strain_features')])
def test_bad_blocks_are_rejected(block, message):
    """Each with a message that names the problem."""
    with pytest.raises(ValueError, match=message):
        parse_hyperthermoviscous_config({HYPERTHERMOVISCOUSMETRIC: block})


def test_unsupported_models_are_rejected():
    """Order 1 on LP, a LieSplit without the bracket, and a sphere."""
    from tests.unit.test_lp_sphere import lp_parameters
    without = parameters_for('lp')
    without['timestepping'].update(termlist=[['model']], timestepper_list=['SSPRK33'], subcycle_list=[1])
    sphere = lp_parameters(model={'metric_bracket': HYPERTHERMOVISCOUSMETRIC})
    sphere[HYPERTHERMOVISCOUSMETRIC] = dict(BLOCK)
    for parameters, message in ((parameters_for('lp', order=1), 'order >= 2'), (without, 'termlist'), (sphere, 'immersed surfaces')):
        with pytest.raises(ValueError, match=message):
            get_model(parameters, EmptyLogger(), has_dynamics_statistics=False)


def test_zero_strengths_change_nothing():
    """A block without strengths is a stage without a tendency."""
    setup = build_model(parameters=parameters_for('lp', c_nu4=0.0))
    assert setup.model.get_aux_var_list(terms=TERMS) == [] and setup.model.get_dependent_aux(terms=TERMS) == []
