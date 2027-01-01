"""The metric bracket ``hyperthermoviscousmetric`` (dimswe.hyperthermoviscous): fourth-order viscosity, conduction, water diffusion with cross effects
and depth smoothing on CF, LP and H1 (spheres: test_hyperthermoviscous_sphere.py).

- structure at a rough state, with the aux variables solved as the dynamics solves them: energy, mass, water, tracers and (LP) momentum to round-off,
  entropy production positive in every process and equal to its forms (both thermodynamic forms, triangles, walls, a learned energy);
- depth smoothing leaves a lake over topography at rest, and uniform velocities, buoyancies and tracers uniform; cross fluxes vanish with their water;
- the operator alone converges at full order, for rotational and divergent flow; the nonlinear tendencies converge to the strong form;
- a lake over topography stays at rest with the viscosity;
- the stage step: energy, and cheap inverses of the auxiliary mass matrix; the statistics; next to thermoviscousmetric on H1;
- the largest eigenvalues behind the time-step rule, also of the coupled scalar processes, and its warning;
- learnable coefficients: gradients and a Hessian-vector product; learned coefficients (Firedrake main): structure, starting point, gradient;
- configuration errors.
"""
import numpy as np
import pytest

pytest.importorskip('firedrake')

import scipy.linalg  # noqa: E402
from firedrake import (Function, MixedFunctionSpace, SpatialCoordinate, TestFunction, TestFunctions, TrialFunction, TrialFunctions,  # noqa: E402
                       as_vector, assemble, cos, div, dot, dx, grad, inner, pi, sin, solve)

from dimswe.hyperthermoviscous import (HYPER_COEFFS, HYPERTHERMOVISCOUSMETRIC, SCALAR_CHANNELS, hyperdiffusive_constants,  # noqa: E402
                                       parse_hyperthermoviscous_config)
from dimswe.logger import EmptyLogger  # noqa: E402
from dimswe.ml.compat import incompatibility_message, learned_components_problems  # noqa: E402
from dimswe.models import get_model  # noqa: E402
from tests.dissipative_helpers import matrix  # noqa: E402
from tests.gradient_helpers import (assert_repeatable, assert_taylor_convergence, build_model, flat, hessian_taylor_test,  # noqa: E402
                                    reduced_taylor_test, setup_problem)
from tests.moist_helpers import direction, physics_integrator, solve_dependent_aux, state_with_aux  # noqa: E402
from tests.unit import test_thermoviscous_metric as second_order  # noqa: E402
from tests.unit.test_thermoviscous_metric import SmoothState, assert_annihilated, fill_lake, fill_rough, fill_smooth  # noqa: E402
from tests.unit.test_walls_lp_h1 import walled  # noqa: E402

TERMS = [HYPERTHERMOVISCOUSMETRIC]
#: strengths as they are used, with some extra damping of the divergence
BLOCK = {'c_nu4': 0.02, 'c_kappa4': 0.01, 'divergence': 0.5}
#: every process and every cross effect
DRY = dict(BLOCK, c_Dh4=0.008)
FULL = dict(DRY, c_Dv4=0.01, c_Dc4=0.006, c_Dr4=0.004, s4_v_theta=2.0, s4_c_theta=-1.5, s4_r_theta=1.0, s4_c_v=0.5, s4_r_v=-0.7)

_PROBLEMS = learned_components_problems()
needs_networks = pytest.mark.skipif(bool(_PROBLEMS), reason='learned components unsupported here: '
                                    + (incompatibility_message(_PROBLEMS) if _PROBLEMS else ''))


def parameters_for(bracket='lp', form='S', moist=True, n=6, family='Q', order=None, only_stage=False, tracer=False, **block):
    """The cfg of the thermoviscous tests with hyperthermoviscousmetric as its only metric bracket.

    Args:
        bracket: 'lp', 'cf' or 'h1' (order 3 with lumped mass on squares).
        form: 'S' or 'Eta'.
        moist: ``mtswe`` instead of ``tswe``.
        n: cells per direction.
        family: 'Q', 'P-' or 'P+'.
        order: another order than that of the helper.
        only_stage: leave the 'model' stage out.
        tracer: with the tracer T1.
        block: the bracket's block (default BLOCK).
    """
    parameters = second_order.parameters_for(bracket, form, moist, n=n, family=family)
    parameters['model']['metric_bracket'] = HYPERTHERMOVISCOUSMETRIC
    parameters.pop(second_order.THERMOVISCOUSMETRIC)
    if tracer:
        parameters['model']['tracer_names'], parameters['initial-conditions']['tracer_init_conds'] = ['T1'], ['gaussian']
        if bracket == 'h1':
            parameters['spatial-discretization']['use_split_form'] = {'h': True, 'S': True, 'T1': True}
    parameters[HYPERTHERMOVISCOUSMETRIC] = block or dict(BLOCK)
    parameters['timestepping'].update(termlist=[['model'], TERMS], timestepper_list=['SSPKG64', 'SSPRK33'], subcycle_list=[1, 1])
    if only_stage:
        parameters['timestepping'].update(termlist=[TERMS], timestepper_list=['SSPRK33'], subcycle_list=[1])
    if order is not None:
        parameters['spatial-discretization']['order'] = order
    return parameters


def fill_rough_tracer(model, sub, thermo_variable):
    """The rough state of the other tests, with a rough tracer where there is one."""
    fill_rough(model, sub, thermo_variable)
    if 'T1' in sub:
        sub['T1'].assign(0.4 * sub['h'])
        sub['T1'].dat.data[:] *= 1.0 + 0.1 * np.random.default_rng(9).uniform(-1, 1, sub['T1'].dat.data_ro.shape)


def metric_term(model):
    """The model's bracket: a metric bracket on CF and LP, a forcing term on H1."""
    terms = getattr(model.dynamics, 'metric_brackets', None) or model.dynamics.forcing_terms
    return next(term for term in terms if term.name == HYPERTHERMOVISCOUSMETRIC)


def assembled(setup, form='S', fill=fill_rough_tracer, bcs=()):
    """(rhs vector, state and aux Functions, their split components with the bracket's own variables) of the bracket at a state."""
    _, full_sub, full_split, xhats = state_with_aux(setup, TERMS, form, fill, bcs)
    model = setup.model
    full_split = {**full_split, **solve_dependent_aux(model, full_split, setup.t0, setup.coeff_sub, TERMS)}
    return flat(assemble(model.rhs(full_split, setup.t0, setup.coeff_sub, xhats, terms=TERMS))), full_sub, full_split


def functional_derivatives(model, state, form):
    """The discrete derivatives of the energy and of the entropy, as vectors of the state space. Those that the bracket does not read are left out, except
    the constant ones of the water in buoyancy form: then the bracket does not change their variables."""
    dynamics, moist = model.dynamics, model.dynamics.thermodynamics.moist
    latent = {'Qv': -float(dynamics.thermodynamics.latent_energy())} if moist and form == 'S' else {}
    if not hasattr(dynamics, 'vars'):  # H1: B_S is pointwise, and a member of the S space
        B_S = Function(state['S'].function_space()).interpolate(state['h'] / 2 + dynamics.hamiltonian.bottom_topography)
        energy = {'S': B_S, 'v': state.get('F_v')}
        if 'dB_S' in state:
            B_S.dat.data[:] += state['dB_S'].dat.data_ro
    else:
        momentum = dynamics.vars.momentum
        energy = {momentum.name: state[momentum.dfdx_name], form: state['B_' + form]}
        if form == 'Eta' and moist:
            latent = {'Qv': state['B_Qv']}
    if 'B_h' in state:
        energy['h'] = Function(state['h'].function_space()).assign(state['B_h'])
        if 'dB_h' in state:
            energy['h'].dat.data[:] += state['dB_h'].dat.data_ro
    entropy = {'Eta': 1.0} if form == 'Eta' else {name: state.get('dSd' + name) for name in ('h', 'S', 'Qv')}
    return tuple(direction(model, {name: value for name, value in slot.items() if value is not None}) for slot in ({**energy, **latent}, entropy))


def check_structure(setup, bracket, form):
    """Energy, momentum, mass, water, tracers and the entropy production of the bracket at a rough state."""
    model, metric = setup.model, metric_term(setup.model)
    rhs, state, split_ = assembled(setup, form)
    energy, entropy = functional_derivatives(model, state, form)
    assert_annihilated(rhs, energy, 'energy')
    if bracket == 'lp':
        for component in (0, 1):
            uniform, uniform_sub, _ = model.get_x_var('uniform')
            uniform_sub['m'].dat.data[:, component] = 1.0
            assert_annihilated(rhs, flat(uniform), 'momentum')
    densities = set(model.get_x_var_list()) - {'v', 'm', form}
    # the mass flux carries everything; else a density changes if it diffuses or a slope carries it
    moved = {'Q' + name.split('_')[1] for name in metric.config.slopes} | {name[2:4].replace('D', 'Q') for name in metric.channels + metric.neutral}
    for name in densities:
        if metric.moves_mass or name in moved:
            assert_annihilated(rhs, direction(model, {name: 1.0}), 'the total of ' + name)
        else:
            assert np.all(rhs[direction(model, {name: 1.0}) != 0] == 0), name
    production = {name: float(assemble(value)) for name, value in metric.entropy_production_forms(split_, setup.coeff_sub).items()}
    print(bracket, form, production)
    assert set(production) == set(metric.production_processes()) == {'hyperviscosity'} | {SCALAR_CHANNELS[name] for name in metric.channels}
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


@pytest.mark.parametrize('bracket, form, moist, family, changes', [
    ('lp', 'S', True, 'Q', {}), ('cf', 'S', True, 'Q', {'velocity': 'U'}), ('h1', 'S', True, 'Q', {}), ('lp', 'Eta', True, 'Q', {}), ('cf', 'Eta', True, 'Q', {}),
    ('h1', 'S', True, 'P-', {}), ('cf', 'S', True, 'P-', {}), ('lp', 'S', False, 'P-', {}), ('cf', 'Eta', False, 'Q', {'velocity': 'U'}),
    ('h1', 'S', False, 'Q', {}), ('h1', 'S', True, 'Q', {'c_Dh4': 0.0}), ('cf', 'Eta', True, 'Q', {'c_Dh4': 0.0}),
    pytest.param('lp', 'Eta', True, 'P+', {}, marks=pytest.mark.slow), pytest.param('cf', 'Eta', False, 'P-', {'velocity': 'U'}, marks=pytest.mark.slow)])
def test_every_process_keeps_the_structure(bracket, form, moist, family, changes):
    """The same with water diffusion, cross effects and depth smoothing, which carries a tracer: the total of every density is exact too."""
    block = dict(FULL if moist else DRY, **changes)
    check_structure(build_model(parameters=parameters_for(bracket, form, moist, family=family, tracer=True, **block)), bracket, form)


@pytest.mark.jax
@needs_networks
@pytest.mark.parametrize('bracket, form', [('cf', 'S'), ('lp', 'Eta'), ('h1', 'S')])
def test_structure_with_a_learned_energy(bracket, form):
    """With a learned internal energy (random weights) the bracket reads its discrete derivatives, also the one in the depth."""
    from tests.nondimensional_helpers import randomize_weights
    parameters = parameters_for(bracket, form, **FULL)
    parameters['model']['hamiltonian'] = 'mtswe-nn'
    parameters['neural_hamiltonian'] = {'architecture': 'residual', 'hidden': [6], 'residual_scale': 0.05}
    setup = build_model(parameters=parameters)
    assert randomize_weights(setup.model) > 0
    check_structure(setup, bracket, form)


@pytest.mark.parametrize('kind, block', [(kind, BLOCK) for kind in ('cf', 'lp', 'h1')] + [('cf', dict(DRY, velocity='U')), ('lp', DRY), ('h1', DRY)])
def test_walls_keep_energy_exact(kind, block):
    """Between two walls. The rows of the essential condition carry no energy."""
    parameters = walled(kind, nu=1e-3)
    parameters['model']['metric_bracket'] = HYPERTHERMOVISCOUSMETRIC
    parameters[HYPERTHERMOVISCOUSMETRIC] = dict(block)
    parameters['timestepping']['termlist'] = [['model'], TERMS]
    setup = build_model(parameters=parameters)
    model = setup.model

    def fill(model, sub, thermo_variable):
        """The rough state with the walls' condition on the velocity, as the time steps keep it."""
        fill_rough_tracer(model, sub, thermo_variable)
        model.apply_essential_bcs(sub)

    rhs, state, split_ = assembled(setup, fill=fill, bcs=model.get_essential_aux_bcs())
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
    """Without velocity the viscosity has no tendency, and the depth smoothing none for a level surface over topography; conduction moves the lake (its
    temperature contains the depth)."""
    def fill(model, sub, thermo_variable):
        """The lake with a level surface to round-off (the projection of fill_lake is iterative on H1)."""
        fill_lake(model, sub, thermo_variable)
        sub['h'].project(1.0 - model.dynamics.hamiltonian.bottom_topography, solver_parameters={'ksp_type': 'preonly', 'pc_type': 'lu'})
        sub['S'].assign(sub['h'])

    for block, moves in (({'c_nu4': 0.02, 'c_Dh4': 0.02}, False), ({'c_kappa4': 0.02}, True)):
        rhs, *_ = assembled(build_model(parameters=parameters_for(kind, moist=False, **block)), fill=fill)
        assert (np.abs(rhs).max() > 1e-12) == moves, (block, np.abs(rhs).max())


@pytest.mark.parametrize('bracket, form, family', [('lp', 'S', 'Q'), ('cf', 'S', 'Q'), ('h1', 'S', 'Q'), ('cf', 'Eta', 'P-')])
def test_depth_smoothing_keeps_uniform_fields_uniform(bracket, form, family):
    """A uniform velocity and uniform mixing ratios stay uniform while a rough depth is smoothed: the mass flux carries the momentum and the tracers."""
    parameters = parameters_for(bracket, form, moist=bracket != 'h1', family=family, tracer=True, only_stage=True, c_Dh4=0.02)
    parameters['timestepping']['timestepper_list'] = ['Euler']
    setup = build_model(parameters=parameters)
    model, velocity, ratios = setup.model, (0.3, -0.2), {'Qv': 0.5, 'Qc': 0.1, 'Qr': 0.05, 'T1': 0.7}

    state, sub, _ = model.get_x_var('state')
    fill_rough(model, sub, form)
    entropy = model.dynamics.thermodynamics.entropy
    specific = {**ratios, 'S': 1.0, 'Eta': float(entropy.eta(1.0, ratios['Qv'] if entropy.moist else None))}
    for name in set(sub) & set(specific):
        sub[name].assign(specific[name] * sub['h'])
    exact = {'ksp_type': 'preonly', 'pc_type': 'lu'}
    if 'm' in sub:
        sub['m'].project(sub['h'] * as_vector(velocity), solver_parameters=exact)
    else:
        sub['v'].project(as_vector(velocity), solver_parameters=exact)
    x1, x1_sub, _ = model.get_full_var('x1', split_x_and_aux=True)
    physics_integrator(setup.timestepper, HYPERTHERMOVISCOUSMETRIC).take_forward_step(x1, x1_sub, [state, setup.x0[1]], setup.t0, 1e-2)

    def norm(value):
        """The L2 norm."""
        return float(assemble(inner(value, value) * dx)) ** 0.5

    change = norm(x1_sub['h'] - sub['h'])
    errors = {name: norm(x1_sub[name] - ratios[name] * x1_sub['h']) / change for name in set(sub) & set(ratios)}
    errors['velocity'] = norm(x1_sub['m'] - x1_sub['h'] * as_vector(velocity) if 'm' in sub else x1_sub['v'] - as_vector(velocity)) / change
    print(bracket, form, family, change, errors)
    assert change > 1e-6 and max(errors.values()) < 1e-8


@pytest.mark.parametrize('bracket, form', [('lp', 'Eta'), ('cf', 'S'), ('h1', 'S')])
def test_cross_fluxes_vanish_with_the_water_they_carry(bracket, form):
    """Without cloud and rain the fluxes of heat and vapour carry none, and with cloud they do."""
    setup = build_model(parameters=parameters_for(bracket, form, c_kappa4=0.02, c_Dv4=0.02, s4_c_theta=2.0, s4_r_v=1.0))

    def fill(amount):
        """The rough state with a given cloud and rain."""
        def set_state(model, sub, thermo_variable):
            """Set it."""
            fill_rough(model, sub, thermo_variable)
            for name in ('Qc', 'Qr'):
                sub[name].assign(amount)
        return set_state

    water = direction(setup.model, {'Qc': 1.0, 'Qr': 1.0}) != 0
    assert np.abs(assembled(setup, form, fill(0.0))[0][water]).max() == 0
    assert np.abs(assembled(setup, form, fill(0.1))[0][water]).max() > 1e-8


def test_velocity_u_leaves_a_uniform_flow_alone():
    """With ``velocity: U`` a uniform flow over varying depth has no friction; the default has some, because ``P(h v)/h`` is not uniform."""
    def fill(model, sub, thermo_variable):
        """A uniform flow over a rough depth."""
        fill_rough(model, sub, thermo_variable)
        sub['v'].project(as_vector([0.3, -0.2]), solver_parameters={'ksp_type': 'preonly', 'pc_type': 'lu'})
    sizes = [np.abs(assembled(build_model(parameters=parameters_for('cf', moist=False, c_nu4=0.02, velocity=source)), fill=fill)[0]).max() for source in 'UF']
    print(sizes)
    assert sizes[0] < 1e-11 * sizes[1]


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
                (spaces['S'], lambda a, b: metric._laplacian(a, b, not metric.continuous), potential, (1 + tau * k4) * potential)):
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


def forces(state, slot, block, velocity_laplacian):
    """``{strength: Z[F]}`` of the module docstring for smooth fields, from the derivatives in ``(M, h, S, Q)`` (missing: 0).

    Args:
        state: SmoothState.
        slot: the derivatives of F.
        block: the coefficients (the slopes are read).
        velocity_laplacian: the operator L of the viscosity.
    """
    zero, water = 0.0 * state.h, ('Qv', 'Qc', 'Qr')

    def laplace(name, derivatives):
        """``Δ F_name``, or 0."""
        return div(grad(derivatives[name])) if name in derivatives else zero

    # the water's energy derivatives are constant
    H = {'M': state.u, 'h': -inner(state.u, state.u) / 2 + state.h * state.theta / 2, 'S': state.varpi}
    R = slot['S'] / H['S'] if 'S' in slot else zero
    X = {name: laplace(name, slot) for name in water}
    chi = {name: ratio / (ratio + 0.01) for name, ratio in state.q.items()}  # the default coupling_scale

    def carried(name):
        """What the slopes add to a channel's force."""
        return sum(block.get('s4_' + a + '_' + name, 0.0) * chi['Q' + a] * X['Q' + a] for a in ('vcr' if name == 'theta' else 'cr'))

    depth, still = sum(state.q[name] * X[name] for name in water), as_vector([zero, zero])
    for A, factor in ((slot, 1.0), (H, -R)):
        depth = depth + factor * (laplace('h', A) + state.theta * laplace('S', A) + (dot(state.u, div(grad(A['M']))) if 'M' in A else zero))
    return {'c_nu4': (velocity_laplacian(slot['M']) if 'M' in slot else still) - R * velocity_laplacian(state.u),
            'c_kappa4': (H['S'] * div(grad(R)) if 'S' in slot else zero) + carried('theta'), 'c_Dv4': X['Qv'] + carried('v'), 'c_Dh4': depth}


#: the water processes are off on H1, whose water is in DG1: there the tendency of a projected field does not converge (its high modes are damped at once)
NO_WATER = {name: 0.0 for name in FULL if name in ('c_Dv4', 'c_Dc4', 'c_Dr4') or name.startswith('s4_')}


@pytest.mark.parametrize('bracket, form, changes', [('lp', 'S', {}), ('h1', 'S', NO_WATER), ('cf', 'Eta', {}), ('cf', 'S', {'velocity': 'U'}),
                                                    pytest.param('lp', 'Eta', {}, marks=pytest.mark.slow)])
def test_every_process_converges_to_the_strong_form(bracket, form, changes):
    """``(x̂, ẋ) = Σ k ∫ w Z[x̂] Z[S]`` for smooth ``x̂`` in every variable, and ``∂t Q = −D₄ Δ(h Δq)`` for cloud and rain, at order 3.

    The reference is one bracket in the variables ``(M, h, S, Q)``, so both thermodynamic forms and all models are the same operator.
    """
    block, errors = dict(FULL, exponent=0.0, **changes), []
    block.update({name: 1e-4 for name, value in block.items() if name.startswith('c_') and value != 0})
    names = ['m' if bracket == 'lp' else 'v', 'h', form, 'Qv', 'Qc', 'Qr']

    def laplacian(u):
        """``L u``."""
        return div(grad(u)) + block['divergence'] * grad(div(u))

    for n in (5, 10):
        setup = build_model(parameters=parameters_for(bracket, form, n=n, order=3, **block))
        model = setup.model
        rhs, *_ = assembled(setup, form, fill_smooth)
        state = SmoothState(model.mesh, model.dynamics.thermodynamics.entropy)
        entropy, h, theta, qv, varpi = state.entropy, state.h, state.theta, state.q['Qv'], state.varpi
        eta_theta, eta_qv = entropy.eta_theta(theta), entropy.eta_q('Qv', qv)
        eta_h = entropy.eta(theta, qv) - theta * eta_theta - qv * eta_qv
        weights = {'c_nu4': h * varpi / eta_theta, 'c_kappa4': h / (-entropy.eta_thetatheta(theta)), 'c_Dv4': h / (-entropy.eta_moist_qvqv(qv)),
                   'c_Dh4': varpi / (eta_theta * theta)}
        production = forces(state, {'h': eta_h, 'S': eta_theta, 'Qv': eta_qv}, block, laplacian)
        x, y = (2 * pi * X for X in SpatialCoordinate(model.mesh))
        scalar, row = cos(x + 0.3) * sin(y - 0.4) + 0.4 * cos(y + 0.2) + 0.3 * sin(x), []
        vector = as_vector([scalar, sin(x - 0.5) + 0.7 * cos(x + y + 0.1)])
        slots = {'m': {'M': vector}, 'v': {'M': vector / h, 'h': -dot(state.u, vector) / h}, 'Eta': {'S': eta_theta * scalar, 'Qv': eta_qv * scalar, 'h': eta_h * scalar}}
        for name in names:
            smooth = vector if name in 'mv' else scalar
            force = forces(state, slots.get(name, {name: scalar}), block, laplacian)
            exact = sum(block[key] * weights[key] * inner(force[key], production[key]) for key in weights)
            if name in ('Qc', 'Qr'):
                exact = exact - block['c_D' + name[1] + '4'] * h * div(grad(scalar)) * div(grad(state.q[name]))
            test, test_sub, _ = model.get_x_var('test')
            test_sub[name].project(smooth, solver_parameters={'ksp_type': 'preonly', 'pc_type': 'lu'})
            value, size = (float(assemble(expression * dx(degree=12))) for expression in (exact, abs(exact)))
            row.append(abs(-float(rhs @ flat(test)) - value) / size)
        errors.append(row)
    errors = np.array(errors)
    print(bracket, form, changes, dict(zip(names, errors.T)))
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


@pytest.mark.parametrize('bracket, block', [('cf', BLOCK), ('h1', BLOCK), ('cf', dict(FULL, velocity='U')), ('h1', FULL), ('lp', FULL)])
def test_statistics_record_the_production_by_process(bracket, block):
    """The statistics equal the bracket's production at the state, in total and by process."""
    setup = build_model(parameters=parameters_for(bracket, **block))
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
    parts = [values['entropy_production_' + process] for process in metric_term(model).production_processes()]
    assert len(parts) == (2 if block is BLOCK else 4)
    assert min(parts) > 0 and values['entropy_production'] == pytest.approx(sum(parts), rel=1e-12)
    assert values['entropy_production'] == pytest.approx(-float(rhs @ entropy), rel=1e-8)
    assert values['dSdS_min'] > 0


def test_h1_shares_aux_variables_with_the_second_order_bracket():
    """With both brackets F_v and the entropy's derivatives exist once, like the B_h of the model, and the tendencies of this one do not change."""
    alone = build_model(parameters=parameters_for('h1', **FULL))
    parameters = parameters_for('h1', **FULL)
    parameters['model']['metric_bracket'] = [second_order.THERMOVISCOUSMETRIC, HYPERTHERMOVISCOUSMETRIC]
    parameters[second_order.THERMOVISCOUSMETRIC] = {'nu': 1e-4, 'kappa': 1e-4}
    parameters['timestepping'].update(termlist=[second_order.TERMS, TERMS], timestepper_list=['SSPRK33', 'SSPRK33'])
    both = build_model(parameters=parameters)
    assert sorted(both.model.dynamics.auxvarlist) == ['B_h', 'F', 'F_v', 'dSdQv', 'dSdS', 'dSdh']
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
    for space, form in ((spaces['m' if bracket == 'lp' else 'v'], lambda a, b: metric._velocity_form(a, b, {})),
                        (spaces['S'], lambda a, b: metric._laplacian(a, b, not metric.continuous))):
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


@pytest.mark.parametrize('bracket, block', [
    ('lp', {'c_kappa4': 0.02, 'c_Dh4': 0.02}), ('h1', {'c_kappa4': 0.02, 'c_Dh4': 0.01}), ('cf', {'c_Dv4': 0.02}), ('h1', {'c_Dv4': 0.02}),
    ('lp', {'c_kappa4': 0.02, 'c_Dv4': 0.01, 's4_v_theta': 2.0}), ('h1', {'c_kappa4': 0.02, 'c_Dv4': 0.02, 's4_v_theta': -3.0})])
def test_time_step_rule_bounds_the_coupled_scalar_processes(bracket, block):
    """The largest eigenvalue of the linearized stage around rest, by power iteration on small states, is within the rule's and above half of it."""
    parameters = parameters_for(bracket, n=5, only_stage=True, **block)
    parameters['timestepping']['timestepper_list'] = ['Euler']
    setup = build_model(parameters=parameters)
    model, metric = setup.model, metric_term(setup.model)
    model.dynamics.hamiltonian.bottom_topography.assign(0.0)
    integrator = physics_integrator(setup.timestepper, HYPERTHERMOVISCOUSMETRIC)
    rest, rest_sub, _ = model.get_x_var('rest')
    for name, value in {'h': 1.0, 'S': 1.0, 'Qv': 1.0, 'Qc': 0.5, 'Qr': 0.5}.items():
        rest_sub[name].assign(value)
    state, _, _ = model.get_x_var('state')
    x1, x1_sub, _ = model.get_full_var('x1', split_x_and_aux=True)
    base, size, step = flat(rest), 1e-5, 1e-5
    vector, growth = np.random.default_rng(4).standard_normal(base.size) * (direction(model, {name: 1.0 for name in ('h', 'S', 'Qv', 'Qc')}) != 0), 0.0
    for _ in range(60):
        vector *= size / np.linalg.norm(vector)
        offset = 0
        for part in state.subfunctions:
            count = part.dat.data_ro.size
            part.dat.data[:] = (base + vector)[offset:offset + count].reshape(part.dat.data_ro.shape)
            offset += count
        integrator.take_forward_step(x1, x1_sub, [state, setup.x0[1]], setup.t0, step)
        new = (flat(x1[0]) - flat(state)) / step
        growth, vector = np.linalg.norm(new) / size, new
    bound = metric.time_step.product / (float(setup.dt) / metric.time_step.substeps)
    print(bracket, block, growth, bound, growth / bound)
    assert 0.5 * bound < growth < 1.02 * bound


def test_time_step_beyond_the_limit_warns():
    """The model warns, and says how many substeps the stage needs."""
    with pytest.warns(UserWarning, match='too large for the fourth-order terms.*substeps'):
        model = get_model(parameters_for('lp', c_nu4=5.0), EmptyLogger(), has_dynamics_statistics=False)
    metric = metric_term(model)
    assert metric.time_step.ratio > 1 and any('dt_sub lambda_max' in line for line in model.term_reports())
    assert any('nu4 = ' in line and 'node spacing 0.0833' in line for line in model.term_reports())


# ------------------------------------------------------------------------------------------ learnable parameters
@pytest.mark.parametrize('bracket, form, block', [('lp', 'S', BLOCK), ('h1', 'S', BLOCK),
                                                  pytest.param('lp', 'S', FULL, marks=pytest.mark.slow), pytest.param('h1', 'S', FULL, marks=pytest.mark.slow),
                                                  pytest.param('cf', 'Eta', BLOCK, marks=pytest.mark.slow),
                                                  pytest.param('cf', 'Eta', dict(FULL, velocity='U'), marks=pytest.mark.slow)])
def test_gradient_in_the_coefficients(bracket, form, block):
    """Taylor test of the gradient in all coefficients, through three steps of the stage."""
    names = [name for name in HYPER_COEFFS if name in block or name == 'exponent']
    parameters = parameters_for(bracket, form, only_stage=True, treat_as_coeffs=True, coeffs=names, **block)
    if block is not BLOCK:
        # one stage per step: compiling the adjoint of three takes up to 40 minutes with every process
        parameters['timestepping']['timestepper_list'] = ['Euler']
    setup = setup_problem(3, obs_steps=[1, 3], parameters=parameters, prepare=lambda setup: fill_smooth(setup.model, setup.x0_sub, form))
    model = setup.model
    assert model.get_coeff_list() == names
    lower, upper = model.get_coeff_bounds()
    np.testing.assert_array_equal(lower, [2 if name == 'exponent' else -np.inf if name.startswith('s4_') else 0 for name in names])
    np.testing.assert_array_equal(upper, [4 if name == 'exponent' else np.inf for name in names])
    x, scale = 1.1 * flat(setup.coeff), model.get_coeff_scaling_factors()
    np.testing.assert_allclose(np.abs(x) / scale, 1.1)
    vector = np.array([0.7, 0.9, 0.8, 0.5, 0.6, -0.4, 0.3, 0.8, -0.7, 0.5, 0.9, 0.8])[:len(names)]
    # a small change of the exponent: a power of the spacing has large third derivatives
    vector = np.append(vector[:len(names) - 1], -0.3 if block is BLOCK else 0.05)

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
                                                            ('cf', 'S', 'P-', {'outputs': ['c_nu4']}), ('lp', 'Eta', 'Q', {'block': FULL}),
                                                            ('h1', 'S', 'Q', {'block': FULL}),
                                                            pytest.param('cf', 'S', 'Q', {'block': dict(FULL, velocity='U')}, marks=pytest.mark.slow)])
def test_learned_coefficients_keep_the_structure(bracket, form, family, network):
    """Any weights give exact energy and positive production, although the factors differ between the cells and are differentiated."""
    from dimswe.ml.weights import set_weights
    block = network.get('block', BLOCK)
    network = {name: value for name, value in network.items() if name != 'block'}
    setup = build_model(parameters=parameters_for(bracket, form, family=family, networks=networks(**network), **block))
    metric = metric_term(setup.model)
    before = assembled(setup, form)[0]
    if network.get('mode') != 'rates':
        # a zero last layer: training starts at the scalar strengths
        scalar = build_model(parameters=parameters_for(bracket, form, family=family, **block), mesh=setup.model.mesh)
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
    assert parse().values == {name: 3.2 if name == 'exponent' else 0.0 for name in HYPER_COEFFS}
    assert parse(c_nu4=0.02, treat_as_coeffs=True).coeffs == ('c_nu4',)
    assert parse(c_nu4=0.02, treat_as_coeffs=True, coeffs=['exponent', 'c_kappa4']).coeffs == ('c_kappa4', 'exponent')
    assert parse(c_nu4=0.02, c_kappa4=0.01, networks={'transport': {}}).network.outputs == ('c_nu4', 'c_kappa4')
    # a slope may start at 0, and a negative one is no error
    learned = parse(c_kappa4=0.01, s4_c_theta=-1.0, networks={'transport': {'outputs': ['s4_v_theta', 'c_kappa4']}})
    assert learned.network.outputs == ('c_kappa4', 's4_v_theta') and learned.slopes == ('s4_v_theta', 's4_c_theta')
    with pytest.warns(UserWarning, match='no effect while c_Dv4 = 0'):
        parse(c_kappa4=0.01, s4_r_v=1.0)


@pytest.mark.parametrize('block, message', [
    ({'nu4': 1.0}, 'unknown'), ({'c_nu4': -1.0}, '>= 0'), ({'c_nu4': True}, 'must be a number'), ({'penalty': 0.5}, 'penalty'),
    ({'treat_as_coeffs': True}, 'every coefficient is 0'), ({'treat_as_coeffs': True, 'coeffs': ['nu']}, 'may contain'),
    ({'treat_as_coeffs': True, 'coeffs': ['divergence']}, 'no effect'), ({'c_nu4': 1.0, 'treat_as_coeffs': True, 'coeffs': ['s4_v_theta']}, 'no effect'),
    ({'coupling_scale': 0}, 'coupling_scale'), ({'velocity': 'v'}, 'velocity must be'), ({'networks': {'transport': {}}}, 'nothing to learn'),
    ({'c_nu4': 1.0, 'networks': {'transport': {'outputs': ['c_kappa4']}}}, 'must be positive'),
    ({'c_nu4': 1.0, 'networks': {'transport': {'strain_features': True}}}, 'strain_features')])
def test_bad_blocks_are_rejected(block, message):
    """Each with a message that names the problem."""
    with pytest.raises(ValueError, match=message):
        parse_hyperthermoviscous_config({HYPERTHERMOVISCOUSMETRIC: block})


def test_unsupported_models_are_rejected():
    """Order 1 on LP, a LieSplit without the bracket, water in the dry model, and a velocity that the model does not have."""
    without = parameters_for('lp')
    without['timestepping'].update(termlist=[['model']], timestepper_list=['SSPRK33'], subcycle_list=[1])
    for parameters, message in ((parameters_for('lp', order=1), 'order >= 2'), (without, 'termlist'), (parameters_for('cf', moist=False, **FULL), 'only the moist model'),
                                (parameters_for('lp', c_nu4=0.02, velocity='U'), 'CF model'), (parameters_for('h1', c_nu4=0.02, velocity='U'), 'H1 on surfaces')):
        with pytest.raises(ValueError, match=message):
            get_model(parameters, EmptyLogger(), has_dynamics_statistics=False)


def test_zero_strengths_change_nothing():
    """A block without strengths is a stage without a tendency."""
    setup = build_model(parameters=parameters_for('lp', c_nu4=0.0))
    assert setup.model.get_aux_var_list(terms=TERMS) == [] and setup.model.get_dependent_aux(terms=TERMS) == []
