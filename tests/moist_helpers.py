"""Shared helpers for tests of the moist thermal shallow-water physics (plan metriplectic-moist-tswe)."""

from firedrake import (Function, LinearVariationalProblem, LinearVariationalSolver, SpatialCoordinate, TestFunction,
                       TrialFunction, cos, inner, pi, sin, solve)

from tests.gradient_helpers import flat

LU = {'snes_type': 'ksponly', 'ksp_type': 'preonly', 'pc_type': 'lu', 'mat_type': 'aij'}


def physics_term(model, name='threewayphysics'):
    """The forcing term of that name."""
    return next(term for term in model.dynamics.forcing_terms if term.name == name)


def with_discrete_B_S(model, x_split):
    """The state dict plus the projected ``B_S = P(h/2 + b)`` that the CF/LP moist physics reads.

    ``physics.rhs`` reads the Hamiltonian's aux ``B_S`` on CF/LP in buoyancy form (the stepper solves it in
    the physics stage). Tests that assemble ``rhs`` directly from a state project it here, as the
    Hamiltonian's aux equation does. Other models get the dict unchanged.
    """
    hamiltonian = model.dynamics.hamiltonian
    if 'B_S' not in hamiltonian.get_aux_vars_list() or not hasattr(model.dynamics, 'auxvarlist'):
        return x_split
    space = model.dynamics.auxspacelist[model.dynamics.auxvarlist.index('B_S')]
    B_S = Function(space, name='B_S')
    test, trial = TestFunction(space), TrialFunction(space)
    dx = model.spaces.dx
    problem = LinearVariationalProblem(inner(test, trial) * dx,
                                       inner(test, x_split['h'] / 2. + hamiltonian.bottom_topography) * dx, B_S)
    LinearVariationalSolver(problem, solver_parameters={'ksp_type': 'preonly', 'pc_type': 'lu'}).solve()
    return dict(x_split, B_S=B_S)


def physics_integrator(timestepper, name='threewayphysics'):
    """The LieSplit sub-integrator whose terms are exactly [name]."""
    return next(integrator for integrator in timestepper.time_integrators if integrator.terms == [name])


def bracket_of(model):
    """The model's threewaymetric term: the metric bracket (CF/LP) or the forcing term (H1)."""
    terms = list(getattr(model.dynamics, 'metric_brackets', [])) + list(model.dynamics.forcing_terms)
    return next(term for term in terms if term.name == 'threewaymetric')


def fill_moist_state(model, sub, thermo_variable='S'):
    """Vapour ±5 % around saturation, cloud around q_p and some rain, on a varying depth (as phase 2's tests)."""
    entropy = model.dynamics.thermodynamics.entropy
    X, Y = SpatialCoordinate(model.mesh)
    L = model.initcond.Lx
    h0, g = model.initcond.H0, model.initcond.g
    terms = list(getattr(model.dynamics, 'metric_brackets', [])) + list(model.dynamics.forcing_terms)
    q_p = next((term.q_p for term in terms if hasattr(term, 'q_p')), 0.05)
    h = h0 + 0.013 * sin(2 * pi * X / L) * cos(2 * pi * Y / L)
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


def state_with_aux(setup, terms, thermo_variable='S', fill=fill_moist_state, bcs=()):
    """A moist state and the aux variables of terms, solved from the dynamics' own aux equations.

    Args:
        fill: function ``(model, sub, thermo_variable)`` that sets the state.
        bcs: essential conditions of the aux solve, on the aux space (walls).

    Returns (full, full_sub, full_split, xhat_subs): x and aux Functions, their sub-functions and split
    components, and the state's test functions.
    """
    model = setup.model
    full, full_sub, full_split = model.get_full_var('aux_state', split_x_and_aux=True)
    fill(model, full_sub, thermo_variable)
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
    solve(residual == 0, full[1], bcs=list(bcs), solver_parameters=LU)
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
