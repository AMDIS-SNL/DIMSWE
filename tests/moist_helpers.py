"""Shared helpers for tests of the moist thermal shallow-water physics (plan metriplectic-moist-tswe)."""

from firedrake import Function, LinearVariationalProblem, LinearVariationalSolver, TestFunction, TrialFunction, inner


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
