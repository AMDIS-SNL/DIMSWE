"""The time steppers and their adjoints with velocities that are kept tangential on spheres (dimswe.tangency), for whole H1 and LP models.

The H1 and LP models are not supported on surfaces yet, so their right-hand sides come from tests/tangential_helpers.py; everything else is the package:
the initial projection, the Runge-Kutta stages with their aux solves, and the adjoint, tangent-linear and second-order adjoint steps. The cases
cover the three inverses of the constrained mass matrix: division (H1 with lumping), a factorization (H1 without) and cell blocks (LP).
"""
import numpy as np
import pytest

pytest.importorskip("firedrake")

from firedrake import Function, assemble, dot  # noqa: E402

from dimswe.optimize_common import ParametricInitialCondition, taylor_test  # noqa: E402
from tests.gradient_helpers import (assert_repeatable, assert_taylor_convergence, build_model, flat, reduced_hessian_taylor_test,  # noqa: E402
                                    setup_problem)
from tests.surface_helpers import energy_rate, euler_tendency, mass_rate, randomize_state, sphere_parameters  # noqa: E402
from tests.tangential_helpers import MODELS, enable_surface_models, rotated_cosine, surface_parameters  # noqa: E402

#: case -> (arguments of surface_parameters, the inverses of the x and aux mass matrices)
CASES = {
    'H1 lumped': (dict(model='H1', order=3, lump_mass=True), 'diagonal', 'diagonal'),
    'H1 triangles': (dict(model='H1', sphere='icosahedral'), 'ksp', 'ksp'),
    'LP quadrilaterals': (dict(model='LP'), 'fieldsplit', 'fieldsplit'),
    'LP triangles': (dict(model='LP', sphere='icosahedral'), 'fieldsplit', 'fieldsplit'),
}


@pytest.fixture(autouse=True)
def surface_models(monkeypatch):
    """H1 and LP models on surfaces for every test here."""
    enable_surface_models(monkeypatch)


def perturb(setup):
    """Add a smooth perturbation to the depth, so that the state is not steady."""
    h = setup.x0_sub['h']
    h.assign(h + Function(h.function_space()).interpolate(rotated_cosine(setup.model.mesh)))


def built(case, **options):
    """The perturbed model of a case, and its velocity name."""
    arguments = dict(CASES[case][0], **options)
    setup = build_model(parameters=surface_parameters(**arguments))
    perturb(setup)
    return setup, MODELS[arguments['model']][1]


@pytest.mark.parametrize('case', CASES)
def test_steps_keep_the_velocity_tangential(case):
    """After the initialization, in every stage and aux field, and after 5 steps; mass and energy are conserved by the tendencies."""
    setup, _ = built(case)
    model, stepper = setup.model, setup.timestepper
    x_tangency, aux_tangency = model.get_x_tangency(), model.get_aux_tangency()
    assert x_tangency.normal_part(setup.x0[0]) < 1e-14
    x, x_sub, _ = model.get_full_var('x', split_x_and_aux=True)
    y, _, _ = model.get_full_var('y', split_x_and_aux=True)
    y[0].assign(setup.x0[0])
    for _ in range(5):
        stepper.take_forward_step(x, x_sub, y, setup.t0, setup.dt)
        y[0].assign(x[0])
    assert np.abs(flat(x[0]) - flat(setup.x0[0])).max() > 1e-3
    assert x_tangency.normal_part(x[0]) < 1e-13
    for i in range(stepper.nstages):
        assert x_tangency.normal_part(stepper.Fi[i][0][0]) < 1e-12 and aux_tangency.normal_part(stepper.Fi[i][0][1]) < 1e-13
    solvers = stepper._stage_solvers
    assert all(solver.strategy == 'mass' for solver in solvers.values()), {name: s.fallback_reason for name, s in solvers.items()}
    assert solvers['F0'].mass_solver.method.startswith(CASES[case][1]) and solvers['aux0'].mass_solver.method.startswith(CASES[case][2])
    # energy and mass for a rough state: in the smooth one the terms of the energy rate are so small that round-off exceeds the relative tolerance
    randomize_state(setup.x0[0])
    x_tangency.project(setup.x0[0])
    tendency = euler_tendency(build_like(setup, case))
    rate, size = energy_rate(setup, tendency)
    assert abs(rate) < 1e-10 * size
    assert max(mass_rate(setup, tendency, name) for name in ('h', 'S')) < 1e-11


def build_like(setup, case):
    """The setup with one explicit Euler step, for the semi-discrete tendency at the same state."""
    from dimswe.timestepping import get_timestepper
    from tests.gradient_helpers import SOLVER_PARAMETERS
    parameters = surface_parameters(**dict(CASES[case][0], method='Euler', dt=setup.dt))
    setup.timestepper = get_timestepper(parameters, setup.model, setup.logger, SOLVER_PARAMETERS)
    return setup


@pytest.mark.parametrize('case', ['H1 triangles', 'LP triangles'])
def test_without_the_constraint_the_velocity_leaves_the_surface(case, monkeypatch):
    """Control: with the same forms and plain mass solves the stages have a normal part."""
    monkeypatch.setattr('dimswe.models.Model.constrain_to_surface', lambda self, variables: None)
    setup, _ = built(case)
    monkeypatch.undo()
    from dimswe.tangency import TangencyConstraint
    tendency = euler_tendency(setup)
    assert setup.model.get_x_tangency() is None
    assert TangencyConstraint(tendency.function_space()).normal_part(tendency) > 1e-4


@pytest.mark.parametrize('case', CASES)
def test_gradient_and_hessian_for_the_initial_state(case):
    """The adjoint gradient and the Hessian-vector product for the full initial state are exact (2 steps), also in directions with a normal part."""
    parameters = surface_parameters(**CASES[case][0])
    setup = setup_problem(2, parameters=parameters, prepare=perturb)
    x0 = flat(setup.x0[0])
    direction = np.random.default_rng(40).standard_normal(x0.size)

    def make_problem():
        """The reduced problem at a state near the truth."""
        return setup.optimizer.reduced_problem(x0 * 1.01, opt_type='ics', coeffs0=None, scaling_factors=np.abs(x0) + 1.0)
    _, remainders, rates = assert_repeatable(lambda: taylor_test(make_problem(), direction))
    print(case, remainders, rates)
    assert_taylor_convergence(rates)
    _, remainders, rates, change = assert_repeatable(lambda: reduced_hessian_taylor_test(make_problem, direction))
    print(case, remainders, rates)
    assert_taylor_convergence(rates, remainders=remainders, change=change)
    # the adjoint stages are tangential like the forward ones, and none of the solves fell back
    stepper = setup.timestepper
    assert all(solver.strategy == 'mass' for solver in stepper._stage_solvers.values())
    for i in range(stepper.nstages):
        for stage in (stepper.mui, stepper.Fdoti, stepper.mudoti):
            assert setup.model.get_x_tangency().normal_part(stage[i][0][0]) < 1e-11


@pytest.mark.parametrize('case', ['H1 triangles', 'LP quadrilaterals'])
def test_initial_condition_map(case):
    """The map from initial-condition parameters gives the state of Model.initialize, with tangential and exact tangents."""
    arguments = CASES[case][0]
    setup = build_model(parameters=surface_parameters(**arguments))
    ic_map = ParametricInitialCondition(setup.model, setup.parameters, ['tilt'])
    start = ic_map.get_initial_values(setup.parameters)
    state = ic_map.forward(start)
    velocity = setup.x0[0].subfunctions[0].dat.data_ro.size
    # the densities are projected iteratively by Model.initialize, the velocity directly
    assert np.allclose(state[:velocity], flat(setup.x0[0])[:velocity], rtol=0, atol=1e-12)
    tangent, tangency = ic_map.tangents()[0], setup.model.get_x_tangency()
    assert np.allclose(tangency.project_flat(tangent), tangent, rtol=0, atol=1e-13)
    step = 1e-5
    difference = (ic_map.forward(start + step) - ic_map.forward(start - step)) / (2 * step)
    assert np.allclose(difference, tangent, rtol=0, atol=1e-7 * np.abs(tangent).max())


def test_initial_guess_of_the_workflows():
    """project_initial_state, which repeats Model.initialize for an initial guess, constrains the velocity too."""
    from workflows.opt_helpers import project_initial_state
    setup = build_model(parameters=surface_parameters('LP'))
    guess = project_initial_state(setup.model, setup.parameters, 'guess')
    assert setup.model.get_x_tangency().normal_part(guess) < 1e-14
    assert np.allclose(flat(guess), flat(setup.x0[0]), rtol=0, atol=1e-8)


def test_other_models_are_not_constrained(monkeypatch):
    """Nothing changes for CF on a sphere, whose H(div) velocity is tangential by itself, nor for H1 and LP on flat meshes."""
    cf = build_model(parameters=sphere_parameters('cubed'))
    assert cf.model.get_x_tangency() is None and cf.model.get_aux_tangency() is None and cf.model.get_tangency('v') is None
    monkeypatch.undo()
    for cfg, _ in MODELS.values():
        setup = build_model(cfg)
        assert setup.model.get_x_tangency() is None and setup.timestepper is not None
        velocity = setup.x0[0].subfunctions[0]
        assert velocity.dat.data_ro.shape[1] == 2 and assemble(dot(velocity, velocity) * setup.model.spaces.dx) > 0


@pytest.mark.parametrize('model', MODELS)
def test_the_models_still_raise_on_surfaces(model, monkeypatch):
    """Until their forms are ported (plans/embedded-manifolds-h1-lp-plan.md, phases 2 and 3), H1 and LP raise on spheres as before."""
    monkeypatch.undo()
    with pytest.raises(ValueError, match='only the CF model'):
        build_model(parameters=surface_parameters(model))
