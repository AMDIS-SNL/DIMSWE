"""Auxiliary variables whose left-hand side is nonlinear in them: Newton's method in the stages, exact derivatives.

No model of the package has such variables, so the tests change the equations of the CF walls model (tests/tswe-cf-walls.cfg):

    (q, B_h + c B_h³) = (q, ∂H/∂h),    (w, (1 + c |F|²) F) = (w, ∂H/∂v),    (z, h (1 + c |P|²) P) = G(z),

for the ordinary aux variables B_h (DG, inverted cell by cell) and F (H(div), with F · n = 0 on the walls), and for the dependent one
P = momentum_U. The Taylor tests are those of test_essential_walls.py: they pass only if every stage equation is solved to round-off and
the adjoint, tangent-linear and second-order adjoint equations have the operator at the solution, with its derivatives.
"""
import numpy as np
import pytest

pytest.importorskip('firedrake')

from firedrake import Constant, Function, FunctionSpace, TestFunction, TrialFunction, UnitSquareMesh, assemble, derivative, dx, inner  # noqa: E402

from dimswe.assembly import NewtonSolver  # noqa: E402
from dimswe.dynamics import MetriplecticDynamics  # noqa: E402
from dimswe.poisson_brackets import WEIGHTED_MOMENTUM  # noqa: E402
from tests.gradient_helpers import build_model  # noqa: E402
from tests.unit import test_essential_walls as walls  # noqa: E402

LU = {'ksp_type': 'preonly', 'pc_type': 'lu'}
STRENGTH = 0.2


def change_equations(monkeypatch, ordinary=True, dependent=True, left_hand_side=None):
    """Make the left-hand sides nonlinear (module docstring). left_hand_side(B_h) replaces B_h + c B_h³."""
    aux, second = MetriplecticDynamics.compute_aux_expressions, MetriplecticDynamics.compute_dependent_aux_expressions
    depth = left_hand_side or (lambda B: B + STRENGTH * B ** 3)

    def changed_aux(self, x, t, coeff, xhats, terms='all'):
        """The aux equations with the changed left-hand sides of B_h and F."""
        expressions = aux(self, x, t, coeff, xhats, terms=terms)
        expressions['B_h'][0] = inner(xhats['B_h'], depth(x['B_h'])) * self.spaces.dx
        if left_hand_side is None:
            expressions['F'][0] = inner(xhats['F'], (1 + STRENGTH * inner(x['F'], x['F'])) * x['F']) * self.spaces.dx
        return expressions

    def changed_dependent(self, x, t, coeff, hats, terms='all'):
        """The dependent aux equations with the changed left-hand side of momentum_U."""
        expressions = second(self, x, t, coeff, hats, terms=terms)
        P = x[WEIGHTED_MOMENTUM]
        expressions[WEIGHTED_MOMENTUM][0] = inner(hats[WEIGHTED_MOMENTUM], x['h'] * (1 + STRENGTH * inner(P, P)) * P) * self.spaces.dx
        return expressions

    if ordinary:
        monkeypatch.setattr(MetriplecticDynamics, 'compute_aux_expressions', changed_aux)
    if dependent:
        monkeypatch.setattr(MetriplecticDynamics, 'compute_dependent_aux_expressions', changed_dependent)


# ------------------------------------------------------------------------------------------------ the solver
def test_newton_solves_a_pointwise_equation():
    """u + u³ = f in DG0, solved from 0 and from its own solution; the inverse of the operator is a division."""
    space = FunctionSpace(UnitSquareMesh(3, 3), 'DG', 0)
    exact, u, scale = Function(space), Function(space), Constant(1.0)
    exact.dat.data[:] = np.linspace(-2.0, 3.0, exact.dat.data_ro.size)
    test = TestFunction(space)
    residual = inner(test, u + scale * u ** 3 - (exact + scale * exact ** 3)) * dx
    solver = NewtonSolver(residual, u, derivative(residual, u, TrialFunction(space)), LU)
    solver.solve()
    np.testing.assert_allclose(u.dat.data_ro, exact.dat.data_ro, rtol=1e-14)
    assert 3 <= solver.iterations <= 15 and solver.mass_solver.method == 'diagonal'
    solver.solve()
    assert solver.iterations <= 1   # (0 if the residual is exactly 0)
    # a changed coefficient reaches the operator and the residual
    exact.assign(0.5)
    scale.assign(3.0)
    solver.solve()
    np.testing.assert_allclose(u.dat.data_ro, exact.dat.data_ro, rtol=1e-14)


@pytest.mark.parametrize('case, message', [('no root', 'Newton'), ('singular', 'get_aux_initial_guess'), ('not finite', 'get_aux_initial_guess')])
def test_newton_failures_are_errors(case, message):
    """u² + 1 = 0 has no solution; u² = 1 has a singular operator at the guess 0; 1/u = 1 is not finite there."""
    space = FunctionSpace(UnitSquareMesh(2, 2), 'DG', 0)
    u, test = Function(space), TestFunction(space)
    if case == 'no root':
        u.assign(0.7)
    value = {'no root': u ** 2 + 1, 'singular': u ** 2 - 1, 'not finite': 1 / u - 1}[case]
    residual = inner(test, value) * dx
    solver = NewtonSolver(residual, u, derivative(residual, u, TrialFunction(space)), LU)
    with pytest.raises(RuntimeError, match=message):
        solver.solve()


# ------------------------------------------------------------------------------------------------ the stages
def test_the_stage_equations_are_solved(monkeypatch):
    """After a step every nonlinear aux equation holds to round-off, F · n = 0 on the walls, and Newton took few iterations."""
    change_equations(monkeypatch)
    setup = build_model(walls.WALLS_CFG)
    integrator, model = setup.timestepper, setup.model
    x1, x1_sub, _ = model.get_full_var('x1', split_x_and_aux=True)
    integrator.take_forward_step(x1, x1_sub, setup.x0, setup.t0, setup.dt)
    for i in range(integrator.nstages):
        for name in ('aux', 'dependent'):
            solver = integrator._stage_solvers[name + str(i)]
            assert isinstance(solver, NewtonSolver) and 1 <= solver.iterations <= 10, (name, i, solver.iterations)
            _, size = solver._residual()
            var = solver.var.copy(deepcopy=True)
            solver.var.assign(0)
            _, scale = solver._residual()
            solver.var.assign(var)
            assert size < 1e-13 * scale, (name, i, size, scale)
    assert walls.wall_flux(model, x1_sub['F']) < 1e-28 and walls.wall_flux(model, x1_sub['v']) < 1e-28
    B = walls.aux_parts(model, integrator.Fi[0][0])['B_h']
    linear = walls.x_parts(model, setup.x0)
    measure = model.spaces.dx
    left, right = assemble((B + STRENGTH * B ** 3) * measure), assemble((inner(linear['v'], linear['v']) + linear['S']) / 2 * measure)
    assert left == pytest.approx(right, rel=1e-12)


def test_an_initial_guess_starts_a_singular_equation(monkeypatch):
    """B_h³ has no derivative at 0, where the iteration starts by default; with the model's guess it converges."""
    change_equations(monkeypatch, dependent=False, left_hand_side=lambda B: B ** 3)

    def first_stage():
        """The aux of the first stage from the initial state."""
        setup = build_model(walls.WALLS_CFG)
        integrator = setup.timestepper
        integrator.reset_internal_vars()
        integrator.t.assign(setup.t0)
        integrator.dt.assign(setup.dt)
        integrator.xk[0].assign(setup.x0[0])
        integrator.auxsolvers[0].solve()
        return walls.aux_parts(setup.model, integrator.Fi[0][0])['B_h'], walls.x_parts(setup.model, setup.x0), setup.model.spaces.dx

    with pytest.raises(RuntimeError, match='get_aux_initial_guess'):
        first_stage()
    monkeypatch.setattr(MetriplecticDynamics, 'get_aux_initial_guess', lambda self, state, t, coeff, terms='all': {'B_h': 1.0 + 0.1 * state['S']})
    B, x0, measure = first_stage()
    assert assemble(B ** 3 * measure) == pytest.approx(assemble((inner(x0['v'], x0['v']) + x0['S']) / 2 * measure), rel=1e-12)


@pytest.mark.parametrize('equations', ['ordinary', 'dependent'])
def test_tangent_step_taylor(monkeypatch, equations):
    """The tangent-linear step is the derivative of the forward step."""
    change_equations(monkeypatch, ordinary=equations == 'ordinary', dependent=equations == 'dependent')
    walls.test_tangent_step_taylor_with_walls(walls.WALLS_CFG)


def test_second_order_adjoint_step_taylor(monkeypatch):
    """The second-order adjoint step is the derivative of the adjoint step."""
    change_equations(monkeypatch)
    walls.test_second_order_adjoint_step_taylor_with_walls(walls.WALLS_CFG)


def test_gradient_taylor(monkeypatch):
    """The adjoint gradient in the full initial state, through two steps."""
    change_equations(monkeypatch)
    walls.test_ic_gradient_taylor_with_walls(walls.WALLS_CFG)


@pytest.mark.slow
def test_hessp_taylor(monkeypatch):
    """The Hessian-vector product, through two steps."""
    change_equations(monkeypatch)
    walls.test_ic_hessp_taylor_with_walls(walls.WALLS_CFG)
