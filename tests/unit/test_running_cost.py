"""Tests for running costs (dimswe.running_cost), with the penalties of a black box along its own trajectory.

All but the first need Firedrake main (learned components; skipped elsewhere with the reason).

- A running cost needs exactly one LieSplit stage of its term.
- Its means are those of the penalties at fixed states (workflows.penalties.SourcePenalties), given the states that the
  physics sees in the run.
- Taylor tests of the gradient in the weights (CF and H1, both checkpoint modes, subcycled physics, two data blocks) and in
  weights and initial state together, with a cost that dominates the loss.
- An inactive cost leaves loss and gradient unchanged up to the round-off of a repeated gradient; an active one refuses Hessian-vector products.

In parallel: tests/integration/test_learned_components_mpi.py. In the workflow: tests/integration/test_black_box_workflow.py.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import yaml

pytest.importorskip("firedrake")

from dimswe.ml.compat import incompatibility_message, learned_components_problems  # noqa: E402
from dimswe.optimize_common import (  # noqa: E402
    Lagrangian_ODEConstrainedOptimization,
    ObservationL2Objective,
)
from dimswe.timestepping import LieSplittingIntegrator  # noqa: E402
from tests.gradient_helpers import (  # noqa: E402
    assert_repeatable,
    assert_taylor_convergence,
    flat,
    reduced_taylor_test,
    setup_problem,
)
from tests.unit.test_black_box_physics import NAME, write_cfg  # noqa: E402
from tests.unit.test_neural_physics import physics_term, slightly_supersaturated  # noqa: E402

_PROBLEMS = learned_components_problems()
needs_learned_components = pytest.mark.skipif(
    bool(_PROBLEMS), reason="learned components unsupported here: "
    + (incompatibility_message(_PROBLEMS) if _PROBLEMS else ""))

STRENGTHS = {'water': 1.0, 'energy': 0.5, 'entropy': 0.2}
#: sizes near those of random sources with the weights of black_box_problem
SIZES = {'water': 1.0e-2, 'energy': 1.0e-4, 'entropy': 2.0e-4}
NSTEPS = 3


def test_a_running_cost_needs_one_stage_of_its_term():
    """The stage is found by the term's name; none or two are errors, and leave no cost behind."""
    def stepper(termlist):
        """What set_running_cost needs of a LieSplittingIntegrator."""
        return SimpleNamespace(termlist=termlist, subcycle_list=[2, 3, 1])

    cost = SimpleNamespace(term='physics')
    attach = LieSplittingIntegrator.set_running_cost
    one = stepper([['model'], ['physics'], 'limiter'])
    assert attach(one, cost) == 3 and one._cost_stage == 1
    assert attach(one, None) == 0 and one.running_cost is None and one._cost_stage is None
    for termlist in ([['model'], ['limiter'], []], [['physics'], ['model'], 'physics']):
        broken = stepper(termlist)
        with pytest.raises(ValueError, match='exactly one LieSplit stage'):
            attach(broken, cost)
        assert broken.running_cost is None


def black_box_problem(tmp_path, bracket='cf', subcycles=None, strengths=STRENGTHS):
    """(setup, x, cost): three steps from a slightly supersaturated state, random weights, and a cost not attached yet."""
    from workflows.penalties import penalties_on_trajectory

    path = write_cfg(tmp_path, bracket)
    if subcycles is not None:
        with open(path) as handle:
            parameters = yaml.safe_load(handle)
        parameters['timestepping']['subcycle_list'][-1] = subcycles
        with open(path, 'w') as handle:
            yaml.safe_dump(parameters, handle)
    setup = setup_problem(NSTEPS, obs_steps=[1, 3], prepare=slightly_supersaturated, cfg=path)
    x = 0.3 * np.random.default_rng(6).standard_normal(setup.model.get_weights_size())
    return setup, x, penalties_on_trajectory(setup.model, strengths, SIZES)


def assert_gradient(optimizer, x, scale, direction, opt_type='coeffs'):
    """Taylor test of the loss with its running cost, which must be the larger part of it."""
    problem = optimizer.reduced_problem(x, opt_type=opt_type, scaling_factors=scale)
    total = problem.full_fun(x)
    cost = optimizer.running_cost.value()
    print('loss', total, 'of which running cost', cost)
    assert cost > 0.5 * total > 0

    def run_test():
        """One Taylor test on a new problem."""
        make_problem = lambda: optimizer.reduced_problem(x, opt_type=opt_type, scaling_factors=scale)
        return reduced_taylor_test(make_problem, direction, eps_list=list(2.5e-3 * 0.5 ** np.arange(6)))

    _, remainders, rates = assert_repeatable(run_test)
    print(remainders, rates)
    assert_taylor_convergence(rates)


@needs_learned_components
@pytest.mark.jax
@pytest.mark.parametrize("bracket, subcycles", [("cf", 2), ("h1", None)])
def test_means_are_those_of_the_states_the_physics_sees(tmp_path, bracket, subcycles):
    """The defects along the run equal those of SourcePenalties at the same states, each evaluation counted once."""
    from workflows.penalties import SourcePenalties, penalties_on_trajectory, trajectory_report
    from workflows.pretrain_nn import physics_stage_points

    setup, x, _ = black_box_problem(tmp_path, bracket, subcycles)
    model, stepper, optimizer = setup.model, setup.timestepper, setup.optimizer
    optimizer.obj(x, None)
    # the states around every substep of the physics, which is the last stage
    pairs = []
    count = stepper.subcycle_list[-1]
    end = model.get_full_var('end', split_x_and_aux=True)
    for n in range(NSTEPS):
        stepper.reset_internal_vars()
        stepper.take_forward_step(end[0], end[1], optimizer.states[n], optimizer.tns[n], setup.dt)
        states = [full[0][0].copy(deepcopy=True) for full in stepper.xks[-count - 1:]]
        pairs += list(zip(states[:-1], states[1:]))
    assert len(pairs) == NSTEPS * count
    owner = physics_term(model, NAME)
    fixed = SourcePenalties(owner, physics_stage_points(model, owner, pairs, setup.dt / count), STRENGTHS, model.mesh.comm)

    data_loss = optimizer.obj(x, None)
    optimizer.set_running_cost(penalties_on_trajectory(model, STRENGTHS, fixed.sizes))
    total = optimizer.obj(x, None)
    along, expected = trajectory_report(optimizer.running_cost), fixed.report(x)
    print(along, expected)
    assert total - data_loss == pytest.approx(expected['value'], rel=1e-9)
    assert along['relative_defects'] == pytest.approx(expected['relative_defects'], rel=1e-9)
    assert along['negative_entropy_fraction'] == pytest.approx(expected['negative_entropy_fraction'], abs=1e-9)
    assert expected['relative_defects']['water'] > 0


@needs_learned_components
@pytest.mark.jax
@pytest.mark.parametrize("bracket, checkpoint, subcycles", [("h1", "stages", None), ("cf", "states", 2)])
def test_gradient_in_the_weights(tmp_path, bracket, checkpoint, subcycles):
    """Taylor test in the weights, with stored and with recomputed stages."""
    setup, x, cost = black_box_problem(tmp_path, bracket, subcycles)
    optimizer = Lagrangian_ODEConstrainedOptimization(setup.model, setup.timestepper, setup.objective, setup.dt,
                                                      checkpoint=checkpoint)
    optimizer.verbose = False
    optimizer.set_running_cost(cost)
    assert_gradient(optimizer, x, np.abs(x) + 1.0e-2, np.random.default_rng(7).standard_normal(x.size))


@needs_learned_components
@pytest.mark.jax
def test_gradient_in_weights_and_initial_state(tmp_path):
    """Taylor test in weights and initial state, whose gradient gets the cost's sources in the state, on two blocks."""
    setup, x, cost = black_box_problem(tmp_path)
    states = setup.optimizer.states
    setup.optimizer.obj(x, None)
    kept = [[state[0].copy(deepcopy=True), None] for state in states]
    objective = ObservationL2Objective([[kept[0], kept[1]], [kept[1], kept[2]]], [[setup.t0], [setup.t0]], 1, [1],
                                       setup.model.spaces.dx)
    optimizer = Lagrangian_ODEConstrainedOptimization(setup.model, setup.timestepper, objective, setup.dt)
    optimizer.verbose = False
    optimizer.set_running_cost(cost)
    rng = np.random.default_rng(8)
    initial = np.concatenate([flat(kept[0][0]), flat(kept[1][0])])
    # changes of the state of up to about 2e-5, a fiftieth of the unit of the supersaturation: with five times that
    # the first two steps are not in the asymptotic range yet (rates 2.4, 2.2, then 1.98)
    direction = 0.2 * np.concatenate([rng.standard_normal(x.size), 0.03 * rng.standard_normal(initial.size)])
    scale = np.concatenate([np.abs(x) + 1.0e-2, np.ones(initial.size)])
    assert_gradient(optimizer, np.concatenate([x, initial]), scale, direction, opt_type='coeffs+ics')


@needs_learned_components
@pytest.mark.jax
def test_inactive_cost_and_second_derivatives(tmp_path):
    """Strengths of 0 change nothing beyond round-off; an active cost has no Hessian-vector products, also not silently."""
    from workflows.penalties import penalties_on_trajectory

    setup, x, cost = black_box_problem(tmp_path)
    optimizer = setup.optimizer
    loss, gradient = optimizer.obj(x, None), optimizer.jac(x, None)

    def assert_unchanged(name):
        """Loss and gradient are the first ones, up to the last digits that also differ between two equal calls."""
        value, change = optimizer.obj(x, None), np.max(np.abs(optimizer.jac(x, None) - gradient))
        print(name, value - loss, change, 'of', np.max(np.abs(gradient)))
        assert value == pytest.approx(loss, rel=1e-13) and change < 1e-13 * np.max(np.abs(gradient))

    assert_unchanged('repeated without a cost')
    measured = penalties_on_trajectory(setup.model, dict.fromkeys(STRENGTHS, 0.0), SIZES)
    optimizer.set_running_cost(measured)
    assert not measured.active
    assert_unchanged('with an inactive cost')
    assert measured.means()['water'] > 0 and optimizer.reduced_problem(x).has_hessp()

    optimizer.set_running_cost(cost)
    assert not optimizer.reduced_problem(x).has_hessp()
    assert not np.allclose(optimizer.jac(x, None), gradient)
    with pytest.raises(NotImplementedError, match='running cost'):
        optimizer.hessp(x, None, coeffs_dir_arr=x)
    optimizer.set_running_cost(None)
    assert_unchanged('after removing the cost')
