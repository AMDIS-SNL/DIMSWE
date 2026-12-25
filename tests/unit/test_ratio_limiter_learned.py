"""The term 'ratiolimiter' with a learned Hamiltonian in entropy form (dimswe.ratio_limiter, dimswe.neural_hamiltonians).

Mixing Eta and Qv within the cells releases energy, which the term returns as heat. With a learned energy

- the total learned energy is kept to round-off for the residual architecture, for both energy parts;
- an untrained network that replaces the analytic energy, with a temperature of any sign, gives a finite state with the same
  mass of h and Qv;
- Taylor tests of the gradient and the Hessian-vector product in [residual_scale, weights] go through the heat (slow).

Needs Firedrake main (skipped elsewhere with the reason).
"""
import numpy as np
import pytest

pytest.importorskip('firedrake')

from firedrake import assemble  # noqa: E402

from dimswe.ml.compat import incompatibility_message, learned_components_problems  # noqa: E402
from dimswe.timestepping import Euler  # noqa: E402
from tests.unit.test_neural_hamiltonian import randomize_weights  # noqa: E402
from tests.unit.test_ratio_limiter import entropy_parameters, noisy_state  # noqa: E402

_PROBLEMS = learned_components_problems()
pytestmark = [pytest.mark.jax, pytest.mark.skipif(bool(_PROBLEMS), reason='learned components unsupported here: '
                                                  + (incompatibility_message(_PROBLEMS) if _PROBLEMS else ''))]


def learned_parameters(architecture='residual', energy_part='equation_of_state', residual_scale=2e-3, **changes):
    """The entropy-form cfg of test_ratio_limiter with a small network (it changes the temperature by some ten percent)."""
    parameters = entropy_parameters(**changes)
    parameters['model']['hamiltonian'] += '-nn'
    parameters['neural_hamiltonian'] = {
        'energy_part': energy_part, 'architecture': architecture, 'hidden': [4], 'activation': 'tanh', 'seed': 0,
        'residual_scale': residual_scale, 'treat_as_coeffs': architecture == 'residual', 'weights_file': None}
    return parameters


def limited_step(setup, heat=True):
    """One Euler step of ratiolimiter from the setup's state: its state, and the changes of the energy and the masses."""
    from tests.gradient_helpers import SOLVER_PARAMETERS
    model, dt = setup.model, 5e-3
    model.set_timestep(dt)
    term = next(term for term in model.dynamics.forcing_terms if term.name == 'ratiolimiter')
    hamiltonian = term.hamiltonian
    if not heat:
        term.hamiltonian = None
    try:
        stepper = Euler(model, setup.logger, SOLVER_PARAMETERS, terms=['ratiolimiter'])
        if model.has_coeff():
            stepper.set_coeff(setup.coeff)
        x1, state, _ = model.get_full_var('x1', split_x_and_aux=True)
        stepper.take_forward_step(x1, state, setup.x0, 0.0, dt)
    finally:
        term.hamiltonian = hamiltonian
    dx = model.spaces.dx

    def totals(x):
        """The total learned energy and the masses of h and Qv."""
        return np.array([assemble(hamiltonian.total_energy_form(x, setup.coeff_sub, dx)), assemble(x['h'] * dx), assemble(x['Qv'] * dx)])
    before = totals(setup.x0_sub)
    return state, (totals(state) - before) / before


def noisy_setup(parameters, amplitude=0.1):
    """A model with random network weights, at a state that the limiter changes."""
    from tests.gradient_helpers import build_model
    setup = build_model(parameters=parameters)
    randomize_weights(setup.model.dynamics.hamiltonian)
    noisy_state(setup, amplitude=amplitude)
    return setup


@pytest.mark.parametrize('bracket, energy_part', [('cf', 'equation_of_state'), ('lp', 'potential')])
def test_learned_energy_is_kept(bracket, energy_part):
    """Residual: the released energy, network part included, comes back as heat; without the heat it is lost."""
    setup = noisy_setup(learned_parameters(energy_part=energy_part, bracket=bracket))
    # the network's part of the energy must matter
    model = setup.model
    learned = assemble(model.dynamics.hamiltonian.learned_density(setup.x0_sub, setup.coeff_sub)
                       * model.dynamics.hamiltonian.point_space.measure)
    assert abs(learned) > 1e-6
    _, without = limited_step(setup, heat=False)
    _, change = limited_step(setup)
    print(bracket, energy_part, 'network energy', learned, 'without heat', without, 'with heat', change)
    assert abs(without[0]) > 1e-7
    assert abs(change[0]) < 1e-4 * abs(without[0])
    assert np.all(np.abs(change[1:]) < 1e-12)


def test_a_network_that_replaces_the_energy():
    """mlp, untrained: its temperature may have any sign, and the state must stay finite."""
    state, change = limited_step(noisy_setup(learned_parameters(architecture='mlp', bracket='cf'), amplitude=0.02))
    for name, function in state.items():
        assert np.all(np.isfinite(function.dat.data_ro)), name
    assert np.all(np.abs(change[1:]) < 1e-12)


@pytest.mark.slow
def test_parameter_derivatives_go_through_the_heat():
    """Taylor tests of the gradient and the Hessian-vector product in [residual_scale, weights], dry, two Euler stages."""
    from tests.gradient_helpers import (assert_taylor_convergence, flat, hessian_taylor_test, reduced_taylor_test,
                                        setup_problem)
    parameters = learned_parameters(bracket='lp', limiter={'width': 0.2}, terms=['ratiolimiter'], n=3, dry=True)
    parameters['timestepping']['timestepper_list'] = ['Euler', 'Euler']
    parameters['spatial-discretization']['upwind_width'] = 0.5
    setup = setup_problem(1, parameters=parameters, prepare=lambda setup: noisy_state(setup, amplitude=0.3))
    model = setup.model
    rng = np.random.default_rng(5)
    weights = model.get_numpy_weights() + 0.1 * rng.standard_normal(model.get_weights_size())
    x = np.concatenate([flat(setup.coeff) * 1.05, weights])
    eps_list = list(2.5e-3 * 0.5 ** np.arange(6))

    def make_problem():
        """A fresh reduced problem in the parameters."""
        return setup.optimizer.reduced_problem(x, opt_type='coeffs', scaling_factors=np.abs(x) + 1e-2)
    _, remainders, rates = reduced_taylor_test(make_problem, rng.standard_normal(x.size), eps_list=eps_list)
    print('gradient', remainders, rates)
    assert_taylor_convergence(rates)
    direction = 0.1 * (np.abs(x) + 1e-2) * rng.standard_normal(x.size)
    full_jac = setup.optimizer.reduced_problem(x, opt_type='coeffs').full_jac
    _, remainders, rates, change = hessian_taylor_test(full_jac, setup.optimizer.full_hessp('coeffs'), x, direction, eps_list=eps_list)
    print('hessp', remainders, rates)
    assert_taylor_convergence(rates, remainders=remainders, change=change)
