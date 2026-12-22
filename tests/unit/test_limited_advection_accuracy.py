"""Accuracy of limited advection, and limited runs on simplices and hexahedra (plans/dg-positivity-limiter-plan.md section 7).

- Smooth data well above zero: the limited error equals the unlimited one, for both bounds (the limiter is the
  identity up to the squared width).
- Smooth data that come close to zero: the limited scheme still converges. The Bernstein coefficients lie O(h^2)
  below the minimum there, so for DG2 its order may drop towards 2; the point-set bound keeps the order.
- Limited runs of a slotted cylinder on triangles and of a cosine bell on hexahedra (rotation, natural faces): the state
  stays non-negative at every step.
"""
import numpy as np
import pytest

pytest.importorskip('firedrake')

from dimswe.logger import EmptyLogger  # noqa: E402
from dimswe.models import get_model  # noqa: E402
from dimswe.timestepping import get_timestepper  # noqa: E402
from tests.conftest import make_advection_parameters  # noqa: E402
from tests.gradient_helpers import SOLVER_PARAMETERS  # noqa: E402

FINAL_TIME = 0.25


def run_statistics(parameters):
    """The statistics of a run with direct solves."""
    model = get_model(parameters, EmptyLogger())
    timestepper = get_timestepper(parameters, model, EmptyLogger(), SOLVER_PARAMETERS)
    x, x_sub, _ = model.get_full_var('x', split_x_and_aux=True)
    x_new, x_new_sub, _ = model.get_full_var('x_new', split_x_and_aux=True)
    t = model.get_t_var()
    model.initialize(x_sub, t)
    model.create_statistics(x_sub, t, None)
    model.compute_statistics(0, 0)
    dt = parameters['timestepping']['dt']
    for i in range(parameters['timestepping']['num_steps']):
        timestepper.take_forward_step(x_new, x_new_sub, x, t, dt)
        x[0].assign(x_new[0])
        t.assign(float(t) + dt)
        model.compute_statistics(i + 1, i + 1)
    return model.get_statistics()


def translation_error(n, order, limiter, background):
    """The L2 error of a translated 1D Gaussian at FINAL_TIME, with a time error well below the space error."""
    parameters = make_advection_parameters(1, [{'name': 'rho'}], n=n, order=order, positivity_limiter=limiter,
                                           ics={'width': 0.12, 'background': background})
    nsteps = int(np.ceil(FINAL_TIME * n / 0.1))
    parameters['timestepping'].update({'method': 'SSPRK54', 'dt': FINAL_TIME / nsteps, 'num_steps': nsteps})
    statistics = run_statistics(parameters)
    if limiter['densities']:
        assert np.min(statistics['rho_cellmean_min']) >= -1e-12
    return statistics['l2error_rho'][nsteps]


@pytest.mark.parametrize('order', [2, 3])
def test_limiter_does_not_change_the_order(order):
    """Order k + 1 for data above zero with both bounds; near zero the point-set bound keeps it, Bernstein is >= 1.7."""
    def rate(limiter, background):
        """(errors, observed order) between 16 and 32 cells."""
        errors = [translation_error(n, order, limiter, background) for n in (16, 32)]
        return errors, np.log2(errors[0] / errors[1])
    unlimited, unlimited_rate = rate({'densities': []}, 1.0)
    assert unlimited_rate > order - 0.4
    for bound in ('bernstein', 'zhang-shu'):
        errors, observed = rate({'densities': ['rho'], 'bound': bound}, 1.0)
        assert np.allclose(errors, unlimited, rtol=1e-2), (bound, errors, unlimited)
        near_zero, observed = rate({'densities': ['rho'], 'bound': bound}, 0.0)
        print('order', order, bound, 'near zero', near_zero, observed, 'unlimited', unlimited, unlimited_rate)
        assert observed > (order - 0.6 if bound == 'zhang-shu' else 1.7), (bound, near_zero)


@pytest.mark.parametrize('bound', ['bernstein', 'zhang-shu'])
def test_triangles_stay_nonnegative(bound):
    """A slotted cylinder on triangles with LieSplit [SSPRK33, Euler]."""
    parameters = make_advection_parameters(
        2, [{'name': 'rho'}], n=8, order=2, simplicial=True, positivity_limiter={'densities': ['rho'], 'bound': bound},
        ics={'width': 0.3, 'profiles': {'rho': 'slotted-cylinder'}, 'background': 0.0})
    parameters['model']['forcing_terms'] = ['positivitylimiter']
    parameters['timestepping'].update({'method': 'LieSplit', 'timestepper_list': ['SSPRK33', 'Euler'], 'dt': 0.01,
                                       'termlist': [['model'], ['positivitylimiter']], 'subcycle_list': [1, 1],
                                       'num_steps': 10})
    statistics = run_statistics(parameters)
    assert np.max(statistics['positivity_courant']) < 1.0
    assert np.min(statistics['rho_cellmean_min']) >= -1e-12
    if bound == 'bernstein':
        assert np.min(statistics['rho_cellmin_min']) >= -1e-12
    assert np.allclose(statistics['total_rho'], statistics['total_rho'][0], rtol=1e-11)


def test_hexahedra_stay_nonnegative():
    """A cosine bell on a zero background rotating in a box of hexahedra with natural faces."""
    parameters = make_advection_parameters(
        3, [{'name': 'rho'}], ic='advection-rotation', periodic=False, n=4, order=2,
        positivity_limiter={'densities': ['rho']},
        ics={'width': 0.3, 'profiles': {'rho': 'cosine-bell'}, 'background': 0.0, 'period': 1.0, 'axis': [1.0, 1.0, 1.0]})
    parameters['model']['forcing_terms'] = ['positivitylimiter']
    parameters['timestepping'].update({'method': 'LieSplit', 'timestepper_list': ['SSPRK33', 'Euler'], 'dt': 0.005,
                                       'termlist': [['model'], ['positivitylimiter']], 'subcycle_list': [1, 1],
                                       'num_steps': 4})
    statistics = run_statistics(parameters)
    print('positivity courant', statistics['positivity_courant'])
    assert np.max(statistics['positivity_courant']) < 1.0
    assert np.min(statistics['rho_cellmin_min']) >= -1e-12
