"""The positivity limiter in the advection model (plans/dg-positivity-limiter-plan.md 3.5, 4.7).

- A slotted cylinder (discontinuous, zero background) transported with SSPRK33 and the limiter, plus
  the positivitylimiter step (LieSplit [SSPRK33, Euler]): the state stays non-negative on the whole
  cell at every step, the limited initial state included (whole-cell minimum of the Bernstein
  coefficients), and the total is conserved. With initial_condition: false step 0 undershoots.
  Without the limiter the same run undershoots, so the test is meaningful.
- The same with bound: zhang-shu (the cell means stay non-negative).
- A non-SSP integrator is rejected for limited densities; the positivitylimiter entry must be Euler
  with one substep; the forcing term needs limited densities.
- The aux variables: the bound's (with the model terms) and the forcing term's (with its own term).
- The default (no positivity_limiter section) limits every density and needs an SSP integrator;
  densities: [] leaves the model unlimited.
"""
import copy

import h5py
import numpy as np
import pytest

from dimswe.logger import EmptyLogger
from dimswe.models import get_model
from tests.conftest import make_advection_parameters

QUANTITIES = [{'name': 'rho'}]
CYLINDER = {'width': 0.3, 'profiles': {'rho': 'slotted-cylinder'}, 'background': 0.0}  # densities default to background 1


def limited_parameters(bound='bernstein', part2=True, method='SSPRK33', steps=20):
    """Advection of a slotted cylinder with the limiter (and its positivitylimiter step)."""
    parameters = make_advection_parameters(2, QUANTITIES, ic='advection-translation', n=8, order=2, ics=CYLINDER)
    parameters['spatial-discretization']['positivity_limiter'] = {'densities': ['rho'], 'bound': bound,
                                                                  'width': 1e-8}
    parameters['timestepping'].update({'dt': 0.01, 'num_steps': steps})
    if part2:
        parameters['model']['forcing_terms'] = ['positivitylimiter']
        parameters['timestepping'].update({'method': 'LieSplit', 'timestepper_list': [method, 'Euler'],
                                           'termlist': [['model'], ['positivitylimiter']], 'subcycle_list': [1, 1]})
    else:
        parameters['timestepping']['method'] = method
    return parameters


def run(parameters, tmp_path, name):
    """Run the model and return its statistics."""
    from run_model import run_model
    parameters['output'].update({'outfile_name': str(tmp_path / name)})
    run_model(parameters)
    with h5py.File(tmp_path / (name + '.h5'), 'r') as handle:
        return {key: np.array(handle[key]) for key in handle.keys() if not isinstance(handle[key], h5py.Group)}


@pytest.mark.parametrize('bound', ['bernstein', 'zhang-shu'])
def test_limited_slotted_cylinder_stays_positive(bound, tmp_path):
    """With the limiter the minimum stays >= 0 (round-off) and the total is conserved; without it, it does not."""
    stats = run(limited_parameters(bound), tmp_path, 'limited')
    scale = np.max(stats['max_rho'])
    if bound == 'bernstein':
        # Part 2 with the whole-cell bound: the state is non-negative on every cell at every step,
        # step 0 included (the initial state is limited too: initial_condition, the default)
        assert np.min(stats['rho_cellmin_min']) >= -1e-12 * scale
    assert np.min(stats['rho_cellmean_min']) >= -1e-12 * scale
    assert np.allclose(stats['total_rho'], stats['total_rho'][0], rtol=1e-11)

    unlimited = make_advection_parameters(2, QUANTITIES, ic='advection-translation', n=8, order=2, ics=CYLINDER)
    unlimited['timestepping'].update({'method': 'SSPRK33', 'dt': 0.01, 'num_steps': 20})
    reference = run(unlimited, tmp_path, 'unlimited')
    undershoot = np.min(reference['rho_cellmin_min'])
    assert undershoot < -1e-6 * scale, f'the unlimited run must undershoot (min {undershoot}, scale {scale})'


def test_initial_state_limiting_is_optional(tmp_path):
    """With initial_condition: false the projected slotted cylinder undershoots at step 0, and not after it."""
    parameters = limited_parameters(steps=2)
    parameters['spatial-discretization']['positivity_limiter']['initial_condition'] = False
    stats = run(parameters, tmp_path, 'unlimited_ic')
    scale = np.max(stats['max_rho'])
    assert stats['rho_cellmin_min'][0] < -1e-6 * scale
    assert np.min(stats['rho_cellmin_min'][1:]) >= -1e-12 * scale
    limited = run(limited_parameters(steps=2), tmp_path, 'limited_ic')
    # the limiter conserves the projected mass
    assert np.isclose(limited['total_rho'][0], stats['total_rho'][0], rtol=1e-12)


def test_non_ssp_integrator_is_rejected():
    """RK4 with a limited density raises, naming an SSP method and how to switch the limiter off."""
    parameters = limited_parameters(part2=False, method='RK4')
    with pytest.raises(ValueError, match='SSPKG64'):
        get_model(parameters, EmptyLogger())


def test_positivity_limiter_entry_rules():
    """The positivitylimiter entry must be Euler with one substep; the term needs limited densities."""
    parameters = limited_parameters()
    parameters['timestepping']['timestepper_list'] = ['SSPRK33', 'RK4']
    with pytest.raises(ValueError, match='Euler'):
        get_model(parameters, EmptyLogger())
    parameters = limited_parameters()
    parameters['timestepping']['subcycle_list'] = [1, 2]
    with pytest.raises(ValueError, match='one substep'):
        get_model(parameters, EmptyLogger())
    parameters = limited_parameters()
    parameters['spatial-discretization']['positivity_limiter']['densities'] = []
    with pytest.raises(ValueError, match='no density is limited'):
        get_model(parameters, EmptyLogger())


def test_aux_variables_of_the_terms():
    """The transport owns the bound aux variable, the forcing term its own ('_s')."""
    model = get_model(limited_parameters(), EmptyLogger())
    transport = ['rho_bern' + str(j) for j in range(4)]       # DQ1: four Bernstein coefficients
    state = ['rho_bern_s' + str(j) for j in range(4)]
    assert model.get_aux_var_list(terms=['model']) == transport
    assert model.get_aux_var_list(terms=['positivitylimiter']) == state
    assert model.get_aux_var_list() == transport + state
    zhang_shu = get_model(limited_parameters('zhang-shu'), EmptyLogger())
    assert zhang_shu.get_aux_var_list(terms=['model']) == ['rho_mean', 'rho_npow']


def test_default_limits_every_density():
    """Without a positivity_limiter section every density is limited ('auto'), and RK4 is rejected.

    densities: [] restores the unlimited model: no aux variables, RK4 allowed.
    """
    parameters = make_advection_parameters(2, [{'name': 'rho'}, {'name': 'phi', 'degree': 0}], n=4)
    del parameters['spatial-discretization']['positivity_limiter']
    with pytest.raises(ValueError, match='SSPKG64'):
        get_model(copy.deepcopy(parameters), EmptyLogger())
    parameters['timestepping']['method'] = 'SSPRK54'
    model = get_model(copy.deepcopy(parameters), EmptyLogger())
    assert model.dynamics.limited == ['rho'] and model.initial_state_limiter is not None
    parameters['spatial-discretization']['positivity_limiter'] = {'densities': []}
    parameters['timestepping']['method'] = 'RK4'
    model = get_model(copy.deepcopy(parameters), EmptyLogger())
    assert model.get_aux_var_list() == [] and model.dynamics.limited == [] and model.initial_state_limiter is None
