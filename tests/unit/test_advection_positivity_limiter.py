"""The positivity limiter in the advection model (plans/dg-positivity-limiter-plan.md 3.5, 4.7).

- A slotted cylinder (discontinuous, zero background) transported with SSPRK33 and the limiter, plus
  the positivitylimiter step (LieSplit [SSPRK33, Euler]): the state stays non-negative on the whole
  cell at every step (whole-cell minimum of the Bernstein coefficients), and the total is conserved.
  Without the limiter the same run undershoots, so the test is meaningful.
- The same with bound: zhang-shu (the cell means stay non-negative).
- A non-SSP integrator is rejected for limited densities; the positivitylimiter entry must be Euler
  with one substep; the forcing term needs limited densities.
- The aux variables: the bound's (with the model terms) and the forcing term's (with its own term).
- The default (no positivity_limiter section) leaves the model unchanged: no limiter aux variables.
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
        # Part 2 with the whole-cell bound: after every step the state is non-negative on every cell.
        # Step 0 is the unlimited L2 projection of the discontinuous initial condition, which undershoots.
        assert np.min(stats['rho_cellmin_min'][1:]) >= -1e-12 * scale
    assert np.min(stats['rho_cellmean_min']) >= -1e-12 * scale
    assert np.allclose(stats['total_rho'], stats['total_rho'][0], rtol=1e-11)

    unlimited = make_advection_parameters(2, QUANTITIES, ic='advection-translation', n=8, order=2, ics=CYLINDER)
    unlimited['timestepping'].update({'method': 'SSPRK33', 'dt': 0.01, 'num_steps': 20})
    reference = run(unlimited, tmp_path, 'unlimited')
    undershoot = np.min(reference['rho_cellmin_min'])
    assert undershoot < -1e-6 * scale, f'the unlimited run must undershoot (min {undershoot}, scale {scale})'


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


def test_default_leaves_the_model_unchanged():
    """Without a positivity_limiter section nothing is limited and no aux variables are added."""
    parameters = make_advection_parameters(2, QUANTITIES, ic='advection-translation', n=4)
    model = get_model(copy.deepcopy(parameters), EmptyLogger())
    assert model.get_aux_var_list() == [] and model.dynamics.limited == []
