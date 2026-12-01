"""Integration tests of k-form tracers in the CF and LP models (TODO-diff-forms step 5).

The moist thermal shallow-water test configurations are run through run_model with one passive
tracer of every form degree: a 0-form (CG), 1-forms in both 2D complexes (Hdiv and Hcurl) and a
density. The tests check that the runs succeed, write the L2-norm statistics of the non-density
tracers and keep every statistic finite, and that the passive tracers do not change the active
dynamics (one forward step with direct solves agrees with a step without them). The H1 model
rejects tracer degrees.
"""
import h5py
import numpy as np
import pytest

from dimswe.logger import EmptyLogger
from dimswe.models import get_model
from dimswe.parameters import get_parameters
from dimswe.timestepping import get_timestepper
from run_model import run_model
from tests.gradient_helpers import SOLVER_PARAMETERS

pytestmark = pytest.mark.integration

CFGS = {'cf': 'tests/mtswe-cf.cfg', 'lp': 'tests/mtswe-lp.cfg'}
TRACERS = ['T0', 'T1', 'T1c', 'T2']
DEGREES = {'T0': 0, 'T1': 1, 'T1c': 1}
COMPLEXES = {'T1c': 'grad-curl'}


def parameters_for(bracket, tmp_path, name, with_tracers):
    """Parameters of the test cfg, writing to tmp_path/name, with or without the k-form tracers."""
    parameters = get_parameters(CFGS[bracket])
    parameters['output']['outfile_name'] = str(tmp_path / name)
    parameters['output']['output_freq'] = 1  # write the statistics of every step
    if with_tracers:
        parameters['model']['tracer_names'] = list(TRACERS)
        parameters['model']['tracer_degrees'] = dict(DEGREES)
        parameters['model']['tracer_complexes'] = dict(COMPLEXES)
        parameters['initial-conditions']['tracer_init_conds'] = ['gaussian', 'block', 'gaussian', 'block']
        parameters['initial-conditions']['tracer_index_sets'] = {'T1c': ['y']}
    return parameters


def read_statistics(path):
    """All datasets of the statistics in an output file, as numpy arrays keyed by name."""
    with h5py.File(path, 'r') as handle:
        return {name: np.array(handle[name]) for name in handle if isinstance(handle[name], h5py.Dataset)}


@pytest.mark.parametrize("bracket", ['cf', 'lp'])
def test_kform_tracers_run_and_write_statistics(bracket, tmp_path):
    """A run_model run with tracers of every degree succeeds and writes finite statistics."""
    model = run_model(parameters_for(bracket, tmp_path, 'with', True))
    names = model.get_statistics_list()
    for tracer in ('T0', 'T1', 'T1c'):
        assert 'l2norm_' + tracer in names and 'total_' + tracer not in names
    assert 'total_T2' in names and 'l2norm_T2' not in names
    with_tracers = read_statistics(tmp_path / 'with.h5')
    for name in names:
        assert name in with_tracers and np.all(np.isfinite(with_tracers[name])), name
    for tracer in ('T0', 'T1', 'T1c'):
        assert np.all(with_tracers['l2norm_' + tracer] > 0.0)
    assert len(with_tracers['total_energy']) == parameters_for(bracket, tmp_path, 'with', True)['timestepping']['num_steps'] + 1


def forward_step(parameters):
    """One forward step with direct (LU) solves from the parameters' initial condition; returns x1_sub."""
    model = get_model(parameters, EmptyLogger(), has_dynamics_statistics=False)
    coeff, coeff_sub, _ = model.get_coeff_var('coeff')
    timestepper = get_timestepper(parameters, model, EmptyLogger(), SOLVER_PARAMETERS)
    x0, x0_sub, _ = model.get_full_var('x0', split_x_and_aux=True)
    t0 = model.get_t_var()
    model.initialize(x0_sub, t0)
    model.set_coeffs(parameters, coeff_sub)
    timestepper.set_coeff(coeff)
    x1, x1_sub, _ = model.get_full_var('x1', split_x_and_aux=True)
    timestepper.take_forward_step(x1, x1_sub, x0, t0, parameters['timestepping']['dt'])
    return x1_sub


@pytest.mark.parametrize("bracket", ['cf', 'lp'])
def test_kform_tracers_do_not_change_active_dynamics(bracket, tmp_path):
    """Passive k-form tracers leave the velocity/momentum and the active densities unchanged (LU solves).

    The mass matrix is block diagonal, so with direct solves the extra tracer blocks change the
    active fields only at round-off level.
    """
    with_tracers = forward_step(parameters_for(bracket, tmp_path, 'with', True))
    without = forward_step(parameters_for(bracket, tmp_path, 'without', False))
    momentum = 'v' if bracket == 'cf' else 'm'
    for name in (momentum, 'h', 'S', 'Qv', 'Qc', 'Qr'):
        new, old = with_tracers[name].dat.data_ro, without[name].dat.data_ro
        assert np.max(np.abs(new - old)) < 1e-10 * max(1.0, np.max(np.abs(old))), name
    for tracer in TRACERS:
        assert np.all(np.isfinite(with_tracers[tracer].dat.data_ro))


def test_h1_model_rejects_tracer_degrees():
    """Tracer form degrees are a CF/LP feature; the H1 model rejects them."""
    parameters = get_parameters('tests/mtswe-h1.cfg')
    parameters['model']['tracer_degrees'] = {'T': 0}
    with pytest.raises(ValueError):
        get_model(parameters, EmptyLogger())
