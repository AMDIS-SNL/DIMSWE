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


# ---------------------------------------------------------------------------------------------
# 1D models (TODO-diff-forms step 6)
# ---------------------------------------------------------------------------------------------

def parameters_1d(bracket, tmp_path, name):
    """Thermal shallow water on a periodic line with the 1D gaussian initial condition.

    The step is about 0.02 of the time a gravity wave takes to cross a cell.
    """
    parameters = get_parameters(CFGS[bracket])
    parameters['output']['outfile_name'] = str(tmp_path / name)
    parameters['output']['output_freq'] = 1
    parameters['mesh'] = {'type': 'line-periodic', 'nx': 16, 'simplicial_cells': False}
    parameters['model']['hamiltonian'] = 'tswe'
    parameters['model']['tracer_names'] = ['T0', 'T1']
    parameters['model']['tracer_degrees'] = {'T0': 0}
    parameters['initial-conditions'] = {'name': 'gaussian', 'tracer_init_conds': ['gaussian', 'block'],
                                        'dg_tracer_init_conds': []}
    parameters['timestepping']['dt'] = 1.7e-3
    parameters['timestepping']['num_steps'] = 3
    return parameters


@pytest.mark.parametrize("bracket", ['cf', 'lp'])
def test_1d_model_runs(bracket, tmp_path):
    """1D CF/LP thermal shallow water runs through run_model and writes finite statistics."""
    model = run_model(parameters_1d(bracket, tmp_path, 'line'))
    statistics = read_statistics(tmp_path / 'line.h5')
    for name in model.get_statistics_list():
        assert name in statistics and np.all(np.isfinite(statistics[name])), name
    assert 'l2norm_T0' in statistics and 'total_T1' in statistics
    # No vorticity or Coriolis diagnostics in 1D.
    assert not {'q', 'eta', 'zeta', 'coriolis'} & set(model.get_diagnostics_list())


@pytest.mark.parametrize("bracket", ['cf', 'lp'])
def test_1d_model_conserves_mass_and_energy(bracket, tmp_path):
    """One LU forward step of the 1D model conserves the densities exactly and the energy to O(dt^5)."""
    from firedrake import assemble, dx
    parameters = parameters_1d(bracket, tmp_path, 'line')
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
    hamiltonian = model.dynamics.hamiltonian
    for name in ('h', 'S', 'T1'):
        before, after = assemble(x0_sub[name] * dx), assemble(x1_sub[name] * dx)
        assert abs(after - before) < 1e-12 * abs(before), name
    energy_before = assemble(hamiltonian.compute_total_energy(x0_sub) * dx)
    energy_after = assemble(hamiltonian.compute_total_energy(x1_sub) * dx)
    assert abs(energy_after - energy_before) < 1e-8 * abs(energy_before), (energy_before, energy_after)
    # the gaussian IC is not at rest after one step: the velocity/momentum is nonzero
    momentum = 'v' if bracket == 'cf' else 'm'
    assert np.max(np.abs(x1_sub[momentum].dat.data_ro)) > 0.0


# ---------------------------------------------------------------------------------------------
# Natural boundary conditions (TODO-diff-forms step 7)
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("bracket", ['cf', 'lp'])
@pytest.mark.parametrize("mode", ['initial-condition', 'homogeneous'])
def test_bounded_rectangle_with_natural_faces_runs(bracket, mode, tmp_path):
    """CF/LP on a bounded rectangle with natural faces (data from the double vortex, or extrapolated)."""
    parameters = parameters_for(bracket, tmp_path, 'box', False)
    parameters['mesh']['type'] = 'rectangle'
    parameters['model']['boundary_conditions'] = {face: 'natural' for face in ('left', 'right', 'bottom', 'top')}
    parameters['model']['boundary_data'] = mode
    model = run_model(parameters)
    statistics = read_statistics(tmp_path / 'box.h5')
    for name in model.get_statistics_list():
        assert name in statistics and np.all(np.isfinite(statistics[name])), name
    for dens in ('h', 'S', 'Qv'):
        assert 'boundary_flux_' + dens in statistics


@pytest.mark.parametrize("bracket", ['cf', 'lp'])
def test_bounded_line_with_natural_faces_runs(bracket, tmp_path):
    """1D CF/LP on a bounded line with natural faces (gaussian data)."""
    parameters = parameters_1d(bracket, tmp_path, 'segment')
    parameters['mesh']['type'] = 'line'
    parameters['model']['boundary_conditions'] = {'left': 'natural', 'right': 'natural'}
    model = run_model(parameters)
    statistics = read_statistics(tmp_path / 'segment.h5')
    for name in model.get_statistics_list():
        assert name in statistics and np.all(np.isfinite(statistics[name])), name
    assert 'boundary_flux_h' in statistics


def test_missing_boundary_conditions_on_bounded_mesh_is_an_error(tmp_path):
    """A CF/LP model on a bounded mesh needs a BC for every face (it used to run without boundary terms)."""
    parameters = parameters_for('lp', tmp_path, 'box', False)
    parameters['mesh']['type'] = 'rectangle'
    with pytest.raises(ValueError):
        get_model(parameters, EmptyLogger())


def test_h1_model_rejects_boundary_conditions():
    """Boundary conditions are a CF/LP feature; the H1 model rejects them."""
    parameters = get_parameters('tests/mtswe-h1.cfg')
    parameters['model']['boundary_conditions'] = {'left': 'natural'}
    with pytest.raises(ValueError):
        get_model(parameters, EmptyLogger())


# ---------------------------------------------------------------------------------------------
# Essential CF walls and the q variant (TODO-diff-forms step 8)
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("upwind_v", [True, False])
def test_cf_walls_run(upwind_v, tmp_path):
    """run_model on the CF wall cfg (and its q variant): finite statistics, exact mass, no boundary flux stats."""
    parameters = get_parameters('tests/tswe-cf-walls.cfg')
    parameters['output']['outfile_name'] = str(tmp_path / 'walls')
    parameters['spatial-discretization']['upwind_v'] = upwind_v
    model = run_model(parameters)
    statistics = read_statistics(tmp_path / 'walls.h5')
    for name in model.get_statistics_list():
        assert name in statistics and np.all(np.isfinite(statistics[name])), name
    assert not any(name.startswith('boundary_flux_') for name in statistics)
    # run_model uses iterative (CG) mass solves, so the mass is conserved to the solver tolerance
    mass = statistics['total_h']
    assert np.max(np.abs(mass - mass[0])) < 1e-6 * abs(mass[0])


@pytest.mark.parametrize("upwind_v", [True, False])
def test_cf_q_variant_runs_periodic(upwind_v, tmp_path):
    """The CF q variant (upwind_v: false) runs on the periodic double vortex, like the upwinded vorticity."""
    parameters = parameters_for('cf', tmp_path, 'qvar', False)
    parameters['spatial-discretization']['upwind_v'] = upwind_v
    model = run_model(parameters)
    statistics = read_statistics(tmp_path / 'qvar.h5')
    for name in model.get_statistics_list():
        assert name in statistics and np.all(np.isfinite(statistics[name])), name
    assert ('q' in model.get_aux_var_list()) == (not upwind_v)


def test_lp_open_essential_faces_are_not_implemented():
    """Essential faces are walls on LP too: an initial condition with normal flow through them (the double vortex, whose wind is small
    but not zero there) raises NotImplementedError. LP models with walls: tests/unit/test_walls_lp_h1.py."""
    parameters = get_parameters(CFGS['lp'])
    parameters['mesh']['type'] = 'rectangle'
    parameters['model']['boundary_conditions'] = {face: 'essential' for face in ('left', 'right', 'bottom', 'top')}
    with pytest.raises(NotImplementedError, match='walls only'):
        get_model(parameters, EmptyLogger())


def test_cf_open_essential_faces_are_not_implemented():
    """Essential CF faces with normal flow in the initial condition (open faces) raise NotImplementedError."""
    parameters = get_parameters('tests/tswe-cf-walls.cfg')
    # periodic in x, walls on the y faces: the density wave's v = (0, sin 2 pi x) flows through them
    parameters['mesh']['periodic_directions'] = ['x']
    parameters['model']['boundary_conditions'] = {'bottom': 'essential', 'top': 'essential'}
    with pytest.raises(NotImplementedError):
        get_model(parameters, EmptyLogger())
