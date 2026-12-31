"""Integration tests of the advection model: cfgs, run_model and plotting (TODO-advection-model step 6).

- run_model on the test cfgs (translation of every quantity type, the time-dependent deformation
  flow, the bounded 2D rotation): the checkpoint holds the state, aux and diagnostic fields, the
  VTK file exists, and every statistic is finite (NaN errors only for the deformation's
  unknown-solution times);
- a 3D variant of the rotation cfg runs (statistics only);
- the root example cfgs are valid (the model builds; no run);
- plot_advection writes the statistics figures, animations and the numerical-vs-exact pair (and
  only statistics in 3D); plot_model.py dispatches advection and rejects unknown model types;
- plot_adv_dens and the advection plotter share the vector-variable rule.
"""
import os
import subprocess
import sys

import h5py
import numpy as np
import pytest

from dimswe.logger import EmptyLogger
from dimswe.models import get_model
from dimswe.parameters import get_parameters
from run_model import run_model

pytestmark = pytest.mark.integration

TEST_CFGS = ['tests/advection.cfg', 'tests/advection-td.cfg', 'tests/advection-rotation.cfg']
EXAMPLE_CFGS = ['cfg/advection.cfg', 'cfg/advection-rotation-3d.cfg', 'cfg/advection-reversing.cfg']


def parameters_for(cfg, tmp_path, name=None):
    """The cfg's parameters, writing to tmp_path/name."""
    parameters = get_parameters(cfg)
    name = name or os.path.splitext(os.path.basename(cfg))[0]
    parameters['output']['outfile_name'] = str(tmp_path / name)
    return parameters


def read_statistics(path):
    """All datasets of a checkpoint file, as numpy arrays keyed by name."""
    with h5py.File(path, 'r') as handle:
        return {name: np.array(handle[name]) for name in handle if isinstance(handle[name], h5py.Dataset)}


@pytest.mark.parametrize("cfg", TEST_CFGS)
def test_run_model_on_test_cfgs(cfg, tmp_path):
    """run_model writes the checkpoint, the VTK output and finite statistics for every test cfg."""
    parameters = parameters_for(cfg, tmp_path)
    model = run_model(parameters)
    base = parameters['output']['outfile_name']
    assert os.path.exists(base + '.h5') and os.path.exists(base + '.pvd')
    statistics = read_statistics(base + '.h5')
    nstat = parameters['timestepping']['num_steps'] // parameters['output']['stat_freq'] + 1
    deformation = parameters['initial-conditions']['name'] == 'advection-deformation'
    for name in model.get_statistics_list():
        values = statistics[name]
        assert values.shape == (nstat,), name
        if deformation and name.startswith('l2error_'):
            assert np.isfinite(values[0]) and np.all(np.isnan(values[1:])), name
        else:
            assert np.all(np.isfinite(values)), name
    # the fields are in the checkpoint
    from firedrake import CheckpointFile
    with CheckpointFile(base + '.h5', 'r') as checkpoint:
        mesh = checkpoint.load_mesh()
        names = model.get_x_var_list() + model.get_diagnostics_list()
        if parameters['output']['output_aux_vars']:
            names += model.get_aux_var_list()
        for name in names:
            checkpoint.load_function(mesh, name, idx=parameters['timestepping']['num_steps'] // parameters['output']['output_freq'])
    assert (model.velocity_mode == 'aux') == deformation


def test_3d_rotation_runs(tmp_path):
    """A 3D variant of the rotation test cfg (box 4^3, order 1, a few steps) runs with finite statistics."""
    parameters = parameters_for('tests/advection-rotation.cfg', tmp_path, 'rotation3d')
    parameters['mesh'].update({'type': 'box', 'nx': 4, 'ny': 4, 'nz': 4})
    parameters['spatial-discretization']['order'] = 1
    parameters['model']['quantities'] = [{'name': 'a0', 'degree': 0}, {'name': 'a1', 'degree': 1, 'index_set': ['z']},
                                         {'name': 'a2', 'degree': 2}, {'name': 'a3'}, {'name': 'm', 'bundle': 'CV'}]
    parameters['model']['boundary_conditions'] = {face: 'natural' for face in
                                                  ('left', 'right', 'bottom', 'top', 'back', 'front')}
    parameters['initial-conditions']['axis'] = [1.0, 1.0, 1.0]
    parameters['timestepping'].update({'num_steps': 2, 'dt': 0.01})
    model = run_model(parameters)
    statistics = read_statistics(parameters['output']['outfile_name'] + '.h5')
    for name in model.get_statistics_list():
        assert np.all(np.isfinite(statistics[name])), name
    assert 'l2error_a2' in statistics and 'boundary_flux_a3' in statistics


@pytest.mark.parametrize("cfg", EXAMPLE_CFGS)
def test_example_cfgs_build(cfg):
    """The annotated example cfgs are valid: the model builds (its spaces, velocity mode and statistics)."""
    model = get_model(get_parameters(cfg), EmptyLogger())
    assert model.get_x_var_list() and model.get_statistics_list()


def test_plot_advection(tmp_path):
    """plot_advection writes the statistics figures, animations and the numerical-vs-exact pair."""
    matplotlib = pytest.importorskip('matplotlib')
    matplotlib.use('Agg')
    from dimswe.plotting.plot_advection import plot_advection
    parameters = parameters_for('tests/advection.cfg', tmp_path)
    model = run_model(parameters)
    written = plot_advection(parameters, outdir=str(tmp_path / 'plots'))
    for name in model.get_x_var_list():
        assert str(tmp_path / 'plots' / (name + '-statistics.png')) in written
        assert os.path.exists(tmp_path / 'plots' / (name + '-final.png'))
        assert os.path.exists(tmp_path / 'plots' / (name + '-exact.png'))
        assert os.path.exists(tmp_path / 'plots' / (name + '-mov.webp'))
    assert os.path.exists(tmp_path / 'plots' / 'rho-positivity.png')
    for path in written:
        assert os.path.exists(path) and os.path.getsize(path) > 0, path


def test_plot_advection_3d_writes_statistics_only(tmp_path):
    """In 3D only the statistics figures are written."""
    matplotlib = pytest.importorskip('matplotlib')
    matplotlib.use('Agg')
    from dimswe.plotting.plot_advection import plot_advection
    parameters = parameters_for('tests/advection-rotation.cfg', tmp_path, 'rotation3d')
    parameters['mesh'].update({'type': 'box', 'nx': 3, 'ny': 3, 'nz': 3})
    parameters['spatial-discretization']['order'] = 1
    parameters['model']['quantities'] = [{'name': 'a0', 'degree': 0}, {'name': 'a3'}]
    parameters['model']['boundary_conditions'] = {face: 'natural' for face in
                                                  ('left', 'right', 'bottom', 'top', 'back', 'front')}
    parameters['timestepping'].update({'num_steps': 1, 'dt': 0.01})
    run_model(parameters)
    written = plot_advection(parameters, outdir=str(tmp_path / 'plots3d'))
    assert written and all(path.endswith('.png') for path in written)
    assert not any(path.endswith('.webp') for path in written)


def test_plot_model_dispatch(tmp_path):
    """plot_model.py plots an advection run, and rejects an unknown model type (it used to do nothing)."""
    pytest.importorskip('matplotlib')
    import yaml
    parameters = parameters_for('tests/advection.cfg', tmp_path)
    run_model(parameters)
    cfg = tmp_path / 'advection.cfg'
    cfg.write_text(yaml.safe_dump(parameters))
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    env = dict(os.environ, MPLBACKEND='Agg', PYTHONPATH=root + os.pathsep + os.environ.get('PYTHONPATH', ''))
    result = subprocess.run([sys.executable, os.path.join(root, 'plot_model.py'), str(cfg)], cwd=tmp_path,
                            capture_output=True, text=True, env=env)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / 'rho-statistics.png').exists()
    unknown = dict(parameters, model=dict(parameters['model'], type='nonsense'))
    bad = tmp_path / 'bad.cfg'
    bad.write_text(yaml.safe_dump(unknown))
    result = subprocess.run([sys.executable, os.path.join(root, 'plot_model.py'), str(bad)], cwd=tmp_path,
                            capture_output=True, text=True, env=env)
    assert result.returncode != 0 and 'nonsense' in result.stderr


def test_vector_variable_rule():
    """The advection model provides its vector fields; the shallow-water models keep the default names."""
    from dimswe.plotting.plotting import DEFAULT_VECTOR_VARIABLES, vector_variable_names
    model = get_model(get_parameters('tests/advection.cfg'), EmptyLogger())
    vectors = {'wc', 'wd', 'm'}
    assert set(vector_variable_names(model)) == (vectors | {name + suffix for name in vectors for suffix in ('_exact', '_error')}
                                                 | {'u', 'velocity'})
    shallow_water = get_model(get_parameters('tests/mtswe-cf.cfg'), EmptyLogger())
    assert vector_variable_names(shallow_water) == list(DEFAULT_VECTOR_VARIABLES)
