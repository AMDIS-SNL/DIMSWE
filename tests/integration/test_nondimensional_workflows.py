"""The workflows and plots on shallow-water runs, in model units (plans/nondimensional-tswe-plan.md, phase 5).

One small double-vortex truth run (H1 with hyperviscosity, 4 x 4 cells):

- its checkpoint holds the flow numbers and the time step;
- an optimization of ``hyperviscosity.c0`` is validated and plotted, and ``Ro`` is recovered at a fixed ``Bu``;
- ``plot_adv_dens`` and ``compare_runs`` draw the run in physical and in model units.
"""
import h5py
import numpy as np
import pytest

from dimswe.output_units import read_run_metadata, read_time_step
from dimswe.parameters import get_parameters
from tests.workflow_runs import make_tswe_truth_run, run_optimization, run_workflow_main
from workflows.common import dump_yaml

pytestmark = pytest.mark.integration

NUM_STEPS = 2


SCALES = {'length': 5.0e6, 'depth': 750.0, 'gravity': 9.80616, 'humidity': 0.002}


@pytest.fixture(scope='module')
def truth_run(tmp_path_factory):
    """The run directory of the truth run, whose cfg has physical_scales."""
    root = tmp_path_factory.mktemp('nondimensional-workflows')
    parameters = get_parameters('tests/tswe_small.cfg')
    parameters['mesh'].update(nx=4, ny=4)
    parameters['physical_scales'] = SCALES
    dump_yaml(parameters, root / 'base.cfg')
    make_tswe_truth_run(root / 'truth', NUM_STEPS, base=str(root / 'base.cfg'))
    return root / 'truth'


def specification(name, run_dir, target, parameters, maxiter):
    """An optimization spec on one truth run, comparing after every step."""
    return {'optimization_name': name, 'truth': {'runs': [str(run_dir)]}, 'target': target, 'parameters': parameters,
            'window': {'start_index': 0, 'num_steps': NUM_STEPS}, 'losses': [{'type': 'trajectory', 'obs_every': 1}],
            'optimizer': {'maxiter': maxiter, 'gtol': 1.0e-10, 'ftol': 1.0e-14}}


def test_checkpoint_holds_the_flow_numbers(truth_run):
    """Ro, Fr, Bu, the flow length and f, and the time step."""
    cfg = get_parameters(str(truth_run / 'run.cfg'))
    ics = cfg['initial-conditions']
    with h5py.File(truth_run / 'sim.h5', 'r') as h5file:
        metadata = read_run_metadata(h5file)
        assert read_time_step(h5file) == cfg['timestepping']['dt']
    root_Bu = ics['Bu'] ** 0.5
    assert metadata == pytest.approx({'Ro': ics['Ro'], 'Fr': ics['Ro'] / root_Bu, 'Bu': ics['Bu'], 'flow_length': 0.075,
                                      'coriolis': 1.0 / (0.075 * root_Bu)}, rel=1e-12)


def test_coefficient_job_is_validated_and_plotted(truth_run, tmp_path, monkeypatch):
    """c0 is recovered; then the job is validated and plotted."""
    from workflows import plot_validation, validate

    c0 = get_parameters(str(truth_run / 'run.cfg'))['hyperviscosity']['c0']
    spec = specification('c0', truth_run, 'coeffs', {'hyperviscosity.c0': 1.4 * c0, 'hyperviscosity.s': {'fixed': True}}, 4)
    (name, result), = run_optimization(monkeypatch, tmp_path, spec).items()
    assert 0 < result['final_loss'] < 1e-2 * result['initial_loss']
    assert result['parameters']['hyperviscosity.c0']['optimal'] == pytest.approx(c0, rel=0.05)

    job_dir = tmp_path / 'opt' / 'c0' / name
    run_workflow_main(monkeypatch, validate, job_dir)
    run_workflow_main(monkeypatch, plot_validation, job_dir, '--fields', 'h', 'v', '--frames', '1', '--statistics', 'total_energy')
    for figure in ('h__frame-001.png', 'v__frame-001.png', 'errors__h.png', 'statistics__total_energy.png'):
        assert (job_dir / 'plots' / figure).stat().st_size > 0


def test_rossby_number_is_recovered_at_fixed_burger_number(truth_run, tmp_path, monkeypatch):
    """An ic-params job in Ro: the initial state depends on it and the Coriolis parameter does not."""
    true = get_parameters(str(truth_run / 'run.cfg'))['initial-conditions']['Ro']
    spec = specification('rossby', truth_run, 'ic-params', {'initial-conditions.Ro': 0.8 * true}, 8)
    result = next(iter(run_optimization(monkeypatch, tmp_path, spec).values()))
    assert result['final_loss'] < 1e-4 * result['initial_loss']
    assert result['parameters']['initial-conditions.Ro']['optimal'] == pytest.approx(true, rel=1e-2)


@pytest.mark.parametrize('scales', ['physical', 'model'])
def test_plot_model_draws_the_run(truth_run, scales, tmp_path, monkeypatch):
    """Statistics over time, movies and static plots; the drawn depth is in metres with physical_scales."""
    import dimswe.plotting.plotting as plotting
    from dimswe.plotting.plot_adv_dens import plot_adv_dens

    parameters = get_parameters(str(truth_run / 'run.cfg'))
    if scales == 'model':
        parameters['physical_scales'] = None
    parameters['plot']['static_plots'] = True
    drawn = {}
    original = plotting.plot_scalar2D

    def record(func, name, *args, **kwargs):
        """Keep the largest value that is drawn, then draw."""
        drawn[name] = float(np.max(func.dat.data_ro))
        original(func, name, *args, **kwargs)

    monkeypatch.setattr(plotting, 'plot_scalar2D', record)
    monkeypatch.chdir(tmp_path)
    plot_adv_dens(parameters)
    for figure in ('total_energy.png', 'h-mov.webp', 'v-mov.webp', 'v.1.png', 'h.1.png'):
        assert (tmp_path / figure).stat().st_size > 0
    assert drawn['h.0'] == pytest.approx(750.0 if scales == 'physical' else 1.0, rel=0.05)


def test_compare_runs_draws_shallow_water_runs(truth_run, tmp_path, monkeypatch):
    """The fields and a statistic of two runs are drawn."""
    from workflows import compare_runs

    path = tmp_path / 'compare.cfg'
    dump_yaml({'runs': [{'label': label, 'run_dir': str(truth_run)} for label in ('0', '1')],
               'quantities': {'fields': ['h'], 'statistics': ['total_energy']}, 'time_selection': {'frames': [1]},
               'output': {'outdir': str(tmp_path / 'same'), 'movies': False}}, path)
    run_workflow_main(monkeypatch, compare_runs, path)
    assert (tmp_path / 'same' / 'h__frame-001.png').stat().st_size > 0
    assert (tmp_path / 'same' / 'total_energy__timeseries.png').stat().st_size > 0
