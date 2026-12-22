"""The workflows and plots on nondimensional runs (plans/nondimensional-tswe-plan.md, phase 5).

One small double-vortex truth run (H1 with hyperviscosity, 4 x 4 cells) in both forms:

- its checkpoint holds the flow numbers and the time step;
- optimizing ``hyperviscosity.c0`` starts from the same normalized loss in both forms;
- the nondimensional job is validated and plotted, and ``Ro`` is recovered at a fixed ``Bu``;
- ``plot_adv_dens`` and ``compare_runs`` draw nondimensional runs, in physical and in model units.
"""
import h5py
import numpy as np
import pytest

from dimswe.output_units import read_run_metadata, read_time_step
from dimswe.parameters import get_parameters, overall_solver_parameters
from tests.workflow_runs import make_tswe_truth_run, run_optimization, run_workflow_main
from workflows.common import dump_yaml
from workflows.nondimensionalize_cfg import convert_parameters, flow_numbers

pytestmark = pytest.mark.integration

NUM_STEPS = 2


@pytest.fixture(scope='module')
def truth_runs(tmp_path_factory):
    """{form: run directory} of the same run in both forms, with direct solves (CG's iterates depend on the units)."""
    root = tmp_path_factory.mktemp('nondimensional-workflows')
    parameters = get_parameters('tests/tswe_small.cfg')
    parameters['mesh'].update(nx=4, ny=4)
    converted, _ = convert_parameters(parameters)
    with pytest.MonkeyPatch.context() as patch:
        for name, options in list(overall_solver_parameters.items()):
            if options.get('ksp_type') == 'cg':
                patch.setitem(overall_solver_parameters, name, {'ksp_type': 'preonly', 'pc_type': 'lu'})
        for form, cfg in (('dimensional', parameters), ('nondimensional', converted)):
            dump_yaml(cfg, root / (form + '.cfg'))
            make_tswe_truth_run(root / form, NUM_STEPS, base=str(root / (form + '.cfg')))
    return {form: root / form for form in ('dimensional', 'nondimensional')}


def specification(name, run_dir, target, parameters, maxiter):
    """An optimization spec on one truth run, comparing after every step."""
    return {'optimization_name': name, 'truth': {'runs': [str(run_dir)]}, 'target': target, 'parameters': parameters,
            'window': {'start_index': 0, 'num_steps': NUM_STEPS}, 'losses': [{'type': 'trajectory', 'obs_every': 1}],
            'optimizer': {'maxiter': maxiter, 'gtol': 1.0e-10, 'ftol': 1.0e-14}}


def test_checkpoint_holds_the_flow_numbers(truth_runs):
    """Ro, Fr, Bu, the flow length and f, which a dimensional checkpoint does not have; both have dt."""
    flow = flow_numbers(get_parameters(str(truth_runs['dimensional'] / 'run.cfg')))
    cfg = get_parameters(str(truth_runs['nondimensional'] / 'run.cfg'))
    with h5py.File(truth_runs['nondimensional'] / 'sim.h5', 'r') as h5file:
        metadata = read_run_metadata(h5file)
        assert read_time_step(h5file) == cfg['timestepping']['dt']
    expected = {'Ro': flow.Ro, 'Fr': flow.Fr, 'Bu': flow.Bu, 'flow_length': flow.flow_length, 'coriolis': flow.coriolis}
    assert metadata == pytest.approx(expected, rel=1e-12)
    with h5py.File(truth_runs['dimensional'] / 'sim.h5', 'r') as h5file:
        assert read_run_metadata(h5file) == {} and read_time_step(h5file) == 200.0


def test_coefficient_job_matches_the_dimensional_one_and_is_plotted(truth_runs, tmp_path, monkeypatch):
    """The normalized initial loss does not depend on the form; then validate and plot the nondimensional job."""
    from workflows import plot_validation, validate

    results = {}
    for form, run_dir in truth_runs.items():
        c0 = get_parameters(str(run_dir / 'run.cfg'))['hyperviscosity']['c0']
        spec = specification(form, run_dir, 'coeffs', {'hyperviscosity.c0': 1.4 * c0, 'hyperviscosity.s': {'fixed': True}}, 4)
        jobs = run_optimization(monkeypatch, tmp_path, spec)
        assert len(jobs) == 1
        name, results[form] = next(iter(jobs.items()))
        assert 0 < results[form]['final_loss'] < 1e-2 * results[form]['initial_loss']
        assert results[form]['parameters']['hyperviscosity.c0']['optimal'] == pytest.approx(c0, rel=0.05)
    assert results['nondimensional']['initial_loss'] == pytest.approx(results['dimensional']['initial_loss'], rel=1e-6)

    job_dir = tmp_path / 'opt' / 'nondimensional' / name
    run_workflow_main(monkeypatch, validate, job_dir)
    run_workflow_main(monkeypatch, plot_validation, job_dir, '--fields', 'h', 'v', '--frames', '1', '--statistics', 'total_energy')
    for figure in ('h__frame-001.png', 'v__frame-001.png', 'errors__h.png', 'statistics__total_energy.png'):
        assert (job_dir / 'plots' / figure).stat().st_size > 0


def test_rossby_number_is_recovered_at_fixed_burger_number(truth_runs, tmp_path, monkeypatch):
    """An ic-params job in Ro: the initial state depends on it and the Coriolis parameter does not."""
    run_dir = truth_runs['nondimensional']
    true = get_parameters(str(run_dir / 'run.cfg'))['initial-conditions']['Ro']
    spec = specification('rossby', run_dir, 'ic-params', {'initial-conditions.Ro': 0.8 * true}, 8)
    result = next(iter(run_optimization(monkeypatch, tmp_path, spec).values()))
    assert result['final_loss'] < 1e-4 * result['initial_loss']
    assert result['parameters']['initial-conditions.Ro']['optimal'] == pytest.approx(true, rel=1e-2)


@pytest.mark.parametrize('scales', ['physical', 'model'])
def test_plot_model_draws_a_nondimensional_run(truth_runs, scales, tmp_path, monkeypatch):
    """Statistics over time, movies and static plots; the drawn depth is in metres with physical_scales."""
    import dimswe.plotting.plotting as plotting
    from dimswe.plotting.plot_adv_dens import plot_adv_dens

    parameters = get_parameters(str(truth_runs['nondimensional'] / 'run.cfg'))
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


def test_compare_runs_draws_nondimensional_runs(truth_runs, tmp_path, monkeypatch):
    """Two nondimensional runs are compared; a dimensional and a nondimensional one are refused."""
    from workflows import compare_runs

    def comparison(name, *forms):
        """Write a comparison config of the given runs; returns its path."""
        path = tmp_path / (name + '.cfg')
        dump_yaml({'runs': [{'label': str(i), 'run_dir': str(truth_runs[form])} for i, form in enumerate(forms)],
                   'quantities': {'fields': ['h'], 'statistics': ['total_energy']}, 'time_selection': {'frames': [1]},
                   'output': {'outdir': str(tmp_path / name), 'movies': False}}, path)
        return path

    run_workflow_main(monkeypatch, compare_runs, comparison('same', 'nondimensional', 'nondimensional'))
    assert (tmp_path / 'same' / 'h__frame-001.png').stat().st_size > 0
    assert (tmp_path / 'same' / 'total_energy__timeseries.png').stat().st_size > 0
    with pytest.raises(ValueError, match='cannot be compared'):
        run_workflow_main(monkeypatch, compare_runs, comparison('mixed', 'dimensional', 'nondimensional'))
