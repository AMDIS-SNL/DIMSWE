"""Integration test of ``thermoviscousmetric`` through run_model: a cfg with both metric brackets.

run_model reports the transport coefficients and the time-step ratio of the diffusive stage, passes a CFL time step to
its check, and writes the entropy production of every process to the statistics.
"""
import numpy as np
import pytest

from dimswe.parameters import get_parameters
from run_model import run_model

pytestmark = pytest.mark.integration


def test_run_with_both_metric_brackets(tmp_path):
    """Two CFL steps of the LP test cfg on 4 x 4 cells: conservation, production by process, the time-step check."""
    parameters = get_parameters('tests/mtswe-lp-thermoviscous.cfg')
    parameters['mesh'].update(nx=4, ny=4)
    parameters['spatial-discretization']['positivity_limiter'] = {'densities': ['Qc', 'Qr']}
    parameters['output'].update(outfile_name=str(tmp_path / 'sim'))
    parameters['timestepping'].update(dt_type='cfl', cfl_const=0.05, num_steps=2)
    model = run_model(parameters)
    bracket = model.dynamics.metric_brackets[1]
    step = bracket.time_step
    assert step.method == 'SSPRK33' and 0 < step.ratio < 1
    assert step.product == pytest.approx(parameters['timestepping']['dt'] * (180 + 2 * 72) * bracket.config.values['nu'] * 16)
    report = '\n'.join(model.term_reports())
    assert 'Re = 50' in report and 'Pr = 1' in report and 'Sc = 1' in report and 'lambda_max' in report
    statistics = {name: np.asarray(values) for name, values in model.get_statistics().items()}
    parts = [statistics['entropy_production_' + name] for name in ('phase_change', 'shear', 'bulk', 'heat', 'water')]
    np.testing.assert_allclose(sum(parts), statistics['entropy_production'], rtol=1e-12)
    assert np.min(parts[1:]) > 0 and np.min(parts) >= 0
    assert np.ptp(statistics['total_water']) < 1e-12 * statistics['total_water'][0]
    assert np.all(np.diff(statistics['total_entropy']) > 0)


@pytest.mark.parametrize('model', ['lp', 'h1'])
@pytest.mark.parametrize('block', [{'D_c': 1e-3}, {}])
def test_run_without_an_entropy_producing_process(model, block, tmp_path):
    """Only cloud diffusion, or an empty block: run_model finishes, with zero production in the statistics."""
    parameters = get_parameters('tests/mtswe-lp-thermoviscous.cfg')
    parameters['mesh'].update(nx=4, ny=4)
    parameters['model'].update(metric_bracket='thermoviscousmetric', forcing_terms=[])
    parameters['spatial-discretization']['positivity_limiter'] = {'densities': []}
    if model == 'h1':  # without any aux variable
        parameters['model'].update(type='advdens-cf-h1', poisson_bracket='none')
        parameters['spatial-discretization'].update(order=3, lump_mass=True, use_split_form={'h': True, 'S': True})
    parameters['thermoviscousmetric'] = block
    parameters['output'].update(outfile_name=str(tmp_path / 'sim'))
    parameters['timestepping'].update(termlist=[['thermoviscousmetric']], timestepper_list=['SSPRK33'], subcycle_list=[1])
    statistics = run_model(parameters).get_statistics()
    assert np.all(np.asarray(statistics['entropy_production']) == 0)
    assert np.all(np.isfinite(np.asarray(statistics['total_energy'])))
