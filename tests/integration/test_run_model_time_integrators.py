"""Integration tests of the selectable Runge-Kutta methods through run_model.

Every explicit method is a TableauRK built from dimswe.rk_tableaux; these tests run a few of them
(a classical-size SSP method, the long SSP methods, a sparse Kinnmark-Gray method and dense SSP
Kinnmark-Gray hybrids) end to end, from the cfg name to the statistics:

- on tests/advection.cfg (periodic translation, exact solution known): the total of the advected
  density is conserved (every Runge-Kutta method preserves linear invariants; the tolerance is that
  of the iterative stage solves), and the error against the exact solution matches RK4's, because
  the spatial error dominates at this step;
- inside a LieSplit of the H1 shallow-water test case;
- and the renamed SSPRK3 stops with an error that names SSPRK33.
"""
import numpy as np
import pytest

from dimswe.parameters import get_parameters
from run_model import run_model

ADVECTION_METHODS = ['SSPRK33', 'SSPRK63', 'SSPRK104', 'KG53', 'SSPKG52', 'SSPKG64P']

# relative drift of the total density allowed over the run: the stage solves are CG with the
# default relative tolerance (dimswe.parameters.basic_linear_system), not direct solves
MASS_RTOL = 1e-6


def run_advection(method, tmp_path):
    """Run tests/advection.cfg with the given method; return the statistics of steps 0..num_steps."""
    parameters = get_parameters('tests/advection.cfg')
    parameters['output']['outfile_name'] = str(tmp_path / ('advection_' + method))
    parameters['timestepping']['method'] = method
    model = run_model(parameters)
    nsteps = parameters['timestepping']['num_steps']
    return {name: np.asarray(values)[:nsteps + 1] for name, values in model.get_statistics().items()}


@pytest.fixture(scope='module')
def rk4_statistics(tmp_path_factory):
    """Statistics of the reference run with RK4."""
    return run_advection('RK4', tmp_path_factory.mktemp('rk4'))


@pytest.mark.parametrize('method', ADVECTION_METHODS)
def test_advection_runs_conserve_mass_and_match_rk4_accuracy(method, rk4_statistics, tmp_path):
    """Each method runs from its cfg name, conserves the total density and is as accurate as RK4."""
    statistics = run_advection(method, tmp_path)
    assert all(np.all(np.isfinite(values)) for values in statistics.values())
    total = statistics['total_rho']
    assert np.max(np.abs(total - total[0])) <= MASS_RTOL * abs(total[0])
    error = statistics['l2error_rho'][-1]
    reference = rk4_statistics['l2error_rho'][-1]
    # the spatial error dominates at dt = 0.01: every method of order >= 2 is within 10% of RK4
    assert error <= 1.1 * reference


def test_kinnmark_gray_method_runs_inside_a_liesplit(tmp_path):
    """A LieSplit with a Kinnmark-Gray dynamics substep runs on the H1 shallow-water test case.

    tests/mtswe-h1.cfg is the LieSplit [RK4, Euler, SSPRK43] (dynamics, hyperviscosity, DG1
    transport) that test_run_model_cfl also runs; the dynamics substep becomes KG52.
    """
    parameters = get_parameters('tests/mtswe-h1.cfg')
    parameters['output']['outfile_name'] = str(tmp_path / 'mtswe_h1_kg52')
    assert parameters['timestepping']['method'] == 'LieSplit'
    parameters['timestepping']['timestepper_list'][0] = 'KG52'
    parameters['timestepping']['num_steps'] = 1
    model = run_model(parameters)
    statistics = model.get_statistics()
    assert all(np.all(np.isfinite(np.asarray(values))) for values in statistics.values())


def test_renamed_ssprk3_is_an_error(tmp_path):
    """The old name SSPRK3 stops the run with a message naming SSPRK33."""
    parameters = get_parameters('tests/advection.cfg')
    parameters['output']['outfile_name'] = str(tmp_path / 'advection_ssprk3')
    parameters['timestepping']['method'] = 'SSPRK3'
    with pytest.raises(ValueError, match="'SSPRK3' was renamed 'SSPRK33'"):
        run_model(parameters)
