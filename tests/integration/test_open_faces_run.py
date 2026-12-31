"""run_model with open essential faces on CF, LP and H1: the mass budget of the statistics (tests/open_face_helpers.py).

With one Euler step per output the total of every density changes by exactly the boundary flux that the statistics report at the start
of the step, so the reported fluxes are those of the model.
"""
import h5py
import numpy as np
import pytest

from run_model import run_model
from tests.open_face_helpers import KINDS, open_parameters, turning_flow, use_flow  # noqa: F401

pytestmark = pytest.mark.integration


@pytest.mark.parametrize('limited', [False, True])
@pytest.mark.parametrize('kind', KINDS)
def test_mass_budget(use_flow, kind, limited, tmp_path):  # noqa: F811
    """Totals of h, S and the tracers against the boundary fluxes, with the flow entering through two faces and leaving through the others."""
    use_flow(lambda mesh, t: turning_flow(mesh, t, wavelength=3.0))
    parameters = open_parameters(kind, tracers=True, dt=0.002, num_steps=4)
    parameters['output']['outfile_name'] = str(tmp_path / 'open')
    timestepping = parameters['timestepping']
    timestepping['timestepper_list'] = ['Euler'] * len(timestepping['timestepper_list'])
    timestepping['method'] = 'LieSplit' if kind.startswith('h1') else 'Euler'
    if limited:
        parameters['spatial-discretization']['positivity_limiter'] = {}
    run_model(parameters)
    with h5py.File(tmp_path / 'open.h5', 'r') as handle:
        statistics = {name: np.array(handle[name]) for name in handle if isinstance(handle[name], h5py.Dataset)}
    names = ['h', 'S', 'T1'] + (['DGT1'] if kind.startswith('h1') else [])
    for name in names:
        total, flux = statistics['total_' + name], statistics['boundary_flux_' + name]
        # (the DG tracers of H1 are advanced after the model, with its new velocity but the data of the start of the step)
        assert np.abs(flux).max() > 1e-3, name
        np.testing.assert_allclose(np.diff(total), -0.002 * flux[:-1], rtol=0, atol=1e-8 * abs(total[0]), err_msg=name)
