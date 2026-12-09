"""Integration test of dt_type: cfl for the shallow-water models through run_model.

run_model computes dt = cfl_const * spacing / max wave speed once, before the time loop, with the
node spacing and the speed |v| + sqrt(S) of the model, and passes the step to the forcing terms.
The test runs one step of the H1 model and of the CF model with moist physics and checks the
step that was used, the physics' relaxation time, and that the run stays finite.
"""
import numpy as np
import pytest

from dimswe.parameters import get_parameters
from dimswe.physics import ThreeWayPhysics
from run_model import run_model

CFL = 0.5


@pytest.mark.parametrize('cfg', ['tests/mtswe-h1.cfg', 'tests/mtswe-cf-physics.cfg'])
def test_run_model_uses_the_cfl_time_step(cfg, tmp_path):
    """The run uses cfl_const * (dx / order) / max(|v| + sqrt(S)), also in the moist physics."""
    parameters = get_parameters(cfg)
    parameters['output']['outfile_name'] = str(tmp_path / 'sim')
    parameters['timestepping']['dt_type'] = 'cfl'
    parameters['timestepping']['cfl_const'] = CFL
    parameters['timestepping']['num_steps'] = 1
    cfg_dt = parameters['timestepping']['dt']

    model = run_model(parameters)

    expected = CFL * (model.mesh.dx / model.spaces.order) / model.get_max_wavespeed()
    dt = parameters['timestepping']['dt']
    assert dt == pytest.approx(expected, rel=1e-12)
    assert dt != pytest.approx(cfg_dt)
    for term in model.dynamics.forcing_terms:
        if isinstance(term, ThreeWayPhysics):
            assert term.dt == pytest.approx(dt, rel=1e-12)
    statistics = model.get_statistics()
    assert all(np.all(np.isfinite(np.asarray(values))) for values in statistics.values())
