"""Unit tests of the CFL time-step scales of the shallow-water models (dt_type: cfl).

The shallow-water models used to return the speed of light (CF/LP) or had no wave speed at all
(H1). AdvDensModel now gives, for the H1, CF and LP models:

- get_max_wavespeed: max(|v| + sqrt(S)) of the initial condition, before initialize; for the
  double vortex the continuous maximum is about 103.4 m/s (max |v| ~ 19 m/s at the vortices,
  max sqrt(S) ~ 86.8 m/s at the centre, a mesh vertex), so the nodal sample lies in between;
- get_cfl_spacing: the node spacing cell spacing / order;
- set_timestep: the computed dt reaches the moist physics (its relaxation times).

The advection model keeps the cell spacing (Model.get_cfl_spacing).
"""
import pytest

from dimswe.logger import EmptyLogger
from dimswe.models import Model, get_model
from dimswe.parameters import get_parameters
from dimswe.physics import ThreeWayPhysics

CFGS = {'cf': 'tests/mtswe-cf.cfg', 'lp': 'tests/mtswe-lp.cfg', 'h1': 'tests/mtswe-h1.cfg'}
# bounds of the double vortex's nodal max(|v| + sqrt(S)) (see the module docstring)
SPEED_BOUNDS = (85.0, 104.0)


def build(cfg):
    """A model (no statistics) from a test cfg; not initialized."""
    return get_model(get_parameters(cfg), EmptyLogger(), has_dynamics_statistics=False)


@pytest.mark.parametrize('kind', sorted(CFGS))
def test_shallow_water_wave_speed(kind):
    """The wave speed is |v| + sqrt(S) of the double vortex (not the speed of light)."""
    speed = build(CFGS[kind]).get_max_wavespeed()
    assert SPEED_BOUNDS[0] < speed < SPEED_BOUNDS[1]


@pytest.mark.parametrize('kind', sorted(CFGS))
def test_shallow_water_cfl_spacing_is_the_node_spacing(kind):
    """The CFL length scale of order-r models is the cell spacing over r."""
    model = build(CFGS[kind])
    order = model.spaces.order
    assert order > 1
    assert model.get_cfl_spacing(model.mesh.dx) == pytest.approx(model.mesh.dx / order)


def test_default_cfl_spacing_is_the_cell_spacing():
    """Models that do not override it (the advection model) use the cell spacing itself."""
    assert Model.get_cfl_spacing(None, 0.25) == 0.25


def test_set_timestep_reaches_the_moist_physics():
    """Model.set_timestep sets the dt and relaxation times of ThreeWayPhysics."""
    model = build('tests/mtswe-cf-physics.cfg')
    physics = [term for term in model.dynamics.forcing_terms if isinstance(term, ThreeWayPhysics)]
    assert len(physics) == 1
    model.set_timestep(123.0)
    assert physics[0].dt == physics[0].tau_v == physics[0].tau_r == 123.0
