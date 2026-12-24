"""Diffusion of water at a sharp edge with ``thermoviscousmetric`` and the limiters of the state (Firedrake).

One Euler step of the bracket's stage followed by the limiter keeps the water non-negative: cell means and point values, for the vapour
of entropy form (``ratiolimiter``) and for the inactive densities (``positivitylimiter``). Without the limiter the edge undershoots.
Measurements: spikes/thermoviscous_metric/undershoot.py.
"""
import pytest

pytest.importorskip('firedrake')

from firedrake import Function, FunctionSpace, SpatialCoordinate, assemble, conditional, dx, max_value  # noqa: E402

from dimswe.parameters import get_parameters  # noqa: E402
from dimswe.thermoviscous import STIFFNESS_CONSTANTS, THERMOVISCOUSMETRIC  # noqa: E402
from tests.gradient_helpers import build_model  # noqa: E402

CELLS = 8
DIFFUSIVITY = 1e-3


def run(species, form, limiter, kind='lp', order=2):
    """Ten Euler steps at 0.6 of the stability limit for a block of a species on LP or H1 (kind 'h1-lumped'): (smallest cell mean, smallest corner value, relative
    change of the water, relative change of the energy), the first two over all steps."""
    dt = 0.6 * 2.0 / (STIFFNESS_CONSTANTS[kind, order][3] * DIFFUSIVITY * CELLS ** 2)
    parameters = get_parameters('tests/mtswe-lp-thermoviscous.cfg')
    parameters['mesh'].update(nx=CELLS, ny=CELLS)
    parameters['model'].update(metric_bracket=THERMOVISCOUSMETRIC, thermo_variable=form, forcing_terms=[limiter] if limiter else [])
    parameters['spatial-discretization']['order'] = order
    if kind == 'h1-lumped':
        parameters['model'].update(type='advdens-cf-h1', poisson_bracket='none')
        parameters['spatial-discretization'].update(lump_mass=True, use_split_form={'h': True, 'S': True})
    parameters[THERMOVISCOUSMETRIC] = {'D_v' if species == 'Qv' else 'D_c': DIFFUSIVITY}
    if not limiter:
        parameters['spatial-discretization']['positivity_limiter'] = {'densities': []}
    stages = [[THERMOVISCOUSMETRIC]] + ([[limiter]] if limiter else [])
    parameters['timestepping'].update(dt=dt, termlist=stages, timestepper_list=['Euler'] * len(stages), subcycle_list=[1] * len(stages))
    setup = build_model(parameters=parameters)
    model, state = setup.model, setup.x0_sub
    x, y = SpatialCoordinate(model.mesh)
    cells = FunctionSpace(model.mesh, 'DG', 0)
    block = Function(cells).interpolate(0.5 * conditional(max_value(abs(x - 0.5), abs(y - 0.5)) < 0.26, 1.0, 0.0))
    for field in state.values():
        field.assign(0.0)
    state['h'].assign(1.0)
    state[species].interpolate(block)
    if form == 'entropy':
        state['Eta'].interpolate(model.dynamics.thermodynamics.entropy.eta(1.0, state['Qv']))
    else:
        state['S'].assign(1.0)
    water, energy = state[species] * dx, model.dynamics.hamiltonian.compute_total_energy(state) * dx
    before = float(assemble(water)), float(assemble(energy))
    # the water is bilinear (LP at order 2, H1) with its extrema at the corners, or biquadratic (LP at order 3), sampled on 5 x 5 points
    points = 4 if (kind, order) == ('lp', 3) else 1
    mean, corners = Function(cells), Function(FunctionSpace(model.mesh, 'DG', points, variant='equispaced'))
    lowest = [0.0, 0.0]
    for _ in range(10):
        setup.timestepper.take_forward_step(setup.x0, state, setup.x0, setup.t0, setup.dt)
        lowest[0] = min(lowest[0], float(mean.project(state[species]).dat.data_ro.min()))
        lowest[1] = min(lowest[1], float(corners.interpolate(state[species]).dat.data_ro.min()))
    return (*lowest, float(assemble(water)) / before[0] - 1, float(assemble(energy)) / before[1] - 1)


@pytest.mark.parametrize('species, form, limiter', [('Qv', 'entropy', 'ratiolimiter'), ('Qv', 'buoyancy', 'positivitylimiter'),
                                                    ('Qc', 'buoyancy', 'positivitylimiter')])
def test_an_euler_step_and_the_limiter_keep_water_non_negative(species, form, limiter):
    """Both the cell means and the corner values, up to the width of the limiter; the control without it falls below 0."""
    mean, corner, water, energy = run(species, form, limiter)
    print(mean, corner, water, energy)
    assert mean > -1e-6 and corner > -1e-6
    assert abs(water) < 1e-13 and abs(energy) < 1e-4
    if species == 'Qv' and form == 'entropy':
        free = run(species, form, None)
        print(free)
        assert free[0] < -1e-3 and free[1] < -1e-2


@pytest.mark.parametrize('kind, order, species, form, limiter', [('lp', 3, 'Qv', 'entropy', 'ratiolimiter'), ('h1-lumped', 2, 'Qc', 'buoyancy', 'positivitylimiter'),
                                                                 ('h1-lumped', 3, 'Qv', 'buoyancy', 'positivitylimiter')])
def test_the_same_at_order_3_and_on_h1(kind, order, species, form, limiter):
    """The Euler step and the limiter also keep the water non-negative on LP at order 3 and on H1; the control on H1 falls below 0."""
    mean, corner, water, energy = run(species, form, limiter, kind, order)
    print(mean, corner, water, energy)
    assert mean > -1e-6 and corner > -1e-6
    assert abs(water) < 1e-13 and abs(energy) < 1e-4
    if (kind, order) == ('h1-lumped', 3):
        free = run(species, form, None, kind, order)
        print(free)
        assert free[0] < -1e-3 and free[1] < -1e-2
