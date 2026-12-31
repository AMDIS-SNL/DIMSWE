"""The stabilized potential vorticity of the CF q variant (``spatial-discretization.pv_stabilization``, dimswe.pv_stabilization).

- Configuration: wrong values, models without a q variable, and the warning where h and q see different mass fluxes.
- Potential enstrophy, for uniform buoyancy and a rough state: conserved without stabilization when h and q share the mass flux
  F, and otherwise reduced at exactly the rate that enstrophy_dissipation gives. Control: with an upwinded depth it is not conserved.
- Energy and mass on spheres (tests/unit/test_density_advection.py has the flat meshes, the walls and the derivatives).
- Accuracy: the change of the velocity tendency decreases faster for ``projected`` than for ``apvm``, which is first order.
- A lake at rest stays at rest, and a run records the statistic ``potential_enstrophy``.
"""
import warnings

import h5py
import numpy as np
import pytest

pytest.importorskip("firedrake")

from firedrake import (Function, SpatialCoordinate, TestFunction, TrialFunction, as_vector, assemble, cos, inner,  # noqa: E402
                       pi, sin, solve)

from dimswe.logger import EmptyLogger  # noqa: E402
from dimswe.models import get_model  # noqa: E402
from dimswe.parameters import get_parameters  # noqa: E402
from dimswe.pv_stabilization import DEFAULT_CONSTANT, PROJECTED_ADVECTION, PVStabilization, pv_stabilization_kind  # noqa: E402
from run_model import run_model  # noqa: E402
from tests.gradient_helpers import build_model  # noqa: E402
from tests.surface_helpers import energy_rate, euler_tendency, mass_rate, randomize_state, sphere_parameters  # noqa: E402
from tests.unit.test_density_advection import norm_squared, roughen, tendency  # noqa: E402
from tests.unit.test_well_balanced import lake_parameters, speed_after_one_step  # noqa: E402

#: the q variant with one mass flux F for h, S and q (dh/dt = -div F)
SHARED_FLUX = {'upwind_v': False, 'density_velocity': 'F', 'alpha_density': 0.0, 'positivity_limiter': {'densities': []}}
#: the same as keyword arguments of sphere_parameters, whose limiter is off by default
SHARED_FLUX_ON_SPHERES = {key: value for key, value in SHARED_FLUX.items() if key != 'positivity_limiter'}
LU = {'ksp_type': 'preonly', 'pc_type': 'lu'}


def q_parameters(kind='none', cells=6, triangles=False, **disc):
    """The dry double vortex with the q variant, the shared mass flux and a stabilization, one Euler step."""
    parameters = get_parameters('tests/mtswe-cf.cfg')
    parameters['model']['hamiltonian'] = 'tswe'
    parameters['mesh'].update(nx=cells, ny=cells, simplicial_cells=triangles)
    parameters['timestepping'].update(method='Euler', num_steps=1)
    parameters['spatial-discretization'].update({**SHARED_FLUX, 'pv_stabilization': kind, **disc})
    if triangles:
        parameters['mesh']['diagonal'] = 'left'
        parameters['spatial-discretization']['family'] = 'P-'
    return parameters


# ------------------------------------------------------------------------------------- configuration
def test_options_are_validated():
    """Absent and null mean none; wrong names and constants are errors, and so is a constant without a stabilization."""
    def read(**disc):
        return PVStabilization.from_parameters({'spatial-discretization': disc}, width=1e-4)

    assert pv_stabilization_kind({'spatial-discretization': {}}) == 'none'
    assert read() is None and read(pv_stabilization=None) is None and read(pv_stabilization='none') is None
    assert read(pv_stabilization='projected') == PVStabilization('projected', DEFAULT_CONSTANT, 1e-4)
    assert read(pv_stabilization='apvm', pv_stabilization_c=0.25).constant == 0.25
    for disc, message in (({'pv_stabilization': 'supg'}, 'must be one of'), ({'pv_stabilization_c': 0.5}, 'needs pv_stabilization'),
                          ({'pv_stabilization': 'apvm', 'pv_stabilization_c': 0.0}, 'positive number'),
                          ({'pv_stabilization': 'apvm', 'pv_stabilization_c': True}, 'positive number')):
        with pytest.raises(ValueError, match=message):
            read(**disc)


def test_models_without_a_potential_vorticity_raise():
    """The upwinded vorticity term of CF, LP and H1 have no q to stabilize."""
    upwinded = q_parameters('projected', upwind_v=True)
    others = [get_parameters(cfg) for cfg in ('tests/mtswe-lp.cfg', 'tests/mtswe-h1.cfg')]
    for parameters in others:
        parameters['spatial-discretization']['pv_stabilization'] = 'apvm'
    for parameters, message in ((upwinded, 'upwind_v: false'), (others[0], 'CF bracket only'), (others[1], 'CF bracket only')):
        with pytest.raises(ValueError, match=message):
            get_model(parameters, EmptyLogger(), has_dynamics_statistics=False)


def test_different_mass_fluxes_warn():
    """The model warns unless h is transported by F, centred and not limited; only ``projected`` has the variable pi."""
    def build(kind, **disc):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            model = get_model(q_parameters(kind, **disc), EmptyLogger(), has_dynamics_statistics=False)
        return [name for name, _ in model.get_dependent_aux()], any('different mass fluxes' in str(item.message) for item in caught)

    assert build('projected') == ([PROJECTED_ADVECTION], False)
    assert build('apvm') == ([], False)
    assert build('none', alpha_density=1.0) == ([], False)
    assert build('apvm', alpha_density=1.0)[1]
    assert build('projected', density_velocity='U') == (['momentum_U', PROJECTED_ADVECTION], True)


# ------------------------------------------------------------------------------------- potential enstrophy
def enstrophy_rates(setup):
    """(rate of the potential enstrophy, rate that enstrophy_dissipation gives, size of the parts of the first).

    Z = (q, h q) / 2 has the rate (q, d(h q)/dt) - (q^2, dh/dt) / 2, and the equation of q gives the first term from dv/dt.
    """
    model, state = setup.model, setup.x0_sub
    bracket, dx = model.dynamics.poisson_brackets[0], model.spaces.dx
    h, v = state['h'], state['v']
    xdot = tendency(setup)
    names = model.get_x_var_list()
    vdot, hdot = (xdot.subfunctions[names.index(name)] for name in ('v', 'h'))
    test, trial = TestFunction(bracket.q_space), TrialFunction(bracket.q_space)
    q, F, projected = Function(bracket.q_space), Function(v.function_space()), Function(bracket.q_space)
    lhs, rhs = bracket.potential_vorticity_equation(state, setup.t0, trial, test)
    solve(lhs == rhs, q, solver_parameters=LU)
    z, w = TestFunction(v.function_space()), TrialFunction(v.function_space())
    solve(inner(z, w) * dx == inner(z, h * v) * dx, F, solver_parameters=LU)
    # (q, d(h q)/dt): the right-hand side of the q equation is linear in v apart from the Coriolis term
    coriolis = bracket.coriolis.copy(deepcopy=True)
    bracket.coriolis.assign(0.0)
    first = assemble(bracket.potential_vorticity_equation({**state, 'v': vdot}, setup.t0, q, q)[1])
    bracket.coriolis.assign(coriolis)
    second = assemble(0.5 * q ** 2 * hdot * dx)
    dissipation, stabilization = 0.0, bracket.pv_stabilization
    if stabilization is not None:
        if stabilization.kind == 'projected':
            lhs, rhs = stabilization.projection_expressions(q, F, h, trial, test, dx)
            solve(lhs == rhs, projected, solver_parameters=LU)
        dissipation = assemble(stabilization.enstrophy_dissipation(q, F, h, projected) * dx)
    return first - second, dissipation, abs(first) + abs(second)


@pytest.mark.parametrize('triangles', [False, True], ids=['squares', 'triangles'])
@pytest.mark.parametrize('kind', ['none', 'projected', 'apvm'])
def test_potential_enstrophy_rate(kind, triangles):
    """With a shared mass flux and uniform buoyancy, dZ/dt is exactly minus the dissipation of the stabilization, which is positive."""
    setup = build_model(parameters=q_parameters(kind, triangles=triangles))
    roughen(setup)
    setup.x0_sub['S'].dat.data[:] = setup.x0_sub['h'].dat.data_ro
    rate, dissipation, size = enstrophy_rates(setup)
    print(kind, triangles, rate, dissipation, size)
    assert abs(rate + dissipation) <= 1e-10 * size
    assert dissipation == 0.0 if kind == 'none' else dissipation > 1e-6 * size


def test_an_upwinded_depth_does_not_conserve_potential_enstrophy():
    """Control: with alpha_density 1, h and q see different mass fluxes, and Z changes without any stabilization."""
    setup = build_model(parameters=q_parameters('none', alpha_density=1.0))
    roughen(setup)
    setup.x0_sub['S'].dat.data[:] = setup.x0_sub['h'].dat.data_ro
    rate, _, size = enstrophy_rates(setup)
    print(rate, size)
    assert abs(rate) > 1e-6 * size


# ------------------------------------------------------------------------------------- spheres, accuracy, rest, runs
@pytest.mark.parametrize('name', ['cubed', 'icosahedral'])
def test_energy_and_mass_on_a_sphere(name):
    """The projected stabilization conserves energy and the totals of the densities with random states on curved cells."""
    setup = build_model(parameters=sphere_parameters(name, 2, **SHARED_FLUX_ON_SPHERES, pv_stabilization='projected'))
    randomize_state(setup.x0[0])
    xdot = euler_tendency(setup)
    rate, scale = energy_rate(setup, xdot)
    print(name, 'relative dE/dt', abs(rate) / scale)
    assert scale > 0 and abs(rate) <= 1e-10 * scale
    for density in ('h', 'S'):
        assert mass_rate(setup, xdot, density) < 1e-10


def test_projected_is_of_higher_order_than_apvm():
    """On a smooth flow the relative change of dv/dt shrinks at first order for apvm and much faster for projected."""
    changes = {'projected': [], 'apvm': []}
    for cells in (8, 16):
        fields = {}
        for kind in ('none', *changes):
            setup = build_model(parameters=q_parameters(kind, cells=cells))
            x, y = SpatialCoordinate(setup.model.mesh)
            a, b = 2 * pi * x, 2 * pi * y   # the box has unit length
            # the flow does not vanish anywhere, so tau is smooth
            setup.x0_sub['v'].project(as_vector([1.0 + 0.3 * sin(a) * cos(b), 0.6 + 0.2 * cos(a + b)]), solver_parameters=LU)
            setup.x0_sub['h'].project(1 + 0.1 * cos(a + 1) * sin(b), solver_parameters=LU)
            setup.x0_sub['S'].project(1 + 0.1 * sin(a - b), solver_parameters=LU)
            fields[kind] = tendency(setup).subfunctions[0]
        for kind in changes:
            difference = Function(fields['none'].function_space())
            difference.dat.data[:] = fields[kind].dat.data_ro - fields['none'].dat.data_ro
            changes[kind].append(np.sqrt(norm_squared(difference) / norm_squared(fields['none'])))
    rates = {kind: np.log2(coarse / fine) for kind, (coarse, fine) in changes.items()}
    print(changes, rates)
    assert 0.7 < rates['apvm'] < 1.5 and rates['projected'] > 1.7
    assert changes['projected'][1] < 0.2 * changes['apvm'][1]


@pytest.mark.parametrize('kind', ['projected', 'apvm'])
def test_balanced_lake_stays_at_rest(kind):
    """Where the flow vanishes tau is finite, and a balanced lake over topography stays at rest."""
    speeds = []
    for balanced in (None, False):
        parameters = lake_parameters('cf', well_balanced=balanced, topography='seamount')
        parameters['spatial-discretization'].update(SHARED_FLUX, pv_stabilization=kind)
        parameters['timestepping']['method'] = 'Euler'
        speeds.append(speed_after_one_step(build_model(parameters=parameters)))
    print(kind, speeds)
    assert speeds[1] > 0 and speeds[0] <= 1e-6 * speeds[1]


def test_run_records_the_potential_enstrophy(tmp_path):
    """run_model writes potential_enstrophy for the q variant; both stabilizations reduce it, apvm more."""
    changes = {}
    for kind in ('none', 'projected', 'apvm'):
        parameters = q_parameters(kind)
        parameters['timestepping'].update(method='RK4', num_steps=4)
        parameters['output'].update(outfile_name=str(tmp_path / kind), output_freq=4, stat_freq=1)
        model = run_model(parameters)
        assert 'potential_enstrophy' in model.get_statistics_list()
        with h5py.File(tmp_path / (kind + '.h5'), 'r') as stream:
            found = []
            stream.visititems(lambda name, item: found.append(np.array(item)) if name.endswith('potential_enstrophy') else None)
        values = model.get_statistics()['potential_enstrophy']
        assert len(found) == 1 and np.allclose(np.ravel(found[0])[:5], values[:5])
        assert np.all(values > 0)
        changes[kind] = values[4] / values[0] - 1
    print(changes)
    assert changes['apvm'] < changes['projected'] < changes['none']
