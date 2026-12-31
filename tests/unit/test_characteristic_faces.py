"""Characteristic faces of the CF, LP and H1 models: boundaries that let gravity waves out (dimswe.metriplectic_bcs).

- a pulse leaves the box, where natural faces reflect it, also at one end only and in entropy form;
- a uniform flow and a uniform rest state stay as they are to round-off;
- the models converge to an exact solution with flow through every face, and to a plane wave that enters and leaves the box;
- the mass changes by the boundary fluxes that the statistics report;
- the adjoint gradient and the Hessian-vector product are exact;
- configuration: which faces, homogeneous data, the face indicator.
"""
import numpy as np
import pytest

pytest.importorskip('firedrake')

from firedrake import Constant, SpatialCoordinate, as_vector, assemble, cos, exp, inner, pi  # noqa: E402

from dimswe.boundary_conditions import measure_for  # noqa: E402
from dimswe.logger import EmptyLogger  # noqa: E402
from dimswe.models import get_model  # noqa: E402
from dimswe.optimize_common import taylor_test  # noqa: E402
from tests.gradient_helpers import (assert_repeatable, assert_taylor_convergence, build_model, flat, reduced_hessian_taylor_test,  # noqa: E402
                                    setup_problem)
from tests.open_face_helpers import FACES, KINDS, open_parameters, turning_flow, use_flow  # noqa: E402, F401
from tests.unit.test_open_faces import errors, run, uniform_flow  # noqa: E402

ALL = dict.fromkeys(FACES, 'characteristic')


def characteristic_parameters(kind, n=6, faces=None, **options):
    """open_parameters with characteristic faces (default: all four)."""
    return open_parameters(kind, n=n, faces=faces or ALL, **options)


def channel_parameters(kind, n, left, right, **timestepping):
    """A channel along x, periodic and three cells wide in y, with the given types of its ends."""
    parameters = open_parameters(kind, n=n, faces={'left': left, 'right': right}, **timestepping)
    parameters['mesh'].update(periodic_directions=['y'], ny=3)
    return parameters


def rest_with(extra, amplitude):
    """Initial condition: rest with h = S = 1 + amplitude · extra(x), where extra vanishes on the faces to round-off, so that their data are rest."""
    def expressions(mesh, t):
        """The values."""
        x = SpatialCoordinate(mesh)
        h = 1.0 + amplitude * extra(x)
        v = as_vector([0.0 * x[0], 0.0 * x[0]])
        return {'h': h, 'S': h, 'v': v, 'm': v, 'coriolis': Constant(0.0), 'bottom_topography': Constant(0.0)}
    return expressions


def wave_energy(setup, state):
    """∫ |v|² + (h − 1)²: twice the energy of small waves about rest."""
    velocity = state['v'] if 'v' in state else state['m'] / state['h']
    return assemble((inner(velocity, velocity) + (state['h'] - 1.0) ** 2) * setup.model.spaces.dx)


def remaining(setup, steps):
    """The energy of the waves after some steps over that of the start."""
    from tests.unit.test_essential_walls import x_parts
    start = wave_energy(setup, x_parts(setup.model, setup.x0))
    return wave_energy(setup, run(setup, steps)) / start


# ------------------------------------------------------------------------------------------------ waves leave
@pytest.mark.parametrize('kind', KINDS)
def test_a_pulse_leaves_the_channel(use_flow, kind):  # noqa: F811
    """A pulse in the middle splits into two that leave through the ends; at t = 1.3 almost nothing is left. Walls keep nearly all of it."""
    use_flow(rest_with(lambda x: exp(-((x[0] - 0.5) / 0.09) ** 2), 0.05))
    steps = 160
    left = {}
    for face in ('characteristic', 'essential'):
        setup = build_model(parameters=channel_parameters(kind, 20, face, face, num_steps=steps, dt=1.3 / steps))
        left[face] = remaining(setup, steps)
    print(kind, left)
    assert left['characteristic'] < 2e-3 and left['essential'] > 0.7


@pytest.mark.parametrize('kind', ['cf', 'lp'])
def test_one_characteristic_end(use_flow, kind):  # noqa: F811
    """With a natural face on the left and a characteristic one on the right, half of the pulse is reflected on the left and leaves on the right later."""
    use_flow(rest_with(lambda x: exp(-((x[0] - 0.5) / 0.09) ** 2), 0.05))
    setup = build_model(parameters=channel_parameters(kind, 20, 'natural', 'characteristic', num_steps=100, dt=0.0085))
    halfway = remaining(setup, 100)
    end = build_model(parameters=channel_parameters(kind, 20, 'natural', 'characteristic', num_steps=190, dt=0.0095))
    gone = remaining(end, 190)
    print(kind, halfway, gone)
    assert halfway == pytest.approx(0.5, abs=0.1) and gone < 1e-2


def test_a_pulse_leaves_in_entropy_form(use_flow):  # noqa: F811
    """The buoyancy of the boundary terms is that of the prognostic entropy density."""
    use_flow(rest_with(lambda x: exp(-((x[0] - 0.5) / 0.09) ** 2), 0.05))
    parameters = channel_parameters('cf', 20, 'characteristic', 'characteristic', num_steps=160, dt=1.3 / 160)
    parameters['model'].update(thermo_variable='entropy', entropy='idealgas')
    assert remaining(build_model(parameters=parameters), 160) < 2e-3


def test_an_oblique_wave_is_partly_reflected(use_flow):  # noqa: F811
    """A round pulse in a box: the parts that meet the faces at an angle are reflected weakly, and far less than by walls."""
    use_flow(rest_with(lambda x: exp(-((x[0] - 0.5) ** 2 + (x[1] - 0.5) ** 2) / 0.1 ** 2), 0.05))
    left = {}
    for face in ('characteristic', 'essential'):
        setup = build_model(parameters=open_parameters('cf', n=14, faces=dict.fromkeys(FACES, face), num_steps=100, dt=0.012))
        left[face] = remaining(setup, 100)
    print(left)
    assert left['characteristic'] < 0.02 and left['essential'] > 0.7


# ------------------------------------------------------------------------------------------------ equilibria and accuracy
@pytest.mark.parametrize('kind', KINDS)
def test_a_uniform_flow_is_steady(use_flow, kind):  # noqa: F811
    """If the interior state is that of the data, so are the boundary values: nothing changes, to round-off."""
    use_flow(uniform_flow(lambda x, t: as_vector([0.3, 0.1])))
    setup = build_model(parameters=characteristic_parameters(kind, tracers=True))
    from tests.unit.test_essential_walls import x_parts
    start = np.concatenate([part.dat.data_ro.ravel() for part in x_parts(setup.model, setup.x0).values()]).copy()
    end = np.concatenate([part.dat.data_ro.ravel() for part in run(setup, 3).values()])
    assert np.abs(end - start).max() < 1e-12


@pytest.mark.parametrize('kind', KINDS)
def test_convergence_with_flow_through_every_face(use_flow, kind):  # noqa: F811
    """The exact solution of tests/open_face_helpers.py, whose normal velocity changes its sign in time on each face."""
    use_flow()
    found = []
    for n in (6, 12):
        steps = 24 * n // 6
        setup = build_model(parameters=characteristic_parameters(kind, n=n, num_steps=steps, dt=0.4 / steps))
        found.append(errors(setup, run(setup, steps), 0.4))
    rates = np.log2(found[0] / found[1])
    print(kind, found, rates)
    assert found[1].max() < 2e-3 and rates[0] > 1.3 and rates[1:].min() > 1.7


@pytest.mark.parametrize('kind', ['cf', 'h1'])
def test_a_wave_enters_and_leaves(use_flow, kind):  # noqa: F811
    """A small plane wave with 1.3 waves in the box: it comes in at one end with the data and leaves at the other, at second order."""
    amplitude, k = 1e-6, 2 * pi * 1.3

    def wave(mesh, t):
        """The wave that moves along x with the speed 1."""
        x = SpatialCoordinate(mesh)
        a = amplitude * cos(k * (x[0] - t))
        v = as_vector([a, 0.0 * x[1]])
        return {'h': 1.0 + a, 'S': 1.0 + a, 'v': v, 'm': (1.0 + a) * v, 'coriolis': Constant(0.0), 'bottom_topography': Constant(0.0)}

    use_flow(wave)
    found = []
    for n in (8, 16):
        setup = build_model(parameters=channel_parameters(kind, n, 'characteristic', 'characteristic', num_steps=8 * n, dt=1.0 / (8 * n)))
        state, exact = run(setup, 8 * n), wave(setup.model.mesh, Constant(1.0))
        found.append(assemble((state['h'] - exact['h']) ** 2 * setup.model.spaces.dx) ** 0.5 / amplitude)
    print(kind, found)
    assert found[1] < 0.05 and np.log2(found[0] / found[1]) > 1.7


@pytest.mark.parametrize('kind', ['cf', 'lp', 'h1'])
def test_the_mass_changes_by_the_reported_fluxes(use_flow, kind):  # noqa: F811
    """The statistic boundary_flux_h is the boundary term of the equations: its integral over a short step is the change of the mass."""
    use_flow(lambda mesh, t: turning_flow(mesh, t, wavelength=3.0))
    parameters = characteristic_parameters(kind, dt=1e-5)
    setup = build_model(parameters=parameters)
    statistics = get_model(parameters, EmptyLogger(), mesh=setup.model.mesh).statistics
    from tests.unit.test_essential_walls import x_parts
    state = x_parts(setup.model, setup.x0)
    # a disturbance, so that the boundary velocity is not that of the data
    x = SpatialCoordinate(setup.model.mesh)
    state['h'].project(state['h'] * (1.0 + 0.05 * cos(pi * x[0])), solver_parameters={'ksp_type': 'preonly', 'pc_type': 'lu'})
    before = assemble(state['h'] * setup.model.spaces.dx)
    statistics.create_statistics(state, setup.t0, None)
    flux = assemble(statistics.boundary_flux_expressions['h'])
    after = assemble(run(setup, 1)['h'] * setup.model.spaces.dx)
    print(kind, (after - before) / setup.dt, -flux)
    assert abs(flux) > 1e-3 and (after - before) / setup.dt == pytest.approx(-flux, rel=1e-3)


@pytest.mark.parametrize('kind', ['cf', 'lp'])
@pytest.mark.parametrize('face', ['characteristic', 'natural'])
def test_vorticity_diagnostics(use_flow, kind, face):  # noqa: F811
    """The diagnosed vorticity of a shear that has left the data behind: right up to the faces on characteristic ones. Data at rest (a symbolic zero)
    are no obstacle on either kind of face."""
    def rest(mesh, t):
        """Rest with constant data."""
        zero = as_vector([Constant(0.0), 0.0])
        return {'h': Constant(1.0), 'S': Constant(1.0), 'v': 0 * zero, 'm': 0 * zero, 'coriolis': Constant(0.0), 'bottom_topography': Constant(0.0)}

    use_flow(rest)
    model = get_model(open_parameters(kind, faces=dict.fromkeys(FACES, face)), EmptyLogger())
    _, sub, _ = model.get_full_var('state', split_x_and_aux=True)
    x = SpatialCoordinate(model.mesh)
    sub['h'].assign(1.0)
    sub['S'].assign(1.0)
    sub['v' if kind == 'cf' else 'm'].project(as_vector([-x[1], x[0]]), solver_parameters={'ksp_type': 'preonly', 'pc_type': 'lu'})
    model.create_diagnostics(sub, model.get_t_var(), None)
    model.diagnostics.zeta_solver.solve()
    zeta = model.diagnostics.vars['zeta']
    error = assemble((zeta - 2.0) ** 2 * model.spaces.dx) ** 0.5
    print(kind, face, error)
    assert error < 1e-3 if face == 'characteristic' else np.isfinite(error)


# ------------------------------------------------------------------------------------------------ derivatives
@pytest.mark.parametrize('kind', ['cf', 'h1'] + [pytest.param(kind, marks=pytest.mark.slow) for kind in ('cf-F', 'lp', 'h1-plain')])
def test_derivatives_in_the_initial_state(use_flow, kind):  # noqa: F811
    """The boundary velocity and pressure depend on the state: the adjoint gradient and the Hessian-vector product are exact (2 steps)."""
    use_flow()
    faces = dict(ALL, left='essential') if kind.startswith('h1') else dict(ALL, left='natural')
    setup = setup_problem(2, parameters=characteristic_parameters(kind, n=4, faces=faces))
    x0 = flat(setup.x0[0])
    vector = np.random.default_rng(40).standard_normal(x0.size)
    make_problem = lambda: setup.optimizer.reduced_problem(x0 * 1.01, opt_type='ics', coeffs0=None, scaling_factors=0.1 * np.abs(x0) + 0.1)
    _, remainders, rates = assert_repeatable(lambda: taylor_test(make_problem(), vector))
    print(kind, remainders, rates)
    assert_taylor_convergence(rates)
    _, remainders, rates, change = assert_repeatable(lambda: reduced_hessian_taylor_test(make_problem, vector))
    print(kind, remainders, rates)
    assert_taylor_convergence(rates, remainders=remainders, change=change)


# ------------------------------------------------------------------------------------------------ configuration
@pytest.mark.parametrize('kind', ['cf', 'lp', 'h1'])
def test_faces_and_indicator(use_flow, kind):  # noqa: F811
    """Characteristic faces have data and no strong condition; next to open faces an indicator tells them apart."""
    use_flow(uniform_flow(lambda x, t: as_vector([0.3, 0.1])))
    faces = {'left': 'essential', 'right': 'characteristic', 'bottom': 'essential', 'top': 'characteristic'}
    model = get_model(characteristic_parameters(kind, faces=faces), EmptyLogger(), has_dynamics_statistics=False)
    boundary = model.boundary
    assert [face.name for face in boundary.characteristic_faces] == ['right', 'top'] and 'characteristic faces: right, top' in boundary.report()
    assert [face.name for face in boundary.open_faces] == ['left', 'bottom'] and not boundary.has_walls
    assert len(model.get_essential_bcs()) == (0 if kind == 'lp' else 2)
    for name, value in (('left', 0.0), ('bottom', 0.0), ('right', 1.0), ('top', 1.0)):
        assert assemble(boundary.is_characteristic * measure_for(boundary.config.registry[name], degree=2)) == pytest.approx(value, abs=1e-14)


def test_homogeneous_data_have_no_incoming_wave():
    """boundary_data: homogeneous cannot give the incoming wave."""
    parameters = characteristic_parameters('cf')
    parameters['model']['boundary_data'] = 'homogeneous'
    with pytest.raises(ValueError, match='homogeneous'):
        get_model(parameters, EmptyLogger(), has_dynamics_statistics=False)


def test_other_models_do_not_have_them():
    """The parser of the elliptic and advection models knows two types."""
    from dimswe.boundary_conditions import parse_boundary_conditions
    registry = get_model(characteristic_parameters('cf'), EmptyLogger(), has_dynamics_statistics=False).boundary.config.registry
    with pytest.raises(ValueError, match='must be one of'):
        parse_boundary_conditions(ALL, registry)
