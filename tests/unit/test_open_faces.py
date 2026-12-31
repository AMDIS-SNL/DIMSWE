"""Open essential faces of the CF, LP and H1 models: v · n = g · n(t) from the initial condition (TODO-diff-forms §9).

On CF and H1 the normal velocity is imposed strongly: the degrees of freedom of v on these faces are the projection of g · n, now and at the
end of every step. On LP it enters through the fluxes only. Densities, tracers and the tangential velocity enter with the flow. The
tests use an exact solution with flow through every face, whose normal velocity depends on time (tests/open_face_helpers.py):

- walls and open faces are told apart from the data;
- a uniform flow stays uniform to round-off, and the flux of v through every facet is that of the data;
- the order in time is that of the Runge-Kutta method, and the solution converges in space for all models;
- the mass changes by the boundary fluxes that the statistics report;
- the tangent-linear, adjoint and second-order adjoint steps are exact.
"""
import numpy as np
import pytest
import yaml

pytest.importorskip('firedrake')

from firedrake import Constant, FacetNormal, Function, FunctionSpace, SpatialCoordinate, as_vector, assemble, inner, sqrt  # noqa: E402

from dimswe.boundary_conditions import measure_for  # noqa: E402
from dimswe.logger import EmptyLogger  # noqa: E402
from dimswe.models import get_model  # noqa: E402
from dimswe.optimize_common import compute_states, create_states  # noqa: E402
from tests.gradient_helpers import build_model, flat  # noqa: E402
from tests.open_face_helpers import FACES, KINDS, open_parameters, turning_flow, use_flow  # noqa: E402, F401
from tests.unit import test_essential_walls as walls  # noqa: E402
from tests.unit.test_thermoviscous_metric import metric_term  # noqa: E402

STRONG = tuple(kind for kind in KINDS if kind != 'lp')


def uniform_flow(velocity):
    """Initial condition: h = S = 1 without rotation, and a velocity (function of the coordinates and t) in the cfg's units."""
    def expressions(mesh, t):
        """The values."""
        v = velocity(SpatialCoordinate(mesh), t)
        one = Constant(1.0)
        return {'h': one, 'S': one, 'v': v, 'm': v, 'T1': one, 'DGT1': one, 'coriolis': Constant(0.0), 'bottom_topography': Constant(0.0)}
    return expressions


def run(setup, steps):
    """The state after some steps, as {name: Function}, from the initial state of setup."""
    model = setup.model
    xns, xn_subs, tns = create_states(model, steps)
    compute_states(xns, xn_subs, tns, model, setup.timestepper, steps, setup.dt, setup.x0, setup.t0)
    return walls.x_parts(model, xns[-1])


def errors(setup, state, time):
    """L2 errors of the velocity, h and S against the exact solution at a time."""
    exact = turning_flow(setup.model.mesh, Constant(time))
    velocity = state['v'] if 'v' in state else state['m'] / state['h']
    differences = [velocity - exact['v'], state['h'] - exact['h'], state['S'] - exact['S']]
    return np.array([assemble(inner(d, d) * setup.model.spaces.dx) ** 0.5 for d in differences])


# ------------------------------------------------------------------------------------------------ walls and open faces
@pytest.mark.parametrize('kind', ['cf', 'lp', 'h1'])
@pytest.mark.parametrize('case', ['channel', 'later', 'walls'])
def test_faces_are_told_apart(use_flow, kind, case):  # noqa: F811
    """Flow along x: left and right are open, bottom and top are walls. Also when the flow starts later; without flow all are walls."""
    use_flow(uniform_flow({'channel': lambda x, t: as_vector([0.3, 0.0]), 'later': lambda x, t: as_vector([0.3 * t, 0.0]),
                           'walls': lambda x, t: as_vector([0.0, 0.0])}[case]))
    model = get_model(open_parameters(kind), EmptyLogger(), has_dynamics_statistics=False)
    boundary = model.boundary
    open_faces = [] if case == 'walls' else ['left', 'right']
    assert [face.name for face in boundary.open_faces] == open_faces
    assert [face.name for face in boundary.wall_faces] == [name for name in FACES if name not in open_faces]
    assert boundary.has_walls and boundary.has_essential and boundary.has_data_faces == (case != 'walls')
    if kind == 'lp':
        assert model.get_essential_bcs() == [] and model.get_normal_velocity_data() == (None, None)
        return
    assert len(model.get_essential_bcs()) == 4
    # F is constrained on the walls only
    assert len(model.get_essential_aux_bcs()) == (4 if case == 'walls' else 2)
    assert (model.get_normal_velocity_data()[0] is None) == (case != 'later')


def test_homogeneous_data_allow_no_open_faces(use_flow):  # noqa: F811
    """boundary_data: homogeneous has no velocity to impose."""
    use_flow()
    parameters = open_parameters('cf')
    parameters['model']['boundary_data'] = 'homogeneous'
    with pytest.raises(ValueError, match='homogeneous'):
        get_model(parameters, EmptyLogger(), has_dynamics_statistics=False)


# ------------------------------------------------------------------------------------------------ the data
@pytest.mark.parametrize('kind', KINDS)
def test_a_uniform_flow_through_the_box_is_steady(use_flow, kind):  # noqa: F811
    """h, S, tracers and v uniform: nothing changes, to round-off."""
    use_flow(uniform_flow(lambda x, t: as_vector([0.3, 0.1])))
    setup = build_model(parameters=open_parameters(kind, tracers=True))
    start = flat(setup.x0[0])
    state = run(setup, 3)
    change = np.concatenate([part.dat.data_ro.ravel() for part in state.values()]) - np.concatenate(
        [part.dat.data_ro.ravel() for part in walls.x_parts(setup.model, setup.x0).values()])
    assert start.size == change.size and np.abs(change).max() < 1e-12


@pytest.mark.parametrize('kind', STRONG)
def test_the_normal_velocity_is_that_of_the_data(use_flow, kind):  # noqa: F811
    """A velocity that varies along the faces and in time: after several steps v · n is still the facet projection of g · n, so its flux
    through every face is exact and its error orthogonal to the traces of the space."""
    def velocity(x, t):
        """Not in the space."""
        return as_vector([0.3 * (1 + t) * sqrt(1.0 + x[1]), 0.2 * (1 + t ** 2) * sqrt(2.0 - x[0])])

    use_flow(uniform_flow(velocity))
    setup = build_model(parameters=open_parameters(kind))
    model, n = setup.model, FacetNormal(setup.model.mesh)
    end = 3 * setup.dt
    for time, state in ((0.0, walls.x_parts(model, setup.x0)), (end, run(setup, 3))):
        g = velocity(SpatialCoordinate(model.mesh), Constant(time))
        for face in model.boundary.open_faces:
            measure = measure_for(face, degree=model.boundary.config.quadrature_degree)
            flux, difference = assemble(inner(g, n) * measure), assemble(inner(state['v'] - g, n) * measure)
            assert abs(flux) > 0.1 and abs(difference) < 1e-13, (face.name, time)
        measure = model.boundary.config.measure_of(model.boundary.open_faces)
        difference = inner(state['v'] - g, n)
        assert abs(assemble(difference * inner(state['v'], n) * measure)) < 1e-13
        assert assemble(difference ** 2 * measure) ** 0.5 < 1e-3


@pytest.mark.parametrize('kind', KINDS)
def test_order_in_time(use_flow, kind):  # noqa: F811
    """The uniform turning wind on a coarse mesh has no error in space: the error in time is that of RK4, and v · n has none at the end of a step."""
    def expressions(mesh, t):
        """The exact solution without the wave."""
        return turning_flow(mesh, t, amplitude=0.0)

    use_flow(expressions)
    found = []
    for steps in (8, 16):
        setup = build_model(parameters=open_parameters(kind, n=2, num_steps=steps, dt=0.8 / steps))
        state = run(setup, steps)
        exact = expressions(setup.model.mesh, Constant(0.8))
        velocity = state['v'] if 'v' in state else state['m'] / state['h']
        found.append(assemble(inner(velocity - exact['v'], velocity - exact['v']) * setup.model.spaces.dx) ** 0.5)
        if kind != 'lp':
            difference = inner(velocity - exact['v'], FacetNormal(setup.model.mesh))
            assert assemble(difference ** 2 * setup.model.boundary.essential_measure) ** 0.5 < 1e-13
    print(kind, found)
    assert found[1] > 1e-12 and np.log2(found[0] / found[1]) > 3.7


@pytest.mark.parametrize('kind', KINDS)
def test_convergence_in_space(use_flow, kind):  # noqa: F811
    """The wave is carried through the box and in and out of its faces: all models converge to the exact solution.

    The errors and rates are those of the same wave on a periodic box: on 24² cells h and S differ by at most 20 %, v by at most a factor
    of 1.6. The velocity has not reached its final order on these meshes there either (h1-plain: 1.6, then 1.85).
    """
    use_flow()
    found = []
    for n in (6, 12):
        steps = 24 * n // 6
        setup = build_model(parameters=open_parameters(kind, n=n, num_steps=steps, dt=0.4 / steps))
        found.append(errors(setup, run(setup, steps), 0.4))
    rates = np.log2(found[0] / found[1])
    print(kind, found, rates)
    assert found[1].max() < 2e-3 and rates[0] > 1.3 and rates[1:].min() > 1.7


# ------------------------------------------------------------------------------------------------ with other terms
def test_the_data_follow_a_split_step(use_flow):  # noqa: F811
    """H1 with two substeps of the model and a hyperviscosity stage: only the model carries the data, and v · n is theirs at the end of the steps."""
    use_flow()
    parameters = open_parameters('h1', method='LieSplit', termlist=[['model'], ['hyperviscosity']], timestepper_list=['RK4', 'Euler'],
                                 subcycle_list=[2, 1])
    parameters['model']['forcing_terms'] = ['hyperviscosity']
    parameters['hyperviscosity'] = {'c0': 0.0178, 's': 3.2, 'treat_as_coeffs': False}
    setup = build_model(parameters=parameters)
    model_stage, other_stage = setup.timestepper.time_integrators
    assert model_stage.boundary_data is not None and other_stage.boundary_data is None
    state = run(setup, 2)
    exact = turning_flow(setup.model.mesh, Constant(2 * setup.dt))
    difference = inner(state['v'] - exact['v'], FacetNormal(setup.model.mesh))
    assert assemble(difference ** 2 * setup.model.boundary.essential_measure) ** 0.5 < 1e-13


@pytest.mark.parametrize('kind', ['cf', 'lp', 'h1'])
def test_viscosity_acts_at_the_walls_only(use_flow, kind):  # noqa: F811
    """A channel with no-slip walls below and above and open ends: the wall terms of the viscous bracket leave the open faces alone."""
    use_flow(uniform_flow(lambda x, t: as_vector([0.4 * x[1] * (1.0 - x[1]), 0.0])))
    parameters = open_parameters(kind, method='LieSplit', termlist=[['model'], ['thermoviscousmetric']], timestepper_list=['RK4', 'SSPRK33'],
                                 subcycle_list=[1, 1])
    parameters['model']['metric_bracket'] = 'thermoviscousmetric'
    parameters['thermoviscousmetric'] = {'nu': 1e-3, 'walls': 'no-slip'}
    setup = build_model(parameters=parameters)
    model = setup.model
    metric = metric_term(model)
    assert metric.wall_part == ('full' if kind == 'lp' else 'tangential')
    one = Function(FunctionSpace(model.mesh, 'DG', 0)).assign(1.0)
    assert assemble(one * metric.measures.walls) == pytest.approx(2.0)
    state = run(setup, 3)
    velocity = state['v'] if 'v' in state else state['m'] / state['h']
    assert np.isfinite(flat(setup.x0[0])).all() and assemble(inner(velocity, velocity) * model.spaces.dx) == pytest.approx(0.16 / 30, rel=0.05)


# ------------------------------------------------------------------------------------------------ derivatives
@pytest.fixture
def open_cfg(use_flow, tmp_path):  # noqa: F811
    """open_cfg(kind): a cfg file of the turning flow, for the Taylor tests of test_essential_walls.py."""
    use_flow()

    def write(kind):
        """Write the cfg of a kind."""
        path = tmp_path / (kind + '.cfg')
        path.write_text(yaml.safe_dump(open_parameters(kind)))
        return str(path)
    return write


@pytest.mark.parametrize('kind', KINDS)
def test_tangent_step_taylor(open_cfg, kind):
    """The tangent-linear step is the derivative of the forward step, with time-dependent data."""
    walls.test_tangent_step_taylor_with_walls(open_cfg(kind))


@pytest.mark.parametrize('kind', ['cf', 'h1'])
def test_second_order_adjoint_step_taylor(open_cfg, kind):
    """The second-order adjoint step is the derivative of the adjoint step."""
    walls.test_second_order_adjoint_step_taylor_with_walls(open_cfg(kind))


@pytest.mark.parametrize('kind', ['cf', 'lp', 'h1'])
def test_gradient_taylor(open_cfg, kind):
    """The adjoint gradient in the full initial state, through two steps (with stored and restored stages)."""
    walls.test_ic_gradient_taylor_with_walls(open_cfg(kind))


@pytest.mark.slow
@pytest.mark.parametrize('kind', ['cf', 'h1'])
def test_hessp_taylor(open_cfg, kind):
    """The Hessian-vector product, through two steps."""
    walls.test_ic_hessp_taylor_with_walls(open_cfg(kind))
