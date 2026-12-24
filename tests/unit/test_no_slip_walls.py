"""Firedrake tests of ``thermoviscousmetric.walls: no-slip`` in the CF model.

The structure of the wall terms with random states and weights is tested in test_dissipative_forms.py. Here, in a channel that is periodic
in y with walls at x = 0 and 1:

- energy exact and entropy production positive at a model state, also with the eddy viscosity;
- the friction of a flow that vanishes at the walls, and the braking of one that does not;
- the statistics, the time-step constants, a gradient and the configuration errors.
"""
import numpy as np
import pytest

pytest.importorskip('firedrake')

from firedrake import SpatialCoordinate, UnitSquareMesh, as_vector, assemble, cos, pi, sin  # noqa: E402

from dimswe.logger import EmptyLogger  # noqa: E402
from dimswe.metric_brackets import smallest_cell_size  # noqa: E402
from dimswe.models import get_model  # noqa: E402
from dimswe.parameters import get_parameters  # noqa: E402
from dimswe.thermoviscous import STIFFNESS_CONSTANTS, THERMOVISCOUSMETRIC  # noqa: E402
from tests.dissipative_helpers import wall_constants  # noqa: E402
from tests.gradient_helpers import assert_taylor_convergence, build_model, flat, reduced_taylor_test, setup_problem  # noqa: E402
from tests.unit.test_thermoviscous_metric import (TERMS, assert_annihilated, assembled, fill_rough, functional_derivatives,  # noqa: E402
                                                  metric_term, parameters_for)

NU = 2.0e-3


def channel(n=6, form='S', **block):
    """The dry walls cfg with the bracket as its own stage and no-slip walls (unless the block says otherwise)."""
    parameters = get_parameters('tests/tswe-cf-walls.cfg')
    parameters['mesh'].update(nx=n, ny=n)
    parameters['model'].update(metric_bracket=THERMOVISCOUSMETRIC, thermo_variable='entropy' if form == 'Eta' else 'buoyancy')
    parameters[THERMOVISCOUSMETRIC] = {'walls': 'no-slip', **block}
    parameters['timestepping'].update(method='LieSplit', termlist=[['model'], TERMS], timestepper_list=['RK4', 'SSPRK33'], subcycle_list=[1, 1])
    return parameters


def free_rows(model):
    """1 in the entries of the state that the essential condition ``v · n = 0`` leaves free, 0 in the others."""
    ones, _, _ = model.get_x_var('ones')
    for part in ones.subfunctions:
        part.dat.data[...] = 1.0
    for bc in model.get_essential_bcs():
        bc.zero(ones)
    return flat(ones)


def along_the_walls(profile):
    """A state of uniform depth and buoyancy with the velocity ``(0, profile(x))``."""
    def fill(model, sub, thermo_variable):
        """h = θ = 1."""
        model.dynamics.hamiltonian.bottom_topography.assign(0.0)
        sub['h'].assign(1.0)
        sub['S'].assign(1.0)
        x, _ = SpatialCoordinate(model.mesh)
        sub['v'].project(as_vector([0.0 * x, profile(x)]), solver_parameters={'ksp_type': 'preonly', 'pc_type': 'lu'})
    return fill


@pytest.mark.parametrize('form, block', [('S', {'nu': NU, 'kappa': 1e-3}), ('Eta', {'nu': NU, 'kappa': 1e-3}), ('S', {'C_s': 0.3, 'Pr_t': 1.0})])
def test_wall_friction_becomes_heat(form, block):
    """At a rough state: energy to round-off with the walls' friction, more production than with free slip, equal to its form."""
    production = {}
    for walls in ('no-slip', 'free-slip'):
        setup = build_model(parameters=channel(form=form, **dict(block, walls=walls)))
        model, metric = setup.model, metric_term(setup.model)

        def fill(model, sub, thermo_variable):
            """The rough state with v · n = 0 on the walls."""
            fill_rough(model, sub, thermo_variable)
            model.apply_essential_bcs(sub)

        rhs, _, full_sub, full_split = assembled(setup, form, fill, model._essential_aux_bcs)
        energy, entropy = functional_derivatives(model, full_sub, form)
        free = free_rows(model)
        assert 0 < np.sum(free == 0) < free.size and np.abs(energy[free == 0]).max() < 1e-13
        assert_annihilated(rhs * free, energy, 'energy')
        forms = {name: float(assemble(form_)) for name, form_ in metric.entropy_production_forms(full_split, {}).items()}
        assert min(forms.values()) > 0
        assert -float(rhs @ entropy) == pytest.approx(sum(forms.values()), rel=1e-10)
        production[walls] = forms
    assert production['no-slip']['shear'] > 1.01 * production['free-slip']['shear']
    assert production['no-slip']['heat'] == pytest.approx(production['free-slip']['heat'], rel=1e-12)


def momentum_rate(profile, n=12, **block):
    """The rate of the total momentum along the walls at a flow (0, profile(x))."""
    setup = build_model(parameters=channel(n, **block))
    rhs, *_ = assembled(setup, 'S', along_the_walls(profile), setup.model._essential_aux_bcs)
    uniform, uniform_sub, _ = setup.model.get_x_var('uniform')
    uniform_sub['v'].project(as_vector([0.0, 1.0]))
    return -float(rhs @ flat(uniform))


def test_the_walls_take_the_viscous_stress():
    """``v = sin(πx)`` loses momentum at the rate ``ν [∂_x v] = −2πν`` through no-slip walls, and none through free-slip walls."""
    errors = [abs(momentum_rate(lambda x: sin(pi * x), n, nu=NU) / (-2 * pi * NU) - 1) for n in (6, 12)]
    print(errors)
    assert errors[1] < 0.02 and np.log2(errors[0] / errors[1]) > 1.7
    assert abs(momentum_rate(lambda x: sin(pi * x), 6, nu=NU, walls='free-slip')) < 1e-12 * NU


def test_a_flow_along_a_wall_is_braked():
    """A uniform flow has no strain: only no-slip walls act on it, against its direction."""
    assert abs(momentum_rate(lambda x: 1.0 + 0 * x, 6, nu=NU, walls='free-slip')) < 1e-12
    forward, backward = (momentum_rate(lambda x, sign=sign: sign + 0 * x, 6, nu=NU) for sign in (1.0, -1.0))
    assert forward < -NU and backward == pytest.approx(-forward, rel=1e-10)


def test_a_shear_flow_decays_at_the_rate_of_stokes():
    """Steps of the bracket's stage: ``sin(πx)`` between no-slip walls keeps its shape and decays like ``exp(−ν π² t)``.

    On 6 cells the smallest eigenvalue of the discrete operator is 2.26 % larger than π² (from a one-dimensional calculation of
    the same form; 0.57 % on 12 cells).
    """
    parameters = channel(6, nu=NU)
    parameters['timestepping'].update(termlist=[TERMS], timestepper_list=['SSPRK33'], subcycle_list=[1], dt=0.05)
    setup = build_model(parameters=parameters)
    state = setup.x0_sub
    along_the_walls(lambda x: sin(pi * x))(setup.model, state, 'S')
    for field in ('h', 'S'):
        state[field].assign(1.0)
    start = flat(setup.x0[0]).copy()
    steps = 40
    for _ in range(steps):
        setup.timestepper.take_forward_step(setup.x0, state, setup.x0, setup.t0, setup.dt)
    velocity = start.copy()
    velocity[start == 1.0] = 0.0  # h and S
    decay = float(flat(setup.x0[0]) @ velocity) / float(start @ velocity)
    assert np.log(decay) == pytest.approx(-1.0226 * NU * np.pi ** 2 * steps * 0.05, rel=2e-3)


def test_statistics_use_the_wall_condition():
    """The recorded production equals that of the dynamics, whose mass flux has no normal component at the walls."""
    setup = build_model(parameters=channel(nu=NU, kappa=1e-3))

    def fill(model, sub, thermo_variable):
        """The rough state with v · n = 0 on the walls."""
        fill_rough(model, sub, thermo_variable)
        model.apply_essential_bcs(sub)

    rhs, _, full_sub, _ = assembled(setup, 'S', fill, setup.model._essential_aux_bcs)
    _, entropy = functional_derivatives(setup.model, full_sub, 'S')
    model = get_model(setup.parameters, EmptyLogger(), has_dynamics_statistics=True, mesh=setup.model.mesh)
    state, state_sub, _ = model.get_x_var('state')
    for name, sub in state_sub.items():
        sub.dat.data[:] = full_sub[name].dat.data_ro
    model.dynamics.hamiltonian.bottom_topography.assign(setup.model.dynamics.hamiltonian.bottom_topography)
    model.create_statistics(state_sub, model.get_t_var(), {})
    model.compute_statistics(0, 0)
    assert model.get_statistics()['entropy_production'][0] == pytest.approx(-float(rhs @ entropy), rel=1e-8)


# ------------------------------------------------------------------------------------------- time step, derivatives, errors
@pytest.mark.parametrize('kind, key, order', [('cf', 'cf', 2), ('cf', 'cf-triangle', 2), ('cf-bdm', 'cf-bdm', 2),
                                              pytest.param('cf', 'cf', 3, marks=pytest.mark.slow)])
def test_time_step_constants_at_walls(kind, key, order):
    """No-slip walls do not raise the largest eigenvalue of shear: the constant of the periodic meshes bounds it."""
    for diagonal in ('left', 'crossed') if key != 'cf' else (None,):
        mesh = UnitSquareMesh(4, 4, quadrilateral=True) if diagonal is None else UnitSquareMesh(4, 4, diagonal=diagonal)
        largest, bound = wall_constants(kind, order, mesh, smallest_cell_size(mesh), 'tangential')[0], STIFFNESS_CONSTANTS[key, order][0]
        assert bound / 1.45 < largest <= bound, (diagonal, largest)


def test_gradient_with_walls():
    """Taylor test in [nu, kappa] through three steps of the bracket's stage."""
    parameters = channel(nu=NU, kappa=1e-3, treat_as_coeffs=True)
    parameters['timestepping'].update(termlist=[TERMS], timestepper_list=['SSPRK33'], subcycle_list=[1])

    def prepare(setup):
        """A flow that slips along the walls at the start."""
        x, y = SpatialCoordinate(setup.model.mesh)
        for name, value in (('h', 1.0 + 0.1 * cos(pi * x) * sin(2 * pi * y)), ('S', 1.0 + 0.1 * cos(pi * x))):
            setup.x0_sub[name].project(value)
        setup.x0_sub['v'].project(as_vector([0.0 * x, 0.3 + 0.2 * cos(pi * x)]))

    setup = setup_problem(3, obs_steps=[1, 3], parameters=parameters, prepare=prepare)
    x, scale = 1.2 * flat(setup.coeff), setup.model.get_coeff_scaling_factors()
    problem = lambda: setup.optimizer.reduced_problem(x, opt_type='coeffs', scaling_factors=scale)
    _, remainders, rates = reduced_taylor_test(problem, np.array([1.0, -0.6]), eps_list=list(5e-2 * 0.5 ** np.arange(6)))
    print(remainders, rates)
    assert_taylor_convergence(rates)


@pytest.mark.parametrize('bracket', ['cf', 'lp', 'h1'])
def test_models_without_walls_reject_no_slip(bracket):
    """Periodic meshes have no walls."""
    with pytest.raises(ValueError, match='needs walls'):
        get_model(parameters_for(bracket, nu=NU, walls='no-slip'), EmptyLogger(), has_dynamics_statistics=False)
