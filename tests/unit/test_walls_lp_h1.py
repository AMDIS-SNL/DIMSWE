"""Walls of the LP and H1 models (``essential`` faces; tests of the CF walls: test_essential_walls.py, test_no_slip_walls.py).

The setup is tests/tswe-cf-walls.cfg: thermal shallow water in a box that is periodic in y, with walls on the x faces.

- LP: nothing crosses a wall and the walls do no work, because neither the transport nor its transpose has a boundary term;
  u . n is 0 there up to the discretization error. The equations are those of natural faces whose data have no normal velocity;
- H1: the normal velocity is 0 exactly, also in F_v and in the Laplacian Q_v of the hyperviscosity;
- the three models converge to the same solution;
- the viscous bracket: energy exact with free slip and no slip, and the wall stress of a shear flow;
- gradients and Hessian-vector products in the initial state.
"""
import numpy as np
import pytest

pytest.importorskip('firedrake')

from firedrake import FacetNormal, Function, FunctionSpace, UnitSquareMesh, assemble, ds, dx, inner, pi, sin  # noqa: E402

from dimswe.logger import EmptyLogger  # noqa: E402
from dimswe.metric_brackets import smallest_cell_size  # noqa: E402
from dimswe.models import get_model  # noqa: E402
from dimswe.optimize_common import taylor_test  # noqa: E402
from dimswe.parameters import get_parameters  # noqa: E402
from dimswe.thermoviscous import NO_SLIP_SHEAR, STIFFNESS_CONSTANTS, THERMOVISCOUSMETRIC  # noqa: E402
from tests.dissipative_helpers import wall_constants  # noqa: E402
from tests.gradient_helpers import (assert_repeatable, assert_taylor_convergence, build_model, flat, reduced_hessian_taylor_test,  # noqa: E402
                                    setup_problem)
from tests.moist_helpers import state_with_aux  # noqa: E402
from tests.unit.test_essential_walls import x_parts  # noqa: E402
from tests.unit.test_no_slip_walls import NU, along_the_walls, free_rows  # noqa: E402
from tests.unit.test_thermoviscous_metric import (TERMS, assert_annihilated, assembled, fill_rough, functional_derivatives,  # noqa: E402
                                                  metric_term)


def walled(kind, n=6, **block):
    """The walls cfg for a model ('lp', 'cf', 'h1'); with a block, thermoviscousmetric is a stage of its own."""
    parameters = get_parameters('tests/tswe-cf-walls.cfg')
    parameters['mesh'].update(nx=n, ny=n)
    if kind == 'h1':
        parameters['model'].update(type='advdens-cf-h1', poisson_bracket='none')
        parameters['spatial-discretization'].update(order=2, lump_mass=True, use_split_form={'h': True, 'S': True})
    else:
        parameters['model']['poisson_bracket'] = kind
    if block:
        parameters['model']['metric_bracket'] = THERMOVISCOUSMETRIC
        parameters[THERMOVISCOUSMETRIC] = block
        parameters['timestepping'].update(method='LieSplit', termlist=[['model'], TERMS], timestepper_list=['RK4', 'SSPRK33'], subcycle_list=[1, 1])
    return parameters


def normal_flux(model, velocity):
    """∫_walls (velocity · n)² ds."""
    return assemble(inner(velocity, FacetNormal(model.mesh)) ** 2 * model.boundary.essential_measure)


def velocity_of(model, state):
    """The velocity of a state: ``v``, or ``m/h`` on LP."""
    return state['v'] if 'v' in state else state['m'] / state['h']


# ------------------------------------------------------------------------------------------------ the dynamics
def test_h1_walls_constrain_the_normal_component():
    """One condition per face on the component normal to it; the tangential velocity of the initial state is untouched."""
    setup = build_model(parameters=walled('h1'))
    model = setup.model
    assert [face.name for face in model.boundary.essential_faces] == ['left', 'right'] and len(model.get_essential_bcs()) == 2
    # density wave: v = (0, sin 2πx) is along the walls
    x0 = x_parts(model, setup.x0)
    assert normal_flux(model, x0['v']) == 0.0 and assemble(inner(x0['v'], x0['v']) * dx) > 1e-3
    disturbed = Function(x0['v'].function_space()).assign(1.0)
    model.apply_essential_bcs({'v': disturbed})
    assert normal_flux(model, disturbed) < 1e-28
    assert assemble(disturbed[1] * dx) == pytest.approx(1.0) and assemble(disturbed[1] * ds) == pytest.approx(assemble(1.0 * ds(domain=model.mesh)))


@pytest.mark.parametrize('kind', ['lp', 'h1'])
def test_a_step_conserves_mass_and_energy(kind):
    """One step from a state that pushes against the walls: mass to round-off, energy to the accuracy of RK4."""
    setup = build_model(parameters=walled(kind))
    model = setup.model
    x0 = x_parts(model, setup.x0)
    from firedrake import SpatialCoordinate, cos
    x, y = SpatialCoordinate(model.mesh)
    x0['h'].project(1.0 + 0.1 * cos(pi * x) + 0.05 * sin(2 * pi * y) * x)
    x1, x1_sub, _ = model.get_full_var('x1', split_x_and_aux=True)
    setup.timestepper.take_forward_step(x1, x1_sub, setup.x0, setup.t0, setup.dt)
    for name in ('h', 'S'):
        before, after = assemble(x0[name] * dx), assemble(x1_sub[name] * dx)
        assert abs(after - before) < 1e-12 * abs(before), name
    hamiltonian, measure = model.dynamics.hamiltonian, model.spaces.dx
    before, after = (assemble(hamiltonian.compute_total_energy(state) * measure) for state in (x0, x1_sub))
    assert abs(after - before) < 1e-6 * abs(before), (before, after)
    assert np.abs(flat(x1[0]) - flat(setup.x0[0])).max() > 1e-4
    if kind == 'h1':
        assert normal_flux(model, x1_sub['v']) < 1e-28


def test_lp_walls_are_natural_faces_without_normal_velocity():
    """The density wave has no normal velocity on the walls, so with its data the natural terms vanish as well."""
    results = []
    for face in ('essential', 'natural'):
        parameters = walled('lp')
        parameters['model']['boundary_conditions'] = {'left': face, 'right': face}
        setup = build_model(parameters=parameters)
        sub = setup.model.get_full_var('x2', split_x_and_aux=True)
        setup.timestepper.take_forward_step(sub[0], sub[1], setup.x0, setup.t0, setup.dt)
        results.append(flat(sub[0][0]) - flat(setup.x0[0]))
    np.testing.assert_allclose(results[0], results[1], rtol=0, atol=1e-10 * np.abs(results[0]).max())


@pytest.mark.slow
def test_the_models_converge_to_one_solution():
    """Depth at t = 0.1 from a smooth start: LP and H1 approach CF on finer meshes, and u · n on the LP walls goes to 0."""
    from firedrake import SpatialCoordinate, VertexOnlyMesh, as_vector, cos
    from dimswe.optimize_common import compute_states, create_states
    points = [[a, b] for a in (0.03, 0.21, 0.47, 0.76, 0.98) for b in (0.11, 0.43, 0.81)]
    differences, fluxes = {'lp': [], 'h1': []}, []
    for n in (6, 12):
        depths = {}
        for kind in ('cf', 'lp', 'h1'):
            parameters = walled(kind, n)
            steps = 10 * n // 6
            parameters['timestepping'].update(num_steps=steps, dt=0.1 / steps)
            setup = build_model(parameters=parameters)
            model, state = setup.model, x_parts(setup.model, setup.x0)
            x, y = SpatialCoordinate(model.mesh)
            h, u = 1.0 + 0.05 * cos(pi * x) * (1 + 0.5 * sin(2 * pi * y)), as_vector([0.05 * sin(pi * x) * cos(2 * pi * y), 0.1 * cos(pi * x)])
            for name, value in (('h', h), ('S', h * (1 + 0.02 * cos(pi * x))), ('m', h * u), ('v', u)):
                if name in state:
                    state[name].project(value, solver_parameters={'ksp_type': 'preonly', 'pc_type': 'lu'})
            model.apply_essential_bcs(setup.x0)
            xns, xn_subs, tns = create_states(model, steps)
            compute_states(xns, xn_subs, tns, model, setup.timestepper, steps, setup.dt, setup.x0, setup.t0)
            sample = FunctionSpace(VertexOnlyMesh(model.mesh, points), 'DG', 0)
            depths[kind] = Function(sample).interpolate(xn_subs[-1]['h']).dat.data_ro.copy()
            if kind == 'lp':
                fluxes.append(normal_flux(model, velocity_of(model, xn_subs[-1])) ** 0.5)
        for kind in differences:
            differences[kind].append(np.abs(depths[kind] - depths['cf']).max())
    print(differences, fluxes)
    for coarse, fine in list(differences.values()) + [fluxes]:
        assert fine < 1e-2 and np.log2(coarse / fine) > 1.3


def test_hyperviscosity_at_h1_walls():
    """The Laplacian Q_v has no normal component on the walls, so a hyperviscous step keeps v · n = 0."""
    parameters = walled('h1')
    parameters['model']['forcing_terms'] = ['hyperviscosity']
    parameters['hyperviscosity'] = {'c0': 0.0178, 's': 3.2, 'treat_as_coeffs': False}
    parameters['timestepping'].update(method='LieSplit', termlist=[['model'], ['hyperviscosity']], timestepper_list=['RK4', 'Euler'], subcycle_list=[1, 1])
    setup = build_model(parameters=parameters)
    x1, x1_sub, _ = setup.model.get_full_var('x1', split_x_and_aux=True)
    setup.timestepper.take_forward_step(x1, x1_sub, setup.x0, setup.t0, setup.dt)
    assert np.abs(flat(x1[0]) - flat(setup.x0[0])).max() > 0

    def initial(model, sub, thermo_variable):
        """The initial state of the run."""
        for name, field in sub.items():
            if name in ('v', 'h', 'S'):
                field.assign(x_parts(model, setup.x0)[name])

    _, full_sub, _, _ = state_with_aux(setup, ['hyperviscosity'], 'S', initial, setup.model.get_essential_aux_bcs())
    laplacian = full_sub['Q_v']
    assert np.abs(laplacian.dat.data_ro).max() > 1e-6
    assert normal_flux(setup.model, laplacian) < 1e-24 and normal_flux(setup.model, x1_sub['v']) < 1e-28


@pytest.mark.parametrize('kind, change, error, message', [
    ('h1', {'right': 'natural'}, ValueError, 'walls only'), ('h1', {'right': None}, ValueError, 'missing boundary conditions'),
    ('h1', {'initial': 'gravitywave'}, NotImplementedError, 'normal velocity'), ('lp', {'initial': 'gravitywave'}, NotImplementedError, 'normal velocity')])
def test_unsupported_boundaries_are_rejected(kind, change, error, message):
    """H1 has no natural faces, every face needs a type, and a flow through a wall is an error."""
    from dimswe import models
    parameters = walled(kind)
    faces = parameters['model']['boundary_conditions']
    if 'right' in change:
        faces['right'] = change['right']
        if change['right'] is None:
            del faces['right']
        with pytest.raises(error, match=message):
            get_model(parameters, EmptyLogger(), has_dynamics_statistics=False)
        return
    build = models.AdvDensH1Model.create_initcond if kind == 'h1' else models.MetriplecticModel.create_initcond
    owner = models.AdvDensH1Model if kind == 'h1' else models.MetriplecticModel

    def through_the_wall(self, parameters):
        """The density wave with a uniform velocity across the walls added."""
        initcond = build(self, parameters)
        original = initcond.get_value

        def get_value(mesh, t):
            """The values with the changed velocity and momentum."""
            from firedrake import as_vector
            values = dict(original(mesh, t))
            values['v'] = values['v'] + as_vector([0.1, 0.0])
            values['m'] = values['h'] * values['v']
            return values

        initcond.get_value = get_value
        return initcond

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(owner, 'create_initcond', through_the_wall)
        with pytest.raises(error, match=message):
            get_model(parameters, EmptyLogger(), has_dynamics_statistics=False)


# ------------------------------------------------------------------------------------------------ viscosity
@pytest.mark.parametrize('kind, walls', [('lp', 'free-slip'), ('lp', 'no-slip'), ('h1', 'free-slip'), ('h1', 'no-slip')])
def test_viscosity_at_walls_conserves_energy(kind, walls):
    """At a rough state, whose normal velocity on the LP walls is not 0: energy to round-off, production positive and equal to its form."""
    setup = build_model(parameters=walled(kind, nu=NU, kappa=1e-3, walls=walls))
    model, metric = setup.model, metric_term(setup.model)
    assert metric.wall_part == {('lp', 'free-slip'): 'normal', ('lp', 'no-slip'): 'full', ('h1', 'free-slip'): None, ('h1', 'no-slip'): 'tangential'}[kind, walls]

    def fill(model, sub, thermo_variable):
        """The rough state, with v · n = 0 on the walls of H1."""
        fill_rough(model, sub, thermo_variable)
        model.apply_essential_bcs(sub)

    rhs, _, full_sub, full_split = assembled(setup, 'S', fill, model.get_essential_aux_bcs())
    energy, entropy = functional_derivatives(model, full_sub, 'S')
    free = free_rows(model)
    assert (np.sum(free == 0) > 0) == (kind == 'h1') and np.all(energy[free == 0] == 0)
    assert_annihilated(rhs * free, energy, 'energy')
    forms = {name: float(assemble(form_)) for name, form_ in metric.entropy_production_forms(full_split, {}).items()}
    assert min(forms.values()) > 0
    assert -float(rhs @ entropy) == pytest.approx(sum(forms.values()), rel=1e-10)


@pytest.mark.parametrize('kind', ['lp', 'h1'])
def test_no_slip_walls_take_the_viscous_stress(kind):
    """``v = sin(πx)`` along the walls loses momentum at the rate ``−2πν`` with no slip, and none with free slip."""
    def rate(n, walls):
        """The rate of the total momentum along the walls."""
        setup = build_model(parameters=walled(kind, n, nu=NU, walls=walls))
        name = 'v' if kind == 'h1' else 'm'

        def fill(model, sub, thermo_variable):
            """h = θ = 1, so m = v."""
            along_the_walls(lambda x: sin(pi * x))(model, {'v': sub[name], 'h': sub['h'], 'S': sub['S']}, thermo_variable)

        rhs, *_ = assembled(setup, 'S', fill, setup.model.get_essential_aux_bcs())
        uniform, uniform_sub, _ = setup.model.get_x_var('uniform')
        uniform_sub[name].dat.data[:, 1] = 1.0
        return -float(rhs @ flat(uniform))

    assert abs(rate(6, 'free-slip')) < 1e-12 * NU
    errors = [abs(rate(n, 'no-slip') / (-2 * pi * NU) - 1) for n in (6, 12)]
    print(kind, errors)
    assert errors[1] < 0.02 and np.log2(errors[0] / errors[1]) > 1.5


@pytest.mark.parametrize('kind, key, part, lumped', [('lp', 'lp', 'normal', False), ('lp', 'lp', 'full', False), ('h1', 'h1-lumped', 'tangential', True),
                                                     ('h1', 'h1', 'tangential', False)])
def test_time_step_constants_at_walls(kind, key, part, lumped):
    """The constants of the periodic meshes bound the largest eigenvalues between walls, with the larger ones of shear for no slip."""
    mesh = UnitSquareMesh(4, 4, quadrilateral=True)
    values = wall_constants(kind, 2, mesh, smallest_cell_size(mesh), part, lumped)
    print(kind, part, lumped, values)
    shear, bulk, *_ = STIFFNESS_CONSTANTS[key, 2]
    if part != 'normal':
        shear = max(shear, NO_SLIP_SHEAR.get((key, 2), 0.0))
    assert shear / 1.2 < values[0] <= shear and values[1] <= bulk * 1.001


# ------------------------------------------------------------------------------------------------ derivatives
@pytest.mark.parametrize('kind', ['lp', 'h1'])
def test_ic_gradient_taylor_with_walls(kind):
    """The adjoint gradient in the full initial state, through two steps."""
    setup = setup_problem(2, parameters=walled(kind))
    x0 = flat(setup.x0[0])
    vector = np.random.default_rng(40).standard_normal(x0.size)
    make_problem = lambda: setup.optimizer.reduced_problem(x0 * 1.01, opt_type='ics', coeffs0=None, scaling_factors=np.abs(x0) + 1.0)
    _, remainders, rates = assert_repeatable(lambda: taylor_test(make_problem(), vector))
    print(kind, remainders, rates)
    assert_taylor_convergence(rates)


@pytest.mark.slow
def test_ic_hessp_taylor_with_h1_walls():
    """The Hessian-vector product, through the viscous stage with no-slip walls as well."""
    setup = setup_problem(2, parameters=walled('h1', nu=NU, walls='no-slip'))
    x0 = flat(setup.x0[0])
    vector = np.random.default_rng(41).standard_normal(x0.size)
    make_problem = lambda: setup.optimizer.reduced_problem(x0 * 1.01, opt_type='ics', coeffs0=None, scaling_factors=np.abs(x0) + 1.0)
    _, remainders, rates, change = assert_repeatable(lambda: reduced_hessian_taylor_test(make_problem, vector))
    print(remainders, rates)
    assert_taylor_convergence(rates, remainders=remainders, change=change)
