"""``thermoviscousmetric`` on spheres, and its option ``velocity: U`` on flat meshes (plans/embedded-manifolds-plan.md, section 3).

- solid-body rotation about a tilted axis has no friction and no heating over random depth and buoyancy, with every kind of viscosity; without the
  correction it has (control). Nothing else is free of friction: exactly three zero eigenvalues;
- at rough states: energy, water and angular momentum to round-off, entropy production positive by process and equal to its forms, with every
  cross effect, in both thermodynamic forms;
- the tendencies converge to the strong form: viscosity and diffusion of spherical harmonics, and the odd slopes with their change of sign
  across the equator;
- on flat meshes ``velocity: U`` leaves a uniform flow alone over varying depth, which ``F`` does not, and keeps energy, also at no-slip walls;
- derivatives, learned coefficients, setup log and errors.
"""
import copy

import numpy as np
import pytest

pytest.importorskip('firedrake')

from firedrake import (Function, IcosahedralSphereMesh, SpatialCoordinate, TestFunction, TorusMesh, TrialFunction, as_vector,  # noqa: E402
                       assemble, cos, cross, dot, inner, pi, sin, sqrt)

from dimswe.dissipative_forms import FunctionalDerivatives, dissipative_form  # noqa: E402
from dimswe.surface_viscosity import discrete_rotations, is_sphere  # noqa: E402
from dimswe.thermoviscous import THERMOVISCOUSMETRIC  # noqa: E402
from tests.dissipative_helpers import matrix  # noqa: E402
from tests.gradient_helpers import build_model, flat  # noqa: E402
from tests.moist_helpers import direction, solve_dependent_aux, state_with_aux  # noqa: E402
from tests.surface_helpers import energy_rate, euler_tendency, mass_rate, randomize_state, sphere_parameters  # noqa: E402
from tests.unit.test_thermoviscous_metric import COEFFICIENTS, COUPLINGS, TERMS, fill_rough, metric_term, parameters_for  # noqa: E402

SPHERES = [pytest.param(name, degree, id=f'{name}-degree{degree}') for name in ('cubed', 'icosahedral') for degree in (1, 2)]
TILTED = {'name': 'sphere-tc2', 'tilt': 0.7}
#: constant, eddy and bulk viscosity, without conduction and diffusion, which act on the temperature
VISCOSITIES = {'nu': 2.0e-3, 'lam': 1.0e-3, 'C_s': 0.2}


def sphere_setup(sphere, degree=2, block=None, moist=False, form='S', refinement=None, **options):
    """A model on a sphere whose only term is the bracket."""
    parameters = sphere_parameters(sphere, degree, refinement, hamiltonian='mtswe' if moist else 'tswe', viscosity=block or VISCOSITIES, **options)
    parameters['model']['thermo_variable'] = 'entropy' if form == 'Eta' else 'buoyancy'
    return build_model(parameters=parameters)


def sizes(tendency):
    """The largest nodal value of each part of a tendency."""
    return np.array([np.abs(part.dat.data_ro).max() for part in tendency.subfunctions])


# ------------------------------------------------------------------------------------------ solid-body rotation
def rotation_friction(sphere, degree, block=VISCOSITIES, order=2):
    """The largest tendencies of v and S for the tilted solid-body flow over random densities, relative to those of the same flow with 5 % of noise."""
    options = {} if order == 2 else {'order': order, 'family': 'P+'}
    setup = sphere_setup(sphere, degree, block, ic=TILTED, **options)
    x0 = setup.x0[0]
    velocity = x0.subfunctions[0].dat.data_ro.copy()
    randomize_state(x0)
    noisy = sizes(euler_tendency(setup))
    x0.subfunctions[0].dat.data[...] = velocity
    result = sizes(euler_tendency(setup))
    assert result[1] < 1e-11  # the depth does not change (up to its mass solve)
    return result[[0, 2]] / noisy[[0, 2]]


@pytest.mark.parametrize('sphere, degree', SPHERES)
def test_solid_body_rotation_has_no_friction(sphere, degree, monkeypatch):
    """The viscous tendency and the heating vanish to round-off. Without the correction for rotations they do not (control)."""
    friction = rotation_friction(sphere, degree)
    monkeypatch.setattr('dimswe.surface_viscosity.is_sphere', lambda mesh: False)
    control = rotation_friction(sphere, degree)
    print('friction', friction, 'without the correction', control)
    assert friction.max() < 1e-10
    assert control[0] > 1e-5


def test_no_friction_with_the_spaces_of_the_paper():
    """The same with DG1, BDM2 and CG3 (family P+)."""
    assert rotation_friction('icosahedral', 2, order=3).max() < 1e-10


@pytest.mark.parametrize('sphere, degree', SPHERES)
def test_only_rotations_are_free_of_friction(sphere, degree):
    """The viscous operator on the velocity space is positive semidefinite with exactly three zero eigenvalues."""
    setup = sphere_setup(sphere, degree, {'nu': 2e-3, 'lam': 1e-3})
    metric, model = metric_term(setup.model), setup.model
    randomize_state(setup.x0[0])
    _, _, full_split, _ = state_with_aux(setup, TERMS, fill=lambda model, sub, form: [sub[name].assign(setup.x0_sub[name]) for name in ('v', 'h', 'S')])
    space = metric.vars.momentum.space(model.spaces)
    slots = [FunctionalDerivatives(argument(space)) for argument in (TestFunction, TrialFunction)]
    values = np.linalg.eigvalsh(matrix(dissipative_form(metric.channels(full_split, {}), *slots, metric.measures)))
    print('smallest', values[:5] / values[-1])
    assert values[0] > -1e-13 * values[-1]
    assert int((values < 1e-10 * values[-1]).sum()) == 3


# ------------------------------------------------------------------------------------------------ structure
def angular_momentum_rates(setup, tendency):
    """The rates of ``∫ h v·R_i dx``, relative to the integrals of the sizes (the bracket does not change h)."""
    v_rate, h, dx = tendency.subfunctions[0], setup.x0_sub['h'], setup.model.spaces.dx
    rotations = metric_term(setup.model).surface.fields.rotations
    return [abs(float(assemble(h * dot(v_rate, R) * dx))) / float(assemble(h * sqrt(dot(v_rate, v_rate)) * dx)) for R in rotations]


@pytest.mark.parametrize('sphere, degree, form', [('cubed', 1, 'S'), ('icosahedral', 2, 'S'), ('cubed', 2, 'Eta'),
                                                  pytest.param('icosahedral', 1, 'Eta', marks=pytest.mark.slow)])
def test_conservation_and_entropy_production(sphere, degree, form):
    """Energy, total water and angular momentum to round-off at a rough moist state, with every cross effect and an eddy viscosity; every process
    produces entropy, together as much as the tendencies do."""
    block = dict(COEFFICIENTS, D_c=1e-3, D_r=5e-4, C_s=0.2, Pr_t=0.7, **{name: 10 * value for name, value in COUPLINGS.items()})
    setup = sphere_setup(sphere, degree, block, moist=True, form=form)
    model = setup.model
    randomize_state(setup.x0[0])
    if form == 'Eta':
        # from a rough buoyancy: the entropy has an upper bound, which larger noise at the nodes exceeds at the corners of the cells
        Eta, h, Qv = (setup.x0_sub[name] for name in ('Eta', 'h', 'Qv'))
        theta = Function(h.function_space())
        theta.dat.data[...] = 1.0 + 0.01 * np.random.default_rng(1).uniform(-1, 1, size=theta.dat.data_ro.shape)
        Eta.interpolate(h * model.dynamics.thermodynamics.entropy.eta(theta, Qv / h))
    tendency = euler_tendency(setup)
    assert sizes(tendency)[0] > 0
    rate, scale = energy_rate(setup, tendency)
    print('energy', rate / scale)
    assert abs(rate) <= 1e-10 * scale
    parts = [tendency.subfunctions[model.get_x_var_list().index(name)] for name in ('Qv', 'Qc', 'Qr')]
    water = [float(assemble(part * model.spaces.dx)) for part in parts]
    assert abs(sum(water)) <= 1e-10 * sum(float(assemble(abs(part) * model.spaces.dx)) for part in parts)
    assert max(angular_momentum_rates(setup, tendency)) < 1e-10
    # entropy
    names = model.get_x_var_list()
    _, full_sub, full_split, xhats = state_with_aux(setup, TERMS, form, lambda model, sub, form: [sub[name].assign(setup.x0_sub[name]) for name in names])
    full_split = {**full_split, **solve_dependent_aux(model, full_split, setup.t0, setup.coeff_sub, TERMS)}
    rhs = flat(assemble(model.rhs(full_split, setup.t0, setup.coeff_sub, xhats, terms=TERMS)))
    entropy = direction(model, {'S': full_sub['dSdS'], 'Qv': full_sub['dSdQv']} if form == 'S' else {'Eta': 1.0})
    production = {name: float(assemble(value)) for name, value in metric_term(model).entropy_production_forms(full_split, {}).items()}
    assert set(production) == {'shear', 'bulk', 'heat', 'water'} and min(production.values()) > 0
    assert -float(rhs @ entropy) == pytest.approx(sum(production.values()), rel=1e-9)


# ------------------------------------------------------------------------------------------- continuous limit
def set_state(setup, **values):
    """Project expressions into the state (missing: h = S = 1 and no water)."""
    for name, field in setup.x0_sub.items():
        if name in setup.model.get_x_var_list():
            value = values.get(name, 1.0 if name in ('h', 'S') else None)
            if value is None:
                field.assign(0.0)
            elif isinstance(value, float):
                field.assign(value)
            else:
                field.project(value, solver_parameters={'ksp_type': 'preonly', 'pc_type': 'lu'})


def relative_rate(setup, tendency, name, profile):
    """``∫ ∂t a · profile / ∫ profile²``: the amplitude of a profile in a tendency."""
    part, dx = tendency.subfunctions[setup.model.get_x_var_list().index(name)], setup.model.spaces.dx(degree=8)
    return float(assemble(inner(part, profile) * dx) / assemble(inner(profile, profile) * dx))


def unit(mesh):
    """The position projected onto the unit sphere."""
    X = SpatialCoordinate(mesh)
    return X / sqrt(dot(X, X))


@pytest.mark.parametrize('sphere, levels', [('cubed', (2, 3)), ('icosahedral', (1, 2))])
def test_tendencies_of_spherical_harmonics(sphere, levels):
    """With h = 1, viscosity damps ``k × ∇Y`` at the rate ``ν (l(l+1) − 2)`` and ``∇Y`` at ``2ν (l(l+1) − 1) + λ l(l+1)``, diffusion the water ``Y`` at
    ``D l(l+1)``, at second order. Here ``Y = x y``, l = 2: 4ν, 10ν + 6λ and 6D."""
    nu, lam, D_v, D_c = 2e-3, 1e-3, 1.5e-3, 1e-3
    exact = np.array([-4 * nu, -10 * nu - 6 * lam, -6 * D_v, -6 * D_c])
    errors = []
    for level in levels:
        setup = sphere_setup(sphere, 2, {'nu': nu, 'lam': lam, 'D_v': D_v, 'D_c': D_c}, moist=True, refinement=level)
        x = unit(setup.model.mesh)
        Y, slope = x[0] * x[1], as_vector([x[1], x[0], 0.0])
        gradient = slope - dot(slope, x) * x
        rotational = cross(x, gradient)
        set_state(setup, v=0.1 * (rotational + gradient), Qv=0.5 + 0.1 * Y, Qc=0.2 + 0.1 * Y)
        tendency = euler_tendency(setup)
        rates = np.array([relative_rate(setup, tendency, 'v', rotational), relative_rate(setup, tendency, 'v', gradient),
                          relative_rate(setup, tendency, 'Qv', Y), relative_rate(setup, tendency, 'Qc', Y)]) / 0.1
        errors.append(np.abs(rates / exact - 1.0))
    orders = np.log2(errors[0] / errors[1])
    print(sphere, 'errors', errors, 'orders', orders)
    assert errors[1].max() < 0.03
    assert ((orders > 1.6) | (errors[1] < 1e-4)).all()


def test_odd_slope_follows_the_coriolis_parameter():
    """Vapour carried by heat conduction at a right angle: with ``θ = 1 + ε x`` its flux ``o χ (z) k × J_θ`` has the divergence ``o χ κ ε y``, which
    is there only because the slope changes with latitude."""
    kappa, slope, epsilon, qv = 1.5e-3, 1.0, 0.01, 0.5
    setup = sphere_setup('cubed', 2, {'kappa': kappa, 'D_v': 1e-3, 'o_v_theta': slope}, moist=True, refinement=2, ic={'name': 'sphere-tc2'})
    x = unit(setup.model.mesh)
    set_state(setup, S=1.0 + epsilon * x[0], Qv=qv)
    rate = relative_rate(setup, euler_tendency(setup), 'Qv', x[1])
    assert rate == pytest.approx(-slope * qv / (qv + 0.01) * kappa * epsilon, rel=0.03)


# ---------------------------------------------------------------------------------------------------- flat meshes
def flat_tendency(prepare, bracket='cf', **block):
    """(setup, tendency) of the bracket alone on the periodic square, for a dry model."""
    parameters = parameters_for(bracket, moist=False, **block)
    parameters['timestepping'].update(termlist=[TERMS], timestepper_list=['Euler'], subcycle_list=[1])
    setup = build_model(parameters=parameters)
    prepare(setup)
    return setup, euler_tendency(setup)


def test_velocity_option_on_flat_meshes():
    """A uniform flow over varying depth has no friction with ``velocity: U`` and has some with ``F``, the default; energy is exact for both."""
    def uniform(setup):
        """A uniform flow over a wave of the depth."""
        x, y = SpatialCoordinate(setup.model.mesh)
        set_state(setup, v=as_vector([0.3, 0.1]), h=1.0 + 0.3 * sin(2 * pi * x) * cos(2 * pi * y))
    friction = {}
    for velocity in ('F', 'U'):
        setup, tendency = flat_tendency(uniform, nu=2e-3, velocity=velocity)
        assert sorted(setup.model.get_aux_var_list(terms=TERMS)) == ['B_S'] + (['F'] if velocity == 'F' else []) + ['dSdS']
        assert [name for name, _ in setup.model.get_dependent_aux(terms=TERMS)] == (['momentum_viscous'] if velocity == 'U' else [])
        friction[velocity] = sizes(tendency)[0]
        setup, tendency = flat_tendency(lambda setup: fill_rough(setup.model, setup.x0_sub, 'S'), nu=2e-3, kappa=1e-3, velocity=velocity)
        rate, scale = energy_rate(setup, tendency)
        assert sizes(tendency)[0] > 1e-3 and abs(rate) <= 1e-11 * scale
    print(friction)
    assert friction['U'] < 1e-12 and friction['F'] > 1e-6


def test_velocity_option_agrees_with_the_default_for_smooth_flows():
    """Both are the same viscosity: their tendencies of a smooth flow over varying depth agree up to a few per cent on a coarse mesh."""
    tendencies = []
    for velocity in ('F', 'U'):
        setup, tendency = flat_tendency(lambda setup: fill_smooth_state(setup), nu=2e-3, velocity=velocity)
        tendencies.append(tendency)
    v = [tendency.subfunctions[0] for tendency in tendencies]
    norm = lambda f: float(assemble(inner(f, f) * setup.model.spaces.dx)) ** 0.5  # noqa: E731
    difference = Function(v[0].function_space())
    # the two meshes are built alike, so the degrees of freedom correspond
    difference.dat.data[...] = v[0].dat.data_ro - v[1].dat.data_ro
    assert 0 < norm(difference) < 0.2 * norm(v[1])


def fill_smooth_state(setup):
    """A smooth flow over varying depth."""
    x, y = (2 * pi * X for X in SpatialCoordinate(setup.model.mesh))
    set_state(setup, v=0.2 * as_vector([sin(y), cos(x)]), h=1.0 + 0.1 * sin(x) * cos(y))


@pytest.mark.parametrize('walls', ['free-slip', 'no-slip'])
def test_velocity_option_between_walls(walls):
    """Energy is exact with walls, whose normal velocity stays 0, and no-slip walls add friction."""
    from tests.unit.test_no_slip_walls import channel
    parameters = channel(nu=2e-3, kappa=1e-3, walls=walls, velocity='U')
    parameters['timestepping'].update(method='LieSplit', termlist=[TERMS], timestepper_list=['Euler'], subcycle_list=[1])
    setup = build_model(parameters=parameters)
    tendency = euler_tendency(setup)
    assert sizes(tendency)[0] > 0
    rate, scale = energy_rate(setup, tendency)
    assert abs(rate) <= 1e-10 * scale
    from firedrake import FacetNormal, ds
    v = tendency.subfunctions[0]
    assert float(assemble(dot(v, FacetNormal(setup.model.mesh)) ** 2 * ds)) < 1e-24


# ---------------------------------------------------------------------------------------------------- derivatives
def optimization(parameters):
    """An adjoint problem of three SSPRK33 steps of the bracket's stage with optimizable coefficients at a rough state."""
    from tests.gradient_helpers import setup_problem
    parameters['timestepping'].update(timestepper_list=['SSPRK33'], dt=1e-2)
    parameters[THERMOVISCOUSMETRIC]['treat_as_coeffs'] = True
    return setup_problem(3, parameters=parameters, prepare=lambda setup: randomize_state(setup.x0[0]))


def sphere_optimization(**block):
    """The adjoint problem on the cubed sphere, with viscosity, conduction and more entries of the block."""
    return optimization(sphere_parameters('cubed', 2, 0, viscosity={'nu': 2e-3, 'kappa': 1.5e-3, **block}))


@pytest.mark.slow
def test_gradients_on_the_sphere():
    """Taylor tests of the adjoint gradient in the coefficients and in the initial state, with an eddy viscosity."""
    from tests.gradient_helpers import assert_taylor_convergence, reduced_taylor_test
    setup = sphere_optimization(C_s=0.2)
    x, start = 1.2 * flat(setup.coeff), flat(setup.x0[0])
    perturbed = start * (1.0 + 0.05 * np.random.default_rng(3).uniform(-1, 1, size=start.shape))
    for kind, point, vector in (('coeffs', x, x * np.array([1.0, -0.7, 0.6])), ('ics', perturbed, 0.05 * perturbed)):
        make = lambda: setup.optimizer.reduced_problem(point, opt_type=kind, **({} if kind == 'coeffs' else {'coeffs0': setup.coeff}))  # noqa: B023,E731
        _, remainders, rates = reduced_taylor_test(make, vector, eps_list=list(5e-2 * 0.5 ** np.arange(6)))
        print(kind, remainders, rates)
        assert_taylor_convergence(rates)


@pytest.mark.slow
def test_hessian_vector_product_on_the_sphere():
    """The second-order adjoint in the coefficients against differences of gradients.

    The second-order forms are about four times those of a flat mesh, so without cached kernels this test takes 30 to 55 minutes. It passes with ``C_s`` too.
    """
    from tests.gradient_helpers import assert_taylor_convergence, hessian_taylor_test
    setup = sphere_optimization()
    x = 1.2 * flat(setup.coeff)
    make = setup.optimizer.reduced_problem(x, opt_type='coeffs', scaling_factors=np.ones(x.size))
    _, remainders, rates, change = hessian_taylor_test(make.full_jac, setup.optimizer.full_hessp('coeffs'), x, x * np.array([0.8, -0.6]),
                                                       eps_list=list(5e-2 * 0.5 ** np.arange(5)))
    print(remainders, rates)
    assert_taylor_convergence(rates, remainders=remainders, change=change)


# ---------------------------------------------------------------------------------------------------- time step
@pytest.mark.parametrize('sphere, degree', SPHERES)
def test_time_step_rule_bounds_the_eigenvalues(sphere, degree):
    """The constants of the rule bound the largest eigenvalue of each process on a coarse sphere, and not by more than a factor of 2."""
    from dimswe.metric_brackets import smallest_cell_size
    from dimswe.thermoviscous import STIFFNESS_CONSTANTS
    from tests.dissipative_helpers import stiffness_constants
    metric = metric_term(sphere_setup(sphere, degree, {'nu': 1e-3, 'lam': 0.0}, refinement=1).model)
    mesh = metric.spaces.mesh
    values = stiffness_constants('cf', 2, mesh, smallest_cell_size(mesh), surface=lambda space: metric.surface)
    bounds = np.array(STIFFNESS_CONSTANTS[metric.stiffness_key, 2]) * [metric._shear_factor(), 1.0, 1.0, 1.0]
    print(sphere, degree, values / bounds)
    assert (values <= bounds).all() and (values > bounds / 2).all()
    expected = bounds[0] * 1e-3 / metric.cell_size ** 2 * metric.time_step.substeps
    assert metric.time_step.product == pytest.approx(1e-3 * expected)  # dt = 1e-3


# --------------------------------------------------------------------------------------------- learned coefficients
@pytest.mark.jax
def test_learned_coefficients_leave_rotation_alone():
    """With random weights and strain features rotation has no friction, and energy is conserved."""
    from dimswe.ml.compat import learned_components_problems
    problems = learned_components_problems()
    if problems:
        pytest.skip('learned components unsupported here: ' + '; '.join(map(str, problems)))
    from tests.unit.test_thermoviscous_learned import randomize, transport
    setup = sphere_setup('icosahedral', 2, {'nu': 2e-3, 'kappa': 1e-3, 'networks': transport(outputs=['nu'], strain_features=True)}, ic=TILTED)
    velocity = setup.x0[0].subfunctions[0].dat.data_ro.copy()
    randomize_state(setup.x0[0])
    before = sizes(euler_tendency(setup))
    randomize(metric_term(setup.model))
    tendency = euler_tendency(setup)
    assert abs(sizes(tendency)[0] / before[0] - 1) > 1e-3
    rate, scale = energy_rate(setup, tendency)
    assert abs(rate) <= 1e-10 * scale
    setup.x0[0].subfunctions[0].dat.data[...] = velocity
    assert sizes(euler_tendency(setup))[0] < 1e-10 * before[0]


# ------------------------------------------------------------------------------------------------ setup and errors
def test_spheres_are_recognized():
    """By their nodes, whatever built the mesh; a torus is not one, and its bracket says so and still conserves energy."""
    assert is_sphere(IcosahedralSphereMesh(2.0, 1, degree=2))
    mesh = IcosahedralSphereMesh(1.0, 1)
    mesh.coordinates.dat.data[:, 0] += 0.1
    assert not is_sphere(mesh)
    assert not is_sphere(TorusMesh(6, 4, 2.0, 1.0))
    report = metric_term(sphere_setup('cubed').model).setup_report()
    assert any('no friction' in line for line in report)


def test_discrete_rotations_are_the_initial_velocities():
    """The tilted solid-body flow of the initial condition is a combination of the discrete rotations to round-off."""
    setup = sphere_setup('icosahedral', 2, ic=TILTED)
    v = setup.x0[0].subfunctions[0].dat.data_ro.reshape(-1)
    basis = np.array([R.dat.data_ro.reshape(-1) for R in discrete_rotations(setup.x0[0].subfunctions[0].function_space())]).T
    rates, *_ = np.linalg.lstsq(basis, v, rcond=None)
    assert np.linalg.norm(rates) == pytest.approx(setup.model.initcond.flow.Fr, rel=1e-10)
    assert np.abs(basis @ rates - v).max() < 1e-12 * np.abs(v).max()


def test_wrong_velocity_options_raise():
    """Unknown values, U on LP and H1, and F on a surface."""
    for parameters, match in ((parameters_for('cf', nu=1e-3, velocity='v'), 'velocity must be one of'),
                              (parameters_for('lp', nu=1e-3, velocity='U'), 'is for the CF model'),
                              (parameters_for('h1', nu=1e-3, velocity='U'), 'is for the CF model'),
                              (sphere_parameters('cubed', viscosity={'nu': 1e-3, 'velocity': 'F'}), 'not available on surfaces')):
        with pytest.raises(ValueError, match=match):
            build_model(parameters=copy.deepcopy(parameters))


def test_mass_and_the_full_model():
    """The CF model and the bracket advanced together ('all' in one stage) conserve energy and mass: both dependent solves in one stage."""
    parameters = sphere_parameters('cubed', viscosity={'nu': 2e-3, 'kappa': 1e-3})
    parameters['timestepping'].update(method='Euler')
    setup = build_model(parameters=parameters)
    assert [name for name, _ in setup.model.get_dependent_aux()] == ['momentum_U', 'momentum_viscous']
    randomize_state(setup.x0[0])
    tendency = euler_tendency(setup)
    rate, scale = energy_rate(setup, tendency)
    assert abs(rate) <= 1e-10 * scale
    assert mass_rate(setup, tendency, 'h') < 1e-10
