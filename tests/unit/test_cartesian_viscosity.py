"""``thermoviscousmetric`` for the H1 and LP models on spheres (plans/embedded-manifolds-h1-lp-plan.md, phase 4).

Their velocities have three Cartesian components and are tangential at the nodes, so they contain solid-body rotation exactly:

- a tilted rotation over random depth and buoyancy has no friction and no heating, with every kind of viscosity; with a mesh of a higher degree
  it has some (control). Exactly three eigenvalues of the viscous operator are zero;
- at rough states energy, water and angular momentum are kept to round-off and every process produces entropy, together as much as the tendencies do;
- the tendencies of spherical harmonics converge to the exact ones;
- the constants of the time-step rule bound the eigenvalues;
- gradients and Hessian-vector products, through the solve with the depth-weighted mass of H1 on triangles as well;
- learned coefficients, the full model in one stage, and what is rejected.
"""
import contextlib

import numpy as np
import pytest

pytest.importorskip('firedrake')

from firedrake import SpatialCoordinate, TestFunction, TrialFunction, as_vector, assemble, cross, dot, inner, sqrt  # noqa: E402

from dimswe.dissipative_forms import FunctionalDerivatives, dissipative_form  # noqa: E402
from dimswe.metric_brackets import smallest_cell_size  # noqa: E402
from dimswe.tangency import TangencyConstraint  # noqa: E402
from dimswe.thermoviscous import STIFFNESS_CONSTANTS, THERMOVISCOUSMETRIC  # noqa: E402
from dimswe.timestepping import INTEGRATORS  # noqa: E402
from tests.dissipative_helpers import matrix, stiffness_constants  # noqa: E402
from tests.gradient_helpers import (SOLVER_PARAMETERS, assert_taylor_convergence, build_model, flat, hessian_taylor_test,  # noqa: E402
                                    reduced_taylor_test, setup_problem)
from tests.surface_helpers import energy_rate, euler_tendency, mass_rate, randomize_state  # noqa: E402
from tests.tangential_helpers import surface_parameters  # noqa: E402
from tests.unit.test_thermoviscous_metric import COEFFICIENTS, COUPLINGS, TERMS, metric_term  # noqa: E402

#: name -> (model, discretization): H1 with lumped mass (division at the nodes) and on triangles (depth-weighted solve), LP with momentum of degree 2
CASES = {'H1-quadrilaterals': ('H1', dict(sphere='cubed', order=3, lump_mass=True)), 'H1-triangles': ('H1', dict(sphere='icosahedral', order=2)),
         'LP-quadrilaterals': ('LP', dict(sphere='cubed', order=3)), 'LP-triangles': ('LP', dict(sphere='icosahedral', order=3))}
VISCOSITIES = {'nu': 2.0e-3, 'lam': 1.0e-3, 'C_s': 0.2}


def viscous_parameters(case, block=None, refinement=None, moist=False, form='S', degree=None, **discretization):
    """The cfg of a model on a sphere whose only term is the bracket, advanced by one Euler step.

    Args:
        case: a key of CASES; block: the thermoviscousmetric section (default VISCOSITIES).
        refinement: of the mesh (default: the coarsest useful one); degree: ``mesh.degree`` (default: that of the velocity).
        moist, form: the moist model, and the thermodynamic variable 'S' or 'Eta' (LP).
        discretization: more keys of the spatial-discretization section.
    """
    model, options = CASES[case]
    parameters = surface_parameters(model, method='Euler', dt=1e-3, **options)
    parameters['model'].update(hamiltonian='mtswe' if moist else 'tswe', metric_bracket=THERMOVISCOUSMETRIC,
                               thermo_variable='entropy' if form == 'Eta' else 'buoyancy')
    parameters[THERMOVISCOUSMETRIC] = dict(block or VISCOSITIES)
    parameters['spatial-discretization'].update({'positivity_limiter': {'densities': []}, **discretization})
    parameters['timestepping'].update(method='LieSplit', termlist=[TERMS], timestepper_list=['Euler'], subcycle_list=[1])
    if refinement is not None:
        parameters['mesh']['refinement'] = refinement
    if degree is not None:
        parameters['mesh']['degree'] = degree
    return parameters


def set_velocity(setup, velocity):
    """Set v, or the momentum whose velocity P(m/h) is the given one for the present depth."""
    first, h = setup.x0[0].subfunctions[0], setup.x0_sub['h']
    momentum_map = setup.model.get_momentum_map()
    if momentum_map is None:
        first.interpolate(velocity)
    else:
        momentum_map.solve(first, velocity, h)


def roughen(setup):
    """Random noise in every variable, with a tangential velocity."""
    randomize_state(setup.x0[0])
    setup.model.get_x_tangency().project(setup.x0[0])


def part_of(setup, tendency, name):
    """The part of a tendency that belongs to a state variable."""
    return tendency.subfunctions[setup.model.get_x_var_list().index(name)]


def sizes(setup, tendency):
    """The largest nodal values of the tendencies of the velocity and of the buoyancy."""
    return np.array([np.abs(part.dat.data_ro).max() for part in (tendency.subfunctions[0], part_of(setup, tendency, 'S'))])


# ------------------------------------------------------------------------------------------ solid-body rotation
def rotation_friction(case, degree=None):
    """The tendencies of a tilted rotation over random densities, relative to those of the same flow with noise."""
    setup = build_model(parameters=viscous_parameters(case, degree=degree))
    roughen(setup)
    noisy = sizes(setup, euler_tendency(setup))
    set_velocity(setup, cross(as_vector([0.1, -0.2, 0.15]), SpatialCoordinate(setup.model.mesh)))
    return sizes(setup, euler_tendency(setup)) / noisy


@pytest.mark.parametrize('case', CASES)
def test_solid_body_rotation_has_no_friction(case):
    """No force and no heating to round-off; with a mesh of a higher degree than the velocity there is some (control)."""
    order, h1 = CASES[case][1]['order'], case.startswith('H1')
    with pytest.warns(UserWarning, match='above') if h1 else contextlib.nullcontext():
        control = rotation_friction(case, degree=order + 1 if h1 else order)
    friction = rotation_friction(case)
    print(case, 'friction', friction, 'control', control)
    assert friction.max() < 1e-10
    assert control[0] > 1e-7


@pytest.mark.parametrize('case', CASES)
def test_only_rotations_are_free_of_friction(case):
    """The viscous operator on the tangential velocities is positive semidefinite with exactly three zero eigenvalues."""
    setup = build_model(parameters=viscous_parameters(case, {'nu': 2e-3, 'lam': 1e-3}))
    roughen(setup)
    _, values = stage(setup)
    metric = metric_term(setup.model)
    space = metric.velocity_space()
    slots = [FunctionalDerivatives(argument(space), continuous=metric.continuous) for argument in (TestFunction, TrialFunction)]
    viscous = [channel for channel in metric.channels(values, {}) if channel.name in ('shear', 'bulk')]
    basis = np.array(TangencyConstraint(space).basis().convert('dense').getDenseArray())
    operator = basis.T @ matrix(dissipative_form(viscous, *slots, metric.measures)) @ basis
    eigenvalues = np.linalg.eigvalsh(operator)
    print(case, 'smallest', eigenvalues[:5] / eigenvalues[-1])
    assert eigenvalues[0] > -1e-13 * eigenvalues[-1]
    assert int((eigenvalues < 1e-10 * eigenvalues[-1]).sum()) == 3


# ------------------------------------------------------------------------------------------------ structure
def stage(setup):
    """(tendency, values) of the bracket's stage: a mixed Function, and the state with the aux variables of the stage."""
    integrator = INTEGRATORS['Euler'](setup.model, setup.logger, SOLVER_PARAMETERS, terms=TERMS)
    integrator.set_coeff(setup.coeff)
    x1, x1_sub, _ = setup.model.get_full_var('x1', split_x_and_aux=True)
    integrator.take_forward_step(x1, x1_sub, [setup.x0[0], None], setup.t0, 1e-3)
    stage_values, state = integrator.Fi[0], setup.model.get_x_var_list()
    values = {name: value for name, value in stage_values[2].items() if name not in state}
    return stage_values[0][0], {**values, **dict(zip(state, setup.x0[0].subfunctions))}


@pytest.mark.parametrize('case, form', [(case, 'S') for case in CASES] + [('LP-quadrilaterals', 'Eta')])
def test_conservation_and_entropy_production(case, form):
    """Energy, total water and angular momentum to round-off at a rough moist state, with every cross effect and an eddy viscosity; every process
    produces entropy, together as much as the tendencies do."""
    block = dict(COEFFICIENTS, D_c=1e-3, D_r=5e-4, C_s=0.2, Pr_t=0.7, **{name: 10 * value for name, value in COUPLINGS.items()})
    setup = build_model(parameters=viscous_parameters(case, block, moist=True, form=form))
    if form == 'S':
        roughen(setup)
    else:
        # the entropy has an upper bound, which larger noise at the nodes exceeds inside the cells
        randomize_state(setup.x0[0], size=0.005)
        setup.model.get_x_tangency().project(setup.x0[0])
    tendency, values = stage(setup)
    dx, h = setup.model.spaces.dx, setup.x0_sub['h']
    rate, scale = energy_rate(setup, tendency)
    print(case, form, 'energy', rate / scale)
    assert scale > 0 and abs(rate) <= 1e-10 * scale
    assert setup.model.get_x_tangency().normal_part(tendency) < 1e-11
    water = [part_of(setup, tendency, name) for name in ('Qv', 'Qc', 'Qr')]
    assert abs(sum(assemble(part * dx) for part in water)) <= 1e-10 * sum(assemble(abs(part) * dx) for part in water)
    # angular momentum: the momentum density is m, or h v
    force = tendency.subfunctions[0] if case.startswith('LP') else h * tendency.subfunctions[0]
    size = assemble(sqrt(dot(force, force)) * dx)
    torques = [abs(assemble(dot(force, cross(as_vector(axis), SpatialCoordinate(setup.model.mesh))) * dx)) / size for axis in np.eye(3)]
    print('angular momentum', torques)
    assert max(torques) < 1e-10
    production = {name: float(assemble(value)) for name, value in metric_term(setup.model).entropy_production_forms(values, {}).items()}
    assert set(production) == {'shear', 'bulk', 'heat', 'water'} and min(production.values()) > 0
    if form == 'S':
        entropy = assemble((values['dSdS'] * part_of(setup, tendency, 'S') + values['dSdQv'] * part_of(setup, tendency, 'Qv')) * dx)
    else:
        entropy = assemble(part_of(setup, tendency, 'Eta') * dx)
    assert entropy == pytest.approx(sum(production.values()), rel=1e-9)


def test_the_full_model_in_one_stage():
    """H1 with the split form, a DG tracer and the bracket advanced together: every dependent field in one solve, energy and totals exact."""
    parameters = viscous_parameters('H1-triangles', {'nu': 2e-3, 'kappa': 1e-3}, use_split_form=True)
    parameters['model'].update(forcing_terms=['dg1limiter'], dg_tracer_names=['DGT1'])
    parameters['initial-conditions']['dg_tracer_init_conds'] = ['gaussian']
    parameters['timestepping']['method'] = 'Euler'
    setup = build_model(parameters=parameters)
    names = [name for name, _ in setup.model.get_dependent_aux()]
    assert 'momentum_viscous' in names and 'DGT1_split_defect' in names and 'F_v' not in setup.model.get_aux_var_list()
    roughen(setup)
    tendency = euler_tendency(setup)
    rate, scale = energy_rate(setup, tendency)
    totals = {name: mass_rate(setup, tendency, name) for name in ('h', 'DGT1')}
    print('energy', rate / scale, totals)
    assert abs(rate) <= 1e-10 * scale and max(totals.values()) < 1e-10


# ------------------------------------------------------------------------------------------- continuous limit
@pytest.mark.parametrize('case, levels', [('H1-quadrilaterals', (1, 2)), ('H1-triangles', (1, 2)), ('LP-quadrilaterals', (1, 2)), ('LP-triangles', (1, 2))])
def test_tendencies_of_spherical_harmonics(case, levels):
    """With h = 1, viscosity damps ``k × ∇Y`` at the rate ``ν (l(l+1) − 2)`` and ``∇Y`` at ``2ν (l(l+1) − 1) + λ l(l+1)``. Here ``Y = x y``, l = 2."""
    nu, lam = 2e-3, 1e-3
    exact = np.array([-4 * nu, -10 * nu - 6 * lam])
    errors = []
    for level in levels:
        setup = build_model(parameters=viscous_parameters(case, {'nu': nu, 'lam': lam}, refinement=level))
        X = SpatialCoordinate(setup.model.mesh)
        x = X / sqrt(dot(X, X))
        gradient = as_vector([x[1], x[0], 0.0]) - 2 * x[0] * x[1] * x
        rotational = cross(x, gradient)
        setup.x0_sub['h'].assign(1.0)
        setup.x0_sub['S'].assign(1.0)
        setup.x0[0].subfunctions[0].interpolate(0.1 * (rotational + gradient))
        rate, dx = euler_tendency(setup).subfunctions[0], setup.model.spaces.dx(degree=8)
        rates = [assemble(inner(rate, field) * dx) / assemble(inner(field, field) * dx) / 0.1 for field in (rotational, gradient)]
        errors.append(np.abs(np.array(rates) / exact - 1.0))
    orders = np.log2(errors[0] / errors[1])
    print(case, 'errors', errors, 'orders', orders)
    assert errors[1].max() < 0.03
    assert ((orders > 1.6) | (errors[1] < 1e-4)).all()


# ---------------------------------------------------------------------------------------------------- time step
@pytest.mark.parametrize('case', CASES)
def test_time_step_rule_bounds_the_eigenvalues(case):
    """The constants of the rule bound the largest eigenvalue of each process on a coarse sphere, and not by more than a factor of 2.2."""
    metric = metric_term(build_model(parameters=viscous_parameters(case, {'nu': 1e-3, 'lam': 0.0}, refinement=1)).model)
    mesh, (model, options) = metric.spaces.mesh, CASES[case]
    values = stiffness_constants(model.lower(), options['order'], mesh, smallest_cell_size(mesh), lumped=options.get('lump_mass', False),
                                 surface=lambda space: metric.surface, tangential=True)
    bounds = np.array(STIFFNESS_CONSTANTS[metric.stiffness_key, options['order']]) * [metric._shear_factor(), 1.0, 1.0, 1.0]
    print(case, values / bounds)
    assert (values <= bounds).all() and (values > bounds / 2.2).all()


# ---------------------------------------------------------------------------------------------------- derivatives
def optimization(case, method, block):
    """An adjoint problem of two steps of the bracket's stage with optimizable coefficients at a rough state."""
    parameters = viscous_parameters(case, dict(block, treat_as_coeffs=True))
    parameters['timestepping'].update(timestepper_list=[method], dt=1e-2)
    return setup_problem(2, parameters=parameters, prepare=roughen)


@pytest.mark.slow
@pytest.mark.parametrize('case', ['H1-triangles', 'H1-quadrilaterals', 'LP-triangles'])
def test_gradients(case):
    """Taylor tests of the adjoint gradient in the coefficients and in the initial state, with an eddy viscosity."""
    setup = optimization(case, 'SSPRK22', {'nu': 2e-3, 'kappa': 1.5e-3, 'C_s': 0.2})
    x, start = 1.2 * flat(setup.coeff), flat(setup.x0[0])
    perturbed = start * (1.0 + 0.05 * np.random.default_rng(3).uniform(-1, 1, size=start.shape))
    for kind, point, vector in (('coeffs', x, x * np.array([1.0, -0.7, 0.6])), ('ics', perturbed, 0.05 * perturbed)):
        make = lambda: setup.optimizer.reduced_problem(point, opt_type=kind, **({} if kind == 'coeffs' else {'coeffs0': setup.coeff}))  # noqa: B023,E731
        _, remainders, rates = reduced_taylor_test(make, vector, eps_list=list(5e-2 * 0.5 ** np.arange(6)))
        print(case, kind, remainders, rates)
        assert_taylor_convergence(rates)


@pytest.mark.slow
def test_hessian_vector_product():
    """The second-order adjoint in the coefficients against differences of gradients, with the depth-weighted solve of H1 on triangles."""
    setup = optimization('H1-triangles', 'SSPRK22', {'nu': 2e-3, 'kappa': 1.5e-3})
    x = 1.2 * flat(setup.coeff)
    make = setup.optimizer.reduced_problem(x, opt_type='coeffs', scaling_factors=np.ones(x.size))
    _, remainders, rates, change = hessian_taylor_test(make.full_jac, setup.optimizer.full_hessp('coeffs'), x, x * np.array([0.8, -0.6]),
                                                       eps_list=list(5e-2 * 0.5 ** np.arange(5)))
    print(remainders, rates)
    assert_taylor_convergence(rates, remainders=remainders, change=change)


# --------------------------------------------------------------------------------------------- learned coefficients
@pytest.mark.jax
@pytest.mark.parametrize('case', ['H1-triangles', 'LP-triangles'])
def test_learned_coefficients_leave_rotation_alone(case):
    """With random weights and strain features rotation has no friction, and energy is conserved."""
    from dimswe.ml.compat import learned_components_problems
    problems = learned_components_problems()
    if problems:
        pytest.skip('learned components unsupported here: ' + '; '.join(map(str, problems)))
    from tests.unit.test_thermoviscous_learned import randomize, transport
    setup = build_model(parameters=viscous_parameters(case, {'nu': 2e-3, 'kappa': 1e-3, 'networks': transport(outputs=['nu'], strain_features=True)}))
    roughen(setup)
    before = sizes(setup, euler_tendency(setup))
    randomize(metric_term(setup.model))
    tendency = euler_tendency(setup)
    assert abs(sizes(setup, tendency)[0] / before[0] - 1) > 1e-3
    rate, scale = energy_rate(setup, tendency)
    assert abs(rate) <= 1e-10 * scale
    set_velocity(setup, cross(as_vector([0.1, -0.2, 0.15]), SpatialCoordinate(setup.model.mesh)))
    assert sizes(setup, euler_tendency(setup))[0] < 1e-10 * before[0]


# ------------------------------------------------------------------------------------------------ setup and errors
def test_setup_log_and_errors():
    """The log says that rotation has no friction, or that the mesh degree is too high for it; ``velocity: F`` raises on H1."""
    assert any('no friction' in line for line in metric_term(build_model(parameters=viscous_parameters('LP-triangles')).model).setup_report())
    metric = metric_term(build_model(parameters=viscous_parameters('LP-triangles', degree=3)).model)
    assert not metric.rotation_free and any('mesh.degree is above' in line for line in metric.setup_report())
    with pytest.raises(ValueError, match='not available on surfaces'):
        build_model(parameters=viscous_parameters('H1-triangles', {'nu': 1e-3, 'velocity': 'F'}))
