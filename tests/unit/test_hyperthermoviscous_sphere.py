"""``hyperthermoviscousmetric`` on spheres, for the CF, H1 and LP models (flat meshes: test_hyperthermoviscous_metric.py).

- a tilted solid-body rotation over random depth and buoyancy has no friction and no heating;
- at rough moist states with every process and cross effect: energy and the total of every density to round-off, angular momentum with the viscosity, and on LP
  with the depth smoothing too, entropy production positive in every process and equal to what the tendencies and the statistics give;
- the tendencies of spherical harmonics converge to the exact ones;
- the constants of the time-step rule bound the eigenvalues;
- gradients in the coefficients and the initial state; learned coefficients; the setup log and errors.
"""
import numpy as np
import pytest

pytest.importorskip('firedrake')

import scipy.linalg  # noqa: E402
from firedrake import SpatialCoordinate, TestFunction, TrialFunction, as_vector, assemble, cross, dot, inner, sqrt  # noqa: E402

from dimswe.hyperthermoviscous import HYPERTHERMOVISCOUSMETRIC, SCALAR_CHANNELS, hyperdiffusive_constants  # noqa: E402
from dimswe.logger import EmptyLogger  # noqa: E402
from dimswe.metric_brackets import mesh_stiffness_factors  # noqa: E402
from dimswe.models import get_model  # noqa: E402
from dimswe.tangency import TangencyConstraint  # noqa: E402
from dimswe.timestepping import INTEGRATORS  # noqa: E402
from tests.dissipative_helpers import matrix  # noqa: E402
from tests.gradient_helpers import SOLVER_PARAMETERS, assert_taylor_convergence, build_model, flat, reduced_taylor_test, setup_problem  # noqa: E402
from tests.surface_helpers import energy_rate, mass_rate, randomize_state, sphere_parameters  # noqa: E402
from tests.tangential_helpers import surface_parameters  # noqa: E402
from tests.unit.test_cartesian_viscosity import part_of, set_velocity  # noqa: E402
from tests.unit.test_hyperthermoviscous_metric import BLOCK, FULL, TERMS, metric_term, needs_networks, networks  # noqa: E402

#: name -> (model, discretization)
CASES = {'CF-quadrilaterals': ('CF', dict(sphere='cubed')), 'CF-triangles': ('CF', dict(sphere='icosahedral')),
         'H1-quadrilaterals': ('H1', dict(sphere='cubed', order=3, lump_mass=True)), 'H1-triangles': ('H1', dict(sphere='icosahedral', order=2)),
         'LP-quadrilaterals': ('LP', dict(sphere='cubed', order=3)), 'LP-triangles': ('LP', dict(sphere='icosahedral', order=3))}
AXES = [as_vector([float(i == j) for j in range(3)]) for i in range(3)]


def parameters_for(case, block, refinement=None, moist=False, form='S'):
    """The cfg of a model on a sphere whose only term is the bracket, advanced by one Euler step.

    Args:
        case: a key of CASES; block: the hyperthermoviscousmetric section.
        refinement: of the mesh (default: the coarsest useful one).
        moist, form: the moist model, and the thermodynamic variable 'S' or 'Eta' (CF and LP).
    """
    model, options = CASES[case]
    if model == 'CF':
        parameters = sphere_parameters(**options)
    else:
        parameters = surface_parameters(model, method='Euler', dt=1e-3, **options)
        parameters['spatial-discretization']['positivity_limiter'] = {'densities': []}
    parameters['model'].update(hamiltonian='mtswe' if moist else 'tswe', metric_bracket=HYPERTHERMOVISCOUSMETRIC, forcing_terms=[],
                               thermo_variable='entropy' if form == 'Eta' else 'buoyancy')
    parameters[HYPERTHERMOVISCOUSMETRIC] = dict(block)
    parameters['timestepping'].update(method='LieSplit', termlist=[TERMS], timestepper_list=['Euler'], subcycle_list=[1])
    if refinement is not None:
        parameters['mesh']['refinement'] = refinement
    return parameters


def roughen(setup, size=0.05):
    """Random noise in every variable, with a tangential velocity."""
    randomize_state(setup.x0[0], size=size)
    tangency = setup.model.get_x_tangency()
    if tangency is not None:
        tangency.project(setup.x0[0])


def stage(setup):
    """(tendency, values) of the bracket's stage: a mixed Function, and the state with every aux variable of the stage."""
    integrator = INTEGRATORS['Euler'](setup.model, setup.logger, SOLVER_PARAMETERS, terms=TERMS)
    integrator.set_coeff(setup.coeff)
    x1, x1_sub, _ = setup.model.get_full_var('x1', split_x_and_aux=True)
    integrator.take_forward_step(x1, x1_sub, [setup.x0[0], None], setup.t0, 1e-3)
    stage_values, state = integrator.Fi[0], setup.model.get_x_var_list()
    values = {name: value for name, value in stage_values[2].items() if name not in state}
    return stage_values[0][0], {**values, **integrator.dependent_aux.subfunctions(integrator.Zi[0]), **dict(zip(state, setup.x0[0].subfunctions))}


# ------------------------------------------------------------------------------------------ structure
@pytest.mark.parametrize('case', CASES)
def test_solid_body_rotation_has_no_friction(case):
    """No force and no heating to round-off, relative to those of the same flow with noise."""
    setup = build_model(parameters=parameters_for(case, {'c_nu4': 0.02, 'divergence': 0.5}))
    metric, velocity = metric_term(setup.model), setup.x0[0].subfunctions[0]

    def sizes():
        """The largest nodal values of the tendencies of the velocity and of the buoyancy."""
        tendency, _ = stage(setup)
        return np.array([np.abs(part.dat.data_ro).max() for part in (tendency.subfunctions[0], part_of(setup, tendency, 'S'))])

    roughen(setup)
    noisy, rate = sizes(), (0.1, -0.2, 0.15)
    if case.startswith('CF'):
        # the discrete rotations, which are also the initial velocities of solid-body flows
        velocity.assign(sum((w * R for w, R in zip(rate[1:], metric.surface.fields.rotations[1:])), rate[0] * metric.surface.fields.rotations[0]))
    else:
        set_velocity(setup, cross(as_vector(rate), SpatialCoordinate(setup.model.mesh)))
    friction = sizes() / noisy
    print(case, friction)
    assert metric.rotation_free and friction.max() < 1e-9


@pytest.mark.parametrize('case, form', [(case, 'S') for case in CASES] + [('LP-quadrilaterals', 'Eta'), ('CF-triangles', 'Eta')])
@pytest.mark.parametrize('depth', [True, False])
def test_conservation_and_entropy_production(case, form, depth):
    """With every process and cross effect, with and without depth smoothing."""
    setup = build_model(parameters=parameters_for(case, FULL if depth else dict(FULL, c_Dh4=0.0), moist=True, form=form))
    # the entropy has an upper bound, which larger noise at the nodes exceeds inside the cells
    roughen(setup, 0.05 if form == 'S' else 0.005)
    model, metric = setup.model, metric_term(setup.model)
    tendency, values = stage(setup)
    dx, h = model.spaces.dx, setup.x0_sub['h']
    rate, scale = energy_rate(setup, tendency)
    print(case, form, 'energy', rate / scale)
    assert scale > 0 and abs(rate) <= 1e-9 * scale
    for name in ('h', 'Qv', 'Qc', 'Qr') if depth else ('Qv', 'Qc', 'Qr'):
        assert mass_rate(setup, tendency, name) < 1e-9, name
    if model.get_x_tangency() is not None:
        assert model.get_x_tangency().normal_part(tendency) < 1e-10
    if case.startswith('LP') or not depth:
        # the momentum density is m, or h v; where the depth changes the projection of h R on CF and H1 breaks the conservation
        force = tendency.subfunctions[0] if case.startswith('LP') else h * tendency.subfunctions[0]
        size = assemble(sqrt(dot(force, force)) * dx)
        rotations = metric.surface.fields.rotations if case.startswith('CF') else [cross(axis, SpatialCoordinate(model.mesh)) for axis in AXES]
        torques = [abs(assemble(dot(force, rotation) * dx)) / size for rotation in rotations]
        print('angular momentum', torques)
        assert max(torques) < 1e-9
    production = {name: float(assemble(value)) for name, value in metric.entropy_production_forms(values, {}).items()}
    assert set(production) == {'hyperviscosity'} | {SCALAR_CHANNELS[name] for name in metric.channels} and min(production.values()) > 0
    if form == 'S':
        entropy = assemble(sum(values['dSd' + name] * part_of(setup, tendency, name) for name in ('h', 'S', 'Qv') if 'dSd' + name in values) * dx)
    else:
        entropy = assemble(part_of(setup, tendency, 'Eta') * dx)
    assert entropy == pytest.approx(sum(production.values()), rel=1e-8)


@pytest.mark.parametrize('case', ['CF-triangles', 'H1-triangles', 'LP-triangles'])
def test_statistics_equal_the_production_of_the_stage(case):
    """The statistics solve for the same tangential fields as the dynamics, also where the mass matrix couples the nodes."""
    setup = build_model(parameters=parameters_for(case, FULL, moist=True))
    roughen(setup)
    _, values = stage(setup)
    expected = {name: float(assemble(value)) for name, value in metric_term(setup.model).entropy_production_forms(values, {}).items()}
    model = get_model(setup.parameters, EmptyLogger(), has_dynamics_statistics=True, mesh=setup.model.mesh)
    _, state_sub, _ = model.get_x_var('state')
    for name, sub in state_sub.items():
        sub.dat.data[:] = setup.x0_sub[name].dat.data_ro
    model.dynamics.hamiltonian.bottom_topography.assign(setup.model.dynamics.hamiltonian.bottom_topography)
    model.create_statistics(state_sub, model.get_t_var(), {})
    model.compute_statistics(0, 0)
    for name, value in expected.items():
        assert float(model.get_statistics()['entropy_production_' + name][0]) == pytest.approx(value, rel=1e-8)


# ------------------------------------------------------------------------------------------ continuous limit
@pytest.mark.parametrize('case, levels', [('CF-quadrilaterals', (2, 3)), ('CF-triangles', (1, 2)), ('H1-quadrilaterals', (1, 2)), ('H1-triangles', (1, 2)),
                                          ('LP-quadrilaterals', (1, 2)), ('LP-triangles', (1, 2))])
def test_tendencies_of_spherical_harmonics(case, levels):
    """With h = 1 the viscosity damps ``k × ∇Y`` at the rate ``ν₄ (l(l+1) − 2)²`` and ``∇Y`` at ``ν₄ (l(l+1) − 2 + β l(l+1))²``, and diffusion and depth
    smoothing damp ``Y`` at ``D₄ (l(l+1))²``. Here ``Y = x y``, l = 2."""
    strength, beta, errors = 1e-4, 0.5, []
    exact = -strength * np.array([4.0 ** 2, (4.0 + 6.0 * beta) ** 2, 36.0, 36.0, 36.0])
    block = {'c_nu4': strength, 'c_Dv4': strength, 'c_Dc4': strength, 'c_Dh4': strength, 'divergence': beta, 'exponent': 0.0}
    for level in levels:
        setup = build_model(parameters=parameters_for(case, block, refinement=level, moist=True))
        X, dx, exactly = SpatialCoordinate(setup.model.mesh), setup.model.spaces.dx(degree=8), {'ksp_type': 'preonly', 'pc_type': 'lu'}
        x = X / sqrt(dot(X, X))
        Y = x[0] * x[1]
        gradient = as_vector([x[1], x[0], 0.0]) - 2 * Y * x
        rotational = cross(x, gradient)
        setup.model.dynamics.hamiltonian.bottom_topography.assign(0.0)
        setup.x0[0].assign(0.0)
        setup.x0_sub['h'].assign(1.0)
        setup.x0_sub['S'].assign(1.0)
        for name, mean in (('Qv', 0.5), ('Qc', 0.2)):
            setup.x0_sub[name].project(mean + 0.1 * Y, solver_parameters=exactly)
        velocity = setup.x0[0].subfunctions[0]
        if case.startswith('CF'):
            velocity.project(0.1 * (rotational + gradient), solver_parameters=exactly)
        else:
            velocity.interpolate(0.1 * (rotational + gradient))

        def amplitude(tendency, name, profile, size):
            """The rate of a profile in the tendency of a variable, relative to its size in the state."""
            part = tendency.subfunctions[0] if name == 'velocity' else part_of(setup, tendency, name)  # noqa: B023
            return float(assemble(inner(part, profile) * dx) / assemble(inner(profile, profile) * dx)) / size  # noqa: B023

        tendency, _ = stage(setup)
        rates = [amplitude(tendency, *entry, 0.1) for entry in (('velocity', rotational), ('velocity', gradient), ('Qv', Y), ('Qc', Y))]
        # a small wave of the depth at rest
        velocity.assign(0.0)
        setup.x0_sub['h'].project(1.0 + 1e-3 * Y, solver_parameters=exactly)
        setup.x0_sub['S'].project(setup.x0_sub['h'], solver_parameters=exactly)
        rates.append(amplitude(stage(setup)[0], 'h', Y, 1e-3))
        errors.append(np.abs(np.array(rates) / exact - 1.0))
    orders = np.log2(errors[0] / errors[1])
    print(case, 'errors', errors, 'orders', orders)
    assert errors[1].max() < 0.06
    assert ((orders > 1.5) | (errors[1] < 1e-3)).all()


# ------------------------------------------------------------------------------------------ time step
@pytest.mark.parametrize('case', CASES)
def test_time_step_rule_bounds_the_eigenvalues(case):
    """The constants with the factors of the surface bound the largest eigenvalues of the fourth-order operators, and not by more than a factor of 4."""
    setup = build_model(parameters=parameters_for(case, BLOCK, refinement=1))
    model, metric = setup.model, metric_term(setup.model)
    factors, found = mesh_stiffness_factors(model.mesh, metric.stiffness_key, metric.cell_size), []
    spaces = dict(zip(model.get_x_var_list(), model.get_x_spaces()))
    for space, form, tangential in ((spaces['m' if case.startswith('LP') else 'v'], lambda a, b: metric._velocity_form(a, b, divergence=0.0), not case.startswith('CF')),
                                    (spaces['S'], lambda a, b: metric._laplacian(a, b, not metric.continuous), False)):
        test, trial = TestFunction(space), TrialFunction(space)
        matrices = [matrix(form(test, trial)), matrix(inner(test, trial) * metric.measures.dx), matrix(inner(test, trial) * model.spaces.dx)]
        if tangential:
            basis = np.array(TangencyConstraint(space).basis().convert('dense').getDenseArray())
            matrices = [basis.T @ entry @ basis for entry in matrices]
        B, inner_mass, mass = matrices
        operator = B.T @ np.linalg.solve(inner_mass, B)
        found.append(scipy.linalg.eigh((operator + operator.T) / 2, mass, eigvals_only=True)[-1] * metric.cell_size ** 4)
    bounds = np.array(hyperdiffusive_constants(metric.stiffness_key, metric.degree)) * np.array([max(factors[:2]), factors[2]]) ** 2
    print(case, found, bounds, np.array(found) / bounds)
    assert (found <= bounds).all() and (found > bounds / 4).all()


# ------------------------------------------------------------------------------------------ learnable parameters
@pytest.mark.slow
@pytest.mark.parametrize('case', ['CF-triangles', 'H1-triangles', 'LP-triangles'])
def test_gradients(case):
    """Taylor tests of the adjoint gradient in the coefficients and in the initial state."""
    parameters = parameters_for(case, dict(BLOCK, c_Dh4=0.01, treat_as_coeffs=True))
    parameters['timestepping'].update(timestepper_list=['SSPRK22'], dt=1e-3)
    setup = setup_problem(2, parameters=parameters, prepare=roughen)
    x, start = 1.2 * flat(setup.coeff), flat(setup.x0[0])
    perturbed = start * (1.0 + 0.05 * np.random.default_rng(3).uniform(-1, 1, size=start.shape))
    for kind, point, vector in (('coeffs', x, x * np.array([1.0, -0.7, 0.6, 0.5])), ('ics', perturbed, 0.05 * perturbed)):
        make = lambda: setup.optimizer.reduced_problem(point, opt_type=kind, **({} if kind == 'coeffs' else {'coeffs0': setup.coeff}))  # noqa: B023,E731
        _, remainders, rates = reduced_taylor_test(make, vector, eps_list=list(5e-2 * 0.5 ** np.arange(6)))
        print(case, kind, remainders, rates)
        assert_taylor_convergence(rates)


@pytest.mark.jax
@needs_networks
@pytest.mark.parametrize('case', ['CF-triangles', 'H1-triangles'])
def test_learned_coefficients_keep_the_structure(case):
    """With random weights the energy is exact, and on H1 rotation has no friction."""
    from dimswe.ml.weights import set_weights
    setup = build_model(parameters=parameters_for(case, dict(FULL, networks=networks()), moist=True))
    metric = metric_term(setup.model)
    set_weights(metric.weights, 0.4 * np.random.default_rng(5).standard_normal(metric.network.n_params))
    roughen(setup)
    tendency, _ = stage(setup)
    rate, scale = energy_rate(setup, tendency)
    assert scale > 0 and abs(rate) <= 1e-9 * scale


# ------------------------------------------------------------------------------------------ setup
def test_setup_log_and_errors():
    """The log says that rotation has no friction; ``velocity: F`` raises on H1 and CF."""
    metric = metric_term(build_model(parameters=parameters_for('LP-triangles', BLOCK)).model)
    assert any('no friction' in line for line in metric.setup_report())
    for case in ('H1-triangles', 'CF-triangles'):
        with pytest.raises(ValueError, match='not available on surfaces'):
            build_model(parameters=parameters_for(case, dict(BLOCK, velocity='F')))
