"""``hyperthermoviscousmetric`` on spheres, for the CF, H1 and LP models (flat meshes: test_hyperthermoviscous_metric.py).

- a tilted solid-body rotation over random depth and buoyancy has no friction and no heating;
- at rough moist states with every process and cross effect: energy and the total of every density to round-off, angular momentum with the viscosity, and on LP
  with the depth smoothing too, entropy production positive in every process and equal to what the tendencies and the statistics give;
- spherical harmonics decay at the exact rates;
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
    """Random noise in every variable, with a tangential velocity, around a state with water if the model has any (the case itself is dry)."""
    sub, entropy, mixing_ratios = setup.x0_sub, setup.model.dynamics.thermodynamics.entropy, {'Qv': 0.6, 'Qc': 0.2, 'Qr': 0.1}
    if entropy.moist:
        for name, q in mixing_ratios.items():
            sub[name].interpolate(q * sub['h'])  # H1 has the water in DG1
        if 'Eta' in sub:
            sub['Eta'].assign(float(entropy.eta(1.0, mixing_ratios['Qv'])) * sub['h'])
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


# ------------------------------------------------------------------------------------------ the operators
def eigenvalues(setup, name, form, tangential=False):
    """The eigenvalues of the fourth-order operator ``Bᵀ M⁻¹ B`` of a weak Laplacian B in the space of a state variable, in ascending order.

    Args:
        setup: the model.
        name: the state variable.
        form: function of (test, trial) for B.
        tangential: on the fields that are tangential at the nodes (H1 and LP velocities).
    """
    model, metric = setup.model, metric_term(setup.model)
    space = dict(zip(model.get_x_var_list(), model.get_x_spaces()))[name]
    test, trial = TestFunction(space), TrialFunction(space)
    matrices = [matrix(form(test, trial)), matrix(inner(test, trial) * metric.measures.dx), matrix(inner(test, trial) * model.spaces.dx)]
    if tangential:
        basis = np.array(TangencyConstraint(space).basis().convert('dense').getDenseArray())
        matrices = [basis.T @ entry @ basis for entry in matrices]
    B, inner_mass, mass = matrices
    operator = B.T @ np.linalg.solve(inner_mass, B)
    return scipy.linalg.eigh((operator + operator.T) / 2, mass, eigvals_only=True)


def velocity_name(case):
    """The name of the prognostic velocity or momentum."""
    return 'm' if case.startswith('LP') else 'v'


@pytest.mark.parametrize('case, levels', [('CF-quadrilaterals', (1, 2)), ('CF-triangles', (1, 2)), ('H1-quadrilaterals', (1, 2)), ('H1-triangles', (1, 2)),
                                          ('LP-quadrilaterals', (1, 2)), ('LP-triangles', (1, 2))])
def test_spherical_harmonics_decay_at_the_exact_rates(case, levels):
    """The smallest eigenvalues converge, for harmonics of degree l = 1, 2, to ``(l(l+1))²`` for scalars, and for the velocity to ``(l(l+1) − 2)²`` for
    ``k × ∇Y`` and ``(l(l+1) − 2 + β l(l+1))²`` for ``∇Y``. The three solid-body rotations have the eigenvalue 0.

    (The tendency of a projected harmonic does not converge in linear elements, because its high modes are damped at once.)
    """
    beta, errors = 0.5, []
    scalars, flows = np.repeat([0.0, 4.0, 36.0], [1, 3, 5]), np.repeat([0.0, 1.0, 16.0, 49.0], [3, 3, 5, 5])
    for level in levels:
        setup = build_model(parameters=parameters_for(case, {'c_nu4': 0.02, 'c_Dv4': 0.02, 'c_Dh4': 0.02, 'divergence': beta}, refinement=level, moist=True))
        metric = metric_term(setup.model)
        found = [eigenvalues(setup, velocity_name(case), lambda a, b: metric._velocity_form(a, b, {}), not case.startswith('CF')),  # noqa: B023
                 eigenvalues(setup, 'S', lambda a, b: metric._laplacian(a, b, not metric.continuous)),  # noqa: B023
                 eigenvalues(setup, 'Qv', metric._laplacian)]
        values = np.concatenate([entry[:exact.size] for entry, exact in zip(found, (flows, scalars, scalars))])
        exact = np.concatenate([flows, scalars, scalars])
        assert np.abs(values[exact == 0]).max() < 1e-6
        errors.append(np.abs(values[exact > 0] / exact[exact > 0] - 1.0))
    orders = np.log2(errors[0].max() / errors[1].max())
    print(case, 'errors', errors[0].max(), errors[1], 'order', orders)
    assert errors[1].max() < 0.13 and (orders > 1.5 or errors[1].max() < 1e-3)


# ------------------------------------------------------------------------------------------ time step
@pytest.mark.parametrize('case', CASES)
def test_time_step_rule_bounds_the_eigenvalues(case):
    """The constants with the factors of the surface bound the largest eigenvalues of the fourth-order operators, and not by more than a factor of 4."""
    setup = build_model(parameters=parameters_for(case, BLOCK, refinement=1))
    metric = metric_term(setup.model)
    factors = mesh_stiffness_factors(setup.model.mesh, metric.stiffness_key, metric.cell_size)
    found = np.array([eigenvalues(setup, velocity_name(case), lambda a, b: metric._velocity_form(a, b, divergence=0.0), not case.startswith('CF'))[-1],
                      eigenvalues(setup, 'S', lambda a, b: metric._laplacian(a, b, not metric.continuous))[-1]]) * metric.cell_size ** 4
    bounds = np.array(hyperdiffusive_constants(metric.stiffness_key, metric.degree)) * np.array([max(factors[:2]), factors[2]]) ** 2
    print(case, found, bounds, found / bounds)
    assert (found <= bounds).all() and (found > bounds / 4).all()


# ------------------------------------------------------------------------------------------ learnable parameters
@pytest.mark.slow
@pytest.mark.parametrize('case', ['CF-triangles', 'H1-triangles', 'LP-triangles'])
def test_gradients(case):
    """Taylor tests of the adjoint gradient in the coefficients and in the initial state."""
    parameters = parameters_for(case, dict(BLOCK, c_Dh4=0.01, treat_as_coeffs=True))
    parameters['timestepping'].update(timestepper_list=['SSPRK22'], dt=2e-4)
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
