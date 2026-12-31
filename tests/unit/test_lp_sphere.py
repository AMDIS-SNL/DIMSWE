"""The LP model on the cubed and the icosahedral sphere (plans/embedded-manifolds-h1-lp-plan.md phase 3).

- the tendencies converge to the exact ones of a sheared, divergent flow, computed from the vector-invariant form. This is the test of the connection
  terms of the momentum's Lie derivative: without the tangential test function (control) the order is lost on triangles with nodes on the cell boundary;
- a rough state conserves energy and the totals of the densities and tracers, for every upwinding, in split form and with limiters, also in entropy form;
- a tracer that is a constant multiple of the depth stays one;
- the initial momentum gives the initial velocity exactly, and its derivatives with respect to the initial-condition parameters are exact;
- the default mesh degree, what is rejected, and a moist run through run_model.
"""
import warnings

import numpy as np
import pytest

pytest.importorskip("firedrake")

from firedrake import Function, SpatialCoordinate, VectorFunctionSpace, FiniteElement, assemble, cross, dot, dx, inner  # noqa: E402

from dimswe.meshes import surface_mesh_degree  # noqa: E402
from dimswe.optimize_common import ParametricInitialCondition  # noqa: E402
from dimswe.variables import project_tangentially  # noqa: E402
from tests.gradient_helpers import build_model, flat  # noqa: E402
from tests.surface_helpers import energy_rate, euler_tendency, mass_rate, randomize_state, resting_force  # noqa: E402
from tests.tangential_helpers import smooth_flow, surface_parameters  # noqa: E402

#: momentum of degree 2 on both spheres
CASES = {'quadrilaterals': dict(sphere='cubed', order=3), 'triangles': dict(sphere='icosahedral', order=3)}
ROUNDOFF = 1e-10
#: name -> upwinding keys of spatial-discretization
UPWINDING = {'centred': {'alpha_s': 0.0}, 'upwind': {'alpha_s': 1.0}, 'velocity only': {'alpha_s': 1.0, 'alpha_density': 0.0},
             'whole momentum': {'alpha_s': 1.0, 'alpha_density': 0.5, 'alpha_m': 1.0}}


def lp_parameters(case='quadrilaterals', refinement=None, method='Euler', **sections):
    """The cfg of thermal Williamson 2 for LP on a coarse sphere.

    Args:
        case: a key of CASES; refinement: of the mesh (default: the coarsest useful one); method: the Runge-Kutta method.
        sections: {section: keys to change}, with ``_`` for ``-`` in the section names.
    """
    parameters = surface_parameters('LP', method=method, dt=1e-3, **CASES[case])
    if refinement is not None:
        parameters['mesh']['refinement'] = refinement
    for section, keys in sections.items():
        parameters[section.replace('_', '-')].update(keys)
    return parameters


def momentum_errors(case, refinement, **discretization):
    """L2 errors of the tendencies of m, h and S of the smooth flow against the exact ones."""
    setup = build_model(parameters=lp_parameters(case, refinement, spatial_discretization=discretization))
    (v, h, S), (dv, dh, dS) = smooth_flow(setup.model.mesh)
    setup.model.dynamics.poisson_brackets[0].coriolis.interpolate(2 * SpatialCoordinate(setup.model.mesh)[2])
    for part, expression in zip(setup.x0[0].subfunctions, (h * v, h, S)):
        part.interpolate(expression)
    tendency = euler_tendency(setup)
    return [assemble(inner(part - value, part - value) * dx(degree=8)) ** 0.5
            for part, value in zip(tendency.subfunctions, (h * dv + v * dh, dh, dS))]


# --------------------------------------------------------------------------------------------- the gate: connection terms
@pytest.mark.slow
@pytest.mark.parametrize('options', [{'alpha_s': 0.0}, {'alpha_s': 1.0}, {'alpha_s': 1.0, 'use_split_form': True}], ids=['centred', 'upwind', 'upwind split'])
@pytest.mark.parametrize('case', CASES)
def test_tendencies_converge(case, options):
    """The tendencies of m, h and S of a general flow converge to the exact ones."""
    errors = [momentum_errors(case, refinement, **options) for refinement in ((1, 2, 3) if case == 'quadrilaterals' else (0, 1, 2))]
    rates = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    print(case, options, 'errors (m, h, S)', [[float(f'{e:.3g}') for e in row] for row in errors], 'rates', rates)
    assert (rates[-1] > (1.9 if options['alpha_s'] == 0 else 1.6)).all()


@pytest.mark.slow
def test_connection_terms_need_a_tangential_test_function():
    """Control: on triangles with equispaced nodes the momentum tendency is second order as written, and first order without tangential() on the test function."""
    from dimswe import tangency
    from dimswe.differential_forms import FormType
    from dimswe.transport_operators import TransportVelocity, lie_derivative
    from dimswe.assembly import MassSolver
    from firedrake import FacetNormal, IcosahedralSphereMesh, TestFunction, TrialFunction, dS

    def error(refinement, projected):
        """The L2 error of L_u m for m = h v, against the exact Lie derivative of the smooth flow without forces."""
        mesh = IcosahedralSphereMesh(1.0, refinement, degree=2)
        X = SpatialCoordinate(mesh)
        mesh.init_cell_orientations(X)
        V = VectorFunctionSpace(mesh, FiniteElement('DG', mesh.ufl_cell(), 2, variant='equispaced'), dim=3)
        (v, h, S), (dv, dh, _) = smooth_flow(mesh)
        # dv + dh / h * v without Coriolis and pressure: -(L_v (h v)) / h + grad(|v|^2 / 2)
        from firedrake import grad, sqrt
        r = sqrt(dot(X, X))
        exact = -(h * (dv + 2 * X[2] / r * cross(X / r, v) + 0.5 * r * grad(S) + 0.5 * S / h * r * grad(h)) + v * dh) + h * 0.5 * r * grad(dot(v, v))
        constraint, z, n = tangency.TangencyConstraint(V), TestFunction(V), FacetNormal(mesh)
        u, m = Function(V).interpolate(v), Function(V).interpolate(h * v)
        velocity = TransportVelocity.from_tangential_field(tangency.tangential(u), n)
        form = lie_derivative(FormType(2, 2, 'CV', 'curl-div'), velocity, m, tangency.tangential(z) if projected else z, 0.0, n, dx(degree=8), dS(degree=8),
                              facet_normal_velocity=0.5 * dot(u('+') + u('-'), 0.5 * (n('+') - n('-'))))
        result = Function(V)
        MassSolver(inner(z, TrialFunction(V)) * dx(degree=8), {'ksp_type': 'preonly', 'pc_type': 'lu'}, tangency=constraint).solve(result, assemble(form))
        return assemble(inner(result - exact, result - exact) * dx(degree=8)) ** 0.5
    errors = {projected: [error(refinement, projected) for refinement in (1, 2, 3)] for projected in (True, False)}
    rates = {projected: float(np.log2(values[-2] / values[-1])) for projected, values in errors.items()}
    print('errors', errors, 'rates', rates)
    assert rates[True] > 2.0 and rates[False] < 1.5


# --------------------------------------------------------------------------------------------- structure
@pytest.mark.parametrize('split', [False, True], ids=['plain', 'split'])
@pytest.mark.parametrize('upwinding', UPWINDING)
@pytest.mark.parametrize('case', CASES)
def test_energy_and_totals(case, upwinding, split):
    """A rough state conserves energy to round-off, and the totals of h, S and of a DG and a CG tracer."""
    if split and upwinding in ('velocity only', 'whole momentum'):
        pytest.skip('the split form changes the cell terms only')
    parameters = lp_parameters(case, model={'tracer_names': ['T1']}, initial_conditions={'tracer_init_conds': ['gaussian']},
                               spatial_discretization=dict(UPWINDING[upwinding], use_split_form=split))
    check_structure(parameters, ('h', 'S', 'T1'))


def check_structure(parameters, names):
    """Assert conservation of energy and of the totals of names to round-off for a rough state."""
    setup = build_model(parameters=parameters)
    randomize_state(setup.x0[0])
    for name in {'Qc', 'Qr'} & set(names):
        # cloud and rain start at zero
        part, h = (setup.x0[0].subfunctions[setup.model.get_x_var_list().index(field)] for field in (name, 'h'))
        part.dat.data[...] = 1e-2 * h.dat.data_ro * np.random.default_rng(8).uniform(0.5, 1.5, h.dat.data_ro.shape)
    setup.model.get_x_tangency().project(setup.x0[0])
    tendency = euler_tendency(setup)
    rate, size = energy_rate(setup, tendency)
    totals = {name: mass_rate(setup, tendency, name) for name in names}
    print('energy', abs(rate) / size, 'totals', totals)
    assert size > 0 and abs(rate) < ROUNDOFF * size
    assert max(totals.values()) < ROUNDOFF
    assert setup.model.get_x_tangency().normal_part(tendency) < 1e-11


@pytest.mark.parametrize('case', CASES)
def test_split_form_at_rest(case):
    """Constant potentials exert no force in split form, although the divergence theorem is not exact in the curved cells."""
    assert resting_force(build_model(parameters=lp_parameters(case, spatial_discretization={'use_split_form': True}))) < 1e-11


@pytest.mark.parametrize('thermo, split', [('buoyancy', False), ('buoyancy', True), ('entropy', False)])
def test_energy_and_totals_with_limiters(thermo, split):
    """The same for the moist model with every density limited, in the buoyancy (plain and split) and in the entropy form."""
    parameters = lp_parameters(model={'hamiltonian': 'mtswe', 'tracer_names': ['T1'], 'thermo_variable': thermo},
                               initial_conditions={'tracer_init_conds': ['gaussian']},
                               spatial_discretization={'positivity_limiter': {'densities': 'auto'}, 'use_split_form': split})
    check_structure(parameters, ('h', 'S' if thermo == 'buoyancy' else 'Eta', 'Qv', 'Qc', 'Qr', 'T1'))


@pytest.mark.parametrize('case', CASES)
def test_tracer_consistency(case):
    """A tracer that is a multiple of the depth has that multiple of its tendency, with limiters and partial upwinding."""
    parameters = lp_parameters(case, model={'tracer_names': ['T1']}, initial_conditions={'tracer_init_conds': ['gaussian']},
                               spatial_discretization={'positivity_limiter': {'densities': 'auto'}, 'alpha_density': 0.5})
    setup = build_model(parameters=parameters)
    names, parts = setup.model.get_x_var_list(), setup.x0[0].subfunctions
    randomize_state(setup.x0[0])
    setup.model.get_x_tangency().project(setup.x0[0])
    parts[names.index('T1')].dat.data[...] = 0.3 * parts[names.index('h')].dat.data_ro
    tendency = euler_tendency(setup).subfunctions
    depth, tracer = tendency[names.index('h')].dat.data_ro, tendency[names.index('T1')].dat.data_ro
    assert np.abs(depth).max() > 0 and np.allclose(tracer, 0.3 * depth, rtol=0, atol=1e-10 * np.abs(depth).max())


# --------------------------------------------------------------------------------------------- initial momentum
@pytest.mark.parametrize('limiter', [[], 'auto'], ids=['unlimited', 'limited'])
@pytest.mark.parametrize('case', CASES)
def test_initial_momentum_gives_the_velocity(case, limiter):
    """u = P(m / h) is the solid-body rotation of the initial condition to round-off; the projection of h v (control) gives it only approximately."""
    setup = build_model(parameters=lp_parameters(case, spatial_discretization={'positivity_limiter': {'densities': limiter}}))
    model, (m, h) = setup.model, setup.x0[0].subfunctions[:2]
    expression = model.initcond.get_value(model.mesh, setup.t0)['v']
    rotation, u = Function(m.function_space()).interpolate(expression), Function(m.function_space())
    constraint, measure = model.get_tangency('m'), model.spaces.dx

    def recovered(momentum):
        """The largest nodal difference between u for a momentum and the rotation."""
        from dimswe.assembly import MassSolver
        from firedrake import TestFunction, TrialFunction
        z = TestFunction(u.function_space())
        MassSolver(inner(z, TrialFunction(u.function_space())) * measure, {'ksp_type': 'preonly', 'pc_type': 'lu'},
                   tangency=constraint).solve(u, assemble(inner(z, momentum / h) * measure))
        return np.abs(u.dat.data_ro - rotation.dat.data_ro).max()
    projected = Function(m.function_space())
    project_tangentially(h * expression, projected, constraint)
    exact, control = recovered(m), recovered(projected)
    print(case, 'u - v:', exact, 'for m = P(h v):', control)
    assert np.abs(rotation.dat.data_ro).max() > 1e-2 and exact < 1e-13 and control > 1e-6


@pytest.mark.parametrize('limiter', [[], 'auto'], ids=['unlimited', 'limited'])
def test_derivatives_of_the_initial_momentum(limiter):
    """First and second tangents of the map from the buoyancy amplitude and the tilt agree with differences; the state is that of Model.initialize."""
    setup = build_model(parameters=lp_parameters('triangles', spatial_discretization={'positivity_limiter': {'densities': limiter}}))
    names = ['c', 'tilt', 'Bu']
    if 'Bu' not in setup.parameters['initial-conditions']:
        names = names[:2]
    ic_map = ParametricInitialCondition(setup.model, setup.parameters, names)
    start = ic_map.get_initial_values(setup.parameters)
    state = ic_map.forward(start)
    assert np.allclose(state, flat(setup.x0[0]), rtol=0, atol=1e-7)
    tangents, second = ic_map.tangents(), ic_map.second_tangents()
    size = setup.x0[0].subfunctions[0].dat.data_ro.size
    step = 1e-4
    for j in range(len(names)):
        shift = np.eye(len(names))[j] * step
        plus, plus_tangents = ic_map.forward(start + shift), ic_map.tangents()
        minus, minus_tangents = ic_map.forward(start - shift), ic_map.tangents()
        difference = (plus - minus) / (2 * step)
        assert np.abs(difference - tangents[j]).max() < 1e-6 * np.abs(tangents[j]).max()
        if names[j] == 'tilt':
            assert np.abs(tangents[j][:size]).max() > 1e-2
        for k in range(len(names)):
            difference = (plus_tangents[k] - minus_tangents[k]) / (2 * step)
            exact = np.zeros_like(difference) if second[j][k] is None else second[j][k]
            print(names[j], names[k], np.abs(difference - exact).max(), np.abs(exact).max())
            assert np.abs(difference - exact).max() < 1e-5 * max(np.abs(exact).max(), np.abs(tangents[k]).max())


# --------------------------------------------------------------------------------------------- cfg
def test_mesh_degree_and_what_is_rejected():
    """The mesh has the momentum's degree by default; a constant momentum per cell and the viscous bracket raise; a lower degree warns."""
    lp = {'type': 'metriplectic', 'poisson_bracket': 'lp'}
    assert surface_mesh_degree(lp_parameters()) == 2
    assert surface_mesh_degree({'mesh': {}, 'model': lp, 'spatial-discretization': {'order': 3, 'family': 'P+'}}) == 1
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message='mesh.degree')
        build_model(parameters=lp_parameters())
    with pytest.warns(UserWarning, match='below the degree 2 of the LP velocity'):
        build_model(parameters=lp_parameters(mesh={'degree': 1}))
    with pytest.raises(ValueError, match='order: 2 or higher'):
        build_model(parameters=lp_parameters(spatial_discretization={'order': 1}))
    parameters = lp_parameters(model={'metric_bracket': 'thermoviscousmetric'})
    parameters['thermoviscousmetric'] = {'nu': 1e-3}
    with pytest.raises(ValueError, match='only available with the CF model'):
        build_model(parameters=parameters)


@pytest.mark.slow
def test_moist_run(tmp_path):
    """run_model with the phase-change bracket and output: energy, water and mass are kept, the momentum stays tangential, zeta is right."""
    from run_model import run_model
    parameters = lp_parameters(model={'hamiltonian': 'mtswe', 'tracer_names': ['T1'], 'metric_bracket': 'threewaymetric'},
                               initial_conditions={'tracer_init_conds': ['block']},
                               spatial_discretization={'positivity_limiter': {'densities': []}})
    from dimswe.parameters import get_parameters
    parameters['threewaymetric'] = get_parameters('tests/mtswe-cf-threewaymetric.cfg')['threewaymetric']
    parameters['timestepping'].update(method='LieSplit', dt=0.02, num_steps=6, termlist=[['model'], ['threewaymetric']],
                                      timestepper_list=['SSPRK33', 'Euler'], subcycle_list=[1, 1])
    parameters['output'].update(outfile_name=str(tmp_path / 'sim'), output_freq=6, stat_freq=1)
    states = []
    model = run_model(parameters, output_callback=lambda model, xn, xn_sub, t, step, output_step: states.append(xn[0].copy(deepcopy=True)))
    statistics = model.get_statistics()
    for name in ('total_h', 'total_water', 'total_T1'):
        values = np.asarray(statistics[name])
        print(name, values)
        assert values.size == 7 and np.ptp(values) < 1e-10 * abs(values[0])
    energy = np.asarray(statistics['total_energy'])
    assert np.ptp(energy) < 1e-5 * abs(energy[0])
    assert len(states) == 2 and model.get_x_tangency().normal_part(states[-1]) < 1e-13
    # the flow is still close to the solid-body rotation with the speed u0 = Fr about the tilted axis: |zeta| <= 2 u0
    zeta = model.get_diagnostics()['zeta'].dat.data_ro
    assert np.isclose(np.abs(zeta).max(), 2 * model.initcond.flow.Fr, rtol=0.1)
