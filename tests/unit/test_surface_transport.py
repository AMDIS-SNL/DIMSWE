"""The CF model on immersed surfaces (cubed and icosahedral spheres; plans/embedded-manifolds-plan.md phases 0 and 1).

The tangent planes of neighbouring cells differ, so n^- is not -n^+. The tests check what this could break:

- the facet value of a velocity has exactly opposite fluxes for the two cells, which are those of the velocity itself. The transport
  of a constant density is then the divergence, and the mass is conserved also with the 'llf' flux. Controls with n^+ and the
  plain average fail on flat cells;
- the upwinded vorticity: its total vanishes, it does no work, and it converges to 2 Omega . x for solid-body rotation;
- the CF model with random states conserves energy and the totals of its densities, for its variants and with the limiter;
- a steady thermal Williamson 2 flow has tendencies that converge to 0;
- limited tracers stay non-negative and keep their total in a run; gradients pass a Taylor test;
- a mesh from a checkpoint gets its cell orientations; what is not supported raises.
"""
import warnings

import numpy as np
import pytest

pytest.importorskip('firedrake')

from firedrake import (CheckpointFile, CubedSphereMesh, FacetNormal, Function, FunctionSpace,  # noqa: E402
                       IcosahedralSphereMesh, SpatialCoordinate, TestFunction, TrialFunction, UnitSquareMesh, as_vector, assemble, cross, div, dot, dS,
                       dx, norm, solve, sqrt)
from ufl import avg  # noqa: E402

from dimswe import dg_forms  # noqa: E402
from dimswe.dg_forms import UpwindSwitch, cellwise_weak_d, facet_normal_vector, facet_velocity, upwind_trace  # noqa: E402
from dimswe.differential_forms import FormType, interior_product_adjoint  # noqa: E402
from dimswe.logger import EmptyLogger  # noqa: E402
from dimswe.meshes import get_mesh_and_spaces, has_cell_orientations  # noqa: E402
from dimswe.models import get_model  # noqa: E402
from dimswe.transport_operators import TransportVelocity, lie_derivative  # noqa: E402
from tests.gradient_helpers import build_model  # noqa: E402
from tests.surface_helpers import (energy_rate, euler_tendency, mass_rate, randomize_state, register_sphere_case,  # noqa: E402
                                   sphere_parameters)

DENSITY = FormType(2, 2, 'S', 'curl-div')
LLF = UpwindSwitch(1.0, 'llf', 1e-2)
SIGN = UpwindSwitch(1.0, 'sign')
ROUNDOFF = 1e-11
MESHES = [pytest.param(name, degree, id=f'{name}-degree{degree}') for name in ('cubed', 'icosahedral') for degree in (1, 2)]


def sphere(name, degree, refinement=1):
    """An oriented sphere mesh."""
    build = CubedSphereMesh if name == 'cubed' else IcosahedralSphereMesh
    mesh = build(1.0, refinement_level=refinement, degree=degree)
    mesh.init_cell_orientations(SpatialCoordinate(mesh))
    return mesh


def velocity_and_density(mesh, name):
    """Random members of H(div) (order 2) and of the densities (DG1)."""
    rng = np.random.default_rng(5)
    v = Function(FunctionSpace(mesh, 'RTCF' if name == 'cubed' else 'RT', 2))
    q = Function(FunctionSpace(mesh, 'DQ' if name == 'cubed' else 'DG', 1))
    for field in (v, q):
        field.dat.data[...] = rng.normal(size=field.dat.data_ro.shape)
    return v, q


def transport(mesh, v, q, test, switch):
    """The weak transport (test, L_v q) of a density."""
    return lie_derivative(DENSITY, TransportVelocity.from_field(v), q, test, switch, FacetNormal(mesh), dx(degree=6), dS(degree=6))


# --------------------------------------------------------------------------------------------- facet values
@pytest.mark.parametrize('name, degree', MESHES)
def test_facet_velocity_has_the_fluxes_of_the_velocity(name, degree):
    """facet_velocity(v) . n^+- = v^+- . n^+- for v in H(div), and facet_normal_vector has the products 1 and -1."""
    mesh = sphere(name, degree)
    v, _ = velocity_and_density(mesh, name)
    n = FacetNormal(mesh)
    size = assemble(dot(v('+'), n('+')) ** 2 * dS(degree=6))
    for side in ('+', '-'):
        assert assemble((dot(facet_velocity(v), n(side)) - dot(v(side), n(side))) ** 2 * dS(degree=6)) < ROUNDOFF ** 2 * size
        sign = 1. if side == '+' else -1.
        assert assemble((dot(facet_normal_vector(n), n(side)) - sign) ** 2 * dS(degree=6)) < ROUNDOFF ** 2
    if degree == 1:
        # control: the plain average has smaller fluxes on flat cells
        assert assemble((dot(avg(v), n('+')) - dot(v('+'), n('+'))) ** 2 * dS(degree=6)) > 1e-6 * size


def test_flat_meshes_keep_the_plain_facet_values():
    """On a flat mesh the facet values are the expressions they were: avg(v) and n^+."""
    mesh = UnitSquareMesh(2, 2)
    v, n = Function(FunctionSpace(mesh, 'RT', 1)), FacetNormal(mesh)
    assert facet_velocity(v) == avg(v)
    assert facet_normal_vector(n) == n('+')


@pytest.mark.parametrize('name, degree', MESHES)
def test_transport_of_a_constant_is_the_divergence(name, degree):
    """(test, L_v 1) = (test, div v): the facet fluxes are those of v in the cell."""
    mesh = sphere(name, degree)
    v, q = velocity_and_density(mesh, name)
    test, one = TestFunction(q.function_space()), Function(q.function_space()).assign(1.0)
    weak = assemble(transport(mesh, v, one, test, SIGN)).dat.data_ro
    strong = assemble(test * div(v) * dx(degree=6)).dat.data_ro
    assert np.abs(weak - strong).max() < ROUNDOFF * np.abs(strong).max()


@pytest.mark.parametrize('name, degree', MESHES)
@pytest.mark.parametrize('switch', [SIGN, LLF], ids=['upwind', 'llf'])
def test_transport_conserves_mass(name, degree, switch, monkeypatch):
    """(1, L_v q) = 0 to round-off; the control with n^+ as the direction of the dissipation loses mass on flat cells."""
    mesh = sphere(name, degree)
    v, q = velocity_and_density(mesh, name)
    test, one = TestFunction(q.function_space()), Function(q.function_space()).assign(1.0)
    size = np.abs(assemble(transport(mesh, v, q, test, switch)).dat.data_ro).sum()
    assert abs(assemble(transport(mesh, v, q, one, switch))) < ROUNDOFF * size
    if switch is LLF and degree == 1:
        monkeypatch.setattr(dg_forms, 'facet_normal_vector', lambda n: n('+'))
        assert abs(assemble(transport(mesh, v, q, one, switch))) > 1e-6 * size


# --------------------------------------------------------------------------------------------- vorticity
def weak_vorticity(mesh, v, phi):
    """The upwinded weak vorticity (d v, phi) of the CF bracket."""
    n = FacetNormal(mesh)
    return cellwise_weak_d(v, upwind_trace(v, v, n, SIGN), phi, 1, 2, 'grad-curl', n, dx(degree=6), dS(degree=6))


@pytest.mark.parametrize('name, degree', MESHES)
def test_vorticity_total_and_work_vanish(name, degree):
    """(d v, 1) = 0 on a closed surface, and the vorticity term does no work: i_v^*(v) = 0."""
    mesh = sphere(name, degree)
    v, q = velocity_and_density(mesh, name)
    one = Function(q.function_space()).assign(1.0)
    size = np.abs(assemble(weak_vorticity(mesh, v, TestFunction(q.function_space()))).dat.data_ro).sum()
    assert abs(assemble(weak_vorticity(mesh, v, one))) < ROUNDOFF * size
    assert abs(assemble(weak_vorticity(mesh, v, interior_product_adjoint(v, v, 2, 2, 'grad-curl')))) < ROUNDOFF * size


@pytest.mark.parametrize('name', ['cubed', 'icosahedral'])
def test_vorticity_of_solid_body_rotation(name):
    """The projected weak vorticity of Omega x x converges to 2 Omega . x, with this sign (outward normals)."""
    errors = []
    for refinement in (1, 2, 3):
        mesh = sphere(name, 2, refinement)
        v, q = velocity_and_density(mesh, name)
        x, omega = SpatialCoordinate(mesh), as_vector([0.3, -0.5, 0.8])
        v.project(cross(omega, x), solver_parameters={'ksp_type': 'preonly', 'pc_type': 'lu'})
        zeta, test = Function(q.function_space()), TestFunction(q.function_space())
        solve(TrialFunction(q.function_space()) * test * dx == weak_vorticity(mesh, v, test), zeta)
        errors.append(norm(zeta - 2 * dot(omega, x) / sqrt(dot(x, x))))
    rates = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    print(name, 'vorticity errors', errors, 'rates', rates)
    assert rates[-1] > 0.9


# --------------------------------------------------------------------------------------------- the CF model
VARIANTS = {
    'default': {},
    'F-forms': {'density_velocity': 'F', 'vorticity_velocity': 'F'},
    'potential-vorticity': {'upwind_v': False, 'density_velocity': 'U'},
    'split': {'use_split_form': True},
    'lumped': {'lump_mass': True},
}
CASES = ([pytest.param('cubed', 2, variant, id='cubed-2-' + variant) for variant in VARIANTS]
         + [pytest.param('icosahedral', 2, variant, id='icosahedral-2-' + variant) for variant in ('default', 'F-forms', 'split')]
         + [pytest.param(name, 1, 'default', id=name + '-1-default') for name in ('cubed', 'icosahedral')])


@pytest.mark.filterwarnings('ignore:mesh.degree')
@pytest.mark.parametrize('name, degree, variant', CASES)
def test_cf_conserves_energy_and_mass(name, degree, variant, monkeypatch):
    """dE/dt = 0 and constant totals of h and S to round-off, for a random state."""
    register_sphere_case(monkeypatch)
    setup = build_model(parameters=sphere_parameters(name, degree, **VARIANTS[variant]))
    randomize_state(setup.x0[0])
    tendency = euler_tendency(setup)
    rate, scale = energy_rate(setup, tendency)
    print(name, degree, variant, 'relative dE/dt', abs(rate) / scale)
    assert scale > 0 and abs(rate) <= 1e-10 * scale
    for density in ('h', 'S'):
        assert mass_rate(setup, tendency, density) < 1e-10


@pytest.mark.slow
@pytest.mark.filterwarnings('ignore:mesh.degree')
@pytest.mark.parametrize('name, degree', MESHES)
def test_limited_cf_conserves_energy_and_mass(name, degree, monkeypatch):
    """The same with every density limited and a limited tracer (consistent flux): its total is conserved as well."""
    register_sphere_case(monkeypatch)
    setup = build_model(parameters=sphere_parameters(name, degree, limiter={'densities': 'auto'}, tracer=True))
    randomize_state(setup.x0[0])
    tendency = euler_tendency(setup)
    rate, scale = energy_rate(setup, tendency)
    print(name, degree, 'limited: relative dE/dt', abs(rate) / scale)
    assert scale > 0 and abs(rate) <= 1e-10 * scale
    for density in ('h', 'S', 'T1'):
        assert mass_rate(setup, tendency, density) < 1e-10


@pytest.mark.parametrize('name', ['cubed', 'icosahedral'])
def test_steady_flow_has_vanishing_tendencies(name, monkeypatch):
    """Thermal Williamson 2: the tendencies of v, h and S converge to 0, so signs and metric terms are right."""
    register_sphere_case(monkeypatch)
    sizes = []
    for refinement in (1, 2, 3) if name == 'cubed' else (0, 1, 2):
        setup = build_model(parameters=sphere_parameters(name, 2, refinement=refinement))
        tendency = euler_tendency(setup)
        sizes.append([norm(part) for part in tendency.subfunctions])
    rates = np.log2(np.array(sizes[:-1]) / np.array(sizes[1:]))
    print(name, 'tendencies (v, h, S)', sizes, 'rates', rates)
    assert (rates[-1] > 0.9).all()


@pytest.mark.slow
def test_limited_tracer_run(monkeypatch):
    """A block tracer stays non-negative and keeps its total over a run with positivitylimiter."""
    from dimswe.optimize_common import compute_states, create_states
    register_sphere_case(monkeypatch)
    parameters = sphere_parameters('cubed', 2, limiter={'densities': 'auto'}, tracer=True)
    parameters['model']['forcing_terms'] = ['positivitylimiter']
    parameters['timestepping'].update(method='LieSplit', dt=0.04, termlist=[['model'], ['positivitylimiter']],
                                      timestepper_list=['SSPKG64', 'Euler'], subcycle_list=[1, 1])
    setup, nsteps = build_model(parameters=parameters), 6
    xns, xn_subs, tns = create_states(setup.model, nsteps)
    compute_states(xns, xn_subs, tns, setup.model, setup.timestepper, nsteps, setup.dt, setup.x0, setup.t0)
    totals = [float(assemble(state['T1'] * setup.model.spaces.dx)) for state in xn_subs]
    minima = [float(state['T1'].dat.data_ro.min()) for state in xn_subs]
    print('totals', totals, 'minima', minima)
    assert np.ptp(totals) < 1e-10 * abs(totals[0])
    assert min(minima) > -1e-12


@pytest.mark.slow
def test_gradient_in_the_initial_state(monkeypatch):
    """The adjoint gradient in the initial state passes a Taylor test on the cubed sphere."""
    from tests.gradient_helpers import assert_taylor_convergence, flat, reduced_taylor_test, setup_problem
    register_sphere_case(monkeypatch)
    setup = setup_problem(2, parameters=sphere_parameters('cubed', 2))
    start = flat(setup.x0[0])
    perturbed = start * (1. + 0.05 * np.random.default_rng(3).uniform(-1, 1, size=start.shape))
    make_problem = lambda: setup.optimizer.reduced_problem(perturbed, opt_type='ics', coeffs0=setup.coeff)  # noqa: E731
    _, remainders, rates = reduced_taylor_test(make_problem, 0.05 * perturbed)
    print('remainders', remainders, 'rates', rates)
    assert_taylor_convergence(rates)


# --------------------------------------------------------------------------------------------- meshes and validation
@pytest.mark.parametrize('name', ['cubed', 'icosahedral'])
def test_mesh_from_a_checkpoint(name, tmp_path, monkeypatch):
    """A sphere loaded from a checkpoint has outward cell orientations in the model, and the model conserves energy on it."""
    register_sphere_case(monkeypatch)
    parameters = sphere_parameters(name, 2)
    mesh, _ = get_mesh_and_spaces(parameters, None)
    with CheckpointFile(str(tmp_path / 'mesh.h5'), 'w') as checkpoint:
        checkpoint.save_mesh(mesh)
    with CheckpointFile(str(tmp_path / 'mesh.h5'), 'r') as checkpoint:
        loaded = checkpoint.load_mesh()
    print(name, 'orientations in the checkpoint:', has_cell_orientations(loaded))
    setup = build_model(parameters=parameters, mesh=loaded)
    assert has_cell_orientations(loaded)
    from firedrake import CellNormal
    outward = Function(FunctionSpace(loaded, 'DG', 0)).interpolate(dot(CellNormal(loaded), SpatialCoordinate(loaded)))
    assert outward.dat.data_ro.min() > 0.5
    randomize_state(setup.x0[0])
    rate, scale = energy_rate(setup, euler_tendency(setup))
    assert abs(rate) <= 1e-10 * scale


@pytest.mark.parametrize('degree', [1, 2])
def test_cell_spacing_on_a_sphere(degree):
    """run_model's cell spacing works for flat and curved cells, and is that of the cell area."""
    from run_model import minimum_cell_spacing
    spacing = minimum_cell_spacing(sphere('cubed', degree, 2))
    assert 0.5 * np.sqrt(4 * np.pi / 96) < spacing < np.sqrt(4 * np.pi / 96)


def test_unsupported_models_and_cases_raise(monkeypatch):
    """LP, H1, planar cases and the viscous bracket raise on a sphere with a message; flat cells at order 2 warn."""
    register_sphere_case(monkeypatch)
    parameters = sphere_parameters()
    parameters['model']['poisson_bracket'] = 'lp'
    with pytest.raises(ValueError, match='only the CF model'):
        get_model(parameters, EmptyLogger(), has_dynamics_statistics=False)
    parameters = sphere_parameters()
    parameters['model'].update(type='advdens-cf-h1', poisson_bracket='none')
    with pytest.raises(ValueError, match='only the CF model'):
        get_model(parameters, EmptyLogger(), has_dynamics_statistics=False)
    parameters = sphere_parameters()
    parameters['initial-conditions'] = {'name': 'doublevortex', 'tracer_init_conds': [], 'dg_tracer_init_conds': []}
    with pytest.raises(ValueError, match='planar case'):
        get_model(parameters, EmptyLogger(), has_dynamics_statistics=False)
    with pytest.warns(UserWarning, match='mesh.degree'):
        get_model(sphere_parameters(degree=1), EmptyLogger(), has_dynamics_statistics=False)
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message='mesh.degree')
        get_model(sphere_parameters(degree=2), EmptyLogger(), has_dynamics_statistics=False)


def test_unsupported_forms_raise():
    """The transport of 1-forms and of covector-valued forms raises on a surface."""
    mesh = sphere('icosahedral', 1, 0)
    v, _ = velocity_and_density(mesh, 'icosahedral')
    for form in (FormType(1, 2, 'S', 'curl-div'), FormType(2, 2, 'CV', 'curl-div')):
        with pytest.raises(NotImplementedError, match='immersed surfaces'):
            lie_derivative(form, TransportVelocity.from_field(v), v, TestFunction(v.function_space()), SIGN, FacetNormal(mesh), dx, dS)
