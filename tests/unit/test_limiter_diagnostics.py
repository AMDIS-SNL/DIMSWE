"""The positivity limiter's diagnostics, CFL condition and boundary checks (plans/dg-positivity-limiter-plan.md 2.4-2.6, 4.9, 4.10).

- transport_substep and the reference facet normals (no mesh).
- The positivity Courant number of a uniform flow on uniform meshes equals the plan's formulas, for both bounds.
- Forward Euler on limited data keeps every cell mean non-negative at positivity Courant number 1, on intervals,
  triangles, affine and bilinear quadrilaterals, an annulus, prisms and hexahedra, with both bounds. This is the
  statement the limiter rests on. With the smooth trace of the CF/LP active densities the loss stays within its bound.
- The same for tracers with flux: consistent, whose condition holds the ratio of the depth's facet value to the depth: exact values and
  forward Euler for a depth with steep steps and any upwinding weight of the depth; the condition of the depth alone would not do.
- Natural faces: tested with 1, the limited density equations of the advection model and of the CF/LP brackets are
  minus the boundary flux that the statistics report; a limited cylinder that leaves through a face stays non-negative;
  negative boundary data are rejected.
- The statistics of a run: names, ranges, the warning above the SSP coefficient, and dt from set_timestep.
- The checks: densities that are small against the width give a warning; the setup line names the limited densities.
"""
import math
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('firedrake')

from firedrake import (AnnulusMesh, Constant, ExtrudedMesh, FacetNormal, Function, FunctionSpace,  # noqa: E402
                       IntervalMesh, Mesh, SpatialCoordinate, TestFunction, TrialFunction, UnitSquareMesh,
                       VectorFunctionSpace, as_vector, assemble, cos, ds, ds_b, ds_t, ds_v, dS, dS_h, dS_v, dx,
                       pi, sin, solve)

from dimswe.dg_forms import UpwindSwitch, consistent_facet_flux, normal_component, upwind_trace  # noqa: E402
from dimswe.differential_forms import FormType  # noqa: E402
from dimswe.limiter_diagnostics import (BernsteinCourantRate, ConsistentCourantRate, LimiterDiagnostics, TransportSubstep,  # noqa: E402
                                        ZhangShuCourantRate, reference_facet_normals, transport_substep)
from dimswe.logger import EmptyLogger  # noqa: E402
from dimswe.meshes import get_mesh_and_spaces  # noqa: E402
from dimswe.metriplectic_bcs import BoundaryState, build_boundary_data  # noqa: E402
from dimswe.models import get_model  # noqa: E402
from dimswe.poisson_brackets import CurlForm_AdvectedQuantities_Bracket, LiePoisson_AdvectedQuantities_Bracket  # noqa: E402
from dimswe.positivity_limiter import (DepthRatioBound, LimiterConfig, check_boundary_data, density_degree, limiter_report,  # noqa: E402
                                       make_bound, warn_small_densities)
from dimswe.hamiltonians import ThermalShallowWater_Hamiltonian_CF, ThermalShallowWater_Hamiltonian_LP  # noqa: E402
from dimswe.statistics import AdvDensStatistics  # noqa: E402
from dimswe.transport_operators import TransportVelocity, lie_derivative  # noqa: E402
from dimswe.variables import AdvDensVariables_CF, AdvDensVariables_LP  # noqa: E402
from tests.conftest import make_advection_parameters  # noqa: E402

BOUNDS = ['bernstein', 'zhang-shu']


def solve_bound_aux(bound, q):
    """The aux variables of a bound for the field q, as {name: Function}."""
    hats = {name: TestFunction(V) for name, V in zip(bound.aux_names, bound.aux_spaces)}
    trials = {name: TrialFunction(V) for name, V in zip(bound.aux_names, bound.aux_spaces)}
    aux = {}
    for (name, (lhs, rhs)), V in zip(bound.aux_expressions(q, hats, trials).items(), bound.aux_spaces):
        aux[name] = Function(V)
        solve(lhs == rhs, aux[name])
    return aux


# ------------------------------------------------------------------------------------------ no mesh
def test_transport_substep():
    """The substep of a term: its method, dt / subcycles and SSP coefficient; None when no entry advances it."""
    single = {'timestepping': {'method': 'SSPRK33', 'dt': 0.1}}
    assert transport_substep(single, ['model']) == TransportSubstep('SSPRK33', 1.0, 1.0)
    split = {'timestepping': {'method': 'LieSplit', 'timestepper_list': ['RK4', 'SSPRK43', 'Euler'],
                              'termlist': [['model'], ['dg1limiter'], ['positivitylimiter']], 'subcycle_list': [1, 2, 1]}}
    assert transport_substep(split, ['dg1limiter']) == TransportSubstep('SSPRK43', 0.5, 2.0)
    assert transport_substep(split, ['hyperviscosity']) is None


def test_reference_facet_normals():
    """Unit normals per pair of parallel facets: 1 (interval), 3 (triangle), 2 (quadrilateral), 4 (prism)."""
    for factors, count in (((1,), 1), ((2,), 3), ((1, 1), 2), ((2, 1), 4), ((3,), 4)):
        normals = reference_facet_normals(factors)
        assert len(normals) == count
        assert np.allclose([np.linalg.norm(n) for n in normals], 1.0)


# --------------------------------------------------------------------------------- the CFL condition
def _bilinear_quadrilaterals(n):
    """A square of quadrilaterals with displaced vertices (non-affine cells)."""
    base = UnitSquareMesh(n, n, quadrilateral=True)
    X = SpatialCoordinate(base)
    V = base.coordinates.function_space()
    bump = 0.15 * sin(pi * X[0]) * sin(pi * X[1])
    return Mesh(Function(V).interpolate(as_vector([X[0] + bump * cos(3 * X[1]), X[1] + bump * sin(4 * X[0])])))


#: name: mesh builder
MESHES = {
    'interval': lambda: IntervalMesh(8, 1.0),
    'triangle': lambda: UnitSquareMesh(4, 4),
    'quadrilateral': lambda: UnitSquareMesh(4, 4, quadrilateral=True),
    'bilinear': lambda: _bilinear_quadrilaterals(4),
    'annulus': lambda: AnnulusMesh(1.0, 0.5, nr=3, nt=10),
    'prism': lambda: ExtrudedMesh(UnitSquareMesh(3, 3), 3, layer_height=1.0 / 3),
    'hexahedron': lambda: ExtrudedMesh(UnitSquareMesh(3, 3, quadrilateral=True), 3, layer_height=1.0 / 3),
}


def spaces_for(name, degree):
    """A stand-in for the DeRhamComplex on one of MESHES, and the density space."""
    mesh = MESHES[name]()
    # DG on simplices and extruded cells (the annulus is an extruded circle), DQ on quadrilaterals
    cellname = mesh.ufl_cell().cellname
    family = 'DQ' if (cellname() if callable(cellname) else cellname) == 'quadrilateral' else 'DG'
    q = 3 * (degree + 1)
    extruded = name in ('annulus', 'prism', 'hexahedron')
    facets = dS_h(degree=q, domain=mesh) + dS_v(degree=q, domain=mesh) if extruded else dS(degree=q, domain=mesh)
    exterior = (ds_v(degree=q, domain=mesh) + ds_t(degree=q, domain=mesh) + ds_b(degree=q, domain=mesh) if extruded
                else ds(degree=q, domain=mesh))
    spaces = SimpleNamespace(mesh=mesh, dx=dx(degree=q, domain=mesh), dS=facets, ds=exterior, n=FacetNormal(mesh),
                             order=degree + 1, quadrature_spec=('degree', q))
    return spaces, FunctionSpace(mesh, family, degree)


def courant_rate(spaces, space, bound_name, bound, velocity, width):
    """The positivity Courant number per unit time of a density space."""
    if bound_name == 'bernstein':
        return BernsteinCourantRate(spaces, density_degree(space), velocity, width).compute()
    return ZhangShuCourantRate(spaces, bound, velocity, width).compute()


@pytest.mark.parametrize('bound_name', BOUNDS)
def test_courant_number_of_a_uniform_flow(bound_name):
    """Uniform meshes and flow: 2 (|ux| + |uy|) dt / h (Bernstein) and max(|ux|, |uy|) dt / (h t) (point set)."""
    config = LimiterConfig(bound=bound_name)
    spaces, space = spaces_for('quadrilateral', 1)
    velocity = Function(VectorFunctionSpace(spaces.mesh, 'DG', 0)).assign(Constant((1.0, -0.5)))
    bound = make_bound(spaces, density_degree(space), 'q', config)
    rate = courant_rate(spaces, space, bound_name, bound, velocity, 1e-8)
    n = 4
    expected = 2.0 * 1.5 * n if bound_name == 'bernstein' else 1.0 * n / bound.point_set.cfl_fraction
    assert math.isclose(rate, expected, rel_tol=1e-8)
    spaces, space = spaces_for('interval', 1)
    velocity = Function(FunctionSpace(spaces.mesh, 'DG', 0)).assign(-1.0)
    bound = make_bound(spaces, density_degree(space), 'q', config)
    # DG1: dt |u| / h <= 1/2 with both bounds
    assert math.isclose(courant_rate(spaces, space, bound_name, bound, velocity, 1e-8), 2.0 * 8, rel_tol=1e-8)


def empty_and_full_cells(space, spaces, seed):
    """A DG field with strongly varying cells next to empty ones, and non-negative cell means."""
    rng = np.random.default_rng(seed)
    V0 = FunctionSpace(spaces.mesh, 'DG', 0)
    amplitude = Function(V0)
    amplitude.dat.data[:] = rng.integers(0, 2, size=amplitude.dat.data.shape)
    noise = Function(space)
    noise.dat.data[:] = rng.standard_normal(noise.dat.data.shape)
    q = Function(space).project(amplitude * (0.3 + noise))
    phi = TestFunction(V0)
    volume = assemble(phi * spaces.dx).dat.data_ro
    means = Function(V0)
    means.dat.data[:] = assemble(q * phi * spaces.dx).dat.data_ro / volume
    # flip the cells with a negative mean
    sign = Function(V0)
    sign.dat.data[:] = np.where(means.dat.data_ro < 0, -1.0, 1.0)
    return Function(space).project(sign * q), V0, volume


def swirl(spaces):
    """A smooth velocity with components of both signs, that vanishes at some facet points."""
    mesh = spaces.mesh
    X = SpatialCoordinate(mesh)
    dim = mesh.geometric_dimension() if callable(mesh.geometric_dimension) else mesh.geometric_dimension
    if dim == 1:
        return Function(FunctionSpace(mesh, 'CG', 2)).interpolate(cos(3 * X[0]))
    components = [cos(3 * X[1] + 0.4), sin(2 * X[0] - 0.7), cos(2 * X[0] + X[1])][:dim]
    return Function(VectorFunctionSpace(mesh, 'CG', 2)).interpolate(as_vector(components))


FORWARD_EULER_CASES = [(name, 1) for name in MESHES] + [('triangle', 2), ('quadrilateral', 2)]


def euler_step_means(spaces, space, V0, volume, q, limited, velocity, switch, dt):
    """The cell means after one forward Euler step of the transport of the limited density."""
    dim = 1 if len(velocity.ufl_shape) == 0 else velocity.ufl_shape[0]
    form = FormType(dim, dim, 'S') if dim != 2 else FormType(2, 2, 'S', 'curl-div')
    phi = TestFunction(V0)
    transport = lie_derivative(form, TransportVelocity.from_field(velocity), limited, phi, switch, spaces.n, spaces.dx,
                               spaces.dS, skip_cell_terms=True)
    old = assemble(q * phi * spaces.dx).dat.data_ro
    return (old - dt * assemble(transport).dat.data_ro) / volume


@pytest.mark.parametrize('bound_name', BOUNDS)
@pytest.mark.parametrize('name,degree', FORWARD_EULER_CASES)
def test_forward_euler_keeps_the_means_nonnegative(name, degree, bound_name):
    """At positivity Courant number 1, one Euler step of the LLF transport of Lambda(q) keeps every mean >= 0."""
    width = 1e-3
    spaces, space = spaces_for(name, degree)
    q, V0, volume = empty_and_full_cells(space, spaces, seed=3)
    bound = make_bound(spaces, density_degree(space), 'q', LimiterConfig(bound=bound_name, width=1e-6))
    limited = bound.limited(q, solve_bound_aux(bound, q))
    velocity = swirl(spaces)
    dt = 1.0 / courant_rate(spaces, space, bound_name, bound, velocity, width)
    means = euler_step_means(spaces, space, V0, volume, q, limited, velocity, UpwindSwitch(1.0, 'llf', width), dt)
    old = assemble(q * TestFunction(V0) * spaces.dx).dat.data_ro / volume
    print(name, degree, bound_name, 'min mean', means.min(), 'change', np.abs(means - old).max())
    assert old.min() >= -1e-14 and np.abs(means - old).max() > 1e-2
    assert means.min() >= -1e-12


def stepped_depth(spaces, space):
    """A depth on the unit interval that is 0.1 and 1 in turn (cellwise constant; 0.1 in the first cell)."""
    X = SpatialCoordinate(spaces.mesh)
    centre = Function(FunctionSpace(spaces.mesh, 'DG', 0)).interpolate(X[0])
    shallow = np.floor(centre.dat.data_ro * 8).astype(int) % 2 == 0
    cellwise = Function(centre.function_space())
    cellwise.dat.data[:] = np.where(shallow, 0.1, 1.0)
    return Function(space).interpolate(cellwise), shallow


@pytest.mark.parametrize('weight, factor', [(1.0, 1.0), (0.5, 3.25), (0.0, 5.5)])
def test_courant_number_of_a_consistent_tracer(weight, factor):
    """Uniform flow over a depth of 0.1 and 1 in turn: the number is that of the depth times h~ / h_K = (1 + a + (1 - a) 10) / 2."""
    spaces, space = spaces_for('interval', 1)
    depth, _ = stepped_depth(spaces, space)
    velocity = Function(FunctionSpace(spaces.mesh, 'DG', 0)).assign(1.0)
    switch = UpwindSwitch(weight, 'sign')
    rate = ConsistentCourantRate(spaces, density_degree(space), velocity, 1e-8, depth, switch).compute()
    assert math.isclose(rate, 2.0 * 8 * factor, rel_tol=1e-8)
    # the same through a natural face: 0.1 inside, 1 outside
    depth.assign(0.1)
    assert math.isclose(ConsistentCourantRate(spaces, density_degree(space), velocity, 1e-8, depth, switch).compute(), 16.0, rel_tol=1e-8)
    for homogeneous, expected in ((False, factor), (True, 1.0)):
        state = BoundaryState(spaces.ds, {'h': Constant(1.0)}, Constant(1.0), Constant(1.0), homogeneous)
        rate = ConsistentCourantRate(spaces, density_degree(space), velocity, 1e-8, depth, switch, state).compute()
        assert math.isclose(rate, 16.0 * expected, rel_tol=1e-8), homogeneous


def consistent_euler_means(spaces, space, V0, volume, tracer, limited, depth, velocity, switch, width, dt):
    """The cell means after one forward Euler step of a consistent tracer (its limited value and the limited depth given)."""
    dim = 1 if len(velocity.ufl_shape) == 0 else velocity.ufl_shape[0]
    form = FormType(dim, dim, 'S') if dim != 2 else FormType(2, 2, 'S', 'curl-div')
    transport_velocity = TransportVelocity.from_field(velocity)
    un = normal_component(transport_velocity.facet, spaces.n('+'))
    trace = upwind_trace(depth, transport_velocity.upwind, spaces.n, switch, un)
    flux = consistent_facet_flux(limited, depth, trace, transport_velocity.facet, spaces.n, width, form.dim, form.complex, un)
    phi = TestFunction(V0)
    transport = lie_derivative(form, transport_velocity, limited, phi, switch, spaces.n, spaces.dx, spaces.dS, skip_cell_terms=True,
                               fluxes=(flux, None))
    return (assemble(tracer * phi * spaces.dx).dat.data_ro - dt * assemble(transport).dat.data_ro) / volume


def test_consistent_tracer_needs_the_ratio_of_the_depths():
    """A tracer that leaves a shallow cell towards a deep one, depth centred: its mean reaches 0 at the new number 1, and is negative at the old."""
    width = 1e-8
    spaces, space = spaces_for('interval', 1)
    depth, shallow = stepped_depth(spaces, space)
    X = SpatialCoordinate(spaces.mesh)
    V0 = FunctionSpace(spaces.mesh, 'DG', 0)
    volume = assemble(TestFunction(V0) * spaces.dx).dat.data_ro
    here = Function(V0)
    here.dat.data[:] = shallow
    centre = Function(V0).interpolate(X[0])
    # 0 at the inflow end of every shallow cell, its largest value at the outflow end
    tracer = Function(space).interpolate(here * (X[0] - centre + 1.0 / 16))
    velocity = Function(V0).assign(1.0)
    switch = UpwindSwitch(0.0, 'sign')
    new = ConsistentCourantRate(spaces, density_degree(space), velocity, width, depth, switch).compute()
    old = BernsteinCourantRate(spaces, density_degree(space), velocity, width).compute()
    means = {name: consistent_euler_means(spaces, space, V0, volume, tracer, tracer, depth, velocity, switch, width, 1.0 / rate)
             for name, rate in (('new', new), ('old', old))}
    assert abs(means['new'].min()) < 1e-9
    assert means['old'].min() < -0.1


@pytest.mark.parametrize('weight', [1.0, 0.5, 0.0])
@pytest.mark.parametrize('name,degree', [('interval', 1), ('triangle', 1), ('quadrilateral', 1), ('bilinear', 1), ('triangle', 2), ('quadrilateral', 2)])
def test_forward_euler_keeps_the_means_of_consistent_tracers_nonnegative(name, degree, weight):
    """At positivity Courant number 1, one Euler step of a limited consistent tracer keeps every mean >= 0, over a rough limited depth."""
    width = 1e-3
    config = LimiterConfig(width=1e-6)
    spaces, space = spaces_for(name, degree)
    tracer, V0, volume = empty_and_full_cells(space, spaces, seed=3)
    rng = np.random.default_rng(6)
    level, noise = Function(V0), Function(space)
    level.dat.data[:] = 10.0**rng.uniform(-1.0, 0.0, size=level.dat.data.shape)
    noise.dat.data[:] = rng.standard_normal(noise.dat.data.shape)
    depth = Function(space).project(level * (1.0 + 0.3 * noise))
    depth_bound = make_bound(spaces, density_degree(space), 'h', config)
    bound = DepthRatioBound(spaces, density_degree(space), 'q', config, depth_bound)
    aux = {'h': depth, **solve_bound_aux(depth_bound, depth), **solve_bound_aux(bound, tracer)}
    limited, limited_depth = bound.limited(tracer, aux), depth_bound.limited(depth, aux)
    velocity, switch = swirl(spaces), UpwindSwitch(weight, 'tanh', width)
    dt = 1.0 / ConsistentCourantRate(spaces, density_degree(space), velocity, width, limited_depth, switch).compute()
    means = consistent_euler_means(spaces, space, V0, volume, tracer, limited, limited_depth, velocity, switch, width, dt)
    old = assemble(tracer * TestFunction(V0) * spaces.dx).dat.data_ro / volume
    print(name, degree, weight, 'dt', dt, 'min mean', means.min(), 'change', np.abs(means - old).max())
    assert old.min() >= -1e-14 and np.abs(means - old).max() > 1e-4
    assert means.min() >= -1e-12


def test_smooth_active_flux_stays_within_its_defect_bound():
    """The smooth trace of active densities loses at most dt int_dK c width qtilde_out per step (c = 0.14, tanh)."""
    width = 0.3
    spaces, space = spaces_for('quadrilateral', 1)
    q, V0, volume = empty_and_full_cells(space, spaces, seed=4)
    bound = make_bound(spaces, density_degree(space), 'q', LimiterConfig(width=1e-6))
    limited = bound.limited(q, solve_bound_aux(bound, q))
    velocity = swirl(spaces)
    dt = 1.0 / courant_rate(spaces, space, 'bernstein', bound, velocity, 1e-6)
    means = euler_step_means(spaces, space, V0, volume, q, limited, velocity, UpwindSwitch(1.0, 'tanh', width), dt)
    phi = TestFunction(V0)
    outside = assemble((phi('+') * limited('-') + phi('-') * limited('+')) * spaces.dS).dat.data_ro
    defect = 0.14 * width * dt * outside / volume
    print('smallest mean', means.min(), 'largest allowed loss', defect.max())
    assert np.all(means >= -defect - 1e-12)


# ------------------------------------------------------------------------------------ natural faces
def bounded_cylinder(bound='bernstein', steps=20, **ics):
    """Advection of a limited slotted cylinder out of a bounded square, with LieSplit [SSPRK33, Euler]."""
    values = {'width': 0.25, 'profiles': {'rho': 'slotted-cylinder'}, 'background': 0.0,
              'direction': [1.0, 0.4], 'centers': {'rho': [0.85, 0.5]}}
    values.update(ics)
    parameters = make_advection_parameters(2, [{'name': 'rho'}], periodic=False, n=8, order=2, ics=values,
                                           positivity_limiter={'densities': ['rho'], 'bound': bound})
    parameters['model']['forcing_terms'] = ['positivitylimiter']
    parameters['timestepping'].update({'method': 'LieSplit', 'timestepper_list': ['SSPRK33', 'Euler'], 'dt': 0.01,
                                       'termlist': [['model'], ['positivitylimiter']], 'subcycle_list': [1, 1],
                                       'num_steps': steps})
    return parameters


@pytest.mark.parametrize('bound', BOUNDS)
def test_advection_budget_and_positivity_with_natural_faces(bound):
    """A limited cylinder leaving the domain: rate of the total = boundary_flux_rho, and the state stays >= 0."""
    from dimswe.timestepping import get_timestepper
    from tests.gradient_helpers import SOLVER_PARAMETERS
    nsteps = 10
    parameters = bounded_cylinder(bound, nsteps)
    model = get_model(parameters, EmptyLogger())
    timestepper = get_timestepper(parameters, model, EmptyLogger(), SOLVER_PARAMETERS)
    x, x_sub, _ = model.get_full_var('x', split_x_and_aux=True)
    x_new, x_new_sub, _ = model.get_full_var('x_new', split_x_and_aux=True)
    t = model.get_t_var()
    model.initialize(x_sub, t)
    model.create_statistics(x_sub, t, None)
    model.compute_statistics(0, 0)
    dynamics = model.dynamics
    for i in range(nsteps):
        timestepper.take_forward_step(x_new, x_new_sub, x, t, parameters['timestepping']['dt'])
        x[0].assign(x_new[0])
        t.assign(float(t) + parameters['timestepping']['dt'])
        model.compute_statistics(i + 1, i + 1)
    stats = model.get_statistics()
    assert np.min(stats['rho_cellmean_min']) >= -1e-12
    if bound == 'bernstein':
        assert np.min(stats['rho_cellmin_min']) >= -1e-12 and np.min(stats['rho_limited_min']) >= -1e-12
    assert stats['total_rho'][-1] < 0.9 * stats['total_rho'][0], 'the cylinder must leave the domain'
    assert np.all(stats['positivity_courant'] > 0) and np.all(stats['positivity_courant'] < 1.0)

    # the budget at a state where the limiter acts at the boundary
    rho = x_sub['rho']
    rho.dat.data[:] += 0.2 * np.random.default_rng(8).standard_normal(rho.dat.data.shape)
    model.compute_statistics(0, 0)
    assert stats['rho_limited_fraction'][0] > 0.1 and stats['rho_theta_min'][0] < 0.99
    xvars = {'rho': rho, **solve_bound_aux(dynamics.bounds['rho'], rho)}
    one = Function(rho.function_space()).assign(1.0)
    rate = assemble(dynamics.rhs(xvars, t, None, {'rho': one}, terms=['model']))
    flux = stats['boundary_flux_rho'][0]
    assert abs(flux) > 1e-4
    assert abs(rate - flux) < 1e-11 * max(1.0, abs(flux)), (rate, flux)


def limited_bracket(kind, bound, negative=False, flux='llf'):
    """A CF/LP bracket with natural faces on a rectangle, everything limited, and a random state."""
    parameters = {'mesh': {'type': 'rectangle', 'nx': 4, 'ny': 4, 'simplicial_cells': False, 'dim': 2},
                  'spatial-discretization': {'family': 'Q', 'order': 2, 'lump_mass': False, 'alpha_s': 1.0,
                                             'upwind_v': True, 'upwind_width': 0.05,
                                             # rhs alone holds the whole momentum equation only in F form (CF)
                                             'density_velocity': 'F', 'vorticity_velocity': 'F',
                                             'positivity_limiter': {'densities': 'auto', 'bound': bound, 'width': 0.05, 'flux': flux}},
                  'model': {'boundary_conditions': {face: 'natural' for face in ('left', 'right', 'bottom', 'top')}}}
    domain = SimpleNamespace(Lx=1.0, Ly=0.8, Lz=1.0, xc=0.5, yc=0.4, zc=0.5)
    mesh, spaces = get_mesh_and_spaces(parameters, domain)
    variables = (AdvDensVariables_CF if kind == 'cf' else AdvDensVariables_LP)(spaces, ['h', 'S'], ['T'], 2)
    variables.get_total_density_expr = lambda xvars: xvars['h']
    hamiltonian = (ThermalShallowWater_Hamiltonian_CF if kind == 'cf' else ThermalShallowWater_Hamiltonian_LP)(variables, spaces)
    X = SpatialCoordinate(mesh)
    depth = 1.0 + 0.3 * sin(2 * pi * X[0])
    flow = as_vector([0.4 + 0.2 * sin(2 * pi * X[1]), -0.3 + 0.2 * cos(2 * pi * X[0])])
    tracer = (0.5 if not negative else 0.2) * depth + 0.3 * cos(2 * pi * X[1])
    values = {'h': depth, 'S': 1.1 * depth, 'T': tracer, 'v' if kind == 'cf' else 'm': flow if kind == 'cf' else depth * flow}
    initcond = SimpleNamespace(get_value=lambda mesh_, t: values)
    boundary = build_boundary_data(parameters, mesh, initcond, variables, hamiltonian)
    bracket_cls = CurlForm_AdvectedQuantities_Bracket if kind == 'cf' else LiePoisson_AdvectedQuantities_Bracket
    bracket = bracket_cls(spaces, variables, parameters, boundary=boundary)
    bracket.initialize({'coriolis': Constant(1.0)})
    rng = np.random.default_rng(12)
    xvars = {}
    for name, V in zip(variables.varlist + variables.dhdx_var_list, variables.spacelist + variables.dfdx_spacelist()):
        xvars[name] = Function(V)
        # densities that dip below zero in places; h stays positive (the velocity m / h needs it)
        base, spread = {'h': (1.0, 0.1), 'S': (0.3, 0.4), 'T': (0.3, 0.4)}.get(name, (0.0, 1.0))
        xvars[name].dat.data[:] = base + spread * rng.standard_normal(xvars[name].dat.data.shape)
    return SimpleNamespace(parameters=parameters, spaces=spaces, variables=variables, hamiltonian=hamiltonian,
                           boundary=boundary, bracket=bracket, xvars=xvars)


@pytest.mark.parametrize('bound, inactive_flux', [(bound, 'llf') for bound in BOUNDS] + [('bernstein', 'consistent')])
@pytest.mark.parametrize('kind', ['cf', 'lp'])
def test_bracket_budget_with_natural_faces(kind, bound, inactive_flux):
    """Limited active (h, S) and inactive (T) densities: the bracket's rate of each total is its boundary flux."""
    setup = limited_bracket(kind, bound, flux=inactive_flux)
    bracket, variables, xvars, spaces = setup.bracket, setup.variables, setup.xvars, setup.spaces
    assert bracket.limited == ['h', 'S', 'T']
    for name, density_bound in bracket.bounds.items():
        xvars.update(solve_bound_aux(density_bound, xvars[name]))
    statistics = AdvDensStatistics(spaces, setup.hamiltonian, variables, None, 1, boundary=setup.boundary,
                                   alpha_s=bracket.alpha_s)
    limited = [variables.get_variable(name) for name in bracket.limited]
    velocity = (lambda xn, t: xn['v']) if kind == 'cf' else (lambda xn, t: xn['m'] / xn['h'])
    statistics.set_limiter(LimiterDiagnostics(
        spaces, bracket.limiter, [(var.name, var.space(spaces)) for var in limited], velocity, 0.05,
        TransportSubstep('SSPKG64', 1.0, 0.99), 1e-3, switches={var.name: bracket.limited_flux(var) for var in limited},
        boundary_measure=setup.boundary.measure, consistent=bracket.consistent, boundary=setup.boundary))
    state = {name: xvars[name] for name in variables.varlist}
    statistics.create_statistics(state, Constant(0.0), None)
    statistics.compute_statistics(0, 0)
    stats = statistics.get_statistics()
    for name in bracket.limited:
        tests = {other: Function(V) for other, V in zip(variables.varlist, variables.spacelist)}
        tests[name].assign(1.0)
        rate = assemble(bracket.rhs(xvars, Constant(0.0), None, tests))
        flux = stats['boundary_flux_' + name][0]
        assert abs(flux) > 1e-6
        assert abs(rate - flux) < 1e-10 * max(1.0, abs(flux)), (name, rate, flux)
    assert stats['T_limited_fraction'][0] > 0.1 and stats['T_theta_min'][0] < 1.0
    assert 0.0 < stats['positivity_courant'][0] < 1.0
    assert ('T_theta' in statistics.limiter.field_names()) and bracket.consistent == (['T'] if inactive_flux == 'consistent' else [])


def test_negative_boundary_data_are_rejected():
    """Negative data of a limited density raise in the advection model and the brackets; homogeneous data do not."""
    parameters = bounded_cylinder(background=-0.1)
    with pytest.raises(ValueError, match='boundary data'):
        get_model(parameters, EmptyLogger())
    parameters['model']['boundary_data'] = 'homogeneous'
    get_model(parameters, EmptyLogger())
    with pytest.raises(ValueError, match="'T'"):
        limited_bracket('lp', 'bernstein', negative=True)
    # constants and zero data
    mesh = UnitSquareMesh(2, 2)
    check_boundary_data({'a': 0.0, 'b': 1.0}, ds(domain=mesh))
    with pytest.raises(ValueError):
        check_boundary_data({'a': -1.0}, ds(domain=mesh))


# --------------------------------------------------------------------------------- statistics, checks
def test_run_statistics_and_courant_warning(tmp_path):
    """run_model writes the limiter statistics and the theta field; a Courant number above C gives one warning."""
    import h5py
    from run_model import run_model
    parameters = make_advection_parameters(
        2, [{'name': 'rho'}], n=8, order=2, positivity_limiter={'densities': 'auto'},
        ics={'width': 0.3, 'profiles': {'rho': 'slotted-cylinder'}, 'background': 0.0, 'direction': [1.0, 0.0]})
    parameters['timestepping'].update({'method': 'SSPRK33', 'dt': 0.01, 'num_steps': 2})
    parameters['output']['outfile_name'] = str(tmp_path / 'limited')
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message='the positivity Courant number')
        model = run_model(parameters)
    assert 'rho_theta' in model.get_diagnostics_list()
    with h5py.File(tmp_path / 'limited.h5', 'r') as handle:
        stats = {name: np.array(handle[name]) for name in model.get_statistics_list()}
    # 2 |ux| dt / h with h = 1/8 (the LLF smoothing adds a little)
    assert np.allclose(stats['positivity_courant'], 2 * 0.01 * 8, rtol=5e-2)
    assert np.all((stats['rho_limited_fraction'] >= 0) & (stats['rho_limited_fraction'] <= 1))
    assert np.all(stats['rho_theta_min'] <= 1.0) and np.min(stats['rho_limited_min']) >= -1e-12

    # the step that is taken counts, not the cfg's (dt_type: cfl)
    model.set_timestep(0.1)
    with pytest.warns(UserWarning, match='exceeds the SSP coefficient'):
        assert model.limiter_diagnostics.courant_number() > 1.0
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        model.limiter_diagnostics.courant_number()


def test_small_densities_and_the_setup_line():
    """A nonzero density below 1000 widths gives a warning, zero ones do not; the setup line names the densities."""
    V = FunctionSpace(UnitSquareMesh(2, 2), 'DG', 1)
    state = {'a': Function(V).assign(1e-5), 'b': Function(V), 'c': Function(V).assign(1.0)}
    config = LimiterConfig(width=1e-6)
    with pytest.warns(UserWarning, match="'a'"):
        warn_small_densities(config, ['a'], state)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        warn_small_densities(config, ['b', 'c'], state)
    assert limiter_report(config, ['h', 'S']) == 'positivity limiter: h, S (bound bernstein)'
    assert limiter_report(config, []) == 'positivity limiter: off'
    chosen = config.resolve_flux(depth_limited=True)
    assert limiter_report(chosen, ['h', 'T'], ['T']) == 'positivity limiter: h, T (bound bernstein; flux consistent for T)'
