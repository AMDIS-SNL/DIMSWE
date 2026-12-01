"""Unit tests of the natural boundary conditions of the CF and LP models (TODO-diff-forms step 7).

- MetriplecticBCConfig / BoundaryData: cfg validation (faces, types, data modes, missing initial
  condition keys) and the natural-face measure.
- lie_derivative with a BoundaryTrace: for continuous fields with exact exterior data the weak
  form with boundary terms equals the strong Lie derivative, for every degree, dimension and 2D
  complex on bounded meshes; the boundary flux of a density is upwinded (interior value on outflow,
  data on inflow), and 0-forms get the inflow correction.
- Brackets on bounded meshes: the full CF/LP right-hand side equals its strong form for continuous
  fields with exact data; the rate of change of total mass is the boundary flux, which the
  statistics report as boundary_flux_<dens> (equal to round-off for general data); walls (data
  without normal velocity) conserve mass and energy exactly.
- Vorticity diagnostics with boundary terms equal the projection of curl v.
"""
from types import SimpleNamespace

import numpy as np
import pytest
from firedrake import (Constant, FacetNormal, Function, FunctionSpace, SpatialCoordinate, TestFunction,
                       TrialFunction, VectorFunctionSpace, as_vector, assemble, conditional, cos, cross, curl,
                       div, dot, dx, grad, gt, inner, lt, outer, pi, sin, solve)

from dimswe.boundary_conditions import get_boundary_registry, measure_for
from dimswe.dg_forms import BoundaryTrace
from dimswe.diagnostics import AdvDensDiagnostics_CF, AdvDensDiagnostics_LP
from dimswe.differential_forms import FormType, form_space, is_scalar_form, lie_derivative_expr
from dimswe.hamiltonians import ThermalShallowWater_Hamiltonian_CF, ThermalShallowWater_Hamiltonian_LP
from dimswe.meshes import get_mesh_and_spaces
from dimswe.metriplectic_bcs import BoundaryData, MetriplecticBCConfig, build_boundary_data
from dimswe.parameters import overall_solver_parameters
from dimswe.poisson_brackets import CurlForm_AdvectedQuantities_Bracket, LiePoisson_AdvectedQuantities_Bracket
from dimswe.statistics import AdvDensStatistics
from dimswe.transport_operators import TransportVelocity, lie_derivative
from dimswe.ufl_helpers import curl2D, rot2D
from dimswe.variables import AdvDensVariables_CF, AdvDensVariables_LP

BOUNDED_TYPES = {1: 'line', 2: 'rectangle', 3: 'box'}
FACES = {1: ['left', 'right'], 2: ['left', 'right', 'bottom', 'top'],
         3: ['left', 'right', 'bottom', 'top', 'back', 'front']}
DOMAIN = SimpleNamespace(Lx=1.0, Ly=0.8, Lz=0.6, xc=0.5, yc=0.4, zc=0.3)


def mesh_parameters(dim, simplicial, n=4, order=2, bcs='natural', **model):
    """Parameters of a bounded mesh with the given BC type on every face."""
    model_cfg = {'boundary_conditions': {face: bcs for face in FACES[dim]} if bcs else {}}
    model_cfg.update(model)
    return {'mesh': {'type': BOUNDED_TYPES[dim], 'nx': n, 'ny': n, 'nz': n, 'simplicial_cells': simplicial},
            'spatial-discretization': {'family': 'P-' if simplicial else 'Q', 'order': order, 'lump_mass': False,
                                       'alpha_s': 1.0, 'upwind_v': True},
            'model': model_cfg}


def bounded_mesh(dim, simplicial, **kwargs):
    """(parameters, mesh, spaces) of a bounded mesh (3D: tetrahedra, or extruded hexahedra)."""
    parameters = mesh_parameters(dim, simplicial, **kwargs)
    mesh, spaces = get_mesh_and_spaces(parameters, DOMAIN)
    return parameters, mesh, spaces


def all_faces_measure(mesh, dim):
    """Sum of the facet measures of every face of the bounded mesh."""
    registry = get_boundary_registry(mesh, BOUNDED_TYPES[dim])
    measure = None
    for face in registry.values():
        measure = measure_for(face) if measure is None else measure + measure_for(face)
    return measure


def smooth_field(mesh, dim, scalar, rng, shift=0.0, degree=2):
    """Smooth field interpolated into CG: a constant plus sine and cosine modes along each axis."""
    X = SpatialCoordinate(mesh)

    def component():
        coefficients = rng.uniform(-1.0, 1.0, size=(2, dim))
        value = float(rng.uniform(-1.0, 1.0)) + shift
        for i in range(dim):
            value = value + float(coefficients[0, i]) * sin(2 * pi * X[i]) + float(coefficients[1, i]) * cos(2 * pi * X[i])
        return value

    if scalar or dim == 1:
        return Function(FunctionSpace(mesh, 'CG', degree)).interpolate(component())
    return Function(VectorFunctionSpace(mesh, 'CG', degree)).interpolate(as_vector([component() for _ in range(dim)]))


def random_function(V, rng, shift=0.0, scale=1.0):
    """Function in V with degrees of freedom shift + scale * standard normal."""
    f = Function(V)
    f.dat.data[:] = shift + scale * rng.standard_normal(f.dat.data.shape)
    return f


# ---------------------------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------------------------

def variables_for(bracket, dim, spaces=None):
    """Advected-density variables with h, S active and a tracer T, and total density h."""
    cls = AdvDensVariables_CF if bracket == 'cf' else AdvDensVariables_LP
    variables = cls(spaces, ['h', 'S'], ['T'], dim)
    variables.get_total_density_expr = lambda xvars: xvars['h']
    return variables


def test_periodic_mesh_has_no_boundary_data():
    """Fully periodic meshes need no BC cfg and have no boundary data; a BC cfg there is an error."""
    parameters = {'mesh': {'type': 'rectangle-periodic', 'nx': 3, 'ny': 3, 'simplicial_cells': False},
                  'spatial-discretization': {'family': 'Q', 'order': 1, 'lump_mass': False}, 'model': {}}
    mesh, spaces = get_mesh_and_spaces(parameters, DOMAIN)
    variables = variables_for('lp', 2)
    config = MetriplecticBCConfig.from_parameters(parameters, mesh, variables)
    assert config.natural_faces == [] and config.natural_measure() is None
    assert build_boundary_data(parameters, mesh, None, variables, None) is None
    parameters['model']['boundary_conditions'] = {'left': 'natural'}
    with pytest.raises(ValueError):
        MetriplecticBCConfig.from_parameters(parameters, mesh, variables)


def test_bc_config_validation():
    """Missing faces, bad types and modes are ValueErrors; essential faces are rejected for LP (n-forms)
    and not implemented yet for CF (step 8)."""
    parameters, mesh, _ = bounded_mesh(2, False)
    for bracket in ('cf', 'lp'):
        config = MetriplecticBCConfig.from_parameters(parameters, mesh, variables_for(bracket, 2))
        assert [face.name for face in config.natural_faces] == FACES[2]
    missing = mesh_parameters(2, False)
    del missing['model']['boundary_conditions']['top']
    with pytest.raises(ValueError):
        MetriplecticBCConfig.from_parameters(missing, mesh, variables_for('lp', 2))
    bad_type = mesh_parameters(2, False, bcs='dirichlet')
    with pytest.raises(ValueError):
        MetriplecticBCConfig.from_parameters(bad_type, mesh, variables_for('lp', 2))
    bad_mode = mesh_parameters(2, False, boundary_data='exact')
    with pytest.raises(ValueError):
        MetriplecticBCConfig.from_parameters(bad_mode, mesh, variables_for('lp', 2))
    essential = mesh_parameters(2, False, bcs='essential')
    with pytest.raises(ValueError):
        MetriplecticBCConfig.from_parameters(essential, mesh, variables_for('lp', 2))
    with pytest.raises(NotImplementedError):
        MetriplecticBCConfig.from_parameters(essential, mesh, variables_for('cf', 2))


@pytest.mark.parametrize("dim, simplicial", [(1, False), (2, False), (2, True), (3, False), (3, True)])
def test_natural_measure_covers_the_boundary(dim, simplicial):
    """The natural-face measure integrates over the whole boundary of the box."""
    parameters, mesh, _ = bounded_mesh(dim, simplicial, n=3)
    config = MetriplecticBCConfig.from_parameters(parameters, mesh, variables_for('lp', dim))
    one = Function(FunctionSpace(mesh, 'DG', 0)).assign(1.0)
    lengths = [DOMAIN.Lx, DOMAIN.Ly, DOMAIN.Lz][:dim]
    expected = sum(2 * np.prod(lengths) / length for length in lengths)
    assert abs(assemble(one * config.natural_measure()) - expected) < 1e-10 * expected


def test_boundary_data_requires_initial_condition_keys():
    """With boundary_data: initial-condition every state variable must come from the initial condition."""
    parameters, mesh, spaces = bounded_mesh(2, False)
    variables = variables_for('lp', 2, spaces)
    config = MetriplecticBCConfig.from_parameters(parameters, mesh, variables)
    incomplete = SimpleNamespace(get_value=lambda mesh, t: {'h': 1.0, 'S': 1.0})
    with pytest.raises(ValueError):
        BoundaryData(config, incomplete, mesh, variables, None)
    homogeneous = MetriplecticBCConfig.from_parameters(mesh_parameters(2, False, boundary_data='homogeneous'), mesh, variables)
    BoundaryData(homogeneous, incomplete, mesh, variables, None)   # the interior state is used instead


# ---------------------------------------------------------------------------------------------
# lie_derivative with boundary terms
# ---------------------------------------------------------------------------------------------

KFORM_MESHES = [(1, None, False), (2, 'curl-div', False), (2, 'grad-curl', False), (2, 'curl-div', True),
                (2, 'grad-curl', True), (3, None, True), (3, None, False)]
KFORM_CASES = [(dim, cx, simplicial, k) for (dim, cx, simplicial) in KFORM_MESHES for k in range(dim + 1)]


def kform_id(case):
    """Readable pytest id of a (dim, complex, simplicial, k) case."""
    dim, cx, simplicial, k = case
    return str(dim) + "D" + ("-" + cx if cx else "") + ("-simplex" if simplicial else "") + "-k" + str(k)


@pytest.mark.parametrize("case", KFORM_CASES, ids=kform_id)
def test_kform_transport_with_exact_boundary_data_is_strong(case):
    """On a bounded mesh, with exterior data equal to the (continuous) field, weak = strong Lie derivative."""
    dim, cx, simplicial, k = case
    _, mesh, spaces = bounded_mesh(dim, simplicial, bcs=None)
    n = FacetNormal(mesh)
    rng = np.random.default_rng(100 + 10 * dim + k + (5 if cx == 'grad-curl' else 0))
    u = smooth_field(mesh, dim, False, rng)
    a = smooth_field(mesh, dim, is_scalar_form(k, dim), rng)
    ahat = random_function(form_space(spaces, k, dim, cx), rng)
    form = FormType(k, dim, 'S', cx)
    strong = assemble(inner(lie_derivative_expr(u, a, k, dim, cx), ahat) * dx)
    assert abs(strong) > 1e-3
    for exterior in (a, None):
        trace = BoundaryTrace(all_faces_measure(mesh, dim), u, exterior)
        for alpha_s in (0.0, 1.0):
            weak = assemble(lie_derivative(form, TransportVelocity.from_field(u), a, ahat, alpha_s, n,
                                           spaces.dx, spaces.dS, boundary=trace))
            assert abs(weak - strong) < 1e-9 * max(1.0, abs(strong)), (exterior is None, alpha_s, weak, strong)


def constant_velocity(mesh, dim):
    """DG0 velocity (1, 0.37, 0.21)[:dim] (a scalar in 1D): inflow on the low faces, outflow on the high ones."""
    values = (1.0, 0.37, 0.21)[:dim]
    if dim == 1:
        return Function(FunctionSpace(mesh, 'DG', 0)).assign(values[0])
    return Function(VectorFunctionSpace(mesh, 'DG', 0)).interpolate(as_vector(values))


@pytest.mark.parametrize("dim, simplicial", [(1, False), (2, False), (2, True), (3, True), (3, False)])
def test_density_boundary_flux_is_upwinded(dim, simplicial):
    """Tested with 1, the density transport is the boundary flux: interior value out, data in."""
    _, mesh, spaces = bounded_mesh(dim, simplicial, bcs=None)
    n = FacetNormal(mesh)
    rng = np.random.default_rng(200 + dim)
    u = constant_velocity(mesh, dim)
    a = random_function(spaces.DG, rng)
    a_ext = smooth_field(mesh, dim, True, rng)
    measure = all_faces_measure(mesh, dim)
    one = Function(spaces.DG).assign(1.0)
    weak = assemble(lie_derivative(FormType(dim, dim, 'S', 'curl-div'), TransportVelocity.from_field(u), a, one,
                                   1.0, n, spaces.dx, spaces.dS, boundary=BoundaryTrace(measure, u, a_ext)))
    un = u * n[0] if dim == 1 else dot(u, n)
    expected = assemble(conditional(gt(un, 0.0), a, a_ext) * un * measure)
    assert abs(expected) > 1e-6
    assert abs(weak - expected) < 1e-10 * max(1.0, abs(expected))


@pytest.mark.parametrize("dim, simplicial", [(1, False), (2, False), (3, True)])
def test_zero_form_inflow_correction(dim, simplicial):
    """0-forms get (a_ext - a)(u . n) ahat on the inflow facets and nothing on the outflow facets."""
    _, mesh, spaces = bounded_mesh(dim, simplicial, bcs=None)
    n = FacetNormal(mesh)
    rng = np.random.default_rng(300 + dim)
    u = constant_velocity(mesh, dim)
    a = random_function(spaces.CG, rng)
    a_ext = smooth_field(mesh, dim, True, rng)
    ahat = random_function(spaces.CG, rng)
    measure = all_faces_measure(mesh, dim)
    form = FormType(0, dim, 'S', 'curl-div')
    velocity = TransportVelocity.from_field(u)
    with_data = assemble(lie_derivative(form, velocity, a, ahat, 1.0, n, spaces.dx, spaces.dS,
                                        boundary=BoundaryTrace(measure, u, a_ext)))
    without = assemble(lie_derivative(form, velocity, a, ahat, 1.0, n, spaces.dx, spaces.dS))
    un = u * n[0] if dim == 1 else dot(u, n)
    expected = assemble(conditional(lt(un, 0.0), (a_ext - a) * un * ahat, 0.0) * measure)
    assert abs(expected) > 1e-6
    assert abs((with_data - without) - expected) < 1e-10 * max(1.0, abs(expected))


# ---------------------------------------------------------------------------------------------
# Brackets on bounded meshes
# ---------------------------------------------------------------------------------------------

BRACKET_MESHES = [(1, False), (2, False), (2, True), (3, False), (3, True)]
BRACKET_CASES = [(bracket, dim, simplicial) for bracket in ('cf', 'lp') for dim, simplicial in BRACKET_MESHES]


def bracket_id(case):
    """Readable pytest id of a (bracket, dim, simplicial) case."""
    bracket, dim, simplicial = case
    return bracket + "-" + str(dim) + "D" + ("-simplex" if simplicial else "")


def bracket_setup(bracket, dim, simplicial, initial_values, mode='initial-condition'):
    """Bracket, variables, Hamiltonian and boundary data on a bounded mesh with all faces natural.

    initial_values(mesh) returns the dict the fake initial condition provides.
    """
    parameters, mesh, spaces = bounded_mesh(dim, simplicial, boundary_data=mode)
    parameters['mesh']['dim'] = dim
    variables = variables_for(bracket, dim, spaces)
    hamiltonian_cls = ThermalShallowWater_Hamiltonian_CF if bracket == 'cf' else ThermalShallowWater_Hamiltonian_LP
    hamiltonian = hamiltonian_cls(variables, spaces)
    values = initial_values(mesh)
    initcond = SimpleNamespace(get_value=lambda mesh_, t: values)
    boundary = build_boundary_data(parameters, mesh, initcond, variables, hamiltonian)
    bracket_cls = CurlForm_AdvectedQuantities_Bracket if bracket == 'cf' else LiePoisson_AdvectedQuantities_Bracket
    bracket_obj = bracket_cls(spaces, variables, parameters, boundary=boundary)
    X = SpatialCoordinate(mesh)
    bracket_obj.initialize({'coriolis': 1.0 + 0.5 * sin(2 * pi * X[0])} if dim == 2 else {})
    return SimpleNamespace(parameters=parameters, mesh=mesh, spaces=spaces, variables=variables,
                           hamiltonian=hamiltonian, boundary=boundary, bracket=bracket_obj)


@pytest.mark.parametrize("case", BRACKET_CASES, ids=bracket_id)
def test_bracket_with_exact_boundary_data_is_strong(case):
    """Continuous fields with h = 1, exact data (exterior = interior) and consistent dH/dx: weak = strong.

    Tested with a continuous momentum test function and a continuous S test function:

    - momentum: CF (vhat, i_F(omega)) + 2D Coriolis + sum_a (vhat, a grad B_a); LP the strong
      momentum transport + 2D Coriolis + sum_a (mhat, a grad B_a) (the diamond terms carry no
      boundary term, like h grad B);
    - S: (Shat, div(S u_t)) with the transport velocity u_t = F / h (CF) or u (LP), whose weak
      form needs the boundary flux.
    """
    bracket, dim, simplicial = case
    rng = np.random.default_rng(400 + dim)
    holder = {}

    def initial_values(mesh):
        fields = {'h': Function(FunctionSpace(mesh, 'CG', 2)).assign(1.0)}
        for name in ('S', 'T'):
            fields[name] = smooth_field(mesh, dim, True, rng)
        fields['v' if bracket == 'cf' else 'm'] = smooth_field(mesh, dim, False, rng)
        holder.update(fields)
        return fields

    setup = bracket_setup(bracket, dim, simplicial, initial_values)
    mesh, variables = setup.mesh, setup.variables
    momentum = variables.momentum
    xvars = dict(holder)
    state = xvars[momentum.name]
    xvars[momentum.dfdx_name] = state              # F = h v = v (CF), u = m / h = m (LP)
    for name in ('B_h', 'B_S'):
        xvars[name] = smooth_field(mesh, dim, True, rng)
    mhat = smooth_field(mesh, dim, False, rng)
    Shat = smooth_field(mesh, dim, True, rng)
    xhats = {name: Function(V) for name, V in zip(variables.varlist, variables.spacelist)}
    xhats[momentum.name] = mhat
    xhats['S'] = Shat
    weak = assemble(setup.bracket.rhs(xvars, Constant(0.0), None, xhats))

    vel = xvars[momentum.dfdx_name]

    def gradient(f):
        """grad f (f' in 1D)."""
        return f.dx(0) if dim == 1 else grad(f)

    def divergence(w):
        """div w (w' in 1D)."""
        return w.dx(0) if dim == 1 else div(w)

    def pair(a, b):
        """a . b (a b in 1D)."""
        return a * b if dim == 1 else dot(a, b)

    strong = sum(assemble(pair(mhat, xvars[a] * gradient(xvars['B_' + a])) * dx) for a in ('h', 'S'))
    strong += assemble(Shat * divergence(xvars['S'] * vel) * dx)
    if bracket == 'cf':
        if dim == 2:
            strong += assemble((curl2D(state) + setup.bracket.coriolis) * dot(mhat, rot2D(vel)) * dx)
        elif dim == 3:
            strong += assemble(dot(mhat, cross(curl(state), vel)) * dx)
    else:
        if dim == 1:
            strong += assemble(mhat * ((state * vel).dx(0) + state * vel.dx(0)) * dx)
        else:
            strong += assemble(inner(mhat, div(outer(state, vel)) + dot(grad(vel).T, state)) * dx)
        if dim == 2:
            strong += assemble(setup.bracket.coriolis * dot(mhat, rot2D(vel)) * dx)
    assert abs(strong) > 1e-3
    assert abs(weak - strong) < 1e-9 * max(1.0, abs(strong)), (weak, strong)


def random_state(setup, rng):
    """Random DG/conforming interior state and functional derivatives (h near 1)."""
    variables = setup.variables
    xvars = {}
    for name, V in zip(variables.varlist, variables.spacelist):
        xvars[name] = random_function(V, rng, shift=1.0 if name == 'h' else 0.0, scale=0.1 if name == 'h' else 1.0)
    for name, V in zip(variables.dhdx_var_list, variables.dfdx_spacelist()):
        xvars[name] = random_function(V, rng)
    return xvars


@pytest.mark.parametrize("case", BRACKET_CASES, ids=bracket_id)
def test_mass_budget_is_the_boundary_flux(case):
    """d/dt int h = -(boundary flux of h), and the statistics report that flux as boundary_flux_h.

    The data are general (non-polynomial depth, so a rational boundary velocity, and upwind switches
    inside facets): the statistic is built from the brackets' own boundary terms and the natural
    measure has a fixed quadrature degree, so the two agree to round-off, not just to quadrature
    accuracy.
    """
    bracket, dim, simplicial = case
    rng = np.random.default_rng(500 + dim)
    X_shift = 2.0

    def initial_values(mesh):
        X = SpatialCoordinate(mesh)
        depth = X_shift + 0.3 * sin(2 * pi * X[0])          # a closed-form, non-polynomial depth
        velocity = smooth_field(mesh, dim, False, rng)
        fields = {'h': depth, 'S': smooth_field(mesh, dim, True, rng), 'T': smooth_field(mesh, dim, True, rng)}
        fields['v' if bracket == 'cf' else 'm'] = velocity if bracket == 'cf' else depth * velocity
        return fields

    setup = bracket_setup(bracket, dim, simplicial, initial_values)
    xvars = random_state(setup, rng)
    variables = setup.variables
    tests = {name: Function(V) for name, V in zip(variables.varlist, variables.spacelist)}
    tests['h'] = Function(setup.spaces.DG).assign(1.0)
    rate = assemble(setup.bracket.rhs(xvars, Constant(0.0), None, tests))   # = -d/dt int h
    statistics = AdvDensStatistics(setup.spaces, setup.hamiltonian, variables, None, 1,
                                   boundary=setup.boundary, alpha_s=1.0)
    statistics.create_statistics(xvars, Constant(0.0), None)
    statistics.compute_statistics(0, 0)
    flux = statistics.get_statistics()['boundary_flux_h'][0]
    assert abs(flux) > 1e-6
    assert abs(rate - flux) < 1e-10 * max(1.0, abs(flux)), (rate, flux)


@pytest.mark.parametrize("case", BRACKET_CASES, ids=bracket_id)
def test_walls_conserve_mass_and_energy(case):
    """Data without velocity make every face a wall: zero mass flux and exact energy conservation."""
    bracket, dim, simplicial = case
    rng = np.random.default_rng(600 + dim)

    def initial_values(mesh):
        zero_velocity = 0.0 if dim == 1 else as_vector([0.0] * dim)
        fields = {'h': smooth_field(mesh, dim, True, rng, shift=2.0), 'S': smooth_field(mesh, dim, True, rng),
                  'T': smooth_field(mesh, dim, True, rng)}
        fields['v' if bracket == 'cf' else 'm'] = zero_velocity
        return fields

    setup = bracket_setup(bracket, dim, simplicial, initial_values)
    xvars = random_state(setup, rng)
    variables = setup.variables
    momentum = variables.momentum
    mass_tests = {name: Function(V) for name, V in zip(variables.varlist, variables.spacelist)}
    mass_tests['h'] = Function(setup.spaces.DG).assign(1.0)
    energy_tests = {name: Function(V) for name, V in zip(variables.varlist, variables.spacelist)}
    energy_tests[momentum.name] = xvars[momentum.dfdx_name]
    for name, dfdx in zip(variables.advected_quantity_names, variables.dhdx_var_list[1:]):
        energy_tests[name] = xvars[dfdx]
    scale = abs(assemble(setup.bracket.rhs(xvars, Constant(0.0), None, {**energy_tests, momentum.name: xvars[momentum.name]})))
    assert scale > 1e-6
    assert abs(assemble(setup.bracket.rhs(xvars, Constant(0.0), None, mass_tests))) < 1e-12 * scale
    assert abs(assemble(setup.bracket.rhs(xvars, Constant(0.0), None, energy_tests))) < 1e-11 * scale


@pytest.mark.parametrize("bracket", ['cf', 'lp'])
@pytest.mark.parametrize("dim, simplicial", [(2, False), (2, True), (3, False), (3, True)])
def test_vorticity_diagnostics_with_boundary(bracket, dim, simplicial):
    """With exact data the weak vorticity (with its boundary term) is the projection of the curl of v."""
    rng = np.random.default_rng(700 + dim)
    holder = {}

    def initial_values(mesh):
        fields = {'h': Function(FunctionSpace(mesh, 'CG', 2)).assign(1.0), 'S': smooth_field(mesh, dim, True, rng),
                  'T': smooth_field(mesh, dim, True, rng)}
        fields['v' if bracket == 'cf' else 'm'] = smooth_field(mesh, dim, False, rng)
        holder.update(fields)
        return fields

    setup = bracket_setup(bracket, dim, simplicial, initial_values)
    diagnostics_cls = AdvDensDiagnostics_CF if bracket == 'cf' else AdvDensDiagnostics_LP
    diagnostics = diagnostics_cls(setup.spaces, setup.hamiltonian, setup.variables, None, dim, boundary=setup.boundary)
    X = SpatialCoordinate(setup.mesh)
    diagnostics.initialize({'coriolis': 0.0 * X[0]} if dim == 2 else {})
    xn = dict(holder)
    diagnostics.create_diagnostics(xn, Constant(0.0), None)
    diagnostics.compute_diagnostics()
    velocity = holder['v' if bracket == 'cf' else 'm']
    V = diagnostics.vars['zeta'].function_space()
    qhat, qtrial = TestFunction(V), TrialFunction(V)
    vorticity = curl2D(velocity) if dim == 2 else curl(velocity)
    reference = Function(V)
    solve(inner(qtrial, qhat) * dx == inner(vorticity, qhat) * dx, reference,
          solver_parameters=overall_solver_parameters['zetadiag'])
    size = assemble(inner(reference, reference) * dx)
    assert size > 1e-6
    error = assemble(inner(diagnostics.vars['zeta'] - reference, diagnostics.vars['zeta'] - reference) * dx)
    assert error < 1e-10 * size, (error, size)
