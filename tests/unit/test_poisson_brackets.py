"""Unit tests of the CF and LP Poisson brackets and vorticity diagnostics (TODO-diff-forms step 4).

The brackets are now written with the differential-forms operators. The tests check:

- the assembled right-hand side (as a vector over the mixed state space) equals frozen copies of
  the previous brackets (tests/legacy_operators.py) on random states, for both brackets,
  quadrilaterals and triangles, orders 1 and 2, and alpha_s = 0, 1, with a spatially varying
  Coriolis parameter and active and inactive densities;
- the brackets conserve energy exactly: testing with the functional derivatives gives zero;
- 1D/3D brackets have no Coriolis term (a nonzero one is dropped with a warning);
- in 1D, 2D and 3D (hexahedra and tetrahedra) the full CF/LP right-hand side equals its strong
  form for continuous fields, and the brackets conserve energy (TODO-diff-forms step 6);
- the CF and LP vorticity diagnostics equal the previous weak forms.
"""
from types import SimpleNamespace

import warnings
import numpy as np
import pytest
from firedrake import (Constant, Function, MixedFunctionSpace, SpatialCoordinate, TestFunction, TestFunctions,
                       TrialFunction, assemble, dx, inner, pi, sin, solve)

from dimswe.diagnostics import AdvDensDiagnostics_CF, AdvDensDiagnostics_LP
from dimswe.hamiltonians import ThermalShallowWater_Hamiltonian_CF, ThermalShallowWater_Hamiltonian_LP
from dimswe.meshes import get_mesh_and_spaces
from dimswe.poisson_brackets import CurlForm_AdvectedQuantities_Bracket, LiePoisson_AdvectedQuantities_Bracket
from dimswe.ufl_helpers import skewgrad
from dimswe.parameters import overall_solver_parameters
from dimswe.variables import (AdvDensVariables_CF, AdvDensVariables_LP, MoistThermalShallowWaterVariables_CF, MoistThermalShallowWaterVariables_LP,
                              ThermalShallowWaterVariables_CF, ThermalShallowWaterVariables_LP)
from tests.legacy_operators import legacy_cf_rhs, legacy_lp_rhs

BRACKETS = {'cf': (CurlForm_AdvectedQuantities_Bracket, MoistThermalShallowWaterVariables_CF, legacy_cf_rhs),
            'lp': (LiePoisson_AdvectedQuantities_Bracket, MoistThermalShallowWaterVariables_LP, legacy_lp_rhs)}
CASES = [(bracket, simplicial, order, alpha_s) for bracket in ('cf', 'lp') for simplicial in (False, True)
         for order in (1, 2) for alpha_s in (0.0, 1.0)]


def case_id(case):
    """Readable pytest id of a bracket case."""
    bracket, simplicial, order, alpha_s = case
    return bracket + "-" + ("tri" if simplicial else "quad") + "-order" + str(order) + "-alpha" + str(alpha_s)


def make_parameters(dim=2, simplicial=False, order=2, alpha_s=1.0, switch='sign', width=None):
    """Mesh and spatial-discretization parameters of a small periodic mesh.

    switch / width are spatial-discretization.upwind_switch / upwind_width; the default 'sign'
    matches the legacy brackets the tests compare with.
    """
    mesh_type = {1: 'line-periodic', 2: 'rectangle-periodic', 3: 'box-periodic'}[dim]
    return {'mesh': {'type': mesh_type, 'nx': 4, 'ny': 4, 'nz': 3, 'simplicial_cells': simplicial, 'dim': dim},
            'spatial-discretization': {'family': 'P-' if simplicial else 'Q', 'order': order, 'lump_mass': False,
                                       'alpha_s': alpha_s, 'upwind_v': True, 'positivity_limiter': {'densities': []},
                                       'upwind_switch': switch, 'upwind_width': width,
                                       # rhs alone holds the whole momentum equation only in F form (CF)
                                       'density_velocity': 'F', 'vorticity_velocity': 'F'}}


def random_function(V, rng, shift=0.0, scale=1.0):
    """Function in V with degrees of freedom shift + scale * standard normal."""
    f = Function(V)
    f.dat.data[:] = shift + scale * rng.standard_normal(f.dat.data.shape)
    return f


def flat(cofunction):
    """All entries of an assembled (possibly mixed) cofunction as one numpy array."""
    data = cofunction.dat.data_ro
    if isinstance(data, tuple):
        return np.concatenate([np.ravel(block) for block in data])
    return np.ravel(data)


def setup_bracket(bracket_name, simplicial, order, alpha_s, seed):
    """Bracket, variables, random state (with functional derivatives) and mixed test functions."""
    parameters = make_parameters(2, simplicial, order, alpha_s)
    domain = SimpleNamespace(Lx=1.0, Ly=1.0, Lz=1.0, xc=0.5, yc=0.5, zc=0.5)
    mesh, spaces = get_mesh_and_spaces(parameters, domain)
    bracket_cls, vars_cls, legacy = BRACKETS[bracket_name]
    variables = vars_cls(spaces, ['T1'])
    bracket = bracket_cls(spaces, variables, parameters)
    X = SpatialCoordinate(mesh)
    bracket.initialize({'coriolis': 1.0 + 0.5 * sin(2 * pi * X[0])})
    rng = np.random.default_rng(seed)
    xvars = {}
    for name, V in zip(variables.varlist, variables.spacelist):
        xvars[name] = random_function(V, rng, shift=1.0 if name == 'h' else 0.0, scale=0.1 if name == 'h' else 1.0)
    for name, V in zip(variables.dhdx_var_list, variables.dfdx_spacelist()):
        xvars[name] = random_function(V, rng)
    tests = TestFunctions(MixedFunctionSpace(variables.spacelist))
    xhats = dict(zip(variables.varlist, tests))
    return bracket, variables, xvars, xhats, legacy, spaces


@pytest.mark.parametrize("case", CASES, ids=case_id)
def test_bracket_matches_legacy(case):
    """The new CF/LP brackets assemble the same right-hand-side vector as the previous ones."""
    bracket_name, simplicial, order, alpha_s = case
    bracket, variables, xvars, xhats, legacy, spaces = setup_bracket(bracket_name, simplicial, order, alpha_s, 7 + order)
    new = flat(assemble(bracket.rhs(xvars, None, None, xhats)))
    old = flat(assemble(legacy(xvars, xhats, variables.advected_quantity_names, variables.dhdx_var_list[1:],
                               variables.inactive_advected_quantity_names, xvars['h'], bracket.coriolis,
                               alpha_s, spaces.n, spaces.order, spaces.dx, spaces.dS)))
    scale = np.max(np.abs(old))
    assert scale > 1e-6
    assert np.max(np.abs(new - old)) < 1e-12 * scale, np.max(np.abs(new - old)) / scale


@pytest.mark.parametrize("case", [c for c in CASES if c[3] == 1.0], ids=case_id)
def test_bracket_conserves_energy(case):
    """Testing the bracket with the functional derivatives (dH/dx for x, 0 for inactive) gives zero."""
    bracket_name, simplicial, order, alpha_s = case
    bracket, variables, xvars, xhats, _, spaces = setup_bracket(bracket_name, simplicial, order, alpha_s, 20 + order)
    energy_tests = {name: Function(V) for name, V in zip(variables.varlist, variables.spacelist)}
    momentum = variables.momentum
    energy_tests[momentum.name] = xvars[momentum.dfdx_name]
    for name, dfdx in zip(variables.advected_quantity_names, variables.dhdx_var_list[1:]):
        energy_tests[name] = xvars[dfdx]
    rate = assemble(bracket.rhs(xvars, None, None, energy_tests))
    # Size of the individual terms, to make the tolerance relative.
    scale = abs(assemble(bracket.rhs(xvars, None, None, {**energy_tests, momentum.name: xvars[momentum.name]})))
    assert scale > 1e-6
    assert abs(rate) < 1e-11 * scale, (rate, scale)


@pytest.mark.parametrize("bracket_name", ['cf', 'lp'])
@pytest.mark.parametrize("dim", [1, 3])
def test_brackets_in_1d_and_3d_drop_coriolis(bracket_name, dim):
    """1D/3D brackets have no Coriolis term, and warn when the initial condition gives a nonzero one."""
    bracket_cls = BRACKETS[bracket_name][0]
    bracket = bracket_cls(None, _adv_dens(bracket_name, dim), make_parameters(dim))
    assert not bracket.has_coriolis
    with pytest.warns(UserWarning):
        bracket.initialize({'coriolis': 1.0})
    bracket.initialize({'coriolis': 0.0})   # no warning for a zero Coriolis parameter
    bracket.initialize({})


def _adv_dens(bracket_name, dim):
    """Advected-density variables (h active, no tracers) in dim, without spaces."""
    cls = AdvDensVariables_CF if bracket_name == 'cf' else AdvDensVariables_LP
    variables = cls(None, ['h'], [], dim)
    variables.get_total_density_expr = lambda xvars: xvars['h']
    return variables


def test_upwind_v_false_has_q_aux_variable():
    """The q variant (upwind_v: false) is accepted, with the aux variable q in 2D and 3D only (step 8)."""
    for dim, expected in ((1, []), (2, ['q']), (3, ['q'])):
        parameters = make_parameters(dim)
        parameters['spatial-discretization']['upwind_v'] = False
        bracket = CurlForm_AdvectedQuantities_Bracket(None, ThermalShallowWaterVariables_CF(None, [], dim=dim), parameters)
        assert bracket.get_aux_vars_list() == expected


def test_cf_transports_with_the_recovered_velocity_by_default():
    """U is the default of both transport options, and the vorticity falls back to F in 1D and in the q variant."""
    for dim, upwind_v, vorticity in ((1, True, 'F'), (2, True, 'U'), (3, True, 'U'), (2, False, 'F'), (3, False, 'F')):
        parameters = make_parameters(dim)
        discretization = parameters['spatial-discretization']
        del discretization['density_velocity'], discretization['vorticity_velocity']
        discretization['upwind_v'] = upwind_v
        bracket = CurlForm_AdvectedQuantities_Bracket(None, ThermalShallowWaterVariables_CF(None, [], dim=dim), parameters)
        assert (bracket.density_velocity, bracket.vorticity_velocity) == ('U', vorticity), (dim, upwind_v)


@pytest.mark.parametrize("bracket_name", ['cf', 'lp'])
@pytest.mark.parametrize("simplicial", [False, True])
def test_vorticity_diagnostics_match_legacy(bracket_name, simplicial):
    """q, eta and zeta equal the previous weak forms (qhat, zeta) = -(skewgrad qhat, v) in 2D."""
    parameters = make_parameters(2, simplicial)
    domain = SimpleNamespace(Lx=1.0, Ly=1.0, Lz=1.0, xc=0.5, yc=0.5, zc=0.5)
    mesh, spaces = get_mesh_and_spaces(parameters, domain)
    if bracket_name == 'cf':
        variables = ThermalShallowWaterVariables_CF(spaces, [])
        hamiltonian = ThermalShallowWater_Hamiltonian_CF(variables, spaces)
        diagnostics = AdvDensDiagnostics_CF(spaces, hamiltonian, variables, None, 2)
    else:
        variables = ThermalShallowWaterVariables_LP(spaces, [])
        hamiltonian = ThermalShallowWater_Hamiltonian_LP(variables, spaces)
        diagnostics = AdvDensDiagnostics_LP(spaces, hamiltonian, variables, None, 2)
    X = SpatialCoordinate(mesh)
    diagnostics.initialize({'coriolis': 1.0 + 0.5 * sin(2 * pi * X[1]), 'bottom_topography': 0.0})
    rng = np.random.default_rng(5)
    xn = {}
    for name, V in zip(variables.varlist, variables.spacelist):
        xn[name] = random_function(V, rng, shift=1.0 if name == 'h' else 0.0, scale=0.1 if name == 'h' else 1.0)
    diagnostics.create_diagnostics(xn, None, None)
    diagnostics.compute_diagnostics()

    h = xn['h']
    v = xn['v'] if bracket_name == 'cf' else xn['m'] / h
    V = spaces.CG
    qhat, qtrial = TestFunction(V), TrialFunction(V)
    zeta_rhs = inner(-skewgrad(qhat), v) * spaces.dx
    eta_rhs = zeta_rhs + inner(qhat, diagnostics.coriolis) * spaces.dx
    expected = {'zeta': (inner(qhat, qtrial) * spaces.dx, zeta_rhs),
                'eta': (inner(qhat, qtrial) * spaces.dx, eta_rhs),
                'q': (inner(qhat, h * qtrial) * spaces.dx, eta_rhs)}
    for name, (a, L) in expected.items():
        # Same (iterative) solver as the diagnostics, so only the right-hand sides are compared.
        reference = Function(V)
        solve(a == L, reference, solver_parameters=overall_solver_parameters[name + 'diag'])
        error = assemble(inner(diagnostics.vars[name] - reference, diagnostics.vars[name] - reference) * spaces.dx)
        size = assemble(inner(reference, reference) * spaces.dx)
        assert size > 1e-8
        assert error < 1e-16 * size, (name, error, size)


# ---------------------------------------------------------------------------------------------
# Brackets with k-form advected quantities (TODO-diff-forms step 5)
# ---------------------------------------------------------------------------------------------

KFORM_QUANTITIES = [(0, 'curl-div'), (1, 'curl-div'), (1, 'grad-curl'), (2, 'curl-div')]


@pytest.mark.parametrize("bracket_name", ['cf', 'lp'])
@pytest.mark.parametrize("simplicial", [False, True])
@pytest.mark.parametrize("order", [1, 2])
def test_bracket_with_kform_quantities_conserves_energy(bracket_name, simplicial, order):
    """Active and inactive k-forms of every degree (both 2D complexes) keep the bracket energy-conserving.

    The variable set has the density h and, for every (k, complex), one active k-form w (with a
    functional derivative B_w, as from a Hamiltonian H = KE + 1/2 int |w|^2) and one inactive one.
    Testing the bracket with the functional derivatives must give zero.
    """
    from dimswe.differential_forms import FormType
    from dimswe.variables import CFVariablesBase, FormVariable, LPVariablesBase, advected_densities
    parameters = make_parameters(2, simplicial, order, 1.0)
    domain = SimpleNamespace(Lx=1.0, Ly=1.0, Lz=1.0, xc=0.5, yc=0.5, zc=0.5)
    mesh, spaces = get_mesh_and_spaces(parameters, domain)
    advected = advected_densities(2, ['h'], [])
    for k, cx in KFORM_QUANTITIES:
        tag = str(k) + cx[0]
        advected.append(FormVariable('w' + tag, FormType(k, 2, 'S', cx), 'active', 'B_w' + tag))
        advected.append(FormVariable('p' + tag, FormType(k, 2, 'S', cx), 'inactive'))
    base = CFVariablesBase if bracket_name == 'cf' else LPVariablesBase
    variables = base(spaces, 2, advected)
    variables.get_total_density_expr = lambda xvars: xvars['h']
    bracket = BRACKETS[bracket_name][0](spaces, variables, parameters)
    X = SpatialCoordinate(mesh)
    bracket.initialize({'coriolis': 1.0 + 0.5 * sin(2 * pi * X[0])})
    rng = np.random.default_rng(40 + order)
    xvars = {}
    for name, V in zip(variables.varlist, variables.spacelist):
        xvars[name] = random_function(V, rng, shift=1.0 if name == 'h' else 0.0, scale=0.1 if name == 'h' else 1.0)
    for name, V in zip(variables.dhdx_var_list, variables.dfdx_spacelist()):
        xvars[name] = random_function(V, rng)
    energy_tests = {name: Function(V) for name, V in zip(variables.varlist, variables.spacelist)}
    momentum = variables.momentum
    energy_tests[momentum.name] = xvars[momentum.dfdx_name]
    for name, dfdx in zip(variables.advected_quantity_names, variables.dhdx_var_list[1:]):
        energy_tests[name] = xvars[dfdx]
    rate = assemble(bracket.rhs(xvars, None, None, energy_tests))
    scale = abs(assemble(bracket.rhs(xvars, None, None, {**energy_tests, momentum.name: xvars[momentum.name]})))
    assert scale > 1e-6
    assert abs(rate) < 1e-11 * scale, (rate, scale)
    # The full right-hand side over the mixed space also assembles (every block has a test function).
    tests = dict(zip(variables.varlist, TestFunctions(MixedFunctionSpace(variables.spacelist))))
    assert np.all(np.isfinite(flat(assemble(bracket.rhs(xvars, None, None, tests)))))



# ---------------------------------------------------------------------------------------------
# 1D, 2D and 3D brackets (TODO-diff-forms step 6)
# ---------------------------------------------------------------------------------------------

# (dim, simplicial): intervals, quadrilaterals, triangles, extruded hexahedra, tetrahedra.
DIM_MESHES = [(1, False), (2, False), (2, True), (3, False), (3, True)]


def dim_mesh_id(case):
    """Readable pytest id of a (bracket, dim, simplicial) case."""
    bracket_name, dim, simplicial = case
    return bracket_name + "-" + str(dim) + "D" + ("-simplex" if simplicial else "")


DIM_CASES = [(bracket_name, dim, simplicial) for bracket_name in ('cf', 'lp') for dim, simplicial in DIM_MESHES]


def general_setup(bracket_name, dim, simplicial, order=2, switch='sign', width=None, weights=None):
    """Bracket with active densities h, S and an inactive tracer T in dim, on a periodic unit mesh (weights: alpha_... keys)."""
    parameters = make_parameters(dim, simplicial, order, 1.0, switch, width)
    parameters['spatial-discretization'].update(weights or {})
    domain = SimpleNamespace(Lx=1.0, Ly=1.0, Lz=1.0, xc=0.5, yc=0.5, zc=0.5)
    mesh, spaces = get_mesh_and_spaces(parameters, domain)
    cls = AdvDensVariables_CF if bracket_name == 'cf' else AdvDensVariables_LP
    variables = cls(spaces, ['h', 'S'], ['T'], dim)
    variables.get_total_density_expr = lambda xvars: xvars['h']
    bracket = BRACKETS[bracket_name][0](spaces, variables, parameters)
    X = SpatialCoordinate(mesh)
    bracket.initialize({'coriolis': 1.0 + 0.5 * sin(2 * pi * X[0])} if dim == 2 else {})
    return mesh, spaces, variables, bracket


def smooth_field(mesh, dim, scalar, rng, shift=0.0):
    """Periodic trigonometric field interpolated into CG2 (scalar, or a dim-vector; scalar in 1D).

    Every component is a random constant plus random sine and cosine modes along each axis. A single
    plane wave per component is not enough: the tests integrate triple products of such fields
    over the periodic box, which vanish unless the wavevectors cancel (in 3D they almost never do).
    """
    from firedrake import FunctionSpace, VectorFunctionSpace, as_vector, cos
    X = SpatialCoordinate(mesh)

    def component():
        coefficients = rng.uniform(-1.0, 1.0, size=(2, dim))
        value = float(rng.uniform(-1.0, 1.0))
        for i in range(dim):
            value = value + float(coefficients[0, i]) * sin(2 * pi * X[i]) + float(coefficients[1, i]) * cos(2 * pi * X[i])
        return value

    if scalar or dim == 1:
        return Function(FunctionSpace(mesh, 'CG', 2)).interpolate(component() + shift)
    return Function(VectorFunctionSpace(mesh, 'CG', 2)).interpolate(as_vector([component() for _ in range(dim)]))


@pytest.mark.parametrize("case", DIM_CASES, ids=dim_mesh_id)
def test_bracket_matches_strong_form_for_continuous_fields(case):
    """With continuous fields and h = 1, the bracket's momentum equation is the strong one.

    The momentum test function is a continuous vector field (the other tests are zero), so every
    facet term is consistent and the weak form must equal, to round-off,

    - CF: (vhat, i_F(omega)) + 2D (vhat, f rot F) - sum_a (B_a, div(a vhat)), with omega = curl2D v
      (2D), curl v (3D), and no vorticity in 1D;
    - LP: (mhat, div(m (x) u) + grad(u)^T m) + 2D (mhat, h f rot u) - sum_a (B_a, div(a mhat)).

    This checks the 1D and 3D brackets, including the sign of the 3D vorticity term.
    """
    from firedrake import FunctionSpace, cross, curl, div, dot, grad, outer
    from dimswe.ufl_helpers import curl2D, rot2D
    bracket_name, dim, simplicial = case
    mesh, spaces, variables, bracket = general_setup(bracket_name, dim, simplicial)
    rng = np.random.default_rng(60 + dim)
    xvars = {'h': Function(FunctionSpace(mesh, 'CG', 2)).assign(1.0)}
    for name in ('S', 'T', 'B_h', 'B_S'):
        xvars[name] = smooth_field(mesh, dim, True, rng)
    momentum = variables.momentum
    xvars[momentum.name] = smooth_field(mesh, dim, False, rng)
    xvars[momentum.dfdx_name] = smooth_field(mesh, dim, False, rng)
    mhat = smooth_field(mesh, dim, False, rng)
    xhats = {name: Function(V) for name, V in zip(variables.varlist, variables.spacelist)}
    xhats[momentum.name] = mhat
    weak = assemble(bracket.rhs(xvars, None, None, xhats))

    vel = xvars[momentum.dfdx_name]          # F (CF) or u (LP)
    state = xvars[momentum.name]             # v (CF) or m (LP)

    def divergence(w):
        """div w, or w' in 1D."""
        return w.dx(0) if dim == 1 else div(w)

    diamond = sum(assemble(xvars['B_' + a] * divergence(xvars[a] * mhat) * dx) for a in ('h', 'S'))
    if bracket_name == 'cf':
        strong = -diamond
        if dim == 2:
            strong += assemble(curl2D(state) * dot(mhat, rot2D(vel)) * dx)
            strong += assemble(bracket.coriolis * dot(mhat, rot2D(vel)) * dx)
        elif dim == 3:
            strong += assemble(dot(mhat, cross(curl(state), vel)) * dx)
    else:
        if dim == 1:
            strong = assemble(mhat * ((state * vel).dx(0) + state * vel.dx(0)) * dx) - diamond
        else:
            strong = assemble(inner(mhat, div(outer(state, vel)) + dot(grad(vel).T, state)) * dx) - diamond
        if dim == 2:
            strong += assemble(bracket.coriolis * dot(mhat, rot2D(vel)) * dx)
    assert abs(strong) > 1e-3
    assert abs(weak - strong) < 1e-9 * max(1.0, abs(strong)), (weak, strong)


@pytest.mark.parametrize("case", DIM_CASES, ids=dim_mesh_id)
def test_bracket_conserves_energy_in_every_dimension(case):
    """Testing the bracket with the functional derivatives gives zero in 1D, 2D and 3D (random DG fields)."""
    bracket_name, dim, simplicial = case
    mesh, spaces, variables, bracket = general_setup(bracket_name, dim, simplicial, order=2)
    rng = np.random.default_rng(70 + dim)
    xvars = {}
    for name, V in zip(variables.varlist, variables.spacelist):
        xvars[name] = random_function(V, rng, shift=1.0 if name == 'h' else 0.0, scale=0.1 if name == 'h' else 1.0)
    for name, V in zip(variables.dhdx_var_list, variables.dfdx_spacelist()):
        xvars[name] = random_function(V, rng)
    energy_tests = {name: Function(V) for name, V in zip(variables.varlist, variables.spacelist)}
    momentum = variables.momentum
    energy_tests[momentum.name] = xvars[momentum.dfdx_name]
    for name, dfdx in zip(variables.advected_quantity_names, variables.dhdx_var_list[1:]):
        energy_tests[name] = xvars[dfdx]
    rate = assemble(bracket.rhs(xvars, None, None, energy_tests))
    scale = abs(assemble(bracket.rhs(xvars, None, None, {**energy_tests, momentum.name: xvars[momentum.name]})))
    assert scale > 1e-6
    assert abs(rate) < 1e-11 * scale, (rate, scale)
    tests = dict(zip(variables.varlist, TestFunctions(MixedFunctionSpace(variables.spacelist))))
    assert np.all(np.isfinite(flat(assemble(bracket.rhs(xvars, None, None, tests)))))


@pytest.mark.parametrize("bracket_name", ['cf', 'lp'])
@pytest.mark.parametrize("simplicial", [False, True])
def test_3d_vorticity_diagnostics(bracket_name, simplicial):
    """In 3D zeta is the Hcurl projection of curl v (positive sign) and eta = zeta (no Coriolis)."""
    from firedrake import FunctionSpace, curl
    mesh, spaces, variables, _ = general_setup(bracket_name, 3, simplicial)
    hamiltonian_cls = ThermalShallowWater_Hamiltonian_CF if bracket_name == 'cf' else ThermalShallowWater_Hamiltonian_LP
    hamiltonian = hamiltonian_cls(variables, spaces)
    diagnostics_cls = AdvDensDiagnostics_CF if bracket_name == 'cf' else AdvDensDiagnostics_LP
    diagnostics = diagnostics_cls(spaces, hamiltonian, variables, None, 3)
    assert 'coriolis' not in diagnostics.get_diagnostics_list()
    diagnostics.initialize({})
    rng = np.random.default_rng(80)
    xn = {name: Function(V) for name, V in zip(variables.varlist, variables.spacelist)}
    xn['h'].assign(1.0)
    velocity = smooth_field(mesh, 3, False, rng)
    xn[variables.momentum.name] = velocity          # v (CF) or m = h v with h = 1 (LP)
    diagnostics.create_diagnostics(xn, None, None)
    diagnostics.compute_diagnostics()
    V = diagnostics.vars['zeta'].function_space()
    qhat, qtrial = TestFunction(V), TrialFunction(V)
    reference = Function(V)
    solve(inner(qtrial, qhat) * dx == inner(curl(velocity), qhat) * dx, reference,
          solver_parameters=overall_solver_parameters['zetadiag'])
    size = assemble(inner(reference, reference) * dx)
    assert size > 1e-6
    for name in ('zeta', 'eta', 'q'):
        error = assemble(inner(diagnostics.vars[name] - reference, diagnostics.vars[name] - reference) * dx)
        assert error < 1e-10 * size, (name, error, size)


# ---------------------------------------------------------------------------------------------
# Smooth upwind switches (spatial-discretization.upwind_switch)
# ---------------------------------------------------------------------------------------------

SWITCH_CASES = [(bracket_name, dim, simplicial, switch) for bracket_name in ('cf', 'lp')
                for dim, simplicial in [(1, False), (2, False), (2, True), (3, True)] for switch in ('tanh', 'algebraic')]


def switch_id(case):
    """Readable pytest id of a (bracket, dim, simplicial, switch) case."""
    bracket_name, dim, simplicial, switch = case
    return dim_mesh_id((bracket_name, dim, simplicial)) + "-" + switch


@pytest.mark.parametrize("case", SWITCH_CASES, ids=switch_id)
def test_smooth_switch_conserves_mass_and_energy(case):
    """With a smooth upwind switch the brackets still conserve mass and energy exactly (random DG fields).

    The width 0.5 is of the order of the random velocities, so the switch is far from sign on many
    facets: conservation must not rely on alpha being +-alpha_s.
    """
    bracket_name, dim, simplicial, switch = case
    mesh, spaces, variables, bracket = general_setup(bracket_name, dim, simplicial, order=2, switch=switch, width=0.5)
    assert bracket.alpha_s.kind == switch
    rng = np.random.default_rng(90 + dim)
    xvars = {}
    for name, V in zip(variables.varlist, variables.spacelist):
        xvars[name] = random_function(V, rng, shift=1.0 if name == 'h' else 0.0, scale=0.1 if name == 'h' else 1.0)
    for name, V in zip(variables.dhdx_var_list, variables.dfdx_spacelist()):
        xvars[name] = random_function(V, rng)
    momentum = variables.momentum
    energy_tests = {name: Function(V) for name, V in zip(variables.varlist, variables.spacelist)}
    energy_tests[momentum.name] = xvars[momentum.dfdx_name]
    for name, dfdx in zip(variables.advected_quantity_names, variables.dhdx_var_list[1:]):
        energy_tests[name] = xvars[dfdx]
    mass_tests = {name: Function(V) for name, V in zip(variables.varlist, variables.spacelist)}
    mass_tests['h'] = Function(spaces.DG).assign(1.0)
    scale = abs(assemble(bracket.rhs(xvars, None, None, {**energy_tests, momentum.name: xvars[momentum.name]})))
    assert scale > 1e-6
    assert abs(assemble(bracket.rhs(xvars, None, None, energy_tests))) < 1e-11 * scale
    assert abs(assemble(bracket.rhs(xvars, None, None, mass_tests))) < 1e-12 * scale


# ---------------------------------------------------------------------------------------------
# Separate upwinding weights of the densities and the velocity (alpha_density, alpha_velocity)
# ---------------------------------------------------------------------------------------------

def random_state(variables, rng):
    """Random state and functional derivatives, with a positive depth."""
    names = [*zip(variables.varlist, variables.spacelist), *zip(variables.dhdx_var_list, variables.dfdx_spacelist())]
    return {name: random_function(V, rng, shift=1.0 if name == 'h' else 0.0, scale=0.1 if name == 'h' else 1.0) for name, V in names}


@pytest.mark.parametrize('weights', [(0.0, 1.0), (1.0, 0.0), (0.3, 0.8)], ids=lambda w: f'density{w[0]}-velocity{w[1]}')
@pytest.mark.parametrize('bracket_name, dim', [('cf', 2), ('lp', 1), ('lp', 2)])
def test_separate_weights_conserve_mass_and_energy(bracket_name, dim, weights):
    """Energy and mass are conserved for any pair of weights, and each weight changes the tendency."""
    given = dict(zip(('alpha_density', 'alpha_velocity'), weights))
    _, spaces, variables, bracket = general_setup(bracket_name, dim, False, switch='tanh', width=0.5, weights=given)
    xvars = random_state(variables, np.random.default_rng(120 + dim))
    momentum = variables.momentum
    zero = {name: Function(V) for name, V in zip(variables.varlist, variables.spacelist)}
    energy_tests = {**zero, momentum.name: xvars[momentum.dfdx_name],
                    **{name: xvars[dfdx] for name, dfdx in zip(variables.advected_quantity_names, variables.dhdx_var_list[1:])}}
    scale = abs(assemble(bracket.rhs(xvars, None, None, {**energy_tests, momentum.name: xvars[momentum.name]})))
    assert abs(assemble(bracket.rhs(xvars, None, None, energy_tests))) < 1e-11 * scale
    assert abs(assemble(bracket.rhs(xvars, None, None, {**zero, 'h': Function(spaces.DG).assign(1.0)}))) < 1e-12 * scale
    probe = {name: random_function(V, np.random.default_rng(5)) for name, V in zip(variables.varlist, variables.spacelist)}
    rate = assemble(bracket.rhs(xvars, None, None, probe))
    for other in ({'alpha_density': weights[1]}, {'alpha_velocity': weights[0]}):
        changed = general_setup(bracket_name, dim, False, switch='tanh', width=0.5, weights={**given, **other})
        # the same mesh is needed to compare: only the switches are taken over
        alpha_s, velocity_switch = bracket.alpha_s, bracket.velocity_switch
        bracket.alpha_s, bracket.velocity_switch = changed[3].alpha_s, changed[3].velocity_switch
        assert abs(assemble(bracket.rhs(xvars, None, None, probe)) - rate) > 1e-6 * scale, other
        bracket.alpha_s, bracket.velocity_switch = alpha_s, velocity_switch


def test_whole_momentum_weight_conserves_energy_and_is_checked():
    """alpha_m: energy is conserved, equal weights are the default scheme; it excludes alpha_velocity and is for LP only."""
    rates = {}
    for name, given in (('default', {}), ('equal', {'alpha_m': 1.0}), ('whole', {'alpha_m': 0.3}), ('split', {'alpha_velocity': 0.3})):
        _, _, variables, bracket = general_setup('lp', 2, False, switch='tanh', width=0.5, weights=given)
        xvars = random_state(variables, np.random.default_rng(140))
        zero = {key: Function(V) for key, V in zip(variables.varlist, variables.spacelist)}
        energy_tests = {**zero, 'm': xvars['u'], **{key: xvars[dfdx] for key, dfdx in zip(variables.advected_quantity_names, variables.dhdx_var_list[1:])}}
        rates[name] = assemble(bracket.rhs(xvars, None, None, {**energy_tests, 'm': xvars['m']}))
        assert abs(assemble(bracket.rhs(xvars, None, None, energy_tests))) < 1e-11 * abs(rates[name]), name
    assert np.isclose(rates['equal'], rates['default'], rtol=1e-13)
    assert abs(rates['whole'] - rates['default']) > 1e-6 and abs(rates['whole'] - rates['split']) > 1e-6
    with pytest.raises(ValueError, match='not both'):
        general_setup('lp', 2, False, weights={'alpha_m': 1.0, 'alpha_velocity': 1.0})
    with pytest.raises(ValueError, match='option of the LP bracket'):
        general_setup('cf', 2, False, weights={'alpha_m': 1.0})


@pytest.mark.parametrize('dim', [1, 2])
@pytest.mark.parametrize('momentum_weight, uniform', [({'alpha_velocity': 1.0}, True), ({'alpha_m': 0.2}, True), ({'alpha_m': 1.0}, False)],
                         ids=['split', 'whole-equal', 'whole-different'])
def test_uniform_velocity_stays_uniform_on_lp(dim, momentum_weight, uniform):
    """For m = h U with constant U the momentum tendency is U times that of h, also with different weights.

    Without the split of the momentum's jump (dimswe.dg_forms.product_trace), so with alpha_m, this holds for equal weights only.
    """
    weights = {'alpha_density': 0.2, **momentum_weight}
    _, spaces, variables, bracket = general_setup('lp', dim, False, switch='tanh', width=0.5, weights=weights)
    rng = np.random.default_rng(130 + dim)
    xvars = random_state(variables, rng)
    flow = [0.7, -0.4][:dim]
    U = Constant(flow[0]) if dim == 1 else Constant(flow)
    bracket.coriolis = Constant(0.0)
    for name in ('m', 'u'):
        xvars[name].interpolate(xvars['h'] * U if name == 'm' else U)
    for name in variables.dhdx_var_list[1:]:
        xvars[name].assign(0.0)   # no pressure force
    zero = {name: Function(V) for name, V in zip(variables.varlist, variables.spacelist)}
    mtest = random_function(xvars['m'].function_space(), rng)
    htest = Function(spaces.DG).interpolate(mtest * U if dim == 1 else inner(mtest, U))
    momentum_rate = assemble(bracket.rhs(xvars, None, None, {**zero, 'm': mtest}))
    mass_rate = assemble(bracket.rhs(xvars, None, None, {**zero, 'h': htest}))
    assert abs(mass_rate) > 1e-4
    difference = abs(momentum_rate - mass_rate)
    assert (difference < 1e-11 * max(1.0, abs(mass_rate))) if uniform else (difference > 1e-5), (momentum_rate, mass_rate)


def test_product_trace_with_equal_weights_is_the_upwind_trace():
    """[h u] = {u} [h] + {h} [u] exactly, so equal weights change nothing; a constant ratio gives ratio times the depth's trace."""
    from dimswe.dg_forms import exterior_product_trace
    m, m_out, h, h_out = 0.7, -0.4, 1.3, 0.6
    for alpha in (-1.0, 0.0, 0.3, 1.0):
        upwind = 0.5 * ((1 + alpha) * m + (1 - alpha) * m_out)
        assert np.isclose(exterior_product_trace(m, m_out, h, h_out, alpha, alpha), upwind, rtol=1e-14, atol=1e-15)
        depth = 0.5 * ((1 + alpha) * h + (1 - alpha) * h_out)
        assert np.isclose(exterior_product_trace(0.9 * h, 0.9 * h_out, h, h_out, alpha, 0.55), 0.9 * depth, rtol=1e-14)


def test_separate_weights_default_to_alpha_s_and_are_checked():
    """Unset weights are alpha_s; values outside [0, 1] raise; a tracer limited with flux: llf warns if the depth is centred."""
    from dimswe.dg_forms import shallow_water_upwind_switch
    parameters = {'spatial-discretization': {'alpha_s': 0.4, 'alpha_density': None}}
    for key in ('alpha_density', 'alpha_velocity', 'alpha_m'):
        assert shallow_water_upwind_switch(parameters, key) == shallow_water_upwind_switch(parameters)
        for value in (-0.1, 1.5, True, 'full'):
            with pytest.raises(ValueError, match=key):
                shallow_water_upwind_switch({'spatial-discretization': {'alpha_s': 1.0, key: value}}, key)
    variables = AdvDensVariables_LP(None, ['h', 'S'], ['T'], 2)
    variables.get_total_density_expr = lambda xvars: xvars['h']
    parameters = make_parameters(2)
    parameters['spatial-discretization'].update({'alpha_density': 0.0, 'positivity_limiter': {'flux': 'llf'}})
    with pytest.warns(UserWarning, match='constant mixing ratio'):
        LiePoisson_AdvectedQuantities_Bracket(None, variables, parameters)
    parameters['spatial-discretization']['positivity_limiter'] = {}   # the default flux is consistent with the depth
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        LiePoisson_AdvectedQuantities_Bracket(None, variables, parameters)


def test_smooth_switch_differs_from_sign_and_converges():
    """The tanh bracket differs from the sign bracket for a finite width, and converges to it as the width -> 0."""
    def rhs_vector(switch, width):
        _, spaces, variables, bracket = general_setup('lp', 2, True, order=1, switch=switch, width=width)
        rng = np.random.default_rng(95)
        xvars = {}
        for name, V in zip(variables.varlist, variables.spacelist):
            xvars[name] = random_function(V, rng, shift=1.0 if name == 'h' else 0.0, scale=0.1 if name == 'h' else 1.0)
        for name, V in zip(variables.dhdx_var_list, variables.dfdx_spacelist()):
            xvars[name] = random_function(V, rng)
        tests = dict(zip(variables.varlist, TestFunctions(MixedFunctionSpace(variables.spacelist))))
        return flat(assemble(bracket.rhs(xvars, None, None, tests)))

    reference = rhs_vector('sign', None)
    scale = np.max(np.abs(reference))
    differences = [np.max(np.abs(rhs_vector('tanh', width) - reference)) for width in (1.0, 1e-6)]
    assert differences[0] > 1e-3 * scale
    # random velocities have |u . n| far above 1e-6 on (almost) every facet
    assert differences[1] < 1e-6 * scale
