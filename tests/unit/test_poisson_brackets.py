"""Unit tests of the CF and LP Poisson brackets and vorticity diagnostics (TODO-diff-forms step 4).

The brackets are now written with the differential-forms operators. The tests check:

- the assembled right-hand side (as a vector over the mixed state space) equals frozen copies of
  the previous brackets (tests/legacy_operators.py) on random states, for both brackets,
  quadrilaterals and triangles, orders 1 and 2, and alpha_s = 0, 1, with a spatially varying
  Coriolis parameter and active and inactive densities;
- the brackets conserve energy exactly: testing with the functional derivatives gives zero;
- 1D/3D brackets raise until step 6, and their Coriolis term is dropped (with a warning);
- the CF and LP vorticity diagnostics equal the previous weak forms.
"""
from types import SimpleNamespace

import numpy as np
import pytest
from firedrake import (Function, MixedFunctionSpace, SpatialCoordinate, TestFunction, TestFunctions,
                       TrialFunction, assemble, inner, pi, sin, solve)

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


def make_parameters(dim=2, simplicial=False, order=2, alpha_s=1.0):
    """Mesh and spatial-discretization parameters of a small periodic mesh."""
    mesh_type = {1: 'line-periodic', 2: 'rectangle-periodic', 3: 'box-periodic'}[dim]
    return {'mesh': {'type': mesh_type, 'nx': 4, 'ny': 4, 'nz': 3, 'simplicial_cells': simplicial, 'dim': dim},
            'spatial-discretization': {'family': 'P-' if simplicial else 'Q', 'order': order, 'lump_mass': False,
                                       'alpha_s': alpha_s, 'upwind_v': True}}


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
def test_brackets_in_1d_and_3d_raise_and_drop_coriolis(bracket_name, dim):
    """1D/3D brackets are not enabled yet (step 6); they have no Coriolis term and warn about one."""
    bracket_cls = BRACKETS[bracket_name][0]
    bracket = bracket_cls(None, _adv_dens(bracket_name, dim), make_parameters(dim))
    assert not bracket.has_coriolis
    with pytest.warns(UserWarning):
        bracket.initialize({'coriolis': 1.0})
    bracket.initialize({'coriolis': 0.0})   # no warning for a zero Coriolis parameter
    bracket.initialize({})
    with pytest.raises(NotImplementedError):
        bracket.rhs({}, None, None, {})


def _adv_dens(bracket_name, dim):
    """Advected-density variables (h active, no tracers) in dim, without spaces."""
    cls = AdvDensVariables_CF if bracket_name == 'cf' else AdvDensVariables_LP
    variables = cls(None, ['h'], [], dim)
    variables.get_total_density_expr = lambda xvars: xvars['h']
    return variables


def test_upwind_v_false_still_raises():
    """The q-auxiliary-variable path of the CF bracket is still rejected by the constructor."""
    parameters = make_parameters(2)
    parameters['spatial-discretization']['upwind_v'] = False
    with pytest.raises(NotImplementedError):
        CurlForm_AdvectedQuantities_Bracket(None, ThermalShallowWaterVariables_CF(None, []), parameters)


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
