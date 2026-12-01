"""Unit tests of FormVariable / FormVariableSet and the CF and LP variable sets (TODO-diff-forms step 3).

The CF and LP variable sets are now built from differential forms. These tests pin every list the
rest of the code reads (varlist, spacelist, dhdx/dsdx names, density and advected-quantity lists)
to the values of the previous hand-written classes, written out below for 1D, 2D and 3D. Most
tests use a stand-in spaces object (strings instead of Firedrake spaces), so they do not build
meshes; one test checks the spaces of a real DeRhamComplex and that the mixed spaces build.
"""
from types import SimpleNamespace

import pytest
from firedrake import MixedFunctionSpace

from dimswe.differential_forms import FormType
from dimswe.hamiltonians import Hamiltonian_Base
from dimswe.meshes import get_mesh_and_spaces
from dimswe.variables import (AdvDensVariables_CF, AdvDensVariables_LP, FormVariable, FormVariableSet,
                              MoistThermalShallowWaterVariables_CF, MoistThermalShallowWaterVariables_LP,
                              ThermalShallowWaterVariables_CF, ThermalShallowWaterVariables_CF_H1,
                              ThermalShallowWaterVariables_LP, advected_densities)

# Stand-in for a DeRhamComplex: the variable sets only read these attributes.
FAKE_SPACES = SimpleNamespace(CG='CG', Hcurl='Hcurl', Hdiv='Hdiv', DG='DG', CGV='CGV', DGV='DGV')

# Space of the CF velocity before step 3: get_diff_form_space('S', dim - 1, dim, nm1=True).
OLD_CF_VELOCITY_SPACE = {1: 'CG', 2: 'Hdiv', 3: 'Hdiv'}


def expected_lists(bracket, dim, active, inactive):
    """The lists of the previous AdvDensVariables_CF / _LP classes for the given densities."""
    momentum, dfdx, dsdx, bundle, degree, space = {
        'cf': ('v', 'F', 'dSdv', 'S', dim - 1, OLD_CF_VELOCITY_SPACE[dim]),
        'lp': ('m', 'u', 'dSdm', 'CV', dim, 'DGV')}[bracket]
    densities = active + inactive
    return {
        'varlist': [momentum] + densities,
        'spacelist': [space] + ['DG'] * len(densities),
        'dhdx_var_list': [dfdx] + ['B_' + name for name in active],
        'dsdx_var_list': [dsdx] + ['dSd' + name for name in active],
        'bundlelist': [bundle] + ['S'] * len(densities),
        'degreelist': [degree] + [dim] * len(densities),
        'density_names': densities,
        'advected_quantity_names': active,
        'advected_quantity_bundles': ['S'] * len(active),
        'advected_quantity_degrees': [dim] * len(active),
        'inactive_advected_quantity_names': inactive,
        'inactive_advected_quantity_bundles': ['S'] * len(inactive),
        'inactive_advected_quantity_degrees': [dim] * len(inactive),
    }


def assert_lists(variables, expected):
    """Every expected list equals the corresponding attribute of the variable set."""
    for key, value in expected.items():
        assert getattr(variables, key) == value, key
    assert variables.get_varlist() == expected['varlist']
    assert variables.get_dhdx_var_list() == expected['dhdx_var_list']
    if 'spacelist' in expected:
        assert variables.get_spacelist() == expected['spacelist']


# ---------------------------------------------------------------------------------------------
# The CF and LP variable sets reproduce the previous classes
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("bracket", ['cf', 'lp'])
@pytest.mark.parametrize("active, inactive", [(['h', 'S'], []), (['h', 'S'], ['T1', 'T2']), (['rho'], ['Q'])])
def test_adv_dens_variables_match_previous_classes(bracket, dim, active, inactive):
    """AdvDensVariables_CF/_LP give the same lists and spaces as before, in 1D, 2D and 3D."""
    cls = AdvDensVariables_CF if bracket == 'cf' else AdvDensVariables_LP
    variables = cls(FAKE_SPACES, active, inactive, dim)
    assert_lists(variables, expected_lists(bracket, dim, active, inactive))
    assert variables.dim == dim and variables.spaces is FAKE_SPACES


@pytest.mark.parametrize("bracket", ['cf', 'lp'])
@pytest.mark.parametrize("moist", [False, True])
def test_shallow_water_variables_match_previous_classes(bracket, moist):
    """The (moist) thermal shallow-water variable sets keep their names, order, spaces and entropy."""
    classes = {('cf', False): ThermalShallowWaterVariables_CF, ('cf', True): MoistThermalShallowWaterVariables_CF,
               ('lp', False): ThermalShallowWaterVariables_LP, ('lp', True): MoistThermalShallowWaterVariables_LP}
    variables = classes[(bracket, moist)](FAKE_SPACES, ['T1'])
    inactive = ['T1'] + (['Qv', 'Qc', 'Qr'] if moist else [])
    assert_lists(variables, expected_lists(bracket, 2, ['h', 'S'], inactive))
    assert variables.entropy_name == 'S'
    state = {'h': 'depth', 'S': 'buoyancy'}
    assert variables.get_total_density_expr(state) == 'depth'


@pytest.mark.parametrize("bracket", ['cf', 'lp'])
def test_variables_without_spaces(bracket):
    """With spaces = None (symbolic tracing) the name lists exist and spacelist is not set, as before."""
    cls = ThermalShallowWaterVariables_CF if bracket == 'cf' else ThermalShallowWaterVariables_LP
    variables = cls(None, [])
    expected = expected_lists(bracket, 2, ['h', 'S'], [])
    del expected['spacelist']
    assert_lists(variables, expected)
    assert not hasattr(variables, 'spacelist')


@pytest.mark.parametrize("bracket", ['cf', 'lp'])
def test_dfdx_spaces(bracket):
    """dfdx_spacelist is the space of each dH/dx variable; the Hamiltonian uses it."""
    cls = ThermalShallowWaterVariables_CF if bracket == 'cf' else ThermalShallowWaterVariables_LP
    variables = cls(FAKE_SPACES, ['T1'])
    expected = ['Hdiv' if bracket == 'cf' else 'DGV', 'DG', 'DG']
    assert variables.dfdx_spacelist() == expected
    # Same as the previous slicing of the first len(dhdx_var_list) spaces.
    assert variables.dfdx_spacelist() == variables.get_spacelist()[:len(variables.dhdx_var_list)]
    hamiltonian = Hamiltonian_Base(variables, FAKE_SPACES)
    assert hamiltonian.get_spacelist() == expected
    assert hamiltonian.get_aux_vars_list() == variables.dhdx_var_list


def test_h1_variables_unchanged():
    """The H1 variables are not FormVariableSets and keep their lists; the Hamiltonian slices them."""
    variables = ThermalShallowWaterVariables_CF_H1(FAKE_SPACES, ['T1'])
    assert not isinstance(variables, FormVariableSet)
    assert variables.varlist == ['v', 'h', 'S', 'T1']
    assert variables.spacelist == ['CGV', 'CG', 'CG', 'CG']
    assert variables.dhdx_var_list == ['F', 'B_h', 'B_S']
    assert Hamiltonian_Base(variables, FAKE_SPACES).get_spacelist() == ['CGV', 'CG', 'CG']


@pytest.mark.parametrize("bracket", ['cf', 'lp'])
def test_real_spaces_and_mixed_space(bracket):
    """On a real 2D DeRhamComplex the spaces are the complex's own objects and the mixed spaces build."""
    parameters = {'mesh': {'type': 'rectangle-periodic', 'nx': 3, 'ny': 3, 'simplicial_cells': False},
                  'spatial-discretization': {'family': 'Q', 'order': 2, 'lump_mass': False}}
    domain = SimpleNamespace(Lx=1.0, Ly=1.0, Lz=1.0, xc=0.5, yc=0.5, zc=0.5)
    _, spaces = get_mesh_and_spaces(parameters, domain)
    cls = MoistThermalShallowWaterVariables_CF if bracket == 'cf' else MoistThermalShallowWaterVariables_LP
    variables = cls(spaces, [])
    first = spaces.Hdiv if bracket == 'cf' else spaces.DGV
    assert variables.spacelist[0] is first
    assert all(V is spaces.DG for V in variables.spacelist[1:])
    MixedFunctionSpace(variables.spacelist)
    MixedFunctionSpace(variables.dfdx_spacelist())


# ---------------------------------------------------------------------------------------------
# FormVariable and FormVariableSet
# ---------------------------------------------------------------------------------------------

DENSITY_2D = FormType(2, 2, 'S', 'curl-div')


def test_form_variable_properties():
    """Degree, bundle, density and trace flags follow from the form type."""
    velocity = FormVariable('v', FormType(1, 2, 'S', 'curl-div'), 'momentum', 'F')
    momentum = FormVariable('m', FormType(2, 2, 'CV', 'curl-div'), 'momentum', 'u')
    density = FormVariable('h', DENSITY_2D, 'active', 'B_h')
    tracer = FormVariable('T', FormType(0, 2, 'S', 'curl-div'), 'inactive')
    assert (velocity.degree, velocity.bundle) == (1, 'S')
    assert density.is_density and not velocity.is_density and not momentum.is_density and not tracer.is_density
    assert velocity.has_trace and tracer.has_trace and not density.has_trace and not momentum.has_trace
    assert velocity.space(FAKE_SPACES) == 'Hdiv' and momentum.space(FAKE_SPACES) == 'DGV'
    assert tracer.space(FAKE_SPACES) == 'CG' and density.space(FAKE_SPACES) == 'DG'


def test_form_variable_validation():
    """Unknown roles, and dH/dx names that do not match the role, are rejected."""
    with pytest.raises(ValueError):
        FormVariable('h', DENSITY_2D, 'passive')
    with pytest.raises(ValueError):
        FormVariable('h', DENSITY_2D, 'active')              # active needs dH/dh
    with pytest.raises(ValueError):
        FormVariable('v', FormType(1, 2, 'S', 'curl-div'), 'momentum')
    with pytest.raises(ValueError):
        FormVariable('T', DENSITY_2D, 'inactive', 'B_T')     # inactive has no dH/dT


def test_form_variable_set_validation():
    """The momentum must be first and unique, names unique, and every form of the set's dimension."""
    velocity = FormVariable('v', FormType(1, 2, 'S', 'curl-div'), 'momentum', 'F')
    density = FormVariable('h', DENSITY_2D, 'active', 'B_h')
    FormVariableSet(FAKE_SPACES, 2, [velocity, density])
    with pytest.raises(ValueError):
        FormVariableSet(FAKE_SPACES, 2, [density, velocity])                 # momentum not first
    with pytest.raises(ValueError):
        FormVariableSet(FAKE_SPACES, 2, [velocity, density, velocity])       # two momenta / duplicate
    with pytest.raises(ValueError):
        FormVariableSet(FAKE_SPACES, 2, [velocity, density, FormVariable('h', DENSITY_2D, 'inactive')])
    with pytest.raises(ValueError):
        FormVariableSet(FAKE_SPACES, 3, [velocity, density])                 # 2D forms in a 3D set


def test_form_variable_set_with_general_forms():
    """Lists, lookups and spaces for a set with tracers of other degrees (as step 5 will allow)."""
    variables = FormVariableSet(FAKE_SPACES, 2, [
        FormVariable('m', FormType(2, 2, 'CV', 'curl-div'), 'momentum', 'u', 'dSdm'),
        FormVariable('h', DENSITY_2D, 'active', 'B_h', 'dSdh'),
        FormVariable('phi', FormType(0, 2, 'S', 'curl-div'), 'inactive'),
        FormVariable('w', FormType(1, 2, 'S', 'grad-curl'), 'active', 'B_w'),
    ])
    assert variables.varlist == ['m', 'h', 'phi', 'w']
    assert variables.spacelist == ['DGV', 'DG', 'CG', 'Hcurl']
    assert variables.dhdx_var_list == ['u', 'B_h', 'B_w']
    assert variables.dsdx_var_list == ['dSdm', 'dSdh']
    assert variables.dfdx_spacelist() == ['DGV', 'DG', 'Hcurl']
    assert variables.density_names == ['h']
    assert variables.advected_quantity_names == ['h', 'w']
    assert variables.advected_quantity_degrees == [2, 1]
    assert variables.inactive_advected_quantity_names == ['phi']
    assert variables.inactive_advected_quantity_degrees == [0]
    assert variables.momentum.name == 'm'
    assert variables.get_variable('w').form.complex == 'grad-curl'
    with pytest.raises(KeyError):
        variables.get_variable('nope')


def test_advected_densities():
    """advected_densities gives DG top forms, with B_ and dSd names only for the active ones."""
    active, inactive = advected_densities(3, ['rho'], ['T'])
    assert active.form == FormType(3, 3, 'S') and active.role == 'active'
    assert (active.dfdx_name, active.dsdx_name) == ('B_rho', 'dSdrho')
    assert inactive.role == 'inactive' and inactive.dfdx_name is None and inactive.dsdx_name is None


# ---------------------------------------------------------------------------------------------
# Tracers of other form degrees (TODO-diff-forms step 5)
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("bracket", ['cf', 'lp'])
@pytest.mark.parametrize("moist", [False, True])
def test_tracer_degrees_and_complexes(bracket, moist):
    """Tracers can be 0-, 1- (Hdiv or Hcurl) or 2-forms; only densities count as densities."""
    classes = {('cf', False): ThermalShallowWaterVariables_CF, ('cf', True): MoistThermalShallowWaterVariables_CF,
               ('lp', False): ThermalShallowWaterVariables_LP, ('lp', True): MoistThermalShallowWaterVariables_LP}
    tracers = ['T0', 'T1', 'T1c', 'T2']
    degrees = {'T0': 0, 'T1': 1, 'T1c': 1}
    variables = classes[(bracket, moist)](FAKE_SPACES, tracers, tracer_degrees=degrees,
                                         tracer_complexes={'T1c': 'grad-curl'})
    moisture = ['Qv', 'Qc', 'Qr'] if moist else []
    first = 'Hdiv' if bracket == 'cf' else 'DGV'
    assert variables.varlist == [variables.momentum.name, 'h', 'S'] + tracers + moisture
    assert variables.spacelist == [first, 'DG', 'DG', 'CG', 'Hdiv', 'Hcurl', 'DG'] + ['DG'] * len(moisture)
    assert variables.inactive_advected_quantity_degrees == [0, 1, 1, 2] + [2] * len(moisture)
    assert variables.density_names == ['h', 'S', 'T2'] + moisture
    assert variables.get_variable('T1c').form.complex == 'grad-curl'
    assert variables.dhdx_var_list == [variables.momentum.dfdx_name, 'B_h', 'B_S']


@pytest.mark.parametrize("degrees, complexes", [
    ({'X': 0}, {}),                       # unknown tracer
    ({'T': 3}, {}),                       # degree out of range in 2D
    ({'T': -1}, {}),
    ({'T': 1.0}, {}),                     # not an integer
    ({}, {'T': 'grad-curl'}),             # complex for a density (default degree 2)
    ({'T': 0}, {'T': 'grad-curl'}),       # complex for a 0-form
    ({'T': 1}, {'T': 'div-curl'}),        # unknown complex
])
def test_tracer_form_validation(degrees, complexes):
    """Invalid tracer degrees or complexes are rejected with a ValueError."""
    with pytest.raises(ValueError):
        ThermalShallowWaterVariables_CF(FAKE_SPACES, ['T'], tracer_degrees=degrees, tracer_complexes=complexes)


def test_moisture_variables_cannot_change_degree():
    """Only model.tracer_names may get another degree; the moisture variables stay densities."""
    with pytest.raises(ValueError):
        MoistThermalShallowWaterVariables_LP(FAKE_SPACES, ['T'], tracer_degrees={'Qv': 0})


@pytest.mark.parametrize("dim", [1, 3])
def test_advected_densities_with_degrees_in_1d_and_3d(dim):
    """Tracer degrees work in every dimension; the complex is only allowed for 2D 1-forms."""
    variables = AdvDensVariables_LP(FAKE_SPACES, ['rho'], list('abcd')[:dim + 1], dim,
                                    inactive_degrees={name: k for k, name in enumerate('abcd'[:dim + 1])})
    expected = {1: ['CG', 'DG'], 3: ['CG', 'Hcurl', 'Hdiv', 'DG']}[dim]
    assert variables.spacelist[2:] == expected
    with pytest.raises(ValueError):
        AdvDensVariables_LP(FAKE_SPACES, ['rho'], ['a'], dim, inactive_degrees={'a': 1},
                            inactive_complexes={'a': 'curl-div'})
