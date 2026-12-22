"""The nondimensional form of the thermal shallow-water initial conditions (plans/nondimensional-tswe-plan.md, section 2).

- **Comparison:** the fields of every case, converted from its dimensional cfg, equal the dimensional ones divided
  by their units to round-off, on periodic boxes and β-plane channels.
- **Flow numbers:** the three ways of giving two of ``Bu``, ``Ro`` and ``Fr`` give the same state; the peak (or RMS)
  speed is ``Fr``; the default flow numbers are the dimensional defaults, up to rounding.
- **Errors:** dimensional keys, layers that would run dry, geostrophic cases without rotation, and cases without a
  nondimensional form.
- **Defaults with a unit** elsewhere (upwind width, ``threewaymetric`` thresholds) follow the form of the cfg.
- **ic-params:** ``Ro`` or ``Fr`` can be optimized at a fixed ``Bu`` (Taylor test); whatever sets the Coriolis parameter
  cannot.
"""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from dimswe.dg_forms import shallow_water_upwind_switch
from dimswe.dissipation import Hyperviscosity
from dimswe.initial_conditions import get_advdens_initcond
from dimswe.metric_brackets import parse_threewaymetric_config
from dimswe.nondimensional import REMOVED_KEYS
from dimswe.parameters import get_parameters
from tests.nondimensional_helpers import initial_fields, relative_differences
from workflows.nondimensionalize_cfg import CASES, convert_parameters

# largest accepted relative difference of a field (measured without Firedrake: 6e-14)
TOLERANCE = 1e-11
CHANNEL = {'type': 'rectangle', 'periodic_directions': ['x']}

# id: (initial-conditions keys of the dimensional cfg, mesh overrides)
COMPARED = {
    'doublevortex': ({}, {}),
    'TC2': ({}, {}),
    # 6 x 6 cells put a DG2 node on the mountain top; coarser meshes miss the mountain, and compare round-off
    'TC5': ({'subsaturation': 0.01}, {'nx': 6, 'ny': 6}),
    'densitywave': ({}, {}),
    'gaussian': ({}, {'type': 'line-periodic'}),
    'isolatedvortices': ({}, {}),
    'isolatedvortices-beta': ({'n_vortices': 1, 'mode_amplitude': 0.1, 'beta': 2.0e-11}, CHANNEL),
    'isolatedvortices-entropy': ({'thermo_input': 'entropy', 'q0': 0.004, 'subsaturation': 0.01}, {}),
    'vortexovertopography': ({}, {}),
    'vortexovertopography-ridge': ({'topography': 'ridge', 'lambda': 0.8}, {}),
    'vortexovertopography-geostrophic-beta': ({'balance': 'geostrophic', 'beta': 2.0e-11}, CHANNEL),
    'galewsky': ({'perturbation_buoyancy': 0.02}, {}),
    'galewsky-beta': ({'beta': 1.0e-11, 'Ly': 1.0e7}, CHANNEL),
    'gravitywave': ({'buoyancy_amplitude': 0.02}, {}),
    'gravitywave-planewave': ({'mode': 'plane-wave', 'wave_numbers': [2, 1]}, {}),
    'gravitywave-equatorial': ({'f0': 0.0, 'beta': 2.0e-11}, CHANNEL),
    'geostrophicturbulence': ({}, {}),
    'geostrophicturbulence-random': ({'buoyancy': 'random', 'U_rms': 7.0}, {}),
}


def case_parameters(name, mesh=None, **ics):
    """The dimensional moist test cfg on a small mesh with the named initial condition."""
    parameters = get_parameters('tests/mtswe-cf.cfg')
    offsets = {'ox': 0.1, 'oy': 0.15} if name == 'doublevortex' else {}  # required keys of that case
    parameters['initial-conditions'] = {'name': name, 'tracer_init_conds': [], 'dg_tracer_init_conds': [], **offsets, **ics}
    parameters['mesh'].update({'nx': 4, 'ny': 4, **(mesh or {})})
    return parameters


def nondimensional_parameters(name, mesh=None, **ics):
    """A nondimensional cfg with exactly the given initial-condition keys (the rest are defaults)."""
    parameters = case_parameters(name, mesh, **ics)
    parameters['nondimensional'] = True
    return parameters


# ----------------------------------------------------------------------------------- comparison
@pytest.mark.parametrize('case', COMPARED)
def test_fields_equal_the_dimensional_ones(case):
    ics, mesh = COMPARED[case]
    parameters = case_parameters(case.split('-')[0], mesh, **ics)
    converted, units = convert_parameters(parameters)
    time = 1.0e4
    differences = relative_differences(initial_fields(parameters, time), initial_fields(converted, time / units.time), units)
    assert max(differences.values()) < TOLERANCE, differences


@pytest.mark.parametrize('name', sorted(CASES))
def test_default_flow_numbers_are_the_dimensional_defaults(name):
    """TC2, TC5, galewsky and densitywave keep their constants; the others are rounded to three digits."""
    ic = get_advdens_initcond(nondimensional_parameters(name))
    converted = get_advdens_initcond(convert_parameters(case_parameters(name))[0])
    exact = name in ('TC2', 'TC5', 'galewsky', 'densitywave')
    for key in ('Bu', 'Ro', 'Fr'):
        value = getattr(converted.flow, key)
        if value is None:
            assert getattr(ic.flow, key) is None
        else:
            assert getattr(ic.flow, key) == pytest.approx(value, rel=1e-14 if exact else 4e-3)
    assert (ic.g, ic.H0, ic.q0, ic.Lx) == (1.0, 1.0, 1.0, 1.0)


# --------------------------------------------------------------------------------- flow numbers
@pytest.mark.parametrize('name', ['doublevortex', 'TC2', 'densitywave', 'isolatedvortices', 'vortexovertopography',
                                  'galewsky', 'geostrophicturbulence'])
def test_the_three_input_pairs_give_the_same_state(name):
    Bu, Ro = 16.0, 0.4
    fields = [initial_fields(nondimensional_parameters(name, **pair))
              for pair in ({'Bu': Bu, 'Ro': Ro}, {'Bu': Bu, 'Fr': 0.1}, {'Ro': Ro, 'Fr': 0.1})]
    for other in fields[1:]:
        for key, values in fields[0].items():
            np.testing.assert_allclose(other[key], values, rtol=0.0, atol=1e-12, err_msg=key)


@pytest.mark.parametrize('name, ics, tolerance', [
    ('doublevortex', {'ox': 0.25, 'oy': 0.25}, 0.02),
    ('isolatedvortices', {}, 0.03),
    ('vortexovertopography', {}, 0.02),
    ('galewsky', {}, 0.02),
    ('TC2', {}, 1e-3),
    ('densitywave', {}, 1e-3),
])
def test_the_peak_speed_is_the_froude_number(name, ics, tolerance):
    """Up to the periodic mapping of the vortices and the sampling (64 x 64 DG2 nodes)."""
    parameters = nondimensional_parameters(name, Fr=0.05, **ics)
    parameters['mesh'].update(nx=64, ny=64)
    speed = np.linalg.norm(initial_fields(parameters)['v'], axis=1)
    assert speed.max() == pytest.approx(0.05, rel=tolerance)


def test_the_rms_speed_of_turbulence_is_the_froude_number():
    """The mean of the squared speed at equispaced interior points is exact for the low Fourier modes."""
    from firedrake import assemble, dx, inner

    from dimswe.meshes import get_mesh_and_spaces
    parameters = nondimensional_parameters('geostrophicturbulence', Fr=0.05)
    parameters['mesh'].update(nx=32, ny=32)
    ic = get_advdens_initcond(parameters)
    mesh, _ = get_mesh_and_spaces(parameters, ic)
    v = ic.get_value(mesh, 0.0)['v']
    assert math.sqrt(assemble(inner(v, v) * dx(degree=4))) == pytest.approx(0.05, rel=1e-3)


def test_set_params_updates_the_flow():
    """Model.initialize with new parameters re-reads the flow numbers (both class families)."""
    for name in ('doublevortex', 'isolatedvortices'):
        ic = get_advdens_initcond(nondimensional_parameters(name, Bu=16.0, Ro=0.4))
        ic.set_params(nondimensional_parameters(name, Bu=16.0, Ro=0.2))
        assert ic.flow.Fr == pytest.approx(0.05, rel=1e-14)


# --------------------------------------------------------------------------------------- errors
@pytest.mark.parametrize('name', sorted(CASES))
@pytest.mark.parametrize('key', sorted(REMOVED_KEYS))
def test_dimensional_keys_are_rejected(name, key):
    with pytest.raises(ValueError, match='initial-conditions.' + key + ' does not exist'):
        get_advdens_initcond(nondimensional_parameters(name, **{key: 1.0}))


@pytest.mark.parametrize('name', ['doublevortex', 'TC2', 'TC5', 'galewsky', 'densitywave', 'geostrophicturbulence'])
def test_a_flow_that_empties_the_layer_is_rejected(name):
    parameters = nondimensional_parameters(name, Bu=0.05, Ro=1.0)
    with pytest.raises(ValueError, match='Ro/Bu = 20'):
        initial_fields(parameters)  # the turbulence amplitudes are only known with the fields


@pytest.mark.parametrize('name, ics', [('doublevortex', {}), ('geostrophicturbulence', {}),
                                       ('vortexovertopography', {'balance': 'geostrophic'})])
def test_geostrophic_cases_need_rotation(name, ics):
    with pytest.raises(ValueError, match='needs rotation'):
        get_advdens_initcond(nondimensional_parameters(name, Bu=math.inf, Fr=0.1, **ics))


def test_a_vortex_without_rotation_is_in_cyclostrophic_balance():
    """Bu infinite with Fr: f = 0, and the depth falls by about e Fr²/2 at the centre."""
    parameters = nondimensional_parameters('isolatedvortices', n_vortices=1, ox=0.0, oy=0.0, Bu=math.inf, Fr=0.2,
                                           **{'lambda': 1.0})
    parameters['mesh'].update(nx=32, ny=32)
    fields = initial_fields(parameters)
    assert np.all(fields['coriolis'] == 0.0)
    assert fields['h'].max() - fields['h'].min() == pytest.approx(math.e * 0.2 ** 2 / 2.0, rel=0.04)


@pytest.mark.parametrize('name, key', [('gravitywave', 'Ro'), ('gravitywave', 'Fr'), ('gaussian', 'Bu')])
def test_cases_from_rest_reject_a_velocity_scale(name, key):
    with pytest.raises(ValueError, match='starts from rest'):
        get_advdens_initcond(nondimensional_parameters(name, **{key: 0.1}))


# --------------------------------------------------------------------------- defaults with a unit
def test_defaults_with_a_unit_follow_the_form():
    parameters = get_parameters('tests/mtswe-cf-threewaymetric.cfg')
    parameters['threewaymetric'] = {'k_cv': 1.0, 'q_p': 0.2}
    parameters['spatial-discretization'].pop('upwind_width', None)
    config = parse_threewaymetric_config(parameters)
    assert (config.k_r, config.q_p, config.switch_scale) == (2.5e-6, 0.2, 1e-7)
    assert shallow_water_upwind_switch(parameters).width == 1e-2
    parameters['nondimensional'] = True
    config = parse_threewaymetric_config(parameters)
    assert (config.k_cv, config.k_rv, config.k_r, config.q_p, config.switch_scale) == (1.0, 0.0, 0.15, 0.2, 5e-5)
    assert shallow_water_upwind_switch(parameters).width == 1e-4
    parameters['spatial-discretization']['upwind_width'] = 1e-3
    assert shallow_water_upwind_switch(parameters).width == 1e-3


def test_hyperviscosity_scale_and_bounds_follow_the_form():
    """The optimizer's scale and bounds of c0, ordered [s, c0]."""
    parameters = get_parameters('tests/tswe_small.cfg')
    dimensional = Hyperviscosity(parameters, SimpleNamespace(active_density_names=['h', 'S']), None)
    parameters['nondimensional'] = True
    nondimensional = Hyperviscosity(parameters, SimpleNamespace(active_density_names=['h', 'S']), None)
    assert list(dimensional.get_coeff_scaling_factors()) == [3.2, 0.07]
    assert [list(b) for b in dimensional.get_coeff_bounds()] == [[2.0, 0.01], [4.0, 2.0]]
    assert list(nondimensional.get_coeff_scaling_factors()) == [3.2, 0.018]
    lower, upper = nondimensional.get_coeff_bounds()
    # the same interval in the units of the 5000 km box, up to rounding
    factor = 5.0e6 ** 0.2 / math.sqrt(9.80616 * 750.0)
    assert (lower[1], upper[1]) == pytest.approx((0.01 * factor, 2.0 * factor), rel=0.03)
    assert lower[1] < nondimensional.get_coeff_scaling_factors()[1] < upper[1]


# ------------------------------------------------------------------------------------ ic-params
def optimized_parameters(**ics):
    """The converted moist CF test cfg (6 x 6) with a vortex over topography, and the given flow numbers."""
    parameters = get_parameters('tests/mtswe-cf.cfg')
    parameters['initial-conditions'] = {'name': 'vortexovertopography', 'tracer_init_conds': [],
                                        'dg_tracer_init_conds': [], 'subsaturation': 0.01}
    converted, _ = convert_parameters(parameters)
    for key in ('Bu', 'Ro'):
        del converted['initial-conditions'][key]
    converted['initial-conditions'].update(ics)
    return converted


@pytest.mark.parametrize('name, value, offset, scale', [('Ro', 0.3, 0.02, 0.1), ('Fr', 0.054, 0.004, 0.02)])
def test_gradient_in_the_flow_strength(name, value, offset, scale):
    """d loss / d(Ro or Fr, ζ) at fixed Bu converges at second order."""
    from tests.gradient_helpers import assert_taylor_convergence
    from tests.unit.test_tswe_ic_params import ic_params_rates
    parameters = optimized_parameters(Bu=31.1, **{name: value})
    remainders, rates = ic_params_rates(parameters, [name, 'subsaturation'], [offset, 0.003], [scale, 0.01], [1.0, 0.5])
    print(remainders, rates)
    assert_taylor_convergence(rates)


def test_parameters_that_set_the_coriolis_parameter_cannot_be_optimized():
    """The map holds f fixed, so a derivative in Bu, in the pair (Ro, Fr) or in the flow length would be wrong."""
    from dimswe.optimize_common import ParametricInitialCondition
    from tests.gradient_helpers import build_model
    for ics, names in (({'Bu': 31.1, 'Ro': 0.3}, ['Bu']), ({'Ro': 0.3, 'Fr': 0.054}, ['Ro']),
                       ({'Bu': 31.1, 'Ro': 0.3, 'radius': 0.05}, ['radius'])):
        parameters = optimized_parameters(**ics)
        setup = build_model(parameters=parameters)
        with pytest.raises(ValueError, match='Coriolis'):
            ParametricInitialCondition(setup.model, parameters, names)
