"""Tests of the conversion of dimensional shallow-water cfgs (workflows/nondimensionalize_cfg.py).

The conversion factors are checked against the pointwise formulas they must leave unchanged, and the
table of physical constants against the initial-condition classes. Whole runs are compared in
tests/integration/test_nondimensional_comparison.py.
"""
import copy
import math
from pathlib import Path

import numpy as np
import pytest

from dimswe import thermodynamics
from dimswe.initial_conditions import get_advdens_initcond
from dimswe.nondimensional import read_flow_numbers
from workflows.common import load_yaml
from workflows.nondimensionalize_cfg import CASES, case_units, convert_parameters, flow_numbers, physical_case

ROOT = Path(__file__).resolve().parents[2]
# the dimensional ones: a cfg that is nondimensional already has nothing to convert
SHALLOW_WATER_CFGS = [path for path in sorted(ROOT.glob('*tswe*.cfg')) + sorted((ROOT / 'tests').glob('*tswe*.cfg'))
                      if not load_yaml(path).get('nondimensional')]


def parameters_for(name, **ics):
    """A small moist cfg with the named initial condition."""
    parameters = load_yaml(ROOT / 'tests' / 'mtswe-cf-threewaymetric.cfg')
    parameters['initial-conditions'] = {'name': name, 'ox': 0.1, 'oy': 0.1, **ics}
    return parameters


def test_there_are_shallow_water_cfgs():
    assert len(SHALLOW_WATER_CFGS) >= 30


@pytest.mark.parametrize('path', SHALLOW_WATER_CFGS, ids=lambda path: path.name)
def test_every_shallow_water_cfg_converts(path):
    original = load_yaml(path)
    before = copy.deepcopy(original)
    converted, units = convert_parameters(original)
    assert original == before
    assert converted['nondimensional'] is True
    assert converted['spatial-discretization']['upwind_width'] < 0.1
    assert converted['mesh'] == original['mesh'] and converted['model'] == original['model']
    dt = original['timestepping']['dt']
    assert converted['timestepping']['dt'] * units.time == pytest.approx(dt, rel=1e-15)
    with pytest.raises(ValueError, match='already'):
        convert_parameters(converted)


def test_double_vortex_values():
    """The values quoted in the plan (section 3.1)."""
    parameters = load_yaml(ROOT / 'mtswe-cf-threewaymetric.cfg')
    converted, _ = convert_parameters(parameters)
    ics = converted['initial-conditions']
    assert (ics['Bu'], ics['Ro']) == pytest.approx((13.84, 0.8395), rel=1e-3)
    assert converted['timestepping']['dt'] == pytest.approx(6.861e-3, rel=1e-3)
    assert converted['spatial-discretization']['upwind_width'] == pytest.approx(1.166e-4, rel=1e-3)
    assert converted['hyperviscosity']['c0'] == pytest.approx(0.01785, rel=1e-3)
    assert converted['thermodynamics']['L'] == pytest.approx(0.01, rel=1e-6)
    block = converted['threewaymetric']
    assert block['k_cv'] == pytest.approx(97.17, rel=1e-3)
    assert block['k_r'] == pytest.approx(0.1458, rel=1e-3)
    assert (block['q_p'], block['switch_scale']) == pytest.approx((0.05, 5e-5), rel=1e-12)


def test_unit_defaults_are_written_out():
    """Dimensional defaults must not survive as absent keys."""
    parameters = parameters_for('doublevortex')
    parameters['threewaymetric'] = {'k_cv': 1.0e-3}
    parameters['spatial-discretization'].pop('upwind_width', None)
    converted, _ = convert_parameters(parameters)
    assert {'k_r', 'q_p', 'switch_scale'} <= set(converted['threewaymetric'])
    parameters['threewaymetric'] = {}
    assert convert_parameters(parameters)[0]['threewaymetric']['k_cv'] == pytest.approx(97.17, rel=1e-3)
    assert 'upwind_width' in converted['spatial-discretization']
    assert 'k_rv' not in converted['threewaymetric']
    parameters['model']['metric_bracket'] = ['threewaymetric']
    assert convert_parameters(parameters)[0]['threewaymetric']['k_cv'] == pytest.approx(97.17, rel=1e-3)
    parameters['model']['metric_bracket'] = ['threewaymetric', 'thermoviscousmetric']
    with pytest.raises(ValueError, match='only in nondimensional'):
        convert_parameters(parameters)
    # the dimensional path has no positivity limiter; on the nondimensional one it is on by default
    assert converted['spatial-discretization']['positivity_limiter'] == {'densities': []}


def test_dimensional_keys_are_replaced():
    converted, units = convert_parameters(parameters_for('galewsky', u0=40.0, q0=0.004, beta=1.0e-11))
    ics = converted['initial-conditions']
    assert not {'q0', 'u0', 'H0', 'f0', 'Lx'} & set(ics)
    assert ics['Ly'] == 0.5 and ics['perturbation_height'] == 0.012
    assert units.humidity == 0.004
    assert ics['beta'] == pytest.approx(1.0e-11 * units.length ** 2 / units.velocity, rel=1e-14)
    assert ics['Ro'] == pytest.approx(1.181 / 2.0, rel=1e-3)
    pulse, _ = convert_parameters(parameters_for('gravitywave', f0=0.0))
    assert pulse['initial-conditions']['Bu'] == math.inf and 'f0' not in pulse['initial-conditions']


def test_other_models_and_mixed_cfgs_are_rejected():
    parameters = parameters_for('doublevortex')
    with pytest.raises(ValueError, match='Bu'):
        convert_parameters(parameters_for('doublevortex', Bu=1.0))
    with pytest.raises(ValueError, match='RP1'):
        convert_parameters(parameters_for('RP1'))
    parameters['model']['type'] = 'advection'
    with pytest.raises(ValueError, match='shallow-water'):
        convert_parameters(parameters)


@pytest.mark.parametrize('name', sorted(CASES))
def test_constants_match_the_initial_condition_classes(name):
    """The converter's constants are those of the classes, while the classes still have them."""
    parameters = parameters_for(name)
    ic, case, units = get_advdens_initcond(parameters), physical_case(parameters), case_units(parameters)
    assert (ic.Lx, ic.H0, ic.g, ic.q0) == pytest.approx((units.length, units.depth, units.gravity, units.humidity), rel=1e-15)
    coriolis = {'TC2': 'f', 'TC5': 'f', 'densitywave': 'coriolis'}.get(name, 'f0')
    if name != 'gaussian':
        assert getattr(ic, coriolis) == case.coriolis
    expected = {'doublevortex': ('sigmax', None), 'TC2': ('a', 'u0'), 'TC5': ('a', 'u0'), 'galewsky': ('jet_width', 'u0'),
                'geostrophicturbulence': (None, 'U_rms')}.get(name, (None, None))
    for attribute, value in zip(expected, (case.flow_length, case.velocity)):
        if attribute is not None:
            assert getattr(ic, attribute) == pytest.approx(value, rel=1e-15)


@pytest.mark.parametrize('name', sorted(CASES))
def test_flow_numbers_give_back_the_physical_coriolis_and_velocity(name):
    parameters = parameters_for(name)
    case, units, flow = physical_case(parameters), case_units(parameters), flow_numbers(parameters)
    assert flow.coriolis * units.coriolis == pytest.approx(case.coriolis or 0.0, rel=1e-14)
    if case.velocity is not None:
        assert flow.Fr * units.velocity == pytest.approx(case.velocity, rel=1e-14)
    ics = convert_parameters(parameters)[0]['initial-conditions']
    defaults = {'Bu': 1.0, 'Ro': 1.0} if case.velocity is not None else {'Bu': 1.0} if case.coriolis is not None else {}
    assert read_flow_numbers(ics, flow.flow_length, defaults) == flow


@pytest.mark.parametrize('entropy', ['dimswe', 'idealgas'])
@pytest.mark.parametrize('q0', [0.002, 0.007])
def test_moist_thermodynamics_is_unchanged(entropy, q0):
    """q_sat, the entropy, the temperature and the saturation adjustment agree pointwise after rescaling."""
    parameters = parameters_for('doublevortex', q0=q0)
    parameters['model']['entropy'] = entropy
    if entropy == 'idealgas':
        parameters['thermodynamics'].update(c=3.0, R_v=0.5, q_star=1.0e-3)
        parameters['thermodynamics'].pop('alpha', None)
    converted, units = convert_parameters(parameters)
    build = [thermodynamics.build_entropy(thermodynamics.parse_thermodynamics_config(p), *constants)
             for p, constants in ((parameters, (units.gravity, q0, units.depth)), (converted, (1.0, 1.0, 1.0)))]
    rng = np.random.default_rng(1)
    theta = 1.0 + 0.05 * rng.uniform(-1.0, 1.0, 200)
    varpi = 0.5 + 0.2 * rng.uniform(-1.0, 1.0, 200)
    qv, qc = 1.5 * rng.uniform(0.01, 1.0, 200), 0.1 * rng.uniform(0.0, 1.0, 200)
    physical = (theta * units.gravity, qv * q0, qc * q0, varpi * units.depth)
    old, new = build

    def agree(a, b):
        np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-13 * np.max(np.abs(b)))

    agree(old.qsat(physical[0], physical[3]) / q0, new.qsat(theta, varpi))
    if entropy == 'dimswe':
        agree(old.eta(physical[0], physical[1]) / units.gravity, new.eta(theta, qv))
        agree(old.temperature(physical[3], physical[0]) / units.depth, new.temperature(varpi, theta))
    else:
        # the logarithm of a dimensional buoyancy: eta shifts by the constant c ln g
        agree(old.eta(physical[0], physical[1]) - 3.0 * math.log(units.gravity), new.eta(theta, qv))
    for iterations in (1, 3):
        a = thermodynamics.saturation_adjustment(old, *physical, iterations)
        b = thermodynamics.saturation_adjustment(new, theta, qv, qc, varpi, iterations)
        for x, y, unit in zip(a, b, (units.gravity, q0, q0)):
            agree(x / unit, y)
