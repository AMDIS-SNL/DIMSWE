"""Tests of the conversion of shallow-water cfgs in SI units (workflows/nondimensionalize_cfg.py).

The converted cfg of the double vortex must be the one in tests/, which was migrated from the cfg written out here, and the
conversion factors are checked against the pointwise formulas they must leave unchanged. While the dimensional models
existed, whole runs of the two forms were compared as well (plans/nondimensional-tswe-plan.md, section 6).
"""
import copy
import math
from pathlib import Path

import numpy as np
import pytest

from dimswe import thermodynamics
from dimswe.initial_conditions import get_advdens_initcond
from dimswe.nondimensional import check_model_units, read_flow_numbers
from workflows.common import dump_yaml, load_yaml
from workflows.nondimensionalize_cfg import CASES, case_units, convert_parameters, flow_numbers, main, physical_case

ROOT = Path(__file__).resolve().parents[2]


def parameters_for(name, **ics):
    """A small moist cfg in SI units with the named initial condition (the former tests/mtswe-cf-threewaymetric.cfg)."""
    parameters = load_yaml(ROOT / 'tests' / 'mtswe-cf-threewaymetric.cfg')
    parameters['initial-conditions'] = {'name': name, 'ox': 0.1, 'oy': 0.1, **ics}
    parameters['timestepping']['dt'] = 400
    parameters['hyperviscosity']['c0'] = 0.07
    parameters['thermodynamics']['L'] = 36773.1
    parameters['threewaymetric'].update(k_cv=1.6667e-3, k_r=2.5e-6, q_p=1.0e-4, switch_scale=1.0e-7)
    parameters['spatial-discretization'].pop('positivity_limiter')
    return parameters


def test_double_vortex_gives_the_cfg_in_model_units():
    """Every converted value agrees with tests/mtswe-cf-threewaymetric.cfg, whose values are rounded to three digits."""
    original = parameters_for('doublevortex', tracer_init_conds=[], dg_tracer_init_conds=[])
    before = copy.deepcopy(original)
    converted, units = convert_parameters(original)
    assert original == before
    assert converted['timestepping']['dt'] * units.time == pytest.approx(400, rel=1e-15)
    # the default width of the dimensional models was 1e-2 m/s; that of the present ones is 1e-4
    assert converted['spatial-discretization'].pop('upwind_width') == pytest.approx(1.166e-4, rel=1e-3)
    assert converted.pop('physical_scales') == {'length': 5.0e6, 'depth': 750.0, 'gravity': 9.80616, 'humidity': 0.002}
    expected = load_yaml(ROOT / 'tests' / 'mtswe-cf-threewaymetric.cfg')
    assert set(converted) == set(expected)
    for section, block in expected.items():
        assert set(converted[section]) == set(block), section
        for key, value in block.items():
            if isinstance(value, float):
                value = pytest.approx(value, rel=5e-3)
            assert converted[section][key] == value, section + '.' + key
    check_model_units(converted)
    with pytest.raises(ValueError, match='SI units'):
        check_model_units(original)


@pytest.mark.parametrize('name', sorted(CASES))
def test_every_case_converts_to_a_valid_initial_condition(name):
    """The class accepts the converted section, with the flow numbers and sizes of the physical case."""
    original = parameters_for(name)
    converted, units = convert_parameters(original)
    ic, flow = get_advdens_initcond(converted), flow_numbers(original)
    assert (ic.flow.Bu, ic.flow.Ro, ic.flow.Fr) == (flow.Bu, flow.Ro, flow.Fr)
    assert ic.flow.flow_length == pytest.approx(flow.flow_length, rel=1e-14)
    # the defaults of the class are those of the physical case: at full precision for the cases below, else rounded
    default = get_advdens_initcond({**converted, 'initial-conditions': {'name': name, 'ox': 0.1, 'oy': 0.1}})
    exact = name in ('TC2', 'TC5', 'galewsky', 'densitywave')
    for key in ('Bu', 'Ro', 'Fr'):
        value = getattr(flow, key)
        assert getattr(default.flow, key) == (None if value is None else pytest.approx(value, rel=1e-14 if exact else 4e-3))
    with pytest.raises(ValueError, match='already'):
        convert_parameters(converted)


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
    # the dimensional models had no positivity limiter; it is on by default now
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
    parameters['model']['metric_bracket'] = ['threewaymetric', 'thermoviscousmetric']
    with pytest.raises(ValueError, match='thermoviscousmetric'):
        convert_parameters(parameters)
    parameters['model']['type'] = 'advection'
    with pytest.raises(ValueError, match='shallow-water'):
        convert_parameters(parameters)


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


def test_command_line(tmp_path, monkeypatch, capsys):
    """The command writes the converted cfg and reports the units and flow numbers."""
    source, output = tmp_path / 'dimensional.cfg', tmp_path / 'converted.cfg'
    parameters = parameters_for('doublevortex')
    dump_yaml(parameters, source)
    monkeypatch.setattr('sys.argv', ['nondimensionalize_cfg.py', str(source), str(output)])
    main()
    assert load_yaml(output) == convert_parameters(parameters)[0]
    text = capsys.readouterr().out
    assert 'c = 85.7' in text and 'Ro = 0.8395' in text and 'steps' in text
    # a flow without rotation has an infinite Burger number, which must survive the YAML round trip
    dump_yaml(convert_parameters(parameters_for('gravitywave', f0=0.0))[0], output)
    assert load_yaml(output)['initial-conditions']['Bu'] == math.inf
