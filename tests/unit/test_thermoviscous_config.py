"""Tests of the ``thermoviscousmetric`` block and of the transport numbers Re, Pr and Sc (pure Python)."""
import math

import numpy as np
import pytest

from dimswe.nondimensional import FlowNumbers, read_transport_numbers, transport_report
from dimswe.thermoviscous import (THERMOVISCOUS_COEFFS, check_thermoviscous_setup, parse_thermoviscous_config)

FLOW = FlowNumbers(Bu=13.8, Ro=0.84, Fr=0.226, flow_length=0.075)
REST = FlowNumbers(Bu=31.1, Ro=None, Fr=None, flow_length=0.05)


def parse(flow=FLOW, **block):
    """parse_thermoviscous_config on a block given as keywords."""
    return parse_thermoviscous_config({'nondimensional': True, 'thermoviscousmetric': block}, flow)


# ------------------------------------------------------------------------------ transport numbers
def test_numbers_and_coefficients_describe_the_same_run():
    by_number = read_transport_numbers({'Re': 1000, 'Pr': 0.5, 'Sc': '2'}, FLOW)
    nu = 0.226 * 0.075 / 1000
    assert by_number == pytest.approx({'nu': nu, 'kappa': 2 * nu, 'D_v': nu / 2}, rel=1e-14)
    assert read_transport_numbers(by_number, FLOW) == by_number
    assert read_transport_numbers({'nu': nu, 'Pr': 0.5, 'D_v': 0.0}, REST) == pytest.approx({'nu': nu, 'kappa': 2 * nu, 'D_v': 0.0})
    assert read_transport_numbers({}, FLOW) == {'nu': 0.0, 'kappa': 0.0, 'D_v': 0.0}


@pytest.mark.parametrize('section, flow, message', [
    ({'Re': 10, 'nu': 1e-3}, FLOW, 'not both'), ({'nu': 1e-3, 'Pr': 1, 'kappa': 1e-3}, FLOW, 'not both'),
    ({'Re': 10}, REST, 'velocity scale'), ({'Pr': 1}, FLOW, 'viscosity'), ({'nu': 0, 'Sc': 1}, FLOW, 'viscosity'),
    ({'Re': 0}, FLOW, 'positive'), ({'Re': math.inf}, FLOW, 'finite'), ({'nu': -1}, FLOW, '>= 0'), ({'nu': 'thick'}, FLOW, 'number'),
])
def test_inconsistent_numbers_are_rejected(section, flow, message):
    with pytest.raises(ValueError, match=message):
        read_transport_numbers(section, flow)


def test_report_recovers_the_numbers():
    text = '\n'.join(transport_report(FLOW, read_transport_numbers({'Re': 1000, 'Pr': 0.5}, FLOW), cell_size=0.02))
    assert 'Re = 1000' in text and 'Pr = 0.5' in text and 'grid Re = 266.7' in text and 'Ek = ' in text and 'Sc' not in text
    assert len(transport_report(REST, {'nu': 0.0, 'kappa': 0.0, 'D_v': 0.0})) == 1


# ------------------------------------------------------------------------------------- the block
def test_defaults_switch_everything_off():
    config = parse()
    assert set(config.values) == set(THERMOVISCOUS_COEFFS) and not any(config.values.values())
    assert not config.dissipates and config.coeffs == () and config.penalty == 1.0


def test_bulk_viscosity_is_tied_to_the_shear_viscosity():
    tied = parse(nu=1e-4)
    assert tied.bulk_tied and tied.values['lam'] == 2e-4 and tied.active('lam')
    free = parse(nu=1e-4, lam=0.0)
    assert not free.bulk_tied and free.values['lam'] == 0 and not free.active('lam')


def test_empty_coeffs_select_the_nonzero_entries():
    config = parse(nu=1e-4, kappa=1e-5, slopes={'v_theta': 0.3}, treat_as_coeffs=True)
    assert config.coeffs == ('nu', 'kappa', 's_v_theta') and config.bulk_tied
    lower, upper = config.bounds()
    np.testing.assert_array_equal(lower, [0, 0, -np.inf])
    assert np.all(np.isinf(upper))


def test_listed_coeffs_may_start_at_zero_and_untie_the_bulk_viscosity():
    config = parse(nu=1e-4, treat_as_coeffs=True, coeffs=['a_cv', 'lam', 'D_v', 's_c_v'])
    assert config.coeffs == ('lam', 'D_v', 's_c_v', 'a_cv')
    assert not config.bulk_tied and config.values['lam'] == 2e-4
    assert parse(nu=1e-4, coeffs=['nu']).coeffs == ()  # treat_as_coeffs is the switch


@pytest.mark.parametrize('block, message', [
    ({'viscosity': 1.0}, 'unknown'), ({'slopes': {'theta_v': 1.0}}, 'unknown'), ({'slopes': {'r_c': 1.0}}, 'no effect'),
    ({'bulk_coupling': {'vc': 1.0}, 'nu': 1.0}, 'unknown'), ({'slopes': [1.0]}, 'mapping'),
    ({'nu': -1e-4}, '>= 0'), ({'D_c': -1e-4}, '>= 0'), ({'lam': -1e-4}, '>= 0'), ({'D_r': math.nan}, 'finite'),
    ({'slopes': {'v_theta': 0.1}}, 'kappa = 0'), ({'slopes': {'c_v': 0.1}, 'kappa': 1e-4}, 'D_v = 0'),
    ({'bulk_coupling': {'cv': 1.0}, 'kappa': 1e-4}, 'lam = 0'), ({'bulk_coupling': {'cv': 1.0}, 'nu': 1e-4, 'lam': 0}, 'lam = 0'),
    ({'penalty': 0.5}, 'penalty'), ({'coupling_scale': 0}, 'positive'), ({'treat_as_coeffs': 'yes'}, 'true or false'),
    ({'treat_as_coeffs': True}, 'every coefficient is 0'), ({'treat_as_coeffs': True, 'coeffs': ['s_r_c']}, 'may contain'),
    ({'treat_as_coeffs': True, 'coeffs': ['s_v_theta']}, 'kappa = 0'), ({'networks': {'transport': {}, 'x': {'mode': 1}}}, 'Phase 5'),
])
def test_bad_blocks_are_rejected(block, message):
    with pytest.raises(ValueError, match=message):
        parse(**block)


def test_dimensional_runs_are_rejected():
    with pytest.raises(ValueError, match='nondimensional'):
        parse_thermoviscous_config({'thermoviscousmetric': {'nu': 1.0}}, FLOW)


SETUP = dict(moist=True, dim=2, rotation=True, formulation='lp', order=2)


@pytest.mark.parametrize('block, change, message', [
    ({'nu': 1e-4, 'D_v': 1e-4}, {'moist': False}, 'moist model'), ({'D_c': 1e-4}, {'moist': False}, 'moist model'),
    ({'kappa': 1e-4, 'odd_slopes': {'v_theta': 0.1}}, {'dim': 1}, 'two-dimensional'),
    ({'kappa': 1e-4, 'odd_slopes': {'v_theta': 0.1}}, {'rotation': False}, 'Coriolis'),
    ({'nu': 1e-4}, {'order': 1}, 'order >= 2'), ({'nu': 1e-4}, {'order': 1, 'formulation': 'cf'}, 'order >= 2'),
    ({'nu': 1e-4}, {'family': 'P-'}, 'family Q'),
])
def test_setup_errors(block, change, message):
    config = parse(**block)
    with pytest.raises(ValueError, match=message):
        check_thermoviscous_setup(config, **{**SETUP, **change})


def test_admissible_setups_pass():
    everything = parse(nu=1e-4, kappa=1e-4, D_v=1e-4, D_c=1e-5, slopes={'v_theta': 0.1, 'r_v': -3.0}, odd_slopes={'c_theta': 1.0},
                       bulk_coupling={'cv': -10.0, 'cr': 1.0})
    check_thermoviscous_setup(everything, **SETUP)
    check_thermoviscous_setup(parse(nu=1e-4, kappa=1e-4), moist=False, dim=1, rotation=False, formulation='h1', order=1)
