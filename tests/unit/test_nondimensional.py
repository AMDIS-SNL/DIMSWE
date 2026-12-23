"""Tests of the units and flow numbers of the nondimensional shallow-water models (dimswe.nondimensional)."""
import math

import pytest

from dimswe.nondimensional import FlowNumbers, Units, check_model_units, is_shallow_water, read_flow_numbers, setup_report

DEFAULTS = {'Bu': 4.0, 'Ro': 0.3}


def read(defaults=DEFAULTS, flow_length=0.1, **section):
    """read_flow_numbers on a section given as keywords."""
    return read_flow_numbers(section, flow_length, defaults, 'case')


@pytest.mark.parametrize('section, expected', [
    ({}, (4.0, 0.3, 0.15)),
    ({'Bu': 9.0}, (9.0, 0.3, 0.1)),
    ({'Ro': 0.5}, (4.0, 0.5, 0.25)),
    ({'Fr': 0.2}, (4.0, 0.4, 0.2)),
    ({'Bu': 9.0, 'Ro': 0.6}, (9.0, 0.6, 0.2)),
    ({'Bu': 9.0, 'Fr': 0.2}, (9.0, 0.6, 0.2)),
    ({'Ro': 0.6, 'Fr': 0.2}, (9.0, 0.6, 0.2)),
    ({'Bu': None, 'Ro': 0.6, 'Fr': 0.2}, (9.0, 0.6, 0.2)),
    ({'Bu': '9', 'Ro': '6e-1'}, (9.0, 0.6, 0.2)),
])
def test_two_numbers_determine_the_third(section, expected):
    flow = read(**section)
    assert (flow.Bu, flow.Ro, flow.Fr) == pytest.approx(expected, rel=1e-14)
    assert flow.coriolis == pytest.approx(1.0 / (math.sqrt(flow.Bu) * 0.1), rel=1e-14)
    assert flow.depth_anomaly == pytest.approx(flow.Fr ** 2 / flow.Ro, rel=1e-14)


def test_all_three_numbers_are_rejected_even_when_consistent():
    with pytest.raises(ValueError, match='give two of'):
        read(Bu=9.0, Ro=0.6, Fr=0.2)


@pytest.mark.parametrize('section', [
    {'Bu': 0.0}, {'Bu': -1.0}, {'Bu': math.nan}, {'Ro': -0.1}, {'Ro': math.inf}, {'Fr': math.nan}, {'Fr': True},
    {'Ro': [0.3]}, {'Bu': 'large'}, {'Ro': 0.0, 'Fr': 0.1}, {'Ro': 0.3, 'Fr': 0.0},
])
def test_values_out_of_range_are_rejected(section):
    with pytest.raises(ValueError):
        read(**section)


@pytest.mark.parametrize('infinity', [math.inf, 'inf'])
def test_no_rotation(infinity):
    flow = read(Bu=infinity, Fr=0.1)
    assert flow.coriolis == 0.0 and flow.Fr == 0.1 and flow.Ro == math.inf and flow.depth_anomaly is None
    for section in ({}, {'Ro': 0.3}):
        with pytest.raises(ValueError, match='Fr'):
            read(Bu=infinity, **section)


def test_cases_without_a_velocity_scale_or_rotation():
    rest = {'Bu': 4.0}
    assert read(rest) == FlowNumbers(4.0, None, None, 0.1)
    assert read(rest, Bu=math.inf).coriolis == 0.0
    with pytest.raises(ValueError, match='starts from rest'):
        read(rest, Fr=0.1)
    assert read({}).coriolis == 0.0
    with pytest.raises(ValueError, match='no rotation'):
        read({}, Bu=4.0)


class Symbol:
    """Stand-in for an R-space value of ParametricInitialCondition: supports scaling by numbers only."""

    def __init__(self, factor=1.0):
        self.factor = factor

    def __mul__(self, other):
        return Symbol(self.factor * other)

    def __truediv__(self, other):
        return Symbol(self.factor / other)


def test_symbolic_amplitudes_need_a_number_for_the_coriolis_parameter():
    assert read(Ro=Symbol(), Bu=4.0).Fr.factor == 0.5
    assert read(Fr=Symbol()).Ro.factor == 2.0
    for section in ({'Bu': Symbol()}, {'Ro': Symbol(), 'Fr': 0.1}, {'Ro': 0.3, 'Fr': Symbol()}):
        with pytest.raises(ValueError, match='Coriolis'):
            read(**section)
    with pytest.raises(ValueError, match='Coriolis'):
        read(flow_length=Symbol())


def test_units_of_the_double_vortex():
    units = Units(length=5.0e6, depth=750.0, gravity=9.80616, humidity=0.002)
    c = math.sqrt(9.80616 * 750.0)
    assert units.velocity == c
    assert units.time == pytest.approx(16.194 * 3600.0, rel=1e-3)
    assert units.coriolis * units.time == pytest.approx(1.0, rel=1e-15)
    assert units.beta * units.length == pytest.approx(units.coriolis, rel=1e-15)
    assert 36773.1 / units.latent_energy == pytest.approx(0.01, rel=1e-12)
    # S and Eta are depth times buoyancy; the energy density is depth times velocity squared
    assert units.state('S') == pytest.approx(units.depth * units.gravity, rel=1e-15)
    assert units.state('m') == units.state('h') * units.state('v')
    assert units.state('Qv') == units.depth * units.humidity
    with pytest.raises(KeyError, match='T1'):
        units.state('T1')


@pytest.mark.parametrize('bad', [0.0, -1.0, math.inf, None, True])
def test_units_must_be_positive(bad):
    with pytest.raises(ValueError, match='depth'):
        Units(length=1.0, depth=bad, gravity=1.0)


def test_setup_report_lists_numbers_and_times_in_steps():
    text = '\n'.join(setup_report(read(), dt=0.01))
    for part in ('Ro = 0.3', 'Fr = 0.15', 'Bu = 4', 'f = 5 c/L', 'inertial period = 1.257 L/c = 125.7 steps',
                 'turnover time = 0.6667 L/c'):
        assert part in text
    assert 'steps' not in '\n'.join(setup_report(read()))
    rest = '\n'.join(setup_report(read({}), dt=0.01))
    assert 'inertial' not in rest and 'turnover' not in rest
    assert 'symbolic' in '\n'.join(setup_report(read(Ro=Symbol(), Bu=4.0)))


@pytest.mark.parametrize('model, expected', [('metriplectic', True), ('advdens-cf-h1', True), ('advection', False), (None, False)])
def test_shallow_water_models_are_recognized(model, expected):
    assert is_shallow_water({'model': {'type': model}} if model else {}) is expected


def test_cfgs_in_si_units_are_refused():
    """The removed key for every model; an SI time step or latent energy for the shallow-water models only."""
    def parameters(model='metriplectic', **sections):
        """A minimal cfg in model units, with sections replaced."""
        return {'model': {'type': model}, 'timestepping': {'dt_type': 'direct', 'dt': 5.72e-3}, 'thermodynamics': {'L': 0.01},
                **sections}

    check_model_units(parameters())
    check_model_units(parameters(timestepping={'dt_type': 'cfl', 'dt': 200, 'cfl_const': 0.5}))  # this dt is not used
    check_model_units(parameters('advection', timestepping={'dt_type': 'direct', 'dt': 2.0}))
    check_model_units({'model': {'type': 'elliptic'}})
    for value in (True, False):
        for model in ('metriplectic', 'advection'):
            with pytest.raises(ValueError, match='nondimensional was removed'):
                check_model_units(parameters(model, nondimensional=value))
    with pytest.raises(ValueError, match='timestepping.dt = 400'):
        check_model_units(parameters(timestepping={'dt_type': 'direct', 'dt': 400}))
    with pytest.raises(ValueError, match='thermodynamics.L = 36773.1.*nondimensionalize_cfg'):
        check_model_units(parameters(thermodynamics={'L': 36773.1}))
