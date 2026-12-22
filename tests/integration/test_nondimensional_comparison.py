"""The nondimensional shallow-water models against the dimensional ones (plans/nondimensional-tswe-plan.md).

Each case runs a dimensional test cfg and its conversion (workflows/nondimensionalize_cfg.py) for a few
steps with direct solves. The dimensional fields divided by their units must equal the nondimensional
ones to round-off, which shows that every constant with a unit was converted. The sensitivity test
changes the converted values one at a time and requires the comparison to fail, so it also shows that
the comparison would notice a value that was not converted.

These tests go when the dimensional models are removed (phase 6 of the plan).
"""
import warnings

import pytest

from dimswe.logger import EmptyLogger
from dimswe.models import get_model
from dimswe.parameters import get_parameters
from tests.nondimensional_helpers import relative_differences, run_steps, scaled_double_vortex
from workflows.common import dump_yaml, get_by_dotted_path, load_yaml, set_by_dotted_path
from workflows.nondimensionalize_cfg import convert_parameters
from workflows.nondimensionalize_cfg import main as convert_main

# largest accepted relative difference, and how far above it a wrong value must stand out
TOLERANCE = 1e-9
NUM_STEPS = 2

# name: (cfg, thermo_variable, moist state with every phase change active)
CASES = {
    'cf': ('tests/mtswe-cf.cfg', None, False),
    'lp': ('tests/mtswe-lp.cfg', None, False),
    'h1-hyperviscosity': ('tests/tswe_small.cfg', None, False),
    'cf-physics': ('tests/mtswe-cf-physics.cfg', None, True),
    'cf-threewaymetric': ('tests/mtswe-cf-threewaymetric.cfg', None, True),
    'lp-threewaymetric-entropy': ('tests/mtswe-cf-threewaymetric.cfg', 'entropy', True),
    'h1-threewaymetric': ('tests/mtswe-h1-threewaymetric.cfg', None, True),
}


def case_parameters(case):
    """The dimensional parameters of a case, and whether it starts from the moist state."""
    cfg, thermo_variable, moist_state = CASES[case]
    parameters = get_parameters(cfg)
    if thermo_variable is not None:
        parameters['model'].update(thermo_variable=thermo_variable, poisson_bracket='lp')
    return parameters, moist_state


@pytest.fixture
def nondimensional_double_vortex(monkeypatch):
    """Give the nondimensional models a hand-scaled double vortex until the class has its own (phase 2)."""
    import dimswe.models
    original = dimswe.models.get_advdens_initcond

    def install(units):
        """Use the units for the conversion of the next models."""
        monkeypatch.setattr(dimswe.models, 'get_advdens_initcond',
                            lambda parameters: scaled_double_vortex(parameters, units)
                            if parameters.get('nondimensional') else original(parameters))
    return install


@pytest.mark.parametrize('case', CASES)
def test_nondimensional_run_equals_the_dimensional_one(case, nondimensional_double_vortex):
    parameters, moist_state = case_parameters(case)
    converted, units = convert_parameters(parameters)
    nondimensional_double_vortex(units)
    start = relative_differences(run_steps(parameters, 0, moist_state), run_steps(converted, 0, moist_state), units)
    end = relative_differences(run_steps(parameters, NUM_STEPS, moist_state),
                               run_steps(converted, NUM_STEPS, moist_state), units)
    # the measured level sets TOLERANCE (phase 0); shown in pytest's warnings summary
    warnings.warn('nondimensional comparison ' + case + ': start ' + repr(start) + ', end ' + repr(end), stacklevel=1)
    assert start['mesh'] < 1e-14
    assert max(start.values()) < TOLERANCE, start
    assert max(end.values()) < TOLERANCE, end


@pytest.mark.slow
@pytest.mark.parametrize('case, path, factor', [
    ('cf-threewaymetric', 'timestepping.dt', 2.0),
    ('cf-threewaymetric', 'spatial-discretization.upwind_width', 100.0),
    ('cf-threewaymetric', 'thermodynamics.L', 2.0),
    ('cf-threewaymetric', 'threewaymetric.k_cv', 2.0),
    ('cf-threewaymetric', 'threewaymetric.k_r', 2.0),
    ('cf-threewaymetric', 'threewaymetric.q_p', 2.0),
    ('cf-threewaymetric', 'threewaymetric.switch_scale', 100.0),
    ('h1-hyperviscosity', 'hyperviscosity.c0', 2.0),
])
def test_comparison_notices_a_wrong_value(case, path, factor, nondimensional_double_vortex):
    """A wrong unit of any converted value must exceed the tolerance clearly."""
    parameters, moist_state = case_parameters(case)
    converted, units = convert_parameters(parameters)
    nondimensional_double_vortex(units)
    set_by_dotted_path(converted, path, factor * get_by_dotted_path(converted, path))
    differences = relative_differences(run_steps(parameters, NUM_STEPS, moist_state),
                                       run_steps(converted, NUM_STEPS, moist_state), units)
    assert max(differences.values()) > 100.0 * TOLERANCE, differences


def test_transition_key_is_checked():
    """The key is refused where nothing would honour it, instead of being ignored."""
    parameters = get_parameters('tests/advection.cfg')
    parameters['nondimensional'] = True
    with pytest.raises(ValueError, match='shallow-water'):
        get_model(parameters, EmptyLogger())
    parameters = get_parameters('tests/mtswe-cf.cfg')
    parameters['nondimensional'] = True
    with pytest.raises(NotImplementedError, match='doublevortex'):
        get_model(parameters, EmptyLogger())


def test_converter_command_line(tmp_path, monkeypatch, capsys):
    """The command writes the converted cfg and reports the units and flow numbers."""
    output = tmp_path / 'converted.cfg'
    monkeypatch.setattr('sys.argv', ['nondimensionalize_cfg.py', 'tests/mtswe-cf-physics.cfg', str(output)])
    convert_main()
    assert load_yaml(output) == convert_parameters(load_yaml('tests/mtswe-cf-physics.cfg'))[0]
    text = capsys.readouterr().out
    assert 'c = 85.7' in text and 'Ro = 0.8395' in text and 'steps' in text
    # a flow without rotation has an infinite Burger number, which must survive the YAML round trip
    parameters = load_yaml('tswe-gravitywave.cfg')
    parameters['initial-conditions']['f0'] = 0.0
    dump_yaml(convert_parameters(parameters)[0], output)
    assert load_yaml(output)['initial-conditions']['Bu'] == float('inf')
