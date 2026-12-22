"""The nondimensional shallow-water models against the dimensional ones (plans/nondimensional-tswe-plan.md).

Each case runs a dimensional test cfg and its conversion (workflows/nondimensionalize_cfg.py) for a few
steps with direct solves. The dimensional fields divided by their units must equal the nondimensional
ones to round-off, which shows that every constant with a unit was converted. The sensitivity test
changes the converted values one at a time and requires the comparison to fail, so it also shows that
the comparison would notice a value that was not converted.

These tests go when the dimensional models are removed (phase 6 of the plan).
"""
import numpy as np
import pytest

from dimswe.logger import EmptyLogger
from dimswe.models import get_model
from dimswe.parameters import get_parameters
from run_model import run_model
from tests.gradient_helpers import SOLVER_PARAMETERS
from tests.nondimensional_helpers import relative_differences, run_steps
from workflows.common import dump_yaml, get_by_dotted_path, load_yaml, set_by_dotted_path
from workflows.nondimensionalize_cfg import convert_parameters
from workflows.nondimensionalize_cfg import main as convert_main

# Largest accepted relative difference. Phase 0 measured at most 2e-13 (the cloud water), and 2e-14 or
# less for the other fields. A wrong value must exceed 100 times the tolerance.
TOLERANCE = 1e-11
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


# Dry runs with topography, boundaries, a β-plane and in 1D.
# name: (cfg, model type or bracket, initial condition, non-periodic directions, boundary type)
DRY_CASES = {
    'cf-walls': ('tests/tswe-cf-walls.cfg', 'cf', None, None, None),
    'cf-q-walls': ('tests/tswe-cf-q-walls.cfg', 'cf', None, None, None),
    'cf-galewsky-channel': ('tswe-galewsky-channel.cfg', 'cf', None, None, None),
    'cf-beta-channel': ('tswe-isolatedvortices-betachannel.cfg', 'cf', None, None, None),
    # the plane wave gives time-dependent data on the open faces, so it also checks the unit of the stage times
    'cf-natural': ('tswe-gravitywave-planewave.cfg', 'cf', {'amplitude': 0.05}, [], 'natural'),
    'lp-natural': ('tswe-gravitywave-planewave.cfg', 'lp', {'amplitude': 0.05}, [], 'natural'),
    'lp-beta-channel-natural': ('tswe-isolatedvortices-betachannel.cfg', 'lp', None, ['x'], 'natural'),
    'h1-topography': ('tests/tswe_small.cfg', 'h1', {'name': 'vortexovertopography', 'lambda': 0.9}, None, None),
    'cf-lake-at-rest': ('tswe-isolatedvortices.cfg', 'cf', {'name': 'vortexovertopography', 'Ro': 0.0}, None, None),
    'cf-1d': ('tswe-gravitywave.cfg', 'cf', None, None, None),
}
FACES = {'x': ('left', 'right'), 'y': ('bottom', 'top')}


def dry_parameters(case):
    """The dimensional parameters of a dry case on a small mesh, with a fixed time step."""
    cfg, form, ics, periodic, boundary = DRY_CASES[case]
    parameters = get_parameters(cfg)
    if form != 'h1':
        parameters['model'].update(type='metriplectic', poisson_bracket=form)
        parameters['timestepping'].update(method='RK4')
    parameters['mesh'].update(nx=6, ny=6)
    # 0.1 of the time a gravity wave takes to cross a cell; the walls' cfgs have their own (small) step
    if 'dt' not in parameters['timestepping'] or not cfg.startswith('tests/'):
        parameters['timestepping'].update(dt_type='direct', dt=200.0)
    if ics is not None:
        parameters['initial-conditions'].update(ics)
    if case == 'cf-1d':
        parameters['initial-conditions'] = {'name': 'gaussian', 'tracer_init_conds': [], 'dg_tracer_init_conds': []}
        parameters['mesh'] = {'type': 'line-periodic', 'nx': 12, 'simplicial_cells': False}
        parameters['timestepping']['dt'] = 1.0e-4  # a 1 m domain
    if periodic is not None:
        parameters['mesh'].update(type='rectangle', periodic_directions=periodic)
        parameters['model']['boundary_conditions'] = {face: boundary for direction, faces in FACES.items()
                                                      if direction not in periodic for face in faces}
    return parameters


def case_parameters(case):
    """The dimensional parameters of a case, and whether it starts from the moist state."""
    if case in DRY_CASES:
        return dry_parameters(case), False
    cfg, thermo_variable, moist_state = CASES[case]
    parameters = get_parameters(cfg)
    if thermo_variable is not None:
        parameters['model'].update(thermo_variable=thermo_variable, poisson_bracket='lp')
    return parameters, moist_state


@pytest.mark.parametrize('case', [*CASES, *DRY_CASES])
def test_nondimensional_run_equals_the_dimensional_one(case):
    parameters, moist_state = case_parameters(case)
    converted, units = convert_parameters(parameters)
    floor = 1.0 if case == 'cf-lake-at-rest' else 0.0
    for old, new in zip(run_steps(parameters, NUM_STEPS, moist_state), run_steps(converted, NUM_STEPS, moist_state)):
        differences = relative_differences(old, new, units, floor)
        assert max(differences.values()) < TOLERANCE, differences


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
    ('h1-hyperviscosity', 'initial-conditions.Bu', 1.001),
    ('h1-hyperviscosity', 'initial-conditions.Ro', 1.001),
    ('cf-beta-channel', 'initial-conditions.beta', 1.001),
    ('lp-natural', 'initial-conditions.Bu', 1.001),
])
def test_comparison_notices_a_wrong_value(case, path, factor):
    """A wrong unit of any converted value must exceed the tolerance clearly."""
    parameters, moist_state = case_parameters(case)
    converted, units = convert_parameters(parameters)
    set_by_dotted_path(converted, path, factor * get_by_dotted_path(converted, path))
    differences = relative_differences(run_steps(parameters, NUM_STEPS, moist_state)[1],
                                       run_steps(converted, NUM_STEPS, moist_state)[1], units)
    assert max(differences.values()) > 100.0 * TOLERANCE, differences


def test_run_model_with_a_cfl_time_step(tmp_path, capsys, monkeypatch):
    """run_model itself, on a β-plane channel with walls and dt_type: cfl.

    The two time steps correspond, the flow numbers are logged, and the runs agree. The solves are direct: run_model's
    own CG solves of the mixed (v, h, S) systems stop at a relative tolerance of 1e-5, and their iterates depend on
    how the variables are weighted against each other, i.e. on the units (measured: 1e-7 after two steps).
    """
    monkeypatch.setattr('run_model.overall_solver_parameters', SOLVER_PARAMETERS)
    parameters = dry_parameters('cf-beta-channel')
    parameters['timestepping'].update(dt_type='cfl', cfl_const=0.5, num_steps=NUM_STEPS)
    parameters['output'].update(loglevel=0, output_freq=1, stat_freq=1)
    converted, units = convert_parameters(parameters)
    states, energies = [], []
    for name, cfg in (('dimensional', parameters), ('nondimensional', converted)):
        cfg['output']['outfile_name'] = str(tmp_path / name)
        final = {}

        def keep(model, xn, xn_sub, t, step, output_step):
            """Copy the state's dofs at the last output step."""
            final.update({key: xn_sub[key].dat.data_ro.copy() for key in ('h', 'S')}, time=np.array([float(t)]))

        model = run_model(cfg, output_callback=keep)
        states.append(final)
        energies.append(np.asarray(model.get_statistics()['total_energy'], dtype=float))
        assert ('nondimensional run: Ro = 0.3' in capsys.readouterr().out) == (name == 'nondimensional')
    dt = parameters['timestepping']['dt']
    assert converted['timestepping']['dt'] * units.time == pytest.approx(dt, rel=1e-12)
    old, new = states
    np.testing.assert_allclose(old['time'] / units.time, new['time'], rtol=1e-12)
    for key in ('h', 'S'):
        np.testing.assert_allclose(old[key] / units.state(key), new[key], rtol=TOLERANCE)
    np.testing.assert_allclose(energies[0] / (units.depth * units.velocity ** 2 * units.length ** 2), energies[1],
                               rtol=TOLERANCE)


def test_transition_key_is_checked():
    """The key is refused where nothing would honour it, instead of being ignored."""
    parameters = get_parameters('tests/advection.cfg')
    parameters['nondimensional'] = True
    with pytest.raises(ValueError, match='shallow-water'):
        get_model(parameters, EmptyLogger())
    parameters = get_parameters('tests/mtswe-cf.cfg')
    parameters['nondimensional'] = True
    parameters['initial-conditions']['name'] = 'RP1'
    with pytest.raises(NotImplementedError, match='RP1'):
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
