"""The nondimensional shallow-water models against the dimensional ones (plans/nondimensional-tswe-plan.md).

Each case runs a dimensional test cfg and its conversion (workflows/nondimensionalize_cfg.py) for a few
steps with direct solves. The dimensional fields divided by their units must equal the nondimensional
ones to round-off, which shows that every constant with a unit was converted. The sensitivity test
changes the converted values one at a time and requires the comparison to fail, so it also shows that
the comparison would notice a value that was not converted.

These tests go when the dimensional models are removed (phase 6 of the plan).
"""
import math

import numpy as np
import pytest
from firedrake import Function, FunctionSpace, VectorFunctionSpace

from dimswe.logger import EmptyLogger
from dimswe.ml.compat import learned_components_problems
from dimswe.models import get_model
from dimswe.output_units import OutputUnits, read_physical_scales
from dimswe.parameters import get_parameters, overall_solver_parameters
from run_model import run_model
from tests.gradient_helpers import SOLVER_PARAMETERS
from tests.nondimensional_helpers import fill_moist_state, relative_differences, run_steps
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


# More moist runs, all from the moist state.
# name: (cfg, changes by dotted path)
MOIST_CASES = {
    'cf-tswe-entropy': ('tests/mtswe-cf.cfg', {'model.hamiltonian': 'tswe', 'model.thermo_variable': 'entropy'}),
    'cf-entropy': ('tests/mtswe-cf.cfg', {'model.thermo_variable': 'entropy'}),
    'lp-physics-entropy': ('tests/mtswe-lp-physics.cfg', {'model.thermo_variable': 'entropy',
                                                          'threewayphysics.newton_iterations': 3}),
    # q_sat depends on h + 2b, and every default of the block with a unit is left to the code
    'cf-topography-metric-defaults': ('tests/mtswe-cf-threewaymetric.cfg', {
        'initial-conditions': {'name': 'vortexovertopography', 'tracer_init_conds': [], 'dg_tracer_init_conds': []},
        'threewaymetric': {}}),
    'h1-metric-rain-tanh': ('tests/mtswe-h1-threewaymetric.cfg', {'threewaymetric.k_rv': 3.0e-4,
                                                                  'threewaymetric.switch': 'tanh'}),
    'lp-idealgas-metric': ('tests/mtswe-cf-threewaymetric.cfg', {
        'model.entropy': 'idealgas', 'model.thermo_variable': 'entropy', 'model.poisson_bracket': 'lp',
        # q_sat = 0.002 at rest
        'thermodynamics': {'L': 36773.1, 'c': 3.0, 'R_v': 20.0, 'q_star': 4.5e-4}}),
}
RESIDUAL_ENERGY = {'architecture': 'residual', 'hidden': [6], 'residual_scale': 0.05}
MOBILITY = {'mobility': {'mode': 'residual', 'hidden': [6]}}
# Learned components with random weights (Firedrake main), as MOIST_CASES.
LEARNED_CASES = {
    'cf-nn-energy': ('tests/mtswe-cf.cfg', {'model.hamiltonian': 'mtswe-nn', 'neural_hamiltonian': RESIDUAL_ENERGY}),
    'h1-nn-energy-mobility': ('tests/mtswe-h1-threewaymetric.cfg', {
        'model.hamiltonian': 'mtswe-nn', 'neural_hamiltonian': RESIDUAL_ENERGY, 'threewaymetric.networks': MOBILITY}),
    'cf-nn-entropy-mobility': ('tests/mtswe-cf-threewaymetric.cfg', {
        # a small correction: it also shifts the saturation curve, and a large one makes the phase change unstable
        'model.hamiltonian': 'mtswe-nn', 'model.thermo_variable': 'entropy',
        'neural_hamiltonian': {**RESIDUAL_ENERGY, 'residual_scale': 1.0e-3}, 'threewaymetric.networks': MOBILITY}),
    'lp-nn-potential': ('tests/mtswe-lp.cfg', {
        'model.hamiltonian': 'mtswe-nn', 'neural_hamiltonian': {**RESIDUAL_ENERGY, 'energy_part': 'potential'}}),
    'cf-nn-physics': ('tests/mtswe-cf-physics.cfg', {
        'model.forcing_terms': ['neuralthreewayphysics'], 'timestepping.termlist': [['model'], ['neuralthreewayphysics']],
        'neuralthreewayphysics': {'mode': 'residual', 'hidden': [6], 'k_r': 2.5e-6, 'q_p': 1.0e-4}}),
    'lp-nn-physics-rates': ('tests/mtswe-lp-physics.cfg', {
        'model.forcing_terms': ['neuralthreewayphysics'], 'timestepping.termlist': [['model'], ['neuralthreewayphysics']],
        'neuralthreewayphysics': {'mode': 'rates', 'hidden': [6], 'rate_scale': 1.0e-7}}),
    # the default rate scale q0/dt turns all of the cloud into rain
    'lp-nn-physics-default-rates': ('tests/mtswe-lp-physics.cfg', {
        'model.forcing_terms': ['neuralthreewayphysics'], 'timestepping.termlist': [['model'], ['neuralthreewayphysics']],
        'neuralthreewayphysics': {'mode': 'rates', 'hidden': [6]}}),
}
# Cases with a field that is zero up to round-off (the velocity; the cloud): differences relative to its unit.
FLOORS = {'cf-lake-at-rest': 1.0, 'lp-nn-physics-default-rates': 1.0}
needs_learned_components = pytest.mark.skipif(bool(learned_components_problems()),
                                              reason='the learned components need Firedrake main and JAX')


def changed_parameters(cfg, changes):
    """A cfg with values replaced, by dotted path or top-level section."""
    parameters = get_parameters(cfg)
    for path, value in changes.items():
        section, _, key = path.partition('.')
        value = dict(value) if isinstance(value, dict) else value
        if key:
            parameters[section][key] = value
        else:
            parameters[section] = value
    return parameters


def case_parameters(case):
    """The dimensional parameters of a case, and whether it starts from the moist state."""
    if case in DRY_CASES:
        return dry_parameters(case), False
    if case in MOIST_CASES or case in LEARNED_CASES:
        return changed_parameters(*(MOIST_CASES[case] if case in MOIST_CASES else LEARNED_CASES[case])), True
    cfg, thermo_variable, moist_state = CASES[case]
    parameters = get_parameters(cfg)
    if thermo_variable is not None:
        parameters['model'].update(thermo_variable=thermo_variable, poisson_bracket='lp')
    return parameters, moist_state


def without_entropy_datum(samples, parameters, units):
    """Eta of a dimensional ideal-gas run without the constant ``c ln g`` of its entropy, in the unit of ``Units.state``.

    In model units ``θ/g`` is under the logarithm, so the two entropies differ by that constant (times ``h``),
    which does not affect the dynamics. Other runs are returned as they are.
    """
    if parameters['model'].get('entropy') != 'idealgas':
        return samples
    datum = parameters['thermodynamics']['c'] * math.log(units.gravity)
    return dict(samples, Eta=(samples['Eta'] - datum * samples['h']) * units.gravity)


@pytest.mark.parametrize('case', [*CASES, *DRY_CASES, *MOIST_CASES,
                                  *(pytest.param(case, marks=needs_learned_components) for case in LEARNED_CASES)])
def test_nondimensional_run_equals_the_dimensional_one(case):
    """The start and the state after two steps agree in every variable and in the energy."""
    parameters, moist_state = case_parameters(case)
    converted, units = convert_parameters(parameters)
    runs = [run_steps(p, NUM_STEPS, moist_state, random_weights=case in LEARNED_CASES) for p in (parameters, converted)]
    for name, run in zip(('dimensional', 'nondimensional'), runs):
        assert all(np.all(np.isfinite(values)) for samples in run for values in samples.values()), name + ' run not finite'
    for old, new in zip(*runs):
        differences = relative_differences(without_entropy_datum(old, parameters, units), new, units, FLOORS.get(case, 0.0))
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
    ('h1-metric-rain-tanh', 'threewaymetric.k_rv', 2.0),
    ('cf-physics', 'threewayphysics.k_r', 2.0),
    ('cf-physics', 'threewayphysics.q_p', 2.0),
    ('lp-idealgas-metric', 'thermodynamics.R_v', 1.01),
    ('lp-idealgas-metric', 'thermodynamics.q_star', 1.01),
])
def test_comparison_notices_a_wrong_value(case, path, factor):
    """A wrong unit of any converted value must exceed the tolerance clearly."""
    parameters, moist_state = case_parameters(case)
    converted, units = convert_parameters(parameters)
    set_by_dotted_path(converted, path, factor * get_by_dotted_path(converted, path))
    differences = relative_differences(run_steps(parameters, NUM_STEPS, moist_state)[1],
                                       run_steps(converted, NUM_STEPS, moist_state)[1], units)
    assert max(differences.values()) > 100.0 * TOLERANCE, differences


@pytest.mark.parametrize('case', ['cf-threewaymetric', 'lp-threewaymetric-entropy', 'h1-threewaymetric'])
def test_statistics_and_diagnostics_correspond(case, tmp_path, monkeypatch):
    """Every statistic, diagnostic field, state and auxiliary variable of a moist run_model run, with direct solves.

    The outputs are computed from the state with constants of their own (q_sat, the latent energy, the Coriolis parameter), so equal
    states do not imply equal outputs. Values that nearly cancel are compared with 1 % of their unit.
    """
    direct = {'ksp_type': 'preonly', 'pc_type': 'lu'}
    for name, options in list(overall_solver_parameters.items()):
        if options.get('ksp_type') == 'cg':
            monkeypatch.setitem(overall_solver_parameters, name, direct)
    parameters, _ = case_parameters(case)
    parameters['timestepping'].update(num_steps=NUM_STEPS)
    for section in ('output', 'plot'):  # the H1 cfg has none, as it is not made for run_model
        parameters.setdefault(section, get_parameters('tests/mtswe-cf-threewaymetric.cfg')[section])
    parameters['output'].update(loglevel=-1, output_freq=1, stat_freq=1)
    converted, units = convert_parameters(parameters)

    def moist_start(model, xn, t):
        """Start from the moist state of the run comparison."""
        fill_moist_state(model, dict(zip(model.get_x_var_list(), xn[0].subfunctions)))

    def sample_last(model, xn, xn_sub, t, step, output_step):
        """Point values of the state and of the auxiliary variables at the last output."""
        if step == NUM_STEPS:
            for name in model.get_x_var_list() + model.get_aux_var_list():
                field = xn_sub[name]
                make_space = VectorFunctionSpace if len(field.ufl_shape) == 1 else FunctionSpace
                space = make_space(model.mesh, 'DG', model.spaces.order)
                variables[name] = Function(space).interpolate(field).dat.data_ro.copy()

    outputs = []
    for name, cfg in (('dimensional', parameters), ('nondimensional', converted)):
        cfg['output']['outfile_name'] = str(tmp_path / name)
        variables = {}
        model = run_model(cfg, initial_state=moist_start, output_callback=sample_last)
        fields = {field: function.dat.data_ro.copy() for field, function in model.get_diagnostics().items()}
        statistics = {key: np.array(values, dtype=float) for key, values in model.get_statistics().items()}
        assert {'qsat', 'rh', 'temperature'} <= set(fields) and 'entropy_production' in statistics
        assert np.min(statistics['entropy_production']) > 0.0
        assert 'm' in variables or 'v' in variables
        outputs.append((statistics, fields, variables))
    # the converted cfg carries its units, and the plots' table gives the unit of every output
    output_units = OutputUnits(read_physical_scales(converted))
    assert output_units.scales == units
    for old, new, integral in zip(*outputs, (True, False, False)):
        assert set(old) == set(new)
        for name, values in new.items():
            scale = max(np.max(np.abs(values)), 0.01)
            difference = np.max(np.abs(old[name] / output_units.factor(name, integral) - values)) / scale
            assert difference < TOLERANCE, (name, difference)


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
