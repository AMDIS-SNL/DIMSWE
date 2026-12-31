"""Reference results of the thermal shallow-water models: short runs, their outputs, and the initial conditions.

The models once had a dimensional form as well, and every constant was checked by comparing the two forms to round-off
(plans/nondimensional-tswe-plan.md, section 6). The values in ``shallow_water_references.json`` were computed with the
nondimensional code that had passed that comparison, just before the dimensional form was removed. They take over its role:
a changed default, unit or formula shows up as a difference (``tests/integration/test_shallow_water_references.py``).
The cases with ``threewaymetric`` were computed again when its switch began to read the discrete affinity, and the H1 cases
when the density and momentum equations of H1 became one antisymmetric form. ``h1-nn-energy-mobility`` was computed once
more when the learned mobility on H1 began to see every cell's own water at the points on its edges. The CF cases were computed
again when the recovered velocity U became the default of ``density_velocity`` and ``vorticity_velocity``. ``cf-limited`` and
``lp-limited-thermoviscous`` were computed again when the limited water began to use the flux that is consistent with the depth
(``positivity_limiter.flux: auto``); their values moved by at most 4e-9.

What is stored are the minimum, the maximum and the root mean square of every field at its nodes. They do not depend on the
numbering of the mesh, so they hold for every Firedrake version. All solves are direct, because the iterates of a CG solve
depend on its tolerance.

To write the file again after an intended change of the models (Firedrake main, for the learned components):

    python -m tests.shallow_water_references tests/shallow_water_references.json
"""
import json
import sys
from pathlib import Path

import numpy as np

from dimswe.parameters import get_parameters
from tests.nondimensional_helpers import fill_moist_state, initial_fields, run_steps

REFERENCE_FILE = Path(__file__).with_suffix('.json')
NUM_STEPS = 2
UNLIMITED = {'spatial-discretization.positivity_limiter': {'densities': []}}
FACES = {'x': ('left', 'right'), 'y': ('bottom', 'top')}
CHANNEL = {'type': 'rectangle', 'periodic_directions': ['x']}

# Dry runs with topography, boundaries, a β-plane and in 1D, on 6 x 6 cells without the positivity limiter.
# name: (cfg, H1 model or bracket, initial-conditions keys, periodic directions or None, boundary type)
DRY_CASES = {
    'h1-hyperviscosity': ('tests/tswe_small.cfg', 'h1', {}, None, None),
    'cf-walls': ('tests/tswe-cf-walls.cfg', 'cf', {}, None, None),
    'cf-q-walls': ('tests/tswe-cf-q-walls.cfg', 'cf', {}, None, None),
    'cf-galewsky-channel': ('cfg/tswe-galewsky-channel.cfg', 'cf', {}, None, None),
    'cf-beta-channel': ('cfg/tswe-isolatedvortices-betachannel.cfg', 'cf', {}, None, None),
    # the plane wave gives time-dependent data on the open faces, so it also checks the stage times
    'cf-natural': ('cfg/tswe-gravitywave-planewave.cfg', 'cf', {'amplitude': 0.05}, [], 'natural'),
    'lp-natural': ('cfg/tswe-gravitywave-planewave.cfg', 'lp', {'amplitude': 0.05}, [], 'natural'),
    'lp-beta-channel-natural': ('cfg/tswe-isolatedvortices-betachannel.cfg', 'lp', {}, ['x'], 'natural'),
    'h1-topography': ('tests/tswe_small.cfg', 'h1',
                      {'name': 'vortexovertopography', 'Bu': 31.1, 'Ro': 0.3, 'lambda': 0.9}, None, None),
    'cf-lake-at-rest': ('cfg/tswe-isolatedvortices.cfg', 'cf', {'name': 'vortexovertopography', 'Ro': 0.0}, None, None),
    'cf-1d': ('cfg/tswe-gravitywave.cfg', 'cf', None, None, None),
}

RESIDUAL_ENERGY = {'architecture': 'residual', 'hidden': [6], 'residual_scale': 0.05}
MOBILITY = {'mobility': {'mode': 'residual', 'hidden': [6]}}
NEURAL_PHYSICS = {'model.forcing_terms': ['neuralthreewayphysics'],
                  'timestepping.termlist': [['model'], ['neuralthreewayphysics']]}
# Moist runs from the state of ``fill_moist_state``, in which every phase change is active.
# name: (cfg, changes by dotted path)
MOIST_CASES = {
    'cf': ('tests/mtswe-cf.cfg', {}),
    'lp': ('tests/mtswe-lp.cfg', {}),
    'cf-physics': ('tests/mtswe-cf-physics.cfg', {}),
    'cf-threewaymetric': ('tests/mtswe-cf-threewaymetric.cfg', {}),
    'lp-threewaymetric-entropy': ('tests/mtswe-cf-threewaymetric.cfg', {'model.thermo_variable': 'entropy',
                                                                        'model.poisson_bracket': 'lp'}),
    'h1-threewaymetric': ('tests/mtswe-h1-threewaymetric.cfg', {}),
    'cf-tswe-entropy': ('tests/mtswe-cf.cfg', {'model.hamiltonian': 'tswe', 'model.thermo_variable': 'entropy'}),
    'cf-entropy': ('tests/mtswe-cf.cfg', {'model.thermo_variable': 'entropy'}),
    'lp-physics-entropy': ('tests/mtswe-lp-physics.cfg', {'model.thermo_variable': 'entropy',
                                                          'threewayphysics.newton_iterations': 3}),
    # q_sat depends on h + 2b, and every default of the block and of the case is left to the code
    'cf-topography-metric-defaults': ('tests/mtswe-cf-threewaymetric.cfg', {
        'initial-conditions': {'name': 'vortexovertopography', 'tracer_init_conds': [], 'dg_tracer_init_conds': []},
        'threewaymetric': {}}),
    'h1-metric-rain-tanh': ('tests/mtswe-h1-threewaymetric.cfg', {'threewaymetric.k_rv': 17.5,
                                                                  'threewaymetric.switch': 'tanh'}),
    'lp-idealgas-metric': ('tests/mtswe-cf-threewaymetric.cfg', {
        'model.entropy': 'idealgas', 'model.thermo_variable': 'entropy', 'model.poisson_bracket': 'lp',
        # q_sat = 1 at rest
        'thermodynamics': {'L': 0.01, 'c': 3.0, 'R_v': 0.04, 'q_star': 0.225}}),
}
# Runs with the default positivity limiter, whose forms take minutes to compile. As MOIST_CASES.
LIMITED_CASES = {
    'cf-limited': ('cfg/mtswe-cf-physics.cfg', {'mesh.nx': 6, 'mesh.ny': 6}),
    'lp-limited-thermoviscous': ('tests/mtswe-lp-thermoviscous.cfg', {}),
    'h1-limited': ('cfg/mtswe-h1-physics.cfg', {'mesh.nx': 6, 'mesh.ny': 6}),
}
# Learned components with random weights (Firedrake main). As MOIST_CASES.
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
        **NEURAL_PHYSICS, 'neuralthreewayphysics': {'mode': 'residual', 'hidden': [6], 'k_r': 0.146, 'q_p': 0.05}}),
    'lp-nn-physics-rates': ('tests/mtswe-lp-physics.cfg', {
        **NEURAL_PHYSICS, 'neuralthreewayphysics': {'mode': 'rates', 'hidden': [6], 'rate_scale': 2.9}}),
}
# run_model runs whose statistics, diagnostics and auxiliary variables are stored.
OUTPUT_CASES = ('cf-threewaymetric', 'lp-threewaymetric-entropy', 'h1-threewaymetric', 'cf-beta-channel')

# Initial conditions: id: (initial-conditions keys, mesh overrides), at time 0.17 (the plane wave depends on it)
INITIAL_CONDITIONS = {
    'doublevortex': ({'ox': 0.1, 'oy': 0.15}, {}),
    'TC2': ({}, {}),
    # 6 x 6 cells put a DG2 node on the mountain top; coarser meshes miss the mountain
    'TC5': ({'subsaturation': 0.01}, {'nx': 6, 'ny': 6}),
    'densitywave': ({}, {}),
    'gaussian': ({}, {'type': 'line-periodic'}),
    'isolatedvortices': ({}, {}),
    'isolatedvortices-beta': ({'n_vortices': 1, 'mode_amplitude': 0.1, 'beta': 5.83}, CHANNEL),
    'isolatedvortices-entropy': ({'thermo_input': 'entropy', 'subsaturation': 0.01}, {}),
    'vortexovertopography': ({}, {}),
    'vortexovertopography-ridge': ({'topography': 'ridge', 'lambda': 0.8}, {}),
    'vortexovertopography-geostrophic-beta': ({'balance': 'geostrophic', 'beta': 5.83}, CHANNEL),
    'galewsky': ({'perturbation_buoyancy': 0.02}, {}),
    'galewsky-beta': ({'beta': 25.6, 'Ly': 0.353}, CHANNEL),
    'gravitywave': ({'buoyancy_amplitude': 0.02}, {}),
    'gravitywave-planewave': ({'mode': 'plane-wave', 'wave_numbers': [2, 1]}, {}),
    'gravitywave-equatorial': ({'Bu': float('inf'), 'beta': 5.83}, CHANNEL),
    'geostrophicturbulence': ({}, {}),
    'geostrophicturbulence-random': ({'buoyancy': 'random', 'Ro': 0.43}, {}),
}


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


def dry_parameters(case):
    """The parameters of one of DRY_CASES."""
    cfg, form, ics, periodic, boundary = DRY_CASES[case]
    parameters = changed_parameters(cfg, UNLIMITED)
    parameters['mesh'].update(nx=6, ny=6)
    if form != 'h1':
        parameters['model'].update(type='metriplectic', poisson_bracket=form)
        parameters['timestepping'].update(method='RK4')
    if not cfg.startswith('tests/'):
        # 0.02 of the time a gravity wave takes to cross a cell; the test cfgs have their own step
        parameters['timestepping'].update(dt_type='direct', dt=3.43e-3)
    if case == 'cf-1d':
        parameters['initial-conditions'] = {'name': 'gaussian', 'tracer_init_conds': [], 'dg_tracer_init_conds': []}
        parameters['mesh'] = {'type': 'line-periodic', 'nx': 12, 'simplicial_cells': False}
    else:
        parameters['initial-conditions'].update(ics)
    if periodic is not None:
        parameters['mesh'].update(type='rectangle', periodic_directions=periodic)
        parameters['model']['boundary_conditions'] = {face: boundary for direction, faces in FACES.items()
                                                      if direction not in periodic for face in faces}
    return parameters


def case_parameters(case):
    """The parameters of a run."""
    if case in DRY_CASES:
        return dry_parameters(case)
    return changed_parameters(*{**MOIST_CASES, **LIMITED_CASES, **LEARNED_CASES}[case])


def initial_condition_parameters(case):
    """The parameters of one of INITIAL_CONDITIONS: only the listed keys are given, so the rest are the case's defaults."""
    ics, mesh = INITIAL_CONDITIONS[case]
    parameters = get_parameters('tests/mtswe-cf.cfg')
    parameters['initial-conditions'] = {'name': case.split('-')[0], 'tracer_init_conds': [], 'dg_tracer_init_conds': [], **ics}
    parameters['mesh'].update({'nx': 4, 'ny': 4, **mesh})
    return parameters


def summary(values):
    """[minimum, maximum, root mean square] of an array."""
    values = np.asarray(values, dtype=float)
    return [float(np.min(values)), float(np.max(values)), float(np.sqrt(np.mean(values ** 2)))]


def run_summary(case, parameters=None):
    """``{variable: summary}`` of the state after NUM_STEPS steps, and of the total energy.

    Args:
        case: a run.
        parameters: used instead of the case's own parameters, if given.
    """
    parameters = case_parameters(case) if parameters is None else parameters
    end = run_steps(parameters, NUM_STEPS, moist_state=case not in DRY_CASES, random_weights=case in LEARNED_CASES)[1]
    return {name: summary(values) for name, values in end.items() if name != 'mesh'}


def initial_condition_summary(case):
    """``{field: summary}`` of an initial condition."""
    fields = initial_fields(initial_condition_parameters(case), 0.17)
    return {name: summary(values) for name, values in fields.items() if name != 'mesh'}


def output_summary(case, outfile):
    """``{output: summary}`` of a run_model run: its statistics, diagnostic fields and auxiliary variables at the last step.

    The β-channel takes its time step from ``dt_type: cfl``; the step is stored as ``dt``.

    Args:
        case: one of OUTPUT_CASES.
        outfile: path of the run's output, without a suffix.
    """
    from firedrake import Function, FunctionSpace, VectorFunctionSpace

    from dimswe.parameters import overall_solver_parameters
    from run_model import run_model
    parameters = case_parameters(case)
    for section in ('output', 'plot'):  # the H1 cfg has none, as it is not made for run_model
        parameters.setdefault(section, get_parameters('tests/mtswe-cf-threewaymetric.cfg')[section])
    parameters['timestepping'].update(num_steps=NUM_STEPS)
    parameters['output'].update(loglevel=-1, output_freq=1, stat_freq=1, outfile_name=str(outfile))
    if case in DRY_CASES:
        parameters['timestepping'].update(dt_type='cfl', cfl_const=0.5)
    variables = {}

    def moist_start(model, xn, t):
        """Start from the moist state."""
        fill_moist_state(model, dict(zip(model.get_x_var_list(), xn[0].subfunctions)))

    def sample_last(model, xn, xn_sub, t, step, output_step):
        """Point values of the auxiliary variables at the last output."""
        if step == NUM_STEPS:
            for name in model.get_aux_var_list():
                field = xn_sub[name]
                make_space = VectorFunctionSpace if len(field.ufl_shape) == 1 else FunctionSpace
                space = make_space(model.mesh, 'DG', model.spaces.order)
                variables[name] = Function(space).interpolate(field).dat.data_ro.copy()

    direct, saved = {'ksp_type': 'preonly', 'pc_type': 'lu'}, dict(overall_solver_parameters)
    try:
        overall_solver_parameters.update({name: direct for name, options in saved.items() if options.get('ksp_type') == 'cg'})
        model = run_model(parameters, initial_state=None if case in DRY_CASES else moist_start, output_callback=sample_last)
    finally:
        overall_solver_parameters.update(saved)
    results = {'dt': summary([parameters['timestepping']['dt']])}
    results.update({'statistic ' + name: summary(np.asarray(values, dtype=float)[-1])
                    for name, values in model.get_statistics().items()})
    results.update({'diagnostic ' + name: summary(field.dat.data_ro) for name, field in model.get_diagnostics().items()})
    results.update({'auxiliary ' + name: summary(values) for name, values in variables.items()})
    return results


def differences(results, reference, floor=1e-2):
    """``{name: relative difference}`` of two dicts of summaries, relative to the largest absolute value of the field.

    Args:
        results, reference: ``{name: [min, max, rms]}`` with the same names.
        floor: smallest scale in model units, for fields that are zero up to round-off.
    """
    assert set(results) == set(reference), set(results) ^ set(reference)
    return {name: float(np.max(np.abs(np.subtract(values, reference[name]))) / max(np.max(np.abs(reference[name])), floor))
            for name, values in results.items()}


def compute_references(directory):
    """All references: ``{'runs': ..., 'outputs': ..., 'initial_conditions': ...}``, each by case."""
    runs = [*DRY_CASES, *MOIST_CASES, *LIMITED_CASES, *LEARNED_CASES]
    return {'runs': {case: run_summary(case) for case in runs},
            'outputs': {case: output_summary(case, Path(directory) / case) for case in OUTPUT_CASES},
            'initial_conditions': {case: initial_condition_summary(case) for case in INITIAL_CONDITIONS}}


def read_references():
    """The stored references, as ``compute_references`` returns them."""
    return json.loads(REFERENCE_FILE.read_text(encoding='utf-8'))


def format_references(references):
    """The references as JSON text with one field per line, so that a change can be read in a diff."""
    def entries(values, depth):
        """The items of a dict, indented by depth."""
        lines = [' ' * depth + json.dumps(key) + ': ' + (entries(value, depth + 1) if isinstance(value, dict) else json.dumps(value))
                 for key, value in values.items()]
        return '{\n' + ',\n'.join(lines) + '\n' + ' ' * (depth - 1) + '}'
    return entries(references, 1) + '\n'


def main():
    """Compute the references and write them to the path on the command line."""
    import tempfile
    with tempfile.TemporaryDirectory() as directory:
        references = compute_references(directory)
    Path(sys.argv[1]).write_text(format_references(references), encoding='utf-8')


if __name__ == '__main__':
    main()
