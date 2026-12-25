"""TEMPORARY (Phase 0 of plans/learned-microphysics-report-plan.md): cfgs of the pilot runs. Pure Python."""
from copy import deepcopy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DT, STEPS = 0.0137, 60          # at 25 x 25 cells; the step falls with the cell size
K_CV, K_R, Q_P = 97.2, 5.0, 0.005
RATE_SCALE = 73.0               # q0/dt at 25 x 25, fixed so that weights keep their meaning
TEMPLATES = {'h1': 'mtswe-h1-threewaymetric.cfg', 'lp': 'mtswe-lp-physics.cfg', 'lpe': 'mtswe-lp-entropy-threewaymetric.cfg'}
SHARED = 1.7e-4                 # nu = kappa = D of thermoviscousmetric in the runs with shared dissipation
FLOWS = {
    'doublevortex': {'ox': 0.1, 'oy': 0.1, 'Bu': 13.8, 'Ro': 0.84},
    'gravitywave': {'mode': 'pulse', 'height_amplitude': 0.1, 'width': 0.05, 'Bu': 31.1},
    'isolatedvortices': {'n_vortices': 2, 'ox': 0.1, 'oy': 0.0, 'signs': [1, 1], 'radius': 0.1, 'Bu': 7.79, 'Ro': 0.3},
    'vortexovertopography': {'topography': 'seamount', 'topography_height': 0.1, 'topography_width': 0.05, 'ox': 0.1,
                             'oy': 0.0, 'radius': 0.05, 'Bu': 31.1, 'Ro': 0.3},
    'TC5': {}, 'densitywave': {},
}


def case(kind, n=25, physics='full', flow='doublevortex', k_r=K_R, k_cv=K_CV, limiter='on', shared=False, network=None):
    """The cfg of one run. physics: full (threewaymetric), fast (threewayphysics, 3 Newton steps), nn, mobility, none.

    limiter: on, off, or noratio (lpe: positivity only).
    """
    with open(ROOT / TEMPLATES[kind]) as handle:
        p = yaml.safe_load(handle)
    factor = n // 25
    substeps = {1: 3, 2: 2, 4: 1}[factor]
    p['mesh'].update(nx=n, ny=n)
    p['initial-conditions'] = {'name': flow, 'tracer_init_conds': [], 'dg_tracer_init_conds': [], 'subsaturation': 0.0, **FLOWS[flow]}
    for block in ('threewaymetric', 'threewayphysics'):
        p.pop(block, None)
    stages = [('model', 'RK4' if kind == 'h1' else 'SSPKG64', 2)]
    if kind == 'h1':
        stages += [('hyperviscosity', 'Euler', 1), ('dg1limiter', 'SSPRK43', 2)]
    brackets = []
    if shared:
        brackets.append('thermoviscousmetric')
        stages.append(('thermoviscousmetric', 'SSPRK33', 1))
        p['thermoviscousmetric'] = {'nu': SHARED, 'kappa': SHARED, 'D_v': SHARED, 'D_c': SHARED, 'D_r': SHARED}
    if kind == 'lpe' and limiter == 'on':
        stages.append(('ratiolimiter', 'Euler', 1))
    if limiter != 'off':
        stages.append(('positivitylimiter', 'Euler', 1))
    if limiter == 'off':
        p['spatial-discretization']['positivity_limiter'] = {'densities': []}
    if limiter == 'noratio':
        p['spatial-discretization']['positivity_limiter'] = {'ratio_bounds': 'none'}
    if physics in ('full', 'mobility'):
        brackets.append('threewaymetric')
        stages.append(('threewaymetric', 'SSPRK33', substeps))
        p['threewaymetric'] = {'k_cv': k_cv, 'k_rv': 0.0, 'k_r': k_r, 'q_p': Q_P, 'switch': 'rational', 'switch_scale': 5.0e-5,
                               'switch_relative': 1.0, 'treat_as_coeffs': False}
        if physics == 'mobility':
            p['threewaymetric'].update(treat_as_coeffs=True, coeffs=['k_cv'],
                                       networks={'mobility': {'mode': 'rates', 'hidden': [16, 16], 'activation': 'tanh', 'seed': 0}})
    elif physics == 'fast':
        stages.append(('threewayphysics', 'Euler', 1))
        p['threewayphysics'] = {'newton_iterations': 3, 'k_r': k_r, 'q_p': Q_P, 'treat_as_coeffs': False}
    elif physics == 'nn':
        stages.append(('neuralthreewayphysics', 'Euler', 1))
        p['neuralthreewayphysics'] = network or {'mode': 'rates', 'hidden': [16, 16], 'activation': 'tanh', 'seed': 0,
                                                 'rate_scale': RATE_SCALE, 'weights_file': None}
    p['model']['metric_bracket'] = brackets or 'none'
    p['model']['forcing_terms'] = [name for name, _, _ in stages if name != 'model' and name not in brackets]
    p['timestepping'].update(dt=DT / factor, dt_type='direct', num_steps=STEPS * factor, termlist=[[s[0]] for s in stages],
                             timestepper_list=[s[1] for s in stages], subcycle_list=[s[2] for s in stages])
    p['output'].update(output_freq=1, stat_freq=1, output_aux_vars=False)
    return p


def changes(target):
    """The model_changes of a spec that turn a truth cfg of the same kind into target."""
    overrides = {'model.' + key: deepcopy(target['model'][key]) for key in ('metric_bracket', 'forcing_terms')}
    overrides.update({'timestepping.' + key: deepcopy(target['timestepping'][key])
                      for key in ('termlist', 'timestepper_list', 'subcycle_list')})
    blocks = {name: deepcopy(target[name]) for name in ('threewaymetric', 'threewayphysics', 'neuralthreewayphysics') if name in target}
    return {'overrides': overrides, 'blocks': blocks}
