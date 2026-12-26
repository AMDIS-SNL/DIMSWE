"""TEMPORARY: training on every fifth step of T-full (H1). sparse.py stage loss start seed maxiter, one process per stage

stage: prep (truth, start), train, validate, rates. loss: trajectory | windowed | dense.
start: old (target analytic), formula (the fast limit's own step from the observed states, misfit of target truth), reference (target truth)
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import csv

import yaml
from mpi4py import MPI

stage, which, start, seed, maxiter = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
from run_model import run_model
from tests.workflow_runs import on_root
from tmp_pilot.cases import K_R, Q_P, case, changes
from workflows import optimize_params, pretrain_nn, validate
from workflows.common import dump_yaml, resolve_truth_runs

comm, clock = MPI.COMM_WORLD, time.time()
root = Path('pilot-runs').resolve() / f'sparse-{which}-{start}-{seed}'
truth = root / 't-full'
on_root(lambda: truth.mkdir(parents=True, exist_ok=True))
OBSERVED = [0, 5, 10, 15, 20]
LOSSES = {'trajectory': {'type': 'trajectory', 'obs_every': 5}, 'windowed': {'type': 'windowed', 'window_steps': 5}, 'dense': {'type': 'trajectory', 'obs_every': 1}}


def say(*args):
    if comm.rank == 0:
        print('SPARSE', which, start, *args, '(%.0f s)' % (time.time() - clock), flush=True)


def main(module, *args):
    sys.argv = [module.__name__, *map(str, args)]
    module.main()


def model(weights=None):
    target = case('h1', physics='nn')
    target['neuralthreewayphysics'].update(rate_scale=0.1, seed=seed, features='scaled', weights_file=weights)
    return target


def fit(name, truth=None, **settings):
    """Offline fit; returns the weights file."""
    on_root(dump_yaml, {'pretrain_name': name, 'truth': truth or {'runs': [str(root / 't-full')]}, 'model_changes': changes(model()), 'block': 'neuralthreewayphysics',
                        'optimizer': {'maxiter': 3000, 'gtol': 1e-12, 'ftol': 1e-14}, 'output_root': str(root / 'pretrain'), **settings},
            root / f'{name}.cfg')
    main(pretrain_nn, root / f'{name}.cfg')
    say('fit', name, 'done')
    return str(root / 'pretrain' / name / 'weights.npz')


weights = root / 'pretrain' / 'start' / 'weights.npz'
if stage == 'prep':
    p = case('h1')
    p['output'].update(outfile_name=str(truth / 'sim'), loglevel=0)
    on_root(dump_yaml, p, truth / 'run.cfg')
    run_model(p)
    say('truth done')
    if start == 'old':
        fit('start', target='analytic', outputs=OBSERVED, reference_rates={'k_r': K_R, 'q_p': Q_P})
    elif start == 'reference':
        fit('start', target='truth', outputs=list(range(20)))
    else:
        # the observed states with the fast limit as physics: one step of the known dynamics and the known formula
        formula = root / 'formula'
        on_root(lambda: formula.mkdir(exist_ok=True))
        on_root(dump_yaml, case('h1', physics='fast'), formula / 'run.cfg')
        on_root(lambda: (formula / 'sim.h5').symlink_to(truth / 'sim.h5'))
        fit('start', target='truth', outputs=OBSERVED, truth={'runs': [str(formula)]})
elif stage == 'train':
    on_root(dump_yaml, {'optimization_name': 'opt', 'truth': {'runs': [str(truth)], 'mode': 'per-run'}, 'target': 'coeffs', 'parameters': {},
                        'model_changes': changes(model(str(weights))), 'window': {'start_index': 0, 'num_steps': 20}, 'losses': [LOSSES[which]],
                        'normalize': True, 'optimizer': {'method': 'L-BFGS-B', 'maxiter': maxiter, 'gtol': 1.0e-10, 'ftol': 1.0e-14,
                                                         'weight_decay': 1.0e-8}, 'output_root': str(root)}, root / 'opt.cfg')
    main(optimize_params, root / 'opt.cfg')
    say('optimization done')
elif stage == 'validate':
    main(validate, root / 'opt', '--fields', 'h', 'S', 'v', 'Qv', 'Qc', 'Qr')
    if comm.rank == 0:
        for path in sorted((root / 'opt').rglob('errors.csv')):
            for row in csv.DictReader(open(path)):
                if row['output_index'] in ('5', '10', '20', '40', '60'):
                    say(path.parent.name, 'output', row['output_index'],
                        ' '.join('%s %.4f' % (f, float(row[f + '__rel_l2'])) for f in ('v', 'h', 'S', 'Qv', 'Qc', 'Qr')))
else:
    from dimswe.ml.networks import load_params
    result = yaml.safe_load(next((root / 'opt').glob('*/result.yaml')).read_text())
    files = {'start': str(weights), 'optimal': result['networks']['neuralthreewayphysics']['optimal_weights_file']}
    say('loss %.3e -> %.3e' % (result['initial_loss'], result['final_loss']))
    runs = resolve_truth_runs({'runs': [str(truth)]}, root)
    for label, outputs in (('steps 0-19', list(range(0, 20, 2))), ('steps 20-59', list(range(20, 60, 4)))):
        spec = {'outputs': outputs, 'model_changes': changes(model()), 'block': 'neuralthreewayphysics', 'target': 'truth', 'reference_rates': {}}
        data, owner = pretrain_nn.gather_physics_stages(spec, runs)
        if comm.rank == 0:
            terms = pretrain_nn.physics_stage_loss(owner, data)[1]
            for name, path in files.items():
                say('rates', name, label, ' '.join('%s %.1f%%' % (n, 100 * float(v) ** .5) for n, v in terms(load_params(path, owner.network)).items()))
        comm.barrier()
