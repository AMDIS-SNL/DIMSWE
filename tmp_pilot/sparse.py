"""TEMPORARY: training on every fifth step of T-full (H1), from the fit to the fast limit's rates. sparse.py trajectory|windowed seed maxiter

With 'trajectory' it first fits the reference (target: truth) and evaluates it in the model.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import csv

import yaml
from mpi4py import MPI

which, seed, maxiter = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
from run_model import run_model
from tests.workflow_runs import on_root
from tmp_pilot.cases import K_R, Q_P, case, changes
from workflows import optimize_params, pretrain_nn, validate
from workflows.common import dump_yaml, resolve_truth_runs

comm, clock = MPI.COMM_WORLD, time.time()
root = Path('pilot-runs').resolve() / f'sparse-{which}-{seed}'
truth = root / 't-full'
on_root(lambda: truth.mkdir(parents=True, exist_ok=True))
OBSERVED = [0, 5, 10, 15, 20]
LOSSES = {'trajectory': {'type': 'trajectory', 'obs_every': 5}, 'windowed': {'type': 'windowed', 'window_steps': 5}}


def say(*args):
    if comm.rank == 0:
        print('SPARSE', which, *args, '(%.0f s)' % (time.time() - clock), flush=True)


def main(module, *args):
    sys.argv = [module.__name__, *map(str, args)]
    module.main()


def model(weights=None):
    target = case('h1', physics='nn')
    target['neuralthreewayphysics'].update(rate_scale=0.1, seed=seed, features='scaled', weights_file=weights)
    return target


def fit(name, **settings):
    """Offline fit; returns the weights file."""
    on_root(dump_yaml, {'pretrain_name': name, 'truth': {'runs': [str(truth)]}, 'model_changes': changes(model()), 'block': 'neuralthreewayphysics',
                        'optimizer': {'maxiter': 3000, 'gtol': 1e-12, 'ftol': 1e-14}, 'output_root': str(root / 'pretrain'), **settings},
            root / f'{name}.cfg')
    main(pretrain_nn, root / f'{name}.cfg')
    say('fit', name, 'done')
    return str(root / 'pretrain' / name / 'weights.npz')


p = case('h1')
p['output'].update(outfile_name=str(truth / 'sim'), loglevel=0)
on_root(dump_yaml, p, truth / 'run.cfg')
run_model(p)
say('truth done')
runs = resolve_truth_runs({'runs': [str(truth)]}, root)
stages = {}
for label, outputs in (('steps 0-19', list(range(20))), ('steps 20-59', list(range(20, 60)))):
    spec = {'outputs': outputs, 'model_changes': changes(model()), 'block': 'neuralthreewayphysics', 'target': 'truth', 'reference_rates': {}}
    data, owner = pretrain_nn.gather_physics_stages(spec, runs)
    stages[label] = pretrain_nn.physics_stage_loss(owner, data)[1]
say('truth stages done')


def rate_errors(name, weights):
    """Relative errors of the rates at the states the truth's physics sees."""
    from dimswe.ml.networks import load_params
    theta = load_params(weights, owner.network)
    if comm.rank == 0:
        for label, terms in stages.items():
            print('SPARSE', which, 'rates', name, label, ' '.join('%s %.1f%%' % (n, 100 * float(v) ** .5) for n, v in terms(theta).items()), flush=True)


def train(name, weights, loss, maxiter):
    """Train from weights, validate, and print the forecast errors."""
    on_root(dump_yaml, {'optimization_name': name, 'truth': {'runs': [str(truth)], 'mode': 'per-run'}, 'target': 'coeffs', 'parameters': {},
                        'model_changes': changes(model(weights)), 'window': {'start_index': 0, 'num_steps': 20}, 'losses': [loss], 'normalize': True,
                        'optimizer': {'method': 'L-BFGS-B', 'maxiter': maxiter, 'gtol': 1.0e-10, 'ftol': 1.0e-14, 'weight_decay': 1.0e-8},
                        'output_root': str(root)}, root / f'{name}.cfg')
    main(optimize_params, root / f'{name}.cfg')
    say(name, 'optimization done')
    main(validate, root / name, '--fields', 'h', 'S', 'v', 'Qv', 'Qc', 'Qr')
    comm.barrier()
    for path in sorted((root / name).glob('*/result.yaml')):
        result = yaml.safe_load(path.read_text())
        rate_errors(name + ' optimal', result['networks']['neuralthreewayphysics']['optimal_weights_file'])
        say(name, 'loss %.3e -> %.3e' % (result['initial_loss'], result['final_loss']))
    if comm.rank == 0:
        for path in sorted((root / name).rglob('errors.csv')):
            for row in csv.DictReader(open(path)):
                if row['output_index'] in ('5', '20', '40', '60'):
                    print('SPARSE', which, name, path.parent.name, 'output', row['output_index'],
                          ' '.join('%s %.4f' % (f, float(row[f + '__rel_l2'])) for f in ('v', 'h', 'S', 'Qv', 'Qc', 'Qr')), flush=True)


start = fit('start', target='analytic', outputs=OBSERVED, reference_rates={'k_r': K_R, 'q_p': Q_P})
rate_errors('start', start)
train('sparse', start, LOSSES[which], maxiter)
if which == 'trajectory':
    reference = fit('reference', target='truth', outputs=list(range(20)))
    rate_errors('reference', reference)
    train('dense-from-reference', reference, {'type': 'trajectory', 'obs_every': 1}, 2)
