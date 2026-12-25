"""TEMPORARY: convergence of training on T-full (H1). mpiexec -n 4 python tmp_pilot/train.py pretrained|random|scalar maxiter"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mpi4py import MPI

from run_model import run_model
from tests.workflow_runs import on_root
from tmp_pilot.cases import K_R, Q_P, case, changes
from workflows import optimize_params, pretrain_nn, validate
from workflows.common import dump_yaml

start_from, maxiter = sys.argv[1], int(sys.argv[2])
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
comm = MPI.COMM_WORLD
root = Path('pilot-runs').resolve() / f'train-{start_from}-{seed}'
truth = root / 't-full'
on_root(lambda: truth.mkdir(parents=True, exist_ok=True))
clock = time.time()


def say(*args):
    if comm.rank == 0:
        print('TRAIN', start_from, *args, '(%.0f s)' % (time.time() - clock), flush=True)


def main(module, *args):
    sys.argv = [module.__name__, *map(str, args)]
    module.main()


p = case('h1')
p['output'].update(outfile_name=str(truth / 'sim'), loglevel=0)
on_root(dump_yaml, p, truth / 'run.cfg')
run_model(p)
say('truth done')
target = case('h1', physics='fast' if start_from == 'scalar' else 'nn')
parameters = {}
if 'neuralthreewayphysics' in target:
    target['neuralthreewayphysics']['seed'] = seed
if start_from == 'scalar':       # E3's first row: what the fast limit can do today, from wrong values
    target['threewayphysics'].update(treat_as_coeffs=True)
    parameters = {'thermodynamics.L': {'initial': 0.008, 'bounds': [0.002, 0.03]}, 'threewayphysics.k_r': {'initial': 3.0, 'bounds': [0.0, 50.0]},
                  'threewayphysics.q_p': {'initial': 0.008, 'bounds': [0.0, 0.05]}}
if start_from == 'pretrained':
    on_root(dump_yaml, {'pretrain_name': 'rates', 'truth': {'runs': [str(truth)]}, 'outputs': list(range(21)), 'model_changes': changes(target),
                        'block': 'neuralthreewayphysics', 'reference_rates': {'k_r': K_R, 'q_p': Q_P},
                        'optimizer': {'maxiter': 2000}, 'output_root': str(root / 'pretrain')}, root / 'pretrain.cfg')
    main(pretrain_nn, root / 'pretrain.cfg')
    target['neuralthreewayphysics']['weights_file'] = str(root / 'pretrain' / 'rates' / 'weights.npz')
    say('pretraining done')
on_root(dump_yaml, {'optimization_name': 'opt', 'truth': {'runs': [str(truth)], 'mode': 'per-run'}, 'target': 'coeffs', 'parameters': parameters,
                    'model_changes': changes(target), 'window': {'start_index': 0, 'num_steps': 20},
                    'losses': [{'type': 'trajectory', 'obs_every': 1}], 'normalize': True,
                    'optimizer': {'method': 'L-BFGS-B', 'maxiter': maxiter, 'gtol': 1.0e-10, 'ftol': 1.0e-14,
                                  **({} if start_from == 'scalar' else {'weight_decay': 1.0e-6})},
                    'output_root': str(root)}, root / 'optimize.cfg')
main(optimize_params, root / 'optimize.cfg')
say('optimization done')
main(validate, root / 'opt', '--fields', 'h', 'S', 'v', 'Qv', 'Qc', 'Qr')
say('validation done')
if comm.rank == 0:
    for path in sorted((root / 'opt').rglob('errors-summary.yaml')) + sorted((root / 'opt').rglob('result.yaml')):
        print('=====', path, path.read_text(), sep='\n', flush=True)
