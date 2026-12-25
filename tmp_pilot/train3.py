"""TEMPORARY: training on T-full (H1) with a better scaled rate network. train3.py start features seed maxiter

start: pretrained (on pre-physics states) | random | residual (from wrong k_r, q_p); features: new | old
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
from mpi4py import MPI

start_from, features, seed, maxiter = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
from dimswe.ml import rates as rates_module

if features == 'new':
    import jax.numpy as jnp

    def scaled_features(self, z):
        """Inputs of order 1 where the physics acts: the supersaturation itself, cloud and rain in units of their size."""
        qv, qc, qr, s, h, q_sat, b = (z[i] for i in range(rates_module.N_FEATURES))
        return jnp.stack([(qv - q_sat) / self.q0 / 1e-3, qc / self.q0 / 1e-2, qr / self.q0 / 1e-2, (s / self.g - 1.0) / 0.05,
                          (h / self.H0 - 1.0) / 0.1, q_sat / self.q0 - 1.0, b / self.H0 / 0.1])

    rates_module.PhysicsRate.features = scaled_features

from firedrake import CheckpointFile
from run_model import run_model
from tests.gradient_helpers import build_model
from tests.workflow_runs import on_root
from tmp_pilot.cases import K_R, Q_P, case, changes
from workflows import optimize_params, pretrain_nn, validate
from workflows.common import dump_yaml
from workflows.opt_helpers import copy_function_data

comm = MPI.COMM_WORLD
root = Path('pilot-runs').resolve() / f'train3-{start_from}-{features}-{seed}'
truth, before = root / 't-full', root / 'pre-physics'
on_root(lambda: [d.mkdir(parents=True, exist_ok=True) for d in (truth, before)])
clock = time.time()


def say(*args):
    if comm.rank == 0:
        print('TRAIN', start_from, features, seed, *args, '(%.0f s)' % (time.time() - clock), flush=True)


def main(module, *args):
    sys.argv = [module.__name__, *map(str, args)]
    module.main()


p = case('h1')
p['output'].update(outfile_name=str(truth / 'sim'), loglevel=0)
on_root(dump_yaml, p, truth / 'run.cfg')
run_model(p)
say('truth done')
if start_from == 'residual':
    target = case('h1', physics='nn', network={'mode': 'residual', 'hidden': [16, 16], 'activation': 'tanh', 'seed': seed, 'k_r': 3.0, 'q_p': 0.008,
                                               'treat_as_coeffs': False, 'weights_file': None})
else:
    target = case('h1', physics='nn')
    target['neuralthreewayphysics'].update(rate_scale=0.1, seed=seed)
if start_from == 'pretrained':
    # the state that the physics stage sees: one step without physics from every saved state
    with CheckpointFile(str(truth / 'sim.h5'), 'r') as source, CheckpointFile(str(before / 'sim.h5'), 'w') as out:
        mesh = source.load_mesh()
        s = build_model(parameters=case('h1', physics='none'), mesh=mesh)
        x1, x1s, _ = s.model.get_full_var('x1', split_x_and_aux=True)
        out.save_mesh(mesh)
        for k in range(20):
            copy_function_data(s.x0[0], source.load_function(mesh, 'xn0', idx=k))
            s.timestepper.take_forward_step(x1, x1s, s.x0, 0.0, s.dt)
            s.x0[0].assign(x1[0])
            out.save_function(s.x0[0], idx=k, name='xn0')
    q = case('h1')
    q['timestepping']['num_steps'] = 19
    on_root(dump_yaml, q, before / 'run.cfg')
    say('pre-physics states done')
    on_root(dump_yaml, {'pretrain_name': 'rates', 'truth': {'runs': [str(before)]}, 'outputs': None, 'model_changes': changes(target),
                        'block': 'neuralthreewayphysics', 'reference_rates': {'k_r': K_R, 'q_p': Q_P},
                        'optimizer': {'maxiter': 3000, 'gtol': 1e-12}, 'output_root': str(root / 'pretrain')}, root / 'pretrain.cfg')
    main(pretrain_nn, root / 'pretrain.cfg')
    target['neuralthreewayphysics']['weights_file'] = str(root / 'pretrain' / 'rates' / 'weights.npz')
    say('pretraining done')
on_root(dump_yaml, {'optimization_name': 'opt', 'truth': {'runs': [str(truth)], 'mode': 'per-run'}, 'target': 'coeffs', 'parameters': {},
                    'model_changes': changes(target), 'window': {'start_index': 0, 'num_steps': 20},
                    'losses': [{'type': 'trajectory', 'obs_every': 1}], 'normalize': True,
                    'optimizer': {'method': 'L-BFGS-B', 'maxiter': maxiter, 'gtol': 1.0e-10, 'ftol': 1.0e-14, 'weight_decay': 1.0e-8},
                    'output_root': str(root)}, root / 'optimize.cfg')
main(optimize_params, root / 'optimize.cfg')
say('optimization done')
main(validate, root / 'opt', '--fields', 'h', 'S', 'v', 'Qv', 'Qc', 'Qr')
say('validation done')
if comm.rank == 0:
    import csv
    for path in sorted((root / 'opt').rglob('errors.csv')):
        for row in csv.DictReader(open(path)):
            if row['output_index'] in ('5', '20', '40', '60'):
                print('TRAIN', start_from, features, seed, path.parent.name, 'output', row['output_index'],
                      ' '.join('%s %.4f' % (f, float(row[f + '__rel_l2'])) for f in ('v', 'h', 'S', 'Qv', 'Qc', 'Qr')), flush=True)
