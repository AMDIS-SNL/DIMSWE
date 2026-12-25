"""TEMPORARY: offline fits of the scaled rate network on T-full (H1, 25 x 25), old target against new. fits.py nseeds"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
from mpi4py import MPI

from run_model import run_model
from tests.workflow_runs import on_root
from tmp_pilot.cases import K_R, Q_P, case, changes
from workflows import pretrain_nn as fitting
from workflows.common import dump_yaml, resolve_truth_runs

comm, clock = MPI.COMM_WORLD, time.time()
root = Path('pilot-runs').resolve() / 'fits'
truth = root / 't-full'
on_root(lambda: truth.mkdir(parents=True, exist_ok=True))


def say(*args):
    if comm.rank == 0:
        print('FIT', *args, '(%.0f s)' % (time.time() - clock), flush=True)


p = case('h1')
p['output'].update(outfile_name=str(truth / 'sim'), loglevel=0)
on_root(dump_yaml, p, truth / 'run.cfg')
run_model(p)
say('truth done')
target = case('h1', physics='nn')
target['neuralthreewayphysics'].update(rate_scale=0.1, features='scaled')
spec = {'outputs': list(range(20)), 'model_changes': changes(target), 'block': 'neuralthreewayphysics', 'target': 'truth', 'reference_rates': {}}
runs = resolve_truth_runs({'runs': [str(truth)]}, root)
data, owner = fitting.gather_physics_stages(spec, runs)
say('stages done:', data['points'].shape, 'projections', data['projectors'].shape)
forecast, _ = fitting.gather_physics_stages({**spec, 'outputs': list(range(20, 60))}, runs)
say('forecast stages done')
if comm.rank == 0:
    z = data['points'].reshape(-1, 7)
    d = z[:, 0] - z[:, 5]
    print('FIT states: q_v - q_sat min %.2e 1%% %.2e median %.2e max %.2e; points with cloud %.2f; rms net %.3e rain %.3e'
          % (d.min(), np.quantile(d, .01), np.median(d), d.max(), (z[:, 1] > 1e-5).mean(), *np.sqrt((data['changes'] ** 2).mean((0, 1)))), flush=True)
    loss, terms = fitting.physics_stage_loss(owner, data)
    _, later = fitting.physics_stage_loss(owner, forecast)
    old, _ = fitting.physics_loss(owner, data['points'].reshape(-1, 7), {'k_r': K_R, 'q_p': Q_P})
    percent = lambda t, x: ' '.join('%s %.1f%%' % (n, 100 * float(v) ** .5) for n, v in t(x).items())
    for name, function in (('new', loss), ('old', old)):
        for seed in range(int(sys.argv[1])):
            for maxiter, ftol in ((3000, 1e-14),):
                start = time.time()
                r = fitting.fit(function, terms, owner.network.init_params(seed), {'maxiter': maxiter, 'gtol': 1e-12, 'ftol': ftol})
                print('FIT', name, 'seed', seed, 'loss %.3e -> %.3e' % (r['initial_loss'], r['final_loss']), 'nit', r['nit'], '| training states:',
                      percent(terms, r['theta']), '| steps 20-59:', percent(later, r['theta']), '(%.0f s)' % (time.time() - start), flush=True)
comm.barrier()
