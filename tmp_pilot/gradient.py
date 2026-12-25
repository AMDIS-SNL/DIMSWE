"""TEMPORARY: seconds and memory of loss, gradient and (optional) HVP. mpiexec -n 4 python tmp_pilot/gradient.py kind limiter network hvp"""
import resource
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mpi4py import MPI

from tests.workflow_runs import on_root
from tmp_pilot.cases import case, changes
from workflows.common import dump_yaml
from workflows.profile_hvp import build_job_problem, select_job

kind, limiter, network, hvp = sys.argv[1:5]
comm = MPI.COMM_WORLD
root = Path('pilot-runs').resolve() / f'gradient-{kind}-{limiter}-{network}'
truth = root / 'truth'
on_root(lambda: truth.mkdir(parents=True, exist_ok=True))


def say(*args):
    if comm.rank == 0:
        print(*args, flush=True)


def memory():
    return comm.allreduce(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1e6


from run_model import run_model

p = case(kind, limiter=limiter, physics='full' if network == 'mobility' else 'fast')
p['timestepping']['num_steps'] = 20
p['output'].update(outfile_name=str(truth / 'sim'), loglevel=0)
on_root(dump_yaml, p, truth / 'run.cfg')
start = time.time()
run_model(p)
say('GRAD', kind, limiter, network, 'truth run %.0f s, memory %.1f GB' % (time.time() - start, memory()))
spec = {'optimization_name': root.name, 'truth': {'runs': [str(truth)], 'mode': 'per-run'}, 'target': 'coeffs', 'parameters': {},
        'model_changes': changes(case(kind, limiter=limiter, physics=network)), 'window': {'start_index': 0, 'num_steps': 20},
        'losses': [{'type': 'trajectory', 'obs_every': 1}], 'normalize': True,
        'optimizer': {'method': 'L-BFGS-B', 'maxiter': 1}, 'output_root': str(root / 'opt')}
if network == 'mobility':
    spec['parameters'] = {'threewaymetric.k_cv': {'fixed': 97.2}}
on_root(dump_yaml, spec, root / 'spec.cfg')
spec, job = select_job(root / 'spec.cfg', None)
problem, layout, _ = build_job_problem(spec, job)
x = problem.to_full(problem.z0)
direction = problem.direction_to_full(np.random.default_rng(1).standard_normal(problem.z0.size))
say('GRAD', kind, limiter, network, 'weights', problem.z0.size, layout['nsteps'], layout['nsubsteps'], 'checkpoint stages', layout['checkpoint_stages'])
calls = [('loss', lambda: problem.full_fun(x)), ('gradient', lambda: problem.full_jac(x))]
if hvp == '1':
    calls.append(('hvp', lambda: problem.full_hessp(x, direction)))
for what, call in calls:
    times = []
    for _ in range(4):
        comm.barrier(); start = time.time(); value = call(); comm.barrier(); times.append(time.time() - start)
    say('GRAD', kind, limiter, network, what, 'first %.1f s, then' % times[0], ' '.join('%.2f' % t for t in times[1:]), 'memory %.1f GB' % memory(),
        'value %.6e' % np.linalg.norm(value))
