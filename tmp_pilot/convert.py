"""TEMPORARY: conversion error along an H1 run, and the target model started from the converted state. convert.py kind n limiter"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
from firedrake import CheckpointFile, assemble, dx, inner
from mpi4py import MPI

from run_model import run_model
from tests.workflow_runs import on_root
from tmp_pilot.cases import case
from workflows.common import dump_yaml, load_run_directory
from workflows.convert_state import convert_run, converted_parameters, summarize
from workflows.opt_helpers import copy_function_data

kind, n, limiter = sys.argv[1], int(sys.argv[2]), sys.argv[3]
comm = MPI.COMM_WORLD
root = Path('pilot-runs').resolve() / f'convert-{n}'
truth, out = root / 'h1', root / f'{kind}-{limiter}'


def say(*args):
    if comm.rank == 0:
        print('CONV', kind, n, limiter, *args, flush=True)


if not comm.bcast((truth / 'done').exists() if comm.rank == 0 else None):
    on_root(lambda: truth.mkdir(parents=True, exist_ok=True))
    p = case('h1', n=n, physics='fast')
    p['output'].update(outfile_name=str(truth / 'sim'), loglevel=0, output_freq=n // 25, stat_freq=n // 25)
    on_root(dump_yaml, p, truth / 'run.cfg')
    run_model(p)
    on_root(lambda: (truth / 'done').write_text(''))
run = load_run_directory(truth)
parameters = converted_parameters(run['parameters'], case(kind, n=n, physics='fast', limiter=limiter))
rows = convert_run(run, parameters, out)
for t in (0, 5, 20, 60):
    say('converted output', t, ' '.join('%s %.2e' % (k, v) for k, v in rows[t].items() if k not in ('output_index', 'time')))
say('worst', ' '.join('%s %.2e' % item for item in summarize(rows).items()))

parameters['output'].update(outfile_name=str(root / 'floor'), loglevel=0)
with CheckpointFile(str(out / 'sim.h5'), 'r') as checkpoint:
    mesh = checkpoint.load_mesh()
    volume = assemble(1.0 * dx(domain=mesh))

    def compare(model, xn, xn_sub, t, step, index):
        if index not in (1, 5, 20, 40, 60):
            return
        out = []
        for name in model.get_x_var_list():
            truth_field = checkpoint.load_function(mesh, name, idx=index)
            mean = assemble(truth_field * dx) / volume if truth_field.ufl_shape == () and name not in ('Qc', 'Qr') else None
            spread = truth_field - mean if mean is not None else truth_field
            error = xn_sub[name] - truth_field
            out.append('%s %.4f' % (name, (assemble(inner(error, error) * dx) / assemble(inner(spread, spread) * dx)) ** 0.5))
        say('floor from the converted state, output', index, ' '.join(out))

    run_model(parameters, mesh=mesh, initial_state=lambda model, xn, t: copy_function_data(xn[0], checkpoint.load_function(mesh, 'xn0', idx=0)),
              output_callback=compare)
