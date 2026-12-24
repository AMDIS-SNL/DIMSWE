"""TEMPORARY: a root cfg to its end time, with a summary of its statistics. mpiexec -n 4 python run.py cfg"""
import sys
import time

import numpy as np
from firedrake import COMM_WORLD

from dimswe.parameters import get_parameters
from run_model import run_model

cfg = sys.argv[1]
p = get_parameters(cfg)
p['output']['outfile_name'] = '/tmp/out_' + cfg.replace('.cfg', '')
start = time.time()
KEYS = ('min', 'positivity_courant', 'limited_fraction', 'theta', 'ratio', 'total_energy', 'total_water', 'total_entropy')


def show(model, xn, xn_sub, t, step, output_step):
    """The statistics at an output step."""
    stats, i = model.get_statistics(), step // p['output']['stat_freq']
    values = {k: float(np.asarray(v)[i]) for k, v in stats.items() if any(key in k for key in KEYS)}
    if COMM_WORLD.rank == 0:
        print('STEP', cfg, step, 'wall %.0f' % (time.time() - start), ' '.join('%s=%.5g' % kv for kv in values.items()), flush=True)
    for name, function in xn_sub.items():
        assert np.all(np.isfinite(function.dat.data_ro)), name


model = run_model(p, output_callback=show)
if COMM_WORLD.rank == 0:
    print('DONE', cfg, 'ranks', COMM_WORLD.size, 'steps', p['timestepping']['num_steps'], 'wall %.0f' % (time.time() - start), flush=True)
    for name, series in model.get_statistics().items():
        s = np.asarray(series, dtype=float)
        print('STAT %s %s first %.10g last %.10g min %.6g max %.6g finite %s largest one-step drop %.3g' % (
            cfg, name, s[0], s[-1], s.min(), s.max(), np.all(np.isfinite(s)), -np.diff(s).min()), flush=True)
