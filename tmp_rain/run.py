"""TEMPORARY: rain in the double vortex with threewayphysics. mpiexec -n 4 python run.py model n limiter q_p out"""
import sys
import time

import numpy as np
from firedrake import COMM_WORLD, Function, FunctionSpace, SpatialCoordinate, TestFunction, assemble, max_value
from mpi4py import MPI

from dimswe.parameters import get_parameters
from tests.gradient_helpers import build_model

kind, n, limiter, q_p, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], float(sys.argv[4]), sys.argv[5]
factor = n // 50
p = get_parameters(f'mtswe-{kind}-physics.cfg')
p['mesh'].update({'nx': n, 'ny': n})
p['threewayphysics']['q_p'] = q_p
k_r = p['threewayphysics']['k_r']
ts = p['timestepping']
if limiter == 'off':
    p['spatial-discretization']['positivity_limiter'] = {'densities': []}
    p['model']['forcing_terms'] = [t for t in p['model']['forcing_terms'] if t != 'positivitylimiter']
    keep = [i for i, t in enumerate(ts['termlist']) if t != ['positivitylimiter']]
    for key in ('termlist', 'timestepper_list', 'subcycle_list'):
        ts[key] = [ts[key][i] for i in keep]
steps = ts['num_steps'] * factor
ts.update({'dt': ts['dt'] / factor, 'num_steps': steps})
s = build_model(parameters=p)
m, comm = s.model, COMM_WORLD
m.set_timestep(s.dt)
if comm.rank == 0:
    print('setup', kind, n, limiter, q_p, ts['termlist'], ts['timestepper_list'], ts['subcycle_list'], ts['dt'], steps, flush=True)
dx = m.spaces.dx
x0, x = s.x0, s.x0_sub
x1, x1s, _ = m.get_full_var('x1', split_x_and_aux=True)
V0 = FunctionSpace(m.mesh, 'DG', 0)
test = TestFunction(V0)
nodal = Function(x['Qc'].function_space())
X = SpatialCoordinate(m.mesh)
volume = np.array(assemble(test * dx).dat.data_ro)
L = [float(m.initcond.Lx), float(m.initcond.Ly)]
where = [np.floor(np.array(assemble(X[i] * test * dx).dat.data_ro) / volume / L[i] * n).astype(int) for i in (0, 1)]
gathered = [comm.gather(w, root=0) for w in where]
index = tuple(np.concatenate(g) for g in gathered) if comm.rank == 0 else None


def cells(expr):
    """Cell integrals as an n x n array on rank 0."""
    parts = comm.gather(np.array(assemble(expr * test * dx).dat.data_ro), root=0)
    if comm.rank:
        return None
    result = np.full((n, n), np.nan)
    result[index] = np.concatenate(parts)
    assert np.all(np.isfinite(result))
    return result


NAMES = ['time', 'total cloud', 'total rain', 'min point qc', 'max point qc', 'min mean qc', 'max mean qc', 'min mean qr', 'max mean qr',
         'rain rate', 'rate in cells with mean < q_p', 'rate of the cell means', 'max mean qc / q_p', 'negative cloud', 'total water']
data, series = {}, []
start = time.time()


def record(k, fields):
    nodal.interpolate(x['Qc'] / x['h'])
    low = comm.allreduce(float(nodal.dat.data_ro.min()), op=MPI.MIN)
    high = comm.allreduce(float(nodal.dat.data_ro.max()), op=MPI.MAX)
    c = {q: cells(x[q]) for q in ('h', 'Qv', 'Qc', 'Qr')}
    rate = cells(k_r * max_value(x['Qc'] / x['h'] - q_p, 0.0) * x['h'])
    negative = cells(max_value(-x['Qc'], 0.0))
    if comm.rank:
        return
    qc, qr = c['Qc'] / c['h'], c['Qr'] / c['h']
    row = [k / steps, c['Qc'].sum(), c['Qr'].sum(), low, high, qc.min(), qc.max(), qr.min(), qr.max(), rate.sum(),
           rate[qc < q_p].sum(), (k_r * np.maximum(qc - q_p, 0) * c['h']).sum(), qc.max() / q_p, negative.sum(),
           c['Qv'].sum() + c['Qc'].sum() + c['Qr'].sum()]
    series.append(row)
    if fields:
        for q in c:
            data[f'{q}_{round(4 * k / steps)}'] = c[q]
        print(kind, n, limiter, q_p, k, ' '.join('%.4g' % v for v in row), 'wall %.0f' % (time.time() - start), flush=True)
    np.savez(out, series=np.array(series), names=NAMES, dt=s.dt, steps=steps, **data)


record(0, True)
for k in range(1, steps + 1):
    s.timestepper.take_forward_step(x1, x1s, x0, (k - 1) * s.dt, s.dt)
    x0[0].assign(x1[0])
    if k % (10 * factor) == 0:
        record(k, k % (steps // 4) == 0)
