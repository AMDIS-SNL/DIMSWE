"""TEMPORARY: forward runs. mpiexec -n 4 python tmp_pilot/forward.py <outdir> key=value,key=value ..."""
import json
import sys
import time
from pathlib import Path

import numpy as np
from firedrake import COMM_WORLD, Function, FunctionSpace, SpatialCoordinate, TestFunction, assemble, max_value
from mpi4py import MPI

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dimswe.thermodynamics import buoyancy_density
from tests.gradient_helpers import build_model
from tmp_pilot.cases import K_R, Q_P, case

comm = COMM_WORLD
outdir = Path(sys.argv[1])
options = {}
for item in sys.argv[2].split(','):
    key, value = item.split('=')
    options[key] = {'n': int, 'k_r': float, 'k_cv': float, 'shared': lambda v: v == '1'}.get(key, str)(value)
name = sys.argv[2].replace('=', '-').replace(',', '__')
p = case(**options)
n, factor, steps = p['mesh']['nx'], p['mesh']['nx'] // 25, p['timestepping']['num_steps']
k_r = options.get('k_r', K_R)
start = time.time()
s = build_model(parameters=p)
m, dx, x0, x = s.model, s.model.spaces.dx, s.x0, s.x0_sub
x1, x1s, _ = m.get_full_var('x1', split_x_and_aux=True)
V0 = FunctionSpace(m.mesh, 'DG', 0)
test = TestFunction(V0)
nodal = Function(FunctionSpace(m.mesh, 'DG', 2))
X = SpatialCoordinate(m.mesh)
volume = np.array(assemble(test * dx).dat.data_ro)
where = [np.minimum((np.array(assemble(X[i] * test * dx).dat.data_ro) / volume * 25).astype(int), 24) for i in (0, 1)]
gathered = [comm.gather(w, root=0) for w in where]
index = tuple(np.concatenate(g) for g in gathered) if comm.rank == 0 else None
fine = lambda expr: comm.gather(np.array(assemble(expr * test * dx).dat.data_ro), root=0)


def coarse(parts):
    """Integrals over the 25 x 25 cells, on rank 0."""
    if comm.rank:
        return None
    result = np.zeros((25, 25))
    np.add.at(result, index, np.concatenate(parts))
    return result


h = x['h']
S = x['S'] if 'S' in x else buoyancy_density(m.dynamics.thermodynamics.entropy, h, x['Eta'], x['Qv'])
momentum = (lambda i: h * x['v'][i]) if 'v' in x else (lambda i: x['m'][i])
fields = {'h': h, 'S': S, 'mx': momentum(0), 'my': momentum(1), 'Qv': x['Qv'], 'Qc': x['Qc'], 'Qr': x['Qr']}
series, data = [], {}


def record(k):
    nodal.interpolate(x['Qc'] / h)
    low, high = comm.allreduce(float(nodal.dat.data_ro.min()), op=MPI.MIN), comm.allreduce(float(nodal.dat.data_ro.max()), op=MPI.MAX)
    means = {q: fine(x[q]) for q in ('h', 'Qv', 'Qc', 'Qr')}
    if comm.rank == 0:
        c = {q: np.concatenate(v) for q, v in means.items()}
        qc = c['Qc'] / c['h']
        series.append([k / factor, c['Qc'].sum(), c['Qr'].sum(), high, low, qc.max(), qc.min(), (c['Qr'] / c['h']).min(),
                       c['Qv'].sum() + c['Qc'].sum() + c['Qr'].sum()])
    if k % (10 * factor) == 0:
        for q, expr in fields.items():
            data[f'{q}_{k // factor}'] = coarse(fine(expr))


record(0)
setup = time.time() - start
for k in range(1, steps + 1):
    if k == 3:
        comm.barrier(); loop = time.time()
    s.timestepper.take_forward_step(x1, x1s, x0, (k - 1) * s.dt, s.dt)
    x0[0].assign(x1[0])
    if k % factor == 0:
        record(k)
if comm.rank == 0:
    a = np.array(series)
    outdir.mkdir(parents=True, exist_ok=True)
    np.savez(outdir / (name + '.npz'), series=a, options=json.dumps(options), **data)
    onset = a[np.argmax(a[:, 2] > 1e-9), 0] if (a[:, 2] > 1e-9).any() else -1
    row = lambda t: 'cloud %.3e rain %.3e' % tuple(a[t, 1:3])
    print('RUN', sys.argv[2], '| t20', row(20), '| t60', row(60), '| max qc %.4f cellmean %.4f | min qc %.1e cellmean %.1e qr %.1e | onset step %d | water %.1e | s/step %.2f total %.0f s'
          % (a[:, 3].max(), a[:, 5].max(), a[:, 4].min(), a[:, 6].min(), a[:, 7].min(), onset, a[-1, 8] / a[0, 8] - 1,
             (time.time() - loop) / (steps - 2), time.time() - start), flush=True)
