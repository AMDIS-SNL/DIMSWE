"""TEMPORARY: how quadrature-point values are ordered by cell."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
from firedrake import *
from dimswe.ml.point_spaces import point_space
np.set_printoptions(linewidth=200, threshold=120)
comm = COMM_WORLD
for scheme, degree in (('KMV', 3), ('default', 6)):
    mesh = PeriodicRectangleMesh(6, 6, 1, 1, quadrilateral=True)
    V = point_space(mesh, degree, scheme).space()
    n = Function(FunctionSpace(mesh, 'DG', 0))
    cells = n.dat.data_ro.shape[0]
    n.dat.data[:] = np.arange(cells)
    o = Function(V); o.interpolate(n)
    a = np.asarray(o.dat.data_ro).reshape(-1)
    x, y = SpatialCoordinate(mesh)
    d = Function(n.function_space()).interpolate(x + 10 * y); q = Function(V).interpolate(x + 10 * y)
    lines = [f'LAYOUT rank {comm.rank}/{comm.size} {scheme}{degree}: cells {cells} cell_set {mesh.cell_set.size if hasattr(mesh.cell_set, "size") else "?"} points {a.size} number {n.dat.data_ro[:8]}',
             f'LAYOUT  owner min {a.min()} max {a.max()} nonint {np.abs(a - np.rint(a)).max():.2e} bincount {np.bincount(np.rint(a).astype(int))[:40]}',
             f'LAYOUT  owner {a[:48]}']
    try:
        m = V.cell_node_list; k = n.function_space().cell_node_list
        lines.append(f'LAYOUT  cell_node_list {np.shape(m)} first {np.asarray(m)[:2]} dg0 {np.asarray(k)[:6].ravel()}')
    except Exception as e:
        lines.append(f'LAYOUT  cell_node_list {type(e).__name__} {e}')
    # contiguous blocks?
    b = a.reshape(cells, -1) if a.size % cells == 0 else a[None]
    lines.append(f'LAYOUT  contiguous by cell: {bool(np.all(b == b[:, :1]))}')
    for r in range(comm.size):
        if comm.rank == r: print('\n'.join(lines), flush=True)
        comm.barrier()
