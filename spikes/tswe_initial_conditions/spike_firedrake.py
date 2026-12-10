"""Phase 0, check D: the plan's IC expressions in Firedrake (run by the project; needs Firedrake).

Measures, for TODO-thermal-sw-initial-conditions.md §2–§3, on the double vortex setup
(5000 km periodic box, 50 x 50 quadrilaterals) and on the planar Galewsky box:

  D1. compile + projection time of every prototype field with Firedrake's estimated quadrature
      degree (what ``Variables.initialize`` does today), and the change when the degree is set
      explicitly (2 k + 6), as an L2 difference relative to the field;
  D2. balance: the momentum residual of the analytic expressions at quadrature points (should be
      round-off), and of the projected fields (discretization error);
  D3. compile time and projection time of ``geostrophicturbulence`` against the number of modes;
  D4. spurious condensation: with Qv = (1 - ζ) h qsat(h, s) projected, the fraction of the domain
      and the largest relative excess where the projected Qv exceeds h qsat of the projected h, s;
  D5. the ``ic-params`` path: d/du0 of J = ∫ |u_galewsky(u0)|^2 dx through ``grad``, against a
      central finite difference.

Writes results_firedrake.json next to this file; prints on rank 0. Run serially and on 2 ranks:

    python spike_firedrake.py
    mpiexec -n 2 python spike_firedrake.py
"""
import json
import math
import os
import time

import numpy as np
from firedrake import (COMM_WORLD, Constant, Function, FunctionSpace, PeriodicRectangleMesh, SpatialCoordinate,
                       VectorFunctionSpace, assemble, conditional, derivative, dx, project)
import ufl

RANK0 = COMM_WORLD.rank == 0
OUT = {'nranks': COMM_WORLD.size}
g, H0, f0, L = 9.80616, 750.0, 6.147e-5, 5.0e6


def say(*args):
    """Print on rank 0 only."""
    if RANK0:
        print(*args, flush=True)


def timed(fn):
    """Run fn() collectively and return (result, wall seconds, max over ranks)."""
    COMM_WORLD.barrier()
    t0 = time.perf_counter()
    res = fn()
    COMM_WORLD.barrier()
    return res, COMM_WORLD.allreduce(time.perf_counter() - t0, op=__import__('mpi4py').MPI.MAX)


def norm(e, deg=12):
    """L2 norm of a UFL expression with a fixed quadrature degree."""
    return math.sqrt(abs(assemble(ufl.inner(e, e) * dx(degree=deg))))


# ------------------------------------------------------------------ helpers from the plan (§2.2, §2.3)
def grad_or_zero(e):
    """grad(e), or None for a plain number (Phase 0 check B finding)."""
    return None if isinstance(e, (int, float)) else ufl.grad(e)


def G_force(h, s, B):
    """G = s grad(h + B) + (h/2) grad(s)."""
    G = s * ufl.grad(h + B) if not isinstance(B, (int, float)) else s * ufl.grad(h)
    gs = grad_or_zero(s)
    return G if gs is None else G + h / 2 * gs


def tg_velocity(h, s, B, f):
    """u = perp(G)/f."""
    return ufl.perp(G_force(h, s, B)) / f


def psq(d, Lp):
    """Squared periodic offset ((L/pi) sin(pi d/L))^2."""
    return (Lp / math.pi * ufl.sin(math.pi * d / Lp)) ** 2


def psigned(d, Lp):
    """Signed periodic offset (L/2pi) sin(2 pi d/L)."""
    return Lp / (2 * math.pi) * ufl.sin(2 * math.pi * d / Lp)


def balanced_sum(terms):
    """Pairwise sum (depth log N; Phase 0 check B finding)."""
    while len(terms) > 1:
        terms = [terms[i] + terms[i + 1] if i + 1 < len(terms) else terms[i] for i in range(0, len(terms), 2)]
    return terms[0]


def vortex_fields(X, Lx, Ly, xc, yc, R, Ro, lam, sign=1.0, H=H0, s_inf=g):
    """§2.3 gradient-wind vortex: (h anomaly, s, velocity, Phi) at centre (xc, yc)."""
    V0 = sign * Ro * f0 * R
    dxs, dys = X[0] - xc, X[1] - yc
    r2 = psq(dxs, Lx) + psq(dys, Ly)
    Phi = f0 * V0 * R * ufl.exp((1 - r2 / R ** 2) / 2) + V0 ** 2 / 2 * ufl.exp(1 - r2 / R ** 2)
    h = H - lam * Phi / s_inf
    P = s_inf * H ** 2 / 2 - H * Phi + lam * Phi ** 2 / (2 * s_inf)
    s = 2 * P / h ** 2
    u = V0 / R * ufl.exp((1 - r2 / R ** 2) / 2) * ufl.perp(ufl.as_vector([psigned(dxs, Lx), psigned(dys, Ly)]))
    return h, s, u


def qsat(h, s, B, q0=0.002):
    """physics.qsat: q0 H0/(h + B) exp(20 (1 - s/g))."""
    return q0 * H0 / (h + B) * ufl.exp(20 * (1 - s / g))


# ------------------------------------------------------------------ meshes and spaces (CF order 2 stand-in)
mesh = PeriodicRectangleMesh(50, 50, L, L, quadrilateral=True)
X = SpatialCoordinate(mesh)
Q = FunctionSpace(mesh, 'DQ', 1)
VQ = VectorFunctionSpace(mesh, 'DQ', 1)

cases = {}
# isolatedvortices, Phase 0 check C defaults: R = 500 km, Ro = 0.3, lambda = 0.9, pair at ox = 0.25
h1, s1, u1 = vortex_fields(X, L, L, 0.25 * L, 0.5 * L, 5e5, 0.3, 0.9, +1)
h2, s2, u2 = vortex_fields(X, L, L, 0.75 * L, 0.5 * L, 5e5, 0.3, 0.9, -1)
cases['isolatedvortices'] = dict(h=h1 + h2 - H0, s=s1 + s2 - g, u=u1 + u2, B=0, cyclo=True)
# vortexovertopography: lambda = 1, seamount 0.1 H0, sigma_B = 250 km, vortex 500 km away
B_sm = 0.1 * H0 * ufl.exp(-(psq(X[0] - 0.5 * L, L) + psq(X[1] - 0.5 * L, L)) / (2 * 2.5e5 ** 2))
hv, sv, uv = vortex_fields(X, L, L, 0.6 * L, 0.5 * L, 2.5e5, 0.3, 1.0, +1)
cases['vortexovertopography'] = dict(h=hv - B_sm, s=sv, u=uv, B=B_sm, cyclo=True)
# gravitywave pulse
Gp = ufl.exp(-(psq(X[0] - 0.5 * L, L) + psq(X[1] - 0.5 * L, L)) / (2 * (0.05 * L) ** 2))
cases['gravitywave'] = dict(h=H0 * (1 + 0.1 * Gp), s=g * (1 + 0.02 * Gp), u=ufl.as_vector([0.0 * X[0], 0.0 * X[0]]), B=0,
                            cyclo=None)


def turbulence(N, seed=0, kmin=2, kmax=6):
    """§3.4 random balanced field with N modes (balanced buoyancy), at unit amplitude."""
    rng = np.random.default_rng(seed)
    modes = [(i, j) for i in range(-kmax, kmax + 1) for j in range(-kmax, kmax + 1)
             if kmin ** 2 <= i * i + j * j <= kmax ** 2 and (i > 0 or (i == 0 and j > 0))]
    idx = rng.permutation(len(modes))
    modes = [modes[k] for k in idx[:N]] if N <= len(modes) else [tuple(rng.integers(-12, 13, 2)) for _ in range(N)]
    terms = [float(rng.uniform(0.5, 1.5)) * ufl.cos(2 * math.pi * (int(i) * X[0] + int(j) * X[1]) / L + float(rng.uniform(0, 2 * math.pi)))
             for i, j in modes]
    h = H0 + 3.0 * balanced_sum(terms)
    s = g * (1 + 0.05 * H0 ** 2 / h ** 2)
    return h, s, tg_velocity(h, s, 0, f0)


ht, st, ut = turbulence(52)
cases['geostrophicturbulence'] = dict(h=ht, s=st, u=ut, B=0, cyclo=False)

# ------------------------------------------------------------------ D1, D2
OUT['D1'], OUT['D2'] = {}, {}
for name, c in cases.items():
    row = {}
    for fld, expr, space in [('h', c['h'], Q), ('s', c['s'], Q), ('u', c['u'], VQ),
                             ('Qv', c['h'] * qsat(c['h'], c['s'], c['B']), Q)]:
        if expr == 0:
            # UFL folds a zero field (the pulse's u = 0) to a domain-less Zero, whose projection
            # form 'Zero * dx' has no integration domain. Variables.initialize skips such fields
            # the same way (``if not varexpr[var] == 0``), so the model never projects them.
            row[fld] = dict(skipped='zero field (UFL Zero), not projected, as in Variables.initialize')
            say('D1 %-22s %-3s zero field: skipped, as in Variables.initialize' % (name, fld))
            continue
        p_est, t_first = timed(lambda: project(expr, space))
        _, t_second = timed(lambda: project(expr, space))
        p_fix, t_fix = timed(lambda: project(expr, space, form_compiler_parameters={'quadrature_degree': 2 * 1 + 6}))
        rel = norm(p_est - p_fix) / max(norm(p_est), 1e-300)
        row[fld] = dict(first_s=t_first, again_s=t_second, fixed_degree_first_s=t_fix, rel_diff_fixed_degree=rel)
        say('D1 %-22s %-3s first %.2f s, again %.2f s; degree 8: %.2f s, rel. L2 change %.1e'
            % (name, fld, t_first, t_second, t_fix, rel))
    OUT['D1'][name] = row
    # D2: residual of the analytic fields, and of the projected ones
    if c['cyclo'] is not None:
        def residual(h, s, u):
            r = ufl.perp(u) * f0 + G_force(h, s, c['B'])
            if c['cyclo']:
                r = r + ufl.dot(u, ufl.nabla_grad(u))
            return r
        exact = norm(residual(c['h'], c['s'], c['u']), 20) / norm(G_force(c['h'], c['s'], c['B']), 20)
        hP, sP, uP = project(c['h'], Q), project(c['s'], Q), project(c['u'], VQ)
        disc = norm(residual(hP, sP, uP), 8) / norm(G_force(hP, sP, c['B']), 8)
        OUT['D2'][name] = dict(analytic=exact, projected=disc)
        say('D2 %-22s relative momentum residual: analytic %.1e, projected (DQ1, broken grad) %.1e' % (name, exact, disc))

# ------------------------------------------------------------------ D3
OUT['D3'] = []
for N in (16, 32, 52, 64, 128, 256):
    h_n, s_n, u_n = turbulence(N, seed=N)
    _, t_first = timed(lambda: project(u_n, VQ))
    _, t_again = timed(lambda: project(u_n, VQ))
    OUT['D3'].append(dict(N=N, first_s=t_first, again_s=t_again))
    say('D3 geostrophicturbulence u, N = %3d modes: first (compile + run) %.1f s, again %.2f s' % (N, t_first, t_again))

# ------------------------------------------------------------------ D4
OUT['D4'] = {}
area = L * L
for zeta in (0.0, 1e-3, 1e-2):
    row = {}
    for name in ('isolatedvortices', 'geostrophicturbulence', 'vortexovertopography'):
        c = cases[name]
        hP, sP = project(c['h'], Q), project(c['s'], Q)
        BP = c['B'] if isinstance(c['B'], (int, float)) else project(c['B'], Q)
        QvP = project((1 - zeta) * c['h'] * qsat(c['h'], c['s'], c['B']), Q)
        sat = hP * qsat(hP, sP, BP)
        excess = QvP / sat - 1
        frac = assemble(conditional(ufl.gt(excess, 0), 1.0, 0.0) * dx(degree=8)) / area
        worst = Function(Q).interpolate(excess).dat.data_ro.max(initial=-1.0)
        worst = COMM_WORLD.allreduce(worst, op=__import__('mpi4py').MPI.MAX)
        row[name] = dict(supersaturated_fraction=frac, max_excess_at_nodes=worst)
        say('D4 zeta = %.0e %-22s supersaturated area fraction %.3f, max (Qv/(h qsat) - 1) at nodes %.1e'
            % (zeta, name, frac, worst))
    OUT['D4'][str(zeta)] = row

# ------------------------------------------------------------------ D5
Lg, Lyg, Lj = 2 * math.pi * 6.37122e6 * math.cos(math.pi / 4), math.pi * 6.37122e6 * math.cos(math.pi / 4), 6.57e5
meshG = PeriodicRectangleMesh(64, 32, Lg, Lyg, quadrilateral=True)
XG = SpatialCoordinate(meshG)
R_space = FunctionSpace(meshG, 'R', 0)
u0 = Function(R_space).assign(80.0)
fG, HG = 1.0312e-4, 1.0e4
bracket = ufl.tanh((XG[1] - Lyg / 4) / Lj) - ufl.tanh((XG[1] - 3 * Lyg / 4) / Lj)
hG = HG - fG * u0 * Lj / g * bracket
sG = g * (1 + 0.05 * HG ** 2 / hG ** 2)
J = ufl.inner(tg_velocity(hG, sG, 0, fG), tg_velocity(hG, sG, 0, fG)) * dx(degree=10)
# R values are owned by rank 0; global_data gives the value once on every rank (backend Phase 0, 1c)
dJ = float(assemble(derivative(J, u0)).dat.global_data[0])
eps = 1e-3
u0.assign(80.0 + eps); Jp = assemble(J)
u0.assign(80.0 - eps); Jm = assemble(J)
fd = (Jp - Jm) / (2 * eps)
exact = 2 * 80.0 * Lg * 2 * Lj * (4.0 / 3.0)   # d/du0 of ∫ u0^2 sech^4 over two jets = 2 u0 * 2 * Lx * Lj * 4/3
OUT['D5'] = dict(adjoint=dJ, finite_difference=fd, analytic=exact, rel_adjoint_vs_fd=abs(dJ - fd) / abs(fd))
say('D5 dJ/du0 through grad: derivative %.6e, central FD %.6e, analytic %.6e, rel. diff %.1e'
    % (dJ, fd, exact, abs(dJ - fd) / abs(fd)))

if RANK0:
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results_firedrake_np%d.json' % COMM_WORLD.size)
    with open(path, 'w') as fh:
        json.dump(OUT, fh, indent=2)
    say('wrote ' + path)
