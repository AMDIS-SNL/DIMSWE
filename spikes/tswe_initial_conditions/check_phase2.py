"""Phase 2 check without Firedrake: the five new TSWE cases, evaluated with pure UFL.

Builds every case's fields on a ``ufl.Mesh`` and evaluates them (and derivatives of them) at points:

  1. factory and defaults: every name constructs, ``get_value`` returns every model key;
  2. ``galewsky``: the jet equals the thermo-geostrophic velocity of the depth (exact balance), the
     depth is periodic across the y seam, the mean depth is H0 (periodic and channel), the bump
     perturbs depth (and buoyancy) only;
  3. ``isolatedvortices``: gradient-wind residual round-off in the plane, about 3.5% periodic,
     mean depth H0, the mode perturbation, symbolic Ro;
  4. ``gravitywave``: pulse fields; plane wave satisfies the linearized equations;
  5. ``geostrophicturbulence``: exact geostrophic balance in the three buoyancy modes, RMS speed,
     determinism and seeds, periodicity, mode count, random-buoyancy bound, non-periodic mesh rejected;
  6. ``vortexovertopography``: lake at rest, exact gradient-wind balance at an overlapping offset
     (λ = 1), geostrophic mode, single ridge (no phantom), mean depth;
  7. validation errors and symbolic (ic-params) parameters.

Run from the repository root:  python -I spikes/tswe_initial_conditions/check_phase2.py
"""
import math
import os
import sys
import warnings

import numpy as np
import ufl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # -I leaves the script dir off the path
from ufl_harness import MESH2, R_SPACE, AnnotatedMesh, at, at_vec, cfg, load, lower  # noqa: E402

ic_mod, H, T = load()
RESULTS = []
L = 5.0e6


def report(name, ok, note=''):
    """Record and print one check."""
    RESULTS.append((name, ok))
    print(('PASS' if ok else 'FAIL') + '  ' + name + ('   ' + note if note else ''))


def make(name, **ic):
    """Construct the named case from a minimal cfg."""
    return ic_mod.ADVDENS_INITCONDS[name](cfg(name, **ic))


def plain(Lx=L, Ly=L):
    """A non-periodic frame on [0, Lx] x [0, Ly] (plain offsets: exact formulas in the plane)."""
    return AnnotatedMesh(((0., Lx), (0., Ly)), ())


class Mesh:
    """``MESH2`` with frame annotations, for ``get_value`` (SpatialCoordinate needs a ufl.Mesh)."""

    def __new__(cls, bounds, periodic):
        mesh = ufl.Mesh(MESH2.ufl_coordinate_element())
        mesh.domain_bounds = bounds
        mesh.periodic_directions = periodic
        return mesh


def norm2(v):
    """Euclidean norm of a 2-tuple."""
    return math.hypot(v[0], v[1])


def residual_ratio(fields, points, f, curvature):
    """max |f k×u + G (+ (u·∇)u)| / max |f u| over the points."""
    u, h, S, B = fields['v'], fields['h'], fields['S'], fields['bottom_topography']
    r = f * ufl.perp(u) + H.thermal_pressure_force(h, S / h, B)
    if curvature:
        r = r + ufl.dot(u, ufl.nabla_grad(u))
    num = max(norm2(at_vec(r, p)) for p in points)
    den = max(norm2(at_vec(f * u, p)) for p in points)
    return num / den


def mean_over(expr, x0, x1, y0, y1, n=60):
    """Midpoint-rule mean of a scalar expression over a rectangle."""
    e = lower(expr)
    xs = x0 + (np.arange(n) + 0.5) * (x1 - x0) / n
    ys = y0 + (np.arange(n) + 0.5) * (y1 - y0) / n
    return float(np.mean([[float(e((x, y))) for x in xs] for y in ys]))


# ------------------------------------------------------------------ 1. factory and defaults
KEYS = {'h', 'v', 'm', 'S', 'coriolis', 'bottom_topography', 'Qv', 'Qc', 'Qr'}
for name in ('isolatedvortices', 'galewsky', 'gravitywave', 'geostrophicturbulence', 'vortexovertopography'):
    ic = make(name)
    fields = ic.get_value(MESH2, 0.0)
    report('1. %s: constructs, t0 = 0, every model key' % name,
           isinstance(ic, T.ThermalShallowWaterIC) and ic.get_t0() == 0.0 and KEYS <= set(fields))
report('1. the old stub classes are gone from initial_conditions',
       ic_mod.Galewsky is T.Galewsky and ic_mod.IsolatedVortices is T.IsolatedVortices)

# ------------------------------------------------------------------ 2. galewsky
g = make('galewsky', perturbation_height=0.0)
Lx, Ly = g.Lx, g.Ly
report('2. galewsky domain: Lx = 45° circle, Ly = Lx/2',
       abs(Lx - 2 * math.pi * 6.37122e6 * math.cos(math.pi / 4)) < 1 and Ly == Lx / 2, '%.0f km x %.0f km' % (Lx / 1e3, Ly / 1e3))
gm = Mesh(((0., Lx), (0., Ly)), ('x', 'y'))
fg = g.get_value(gm, 0.0)
pts = [(0.3 * Lx, y * Ly) for y in (0.2, 0.25, 0.3, 0.6, 0.75, 0.8)]
report('2. galewsky: jets in exact geostrophic balance (TC2 buoyancy)', residual_ratio(fg, pts, g.f0, False) < 1e-12,
       '%.1e' % residual_ratio(fg, pts, g.f0, False))
u_max = max(abs(at_vec(fg['v'], (0.3 * Lx, y))[0]) for y in (0.25 * Ly, 0.75 * Ly))
report('2. galewsky: jet maxima ±u0 at Ly/4, 3Ly/4 (to the other jet\'s tail)', abs(u_max - 80.) < 1e-6 and at_vec(fg['v'], (0.3 * Lx, 0.75 * Ly))[0] < 0)
drop = 2 * g.f0 * g.u0 * g.jet_width / g.g
seam = abs(at(fg['h'], (0.3 * Lx, 0.0)) - at(fg['h'], (0.3 * Lx, Ly)))
report('2. galewsky: depth periodic across the y seam (to ~e^{-Ly/2Lj} of the drop)', seam < 1e-4 * drop,
       'jump %.1e m, drop %.0f m' % (seam, drop))
ys = (np.arange(4000) + 0.5) * Ly / 4000
hcol = [at(fg['h'], (0.3 * Lx, y)) for y in ys]
report('2. galewsky: mean depth H0 (two jets)', abs(np.mean(hcol) - g.H0) < 1e-6 * g.H0, 'mean - H0 = %.1e m' % (np.mean(hcol) - g.H0))
ch = Mesh(((0., Lx), (-Ly / 2, Ly / 2)), ('x',))
fc = g.get_value(ch, 0.0)
hcol = [at(fc['h'], (0.3 * Lx, y - Ly / 2)) for y in ys]
report('2. galewsky channel: one eastward jet at mid-channel, mean depth H0',
       abs(at_vec(fc['v'], (0.3 * Lx, 0.0))[0] - 80.) < 1e-9 and abs(np.mean(hcol) - g.H0) < 1e-6 * g.H0)
gp = make('galewsky', perturbation_buoyancy=0.02)
fp = gp.get_value(gm, 0.0)
c = (0.5 * Lx, 0.25 * Ly)
dh = at(fp['h'], c) - at(fg['h'], c)
ds = at(fp['S'] / fp['h'], c) / at(fg['S'] / fg['h'], c) - 1
same_u = norm2([a - b for a, b in zip(at_vec(fp['v'], c), at_vec(fg['v'], c))]) == 0
report('2. galewsky bump: +120 m depth, +2% buoyancy at its centre, velocity unchanged',
       abs(dh - 120.) < 1e-6 and abs(ds - 0.02) < 1e-12 and same_u, 'dh %.3f m, ds/s %.4f' % (dh, ds))

# ------------------------------------------------------------------ 3. isolatedvortices
iv = make('isolatedvortices', ox=0.25, oy=0.0)
cen = [(0.25 * L, 0.5 * L), (0.75 * L, 0.5 * L)]
R = iv.radius * L
around = [(cx + r * R * math.cos(a), cy + r * R * math.sin(a)) for cx, cy in cen for r in (0.5, 1, 1.5, 2) for a in (0.3, 2.0, 4.0)]
ratio_plain = residual_ratio(iv.get_value(Mesh(((0., L), (0., L)), ()), 0.0), around, iv.f0, True)
single = make('isolatedvortices', n_vortices=1, ox=-0.25, oy=0.0)
ratio_single = residual_ratio(single.get_value(Mesh(((0., L), (0., L)), ()), 0.0), around[:12], iv.f0, True)
report('3. isolatedvortices: one vortex, gradient-wind residual in the plane (λ = 0.9) is round-off',
       ratio_single < 1e-9, '%.1e' % ratio_single)
report('3. isolatedvortices: the pair in the plane, superposition error within 2R (Φ tail e^{-4.5} at 3R)',
       ratio_plain < 2e-2, '%.1e' % ratio_plain)
fiv = iv.get_value(MESH2, 0.0)
ratio_per = residual_ratio(fiv, around, iv.f0, True)
report('3. isolatedvortices: periodic-mapping imbalance about 3.5%', ratio_per < 0.05, '%.2e' % ratio_per)
vmax = max(norm2(at_vec(fiv['v'], (cen[0][0] + R, cen[0][1]))), 0)
report('3. isolatedvortices: |u| = Ro f0 R at r = R', abs(vmax - iv.Ro * iv.f0 * R) < 0.04 * iv.Ro * iv.f0 * R,
       '%.3f vs %.3f m/s' % (vmax, iv.Ro * iv.f0 * R))
hm = mean_over(fiv['h'], 0, L, 0, L, n=80)
report('3. isolatedvortices: mean depth H0 (exact torus mean)', abs(hm - iv.H0) < 1e-6, 'mean - H0 = %.1e m' % (hm - iv.H0))
dh_c = at(fiv['h'], cen[0]) - iv.H0
ds_c = at(fiv['S'] / fiv['h'], cen[0]) / iv.g - 1
report('3. isolatedvortices: cyclone centre about -53 m, s/g - 1 about -1.8% (Phase 0 C)',
       abs(dh_c + 53) < 3 and abs(ds_c + 0.018) < 0.003, 'dh %.1f m, ds %.4f' % (dh_c, ds_c))
ivm = make('isolatedvortices', ox=0.25, oy=0.0, mode_amplitude=0.1)
fm = ivm.get_value(MESH2, 0.0)
diffs = [at(fm['h'], (cen[0][0] + R * math.cos(a), cen[0][1] + R * math.sin(a))) - at(fiv['h'], (cen[0][0] + R * math.cos(a), cen[0][1] + R * math.sin(a)))
         for a in np.linspace(0, 2 * math.pi, 7)[:-1]]
report('3. isolatedvortices: mode_n = 3 perturbation has three lobes around the vortex',
       sum(1 for k in range(6) if diffs[k] * diffs[(k + 1) % 6] < 0) == 6, ' '.join('%.2f' % d for d in diffs))
one = make('isolatedvortices', n_vortices=1, ox=0.0, oy=0.0)
report('3. isolatedvortices: n_vortices = 1 at the centre', abs(at(one.get_value(MESH2, 0.0)['h'], (L / 2, L / 2)) - iv.H0) > 20)

# ------------------------------------------------------------------ 4. gravitywave
gw = make('gravitywave', buoyancy_amplitude=0.02)
fw = gw.get_value(MESH2, 0.0)
report('4. gravitywave pulse: +10% depth, +2% buoyancy at the centre, at rest',
       abs(at(fw['h'], (L / 2, L / 2)) - 1.1 * gw.H0) < 1e-9 and abs(at(fw['S'] / fw['h'], (L / 2, L / 2)) / gw.g - 1.02) < 1e-12
       and norm2(at_vec(fw['v'], (L / 3, L / 3))) == 0)
pw = make('gravitywave', mode='plane-wave', wave_numbers=[2, 1], amplitude=1e-3)
k = (2 * math.pi * 2 / L, 2 * math.pi / L)
omega = math.sqrt(pw.f0 ** 2 + pw.g * pw.H0 * (k[0] ** 2 + k[1] ** 2))
worst = 0.0
for t0 in (0.0, 7.3e3, 3.1e4):
    dt = 1.0
    fm_, f0_, fp_ = (pw.get_value(MESH2, t0 + s) for s in (-dt, 0.0, dt))
    for p in [(0.13 * L, 0.71 * L), (0.62 * L, 0.27 * L), (0.9 * L, 0.5 * L)]:
        dhdt = (at(fp_['h'], p) - at(fm_['h'], p)) / (2 * dt)
        cont = dhdt + pw.H0 * at(ufl.div(f0_['v']), p)
        dudt = [(a - b) / (2 * dt) for a, b in zip(at_vec(fp_['v'], p), at_vec(fm_['v'], p))]
        mom = [dudt[i] + at_vec(pw.f0 * ufl.perp(f0_['v']) + pw.g * ufl.grad(f0_['h']), p)[i] for i in range(2)]
        scale_c = omega * pw.amplitude * pw.H0
        scale_m = pw.g * math.hypot(*k) * pw.amplitude * pw.H0
        worst = max(worst, abs(cont) / scale_c, norm2(mom) / scale_m)
report('4. gravitywave plane wave: linearized continuity and momentum residuals (central FD in t)',
       worst < 1e-6, 'max relative %.1e (FD error ~ (ω dt)² = %.0e)' % (worst, (omega * 1.0) ** 2))

# ------------------------------------------------------------------ 5. geostrophicturbulence
modes, _ = make('geostrophicturbulence').modes()
report('5. geostrophicturbulence: 52 modes in the default shell 2-6', len(modes) == 52, '%d' % len(modes))
pts_t = [(x * L, y * L) for x in (0.11, 0.47, 0.83) for y in (0.19, 0.58)]
for buoy in ('uniform', 'balanced', 'random'):
    gt = make('geostrophicturbulence', buoyancy=buoy)
    ft = gt.get_value(MESH2, 0.0)
    rr = residual_ratio(ft, pts_t, gt.f0, False)
    report('5. geostrophicturbulence %s buoyancy: exact geostrophic balance' % buoy, rr < 1e-11, '%.1e' % rr)
gt = make('geostrophicturbulence', buoyancy='uniform')
ft = gt.get_value(MESH2, 0.0)
n = 48
grid = [((i + 0.5) * L / n, (j + 0.5) * L / n) for i in range(n) for j in range(n)]
ul = lower(ft['v'])
speeds2 = [float(ul[0](p)) ** 2 + float(ul[1](p)) ** 2 for p in grid]
urms = math.sqrt(np.mean(speeds2))
report('5. geostrophicturbulence: RMS geostrophic speed = U_rms = 5 m/s', abs(urms - 5.0) < 0.05, '%.3f m/s' % urms)
hl = lower(ft['h'])
report('5. geostrophicturbulence: mean depth H0, periodic in x and y',
       abs(np.mean([float(hl(p)) for p in grid]) - gt.H0) < 1e-9 * gt.H0
       and abs(float(hl((0.0, 0.3 * L))) - float(hl((L, 0.3 * L)))) < 1e-9 and abs(float(hl((0.3 * L, 0.0))) - float(hl((0.3 * L, L)))) < 1e-9)
same = at(make('geostrophicturbulence').get_value(MESH2, 0.0)['h'], (0.3 * L, 0.4 * L)) == at(make('geostrophicturbulence').get_value(MESH2, 0.0)['h'], (0.3 * L, 0.4 * L))
other = at(make('geostrophicturbulence', seed=1).get_value(MESH2, 0.0)['h'], (0.3 * L, 0.4 * L)) != at(make('geostrophicturbulence').get_value(MESH2, 0.0)['h'], (0.3 * L, 0.4 * L))
report('5. geostrophicturbulence: same seed same field, other seed other field', same and other)
gr = make('geostrophicturbulence', buoyancy='random', buoyancy_amplitude=0.02)
fr_ = gr.get_value(MESH2, 0.0)
sl = lower(fr_['S'] / fr_['h'])
dev = max(abs(float(sl(p)) / gr.g - 1) for p in grid)
report('5. geostrophicturbulence random buoyancy: |s/g - 1| <= 0.02', dev <= 0.02 + 1e-12, 'max %.4f' % dev)
capped = make('geostrophicturbulence', k_max=10, max_modes=64)
report('5. geostrophicturbulence: shell 2-10 capped at 64 modes', len(capped.modes()[0]) == 64)
try:
    make('geostrophicturbulence').get_value(Mesh(((0., L), (0., L)), ('x',)), 0.0)
    report('5. geostrophicturbulence rejects a non-periodic mesh', False)
except ValueError:
    report('5. geostrophicturbulence rejects a non-periodic mesh', True)

# ------------------------------------------------------------------ 6. vortexovertopography
lake = make('vortexovertopography', Ro=0.0)
fl = lake.get_value(MESH2, 0.0)
pts_l = [(0.5 * L + 2e5, 0.5 * L + 1e5), (0.45 * L, 0.55 * L), (0.1 * L, 0.9 * L)]
report('6. vortexovertopography Ro = 0: lake at rest (u = 0, h + B constant)',
       all(norm2(at_vec(fl['v'], p)) == 0 for p in pts_l)
       and max(abs(at(fl['h'] + fl['bottom_topography'], p) - at(fl['h'] + fl['bottom_topography'], pts_l[0])) for p in pts_l) < 1e-9)
vt = make('vortexovertopography', ox=0.03, oy=0.02)    # vortex 180 km from the seamount: strong overlap
vc = (0.53 * L, 0.52 * L)
Rv = vt.radius * L
pts_v = [(vc[0] + r * Rv * math.cos(a), vc[1] + r * Rv * math.sin(a)) for r in (0.5, 1, 2) for a in (0.4, 2.2, 4.4)]
rr = residual_ratio(vt.get_value(Mesh(((0., L), (0., L)), ()), 0.0), pts_v, vt.f0, True)
report('6. vortexovertopography λ = 1, overlapping the seamount: exact gradient-wind balance in the plane', rr < 1e-9, '%.1e' % rr)
vg = make('vortexovertopography', ox=0.03, oy=0.02, balance='geostrophic', **{'lambda': 0.8})
rr = residual_ratio(vg.get_value(MESH2, 0.0), pts_v, vg.f0, False)
report('6. vortexovertopography balance: geostrophic (λ = 0.8, overlapping): exact geostrophic balance', rr < 1e-11, '%.1e' % rr)
rd = make('vortexovertopography', topography='ridge', Ro=0.0)
frd = rd.get_value(MESH2, 0.0)
on = at(frd['bottom_topography'], (0.5 * L, 0.5 * L))
along = at(frd['bottom_topography'], (0.2 * L, 0.2 * L))
far = at(frd['bottom_topography'], (0.75 * L, 0.25 * L))      # y - x = -L/2: where a phantom ridge would be
report('6. vortexovertopography ridge: B0 along the diagonal, no phantom ridge at y - x = L/2',
       abs(on - 75.) < 1e-9 and abs(along - 75.) < 1e-9 and far < 1e-6, 'B on/along/opposite %.1f/%.1f/%.1e m' % (on, along, far))
hm = mean_over(fl['h'], 0, L, 0, L, n=80)
hv = mean_over(make('vortexovertopography').get_value(MESH2, 0.0)['h'], 0, L, 0, L, n=80)
hr = mean_over(rd.get_value(MESH2, 0.0)['h'], 0, L, 0, L, n=80)
report('6. vortexovertopography: mean depth H0 with the vortex, and with the ridge',
       abs(hv - lake.H0) < 1e-6 and abs(hr - lake.H0) < 1e-6, 'vortex %.1e m, ridge %.1e m' % (hv - lake.H0, hr - lake.H0))
report('6. vortexovertopography: mean depth H0 (seamount, lake; exact torus mean)', abs(hm - lake.H0) < 1e-6, 'mean - H0 = %.1e m' % (hm - lake.H0))

# ------------------------------------------------------------------ 7. validation and symbolic parameters
bad = [('isolatedvortices', {'n_vortices': 3}), ('isolatedvortices', {'signs': [1, 2]}), ('isolatedvortices', {'radius': -0.1}),
       ('isolatedvortices', {'Ro': 3.0, 'signs': [-1, -1], 'lambda': 0.0}),
       ('galewsky', {'jet_width': 0.0}), ('gravitywave', {'mode': 'wave'}), ('gravitywave', {'wave_numbers': [0, 0]}),
       ('geostrophicturbulence', {'buoyancy': 'thermal'}), ('geostrophicturbulence', {'k_min': 7}),
       ('vortexovertopography', {'topography': 'hill'}), ('vortexovertopography', {'balance': 'exact'}),
       ('vortexovertopography', {'topography_height': 1.2}), ('vortexovertopography', {'sign': 0}),
       ('galewsky', {'subsaturation': 1.0})]
for name, kw in bad:
    try:
        make(name, **kw)
        report('7. %s %r raises' % (name, kw), False)
    except ValueError:
        report('7. %s %r raises' % (name, kw), True)
gr2 = T.Galewsky({'initial-conditions': {'name': 'galewsky', 'Lx': 4.0e6}, 'model': {'tracer_names': [], 'dg_tracer_names': []}})
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter('always')
    make('galewsky', Lx=8.0e6)
report('7. galewsky warns when Ly/jet_width < 10', any('Ly/jet_width' in str(w.message) for w in caught)
       and gr2.Ly == 2.0e6)
for name, key in [('isolatedvortices', 'Ro'), ('galewsky', 'u0'), ('geostrophicturbulence', 'U_rms'),
                  ('vortexovertopography', 'topography_height'), ('gravitywave', 'height_amplitude'),
                  ('isolatedvortices', 'subsaturation')]:
    p = ufl.Coefficient(R_SPACE)
    fields = make(name, **{key: p}).get_value(MESH2, 0.0)
    dh = ufl.algorithms.expand_derivatives(ufl.derivative(fields['Qv'] if key == 'subsaturation' else fields['h'], p,
                                                          ufl.as_ufl(1.0) + 0 * p))
    report('7. %s: symbolic %s (ic-params) builds and the state depends on it' % (name, key),
           not isinstance(dh, ufl.constantvalue.Zero))

print()
failed = [n for n, ok in RESULTS if not ok]
print('%d checks, %d failed' % (len(RESULTS), len(failed)))
for n in failed:
    print('  FAILED: ' + n)
sys.exit(1 if failed else 0)
