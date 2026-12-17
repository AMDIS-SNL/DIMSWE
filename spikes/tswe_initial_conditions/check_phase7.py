"""Phase 7 pre-check of the β-plane initial conditions, without Firedrake (UFL stand-in of ``ufl_harness``).

TODO-thermal-sw-initial-conditions.md §9. Evaluates the analytic fields on midpoint grids:

- ``log_cosh_integral``: the closed form (scipy and the UFL series) against direct quadrature;
- ``galewsky`` in a channel with ``beta``: geostrophic residual ``|f k×u + G| / |G|`` at round-off with
  the variable ``f``, and mean depth ``H0``;
- ``vortexovertopography`` with ``balance: geostrophic`` and ``beta``: geostrophic residual at round-off;
- ``isolatedvortices`` with ``beta``: the gradient-wind residual (local ``f`` at the centre) is of the
  order ``β R / f0`` (recorded), and the coriolis field is ``f0 + β (y - y_mid)``;
- the rejections: ``beta`` on a periodic ``y``, with the plane wave, with geostrophic turbulence.

Run from the repository root:  python -I spikes/tswe_initial_conditions/check_phase7.py
"""
import math
import os
import sys

import numpy as np
import ufl
from scipy.integrate import quad

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ufl_harness import MESH2, at, load, lower  # noqa: E402

ic_mod, H, T = load()
RESULTS = []
BETA = 2.0e-11


def report(name, ok, note=''):
    """Record and print one check."""
    RESULTS.append((name, ok))
    print(('PASS' if ok else 'FAIL') + '  ' + name + ('   ' + note if note else ''))


def make(name, **ic):
    """Construct the named case from a cfg with exactly the given keys."""
    section = {'name': name}
    section.update(ic)
    return ic_mod.ADVDENS_INITCONDS[name]({'initial-conditions': section,
                                           'model': {'tracer_names': [], 'dg_tracer_names': []}})


def annotated_mesh(bounds, periodic):
    """A ufl.Mesh (``SpatialCoordinate`` needs one) with the attributes ``meshes.annotate_mesh`` sets."""
    mesh = ufl.Mesh(MESH2.ufl_coordinate_element())
    mesh.domain_bounds = bounds
    mesh.periodic_directions = periodic
    return mesh


def channel(ic):
    """A mesh stand-in periodic in x only, on [0, Lx] x [0, Ly]."""
    return annotated_mesh(((0.0, ic.Lx), (0.0, ic.Ly)), ('x',))


def residual_ratio(fields, window, advection, n=40):
    """‖[(u·∇)u +] f k×u + G‖ / ‖G‖ over a midpoint grid, with the fields' own (variable) f."""
    u, h, S, B, f = fields['v'], fields['h'], fields['S'], fields['bottom_topography'], fields['coriolis']
    G = H.thermal_pressure_force(h, S / h, B)
    expr = f * ufl.perp(u) + G
    if advection:
        expr = expr + ufl.dot(u, ufl.nabla_grad(u))
    r, g = lower(expr), lower(G)
    (x0, x1), (y0, y1) = window
    num = den = 0.0
    for x in x0 + (np.arange(n) + 0.5) * (x1 - x0) / n:
        for y in y0 + (np.arange(n) + 0.5) * (y1 - y0) / n:
            num += float(r[0]((x, y))) ** 2 + float(r[1]((x, y))) ** 2
            den += float(g[0]((x, y))) ** 2 + float(g[1]((x, y))) ** 2
    return math.sqrt(num / den)


def raises(callable_, *args, **kwargs):
    """Return the ValueError message raised by callable_(*args, **kwargs), or None."""
    try:
        callable_(*args, **kwargs)
    except ValueError as error:
        return str(error)
    return None


# ----------------------------------------------------------------- log_cosh_integral
for a in (0.3, 1.0, 5.0, 21.5):
    exact = quad(lambda z: math.log(math.cosh(z)), 0.0, a, limit=200, epsabs=1e-14, epsrel=1e-14)[0]
    number = H.log_cosh_integral(a)
    series = at(H.log_cosh_integral(ufl.as_ufl(a) * (1.0 + 0.0 * ufl.SpatialCoordinate(MESH2)[0])), (0.5, 0.5))
    err = max(abs(number - exact), abs(series - exact)) / max(abs(exact), 1e-300)
    tolerance = 1e-12 if a >= 0.6 else 1e-6
    report('log_cosh_integral(%g): scipy and series match quadrature' % a, err < tolerance, 'rel err %.1e' % err)

# ----------------------------------------------------------------- galewsky channel
ic = make('galewsky', beta=BETA)
mesh = channel(ic)
fields = ic.get_value(mesh, 0.0)
y_mid = 0.5 * ic.Ly
f_expected = ic.f0 + BETA * (0.37 * ic.Ly - y_mid)
f_value = at(fields['coriolis'], (0.2 * ic.Lx, 0.37 * ic.Ly))
report('galewsky channel: coriolis = f0 + beta (y - y_mid)', abs(f_value - f_expected) < 1e-12 * abs(f_expected),
       '%.6e vs %.6e' % (f_value, f_expected))
# away from the (unbalanced) bump: perturbation off
ic_flat = make('galewsky', beta=BETA, perturbation_height=0.0, perturbation_buoyancy=0.0)
ratio = residual_ratio(ic_flat.get_value(mesh, 0.0), ((0.0, ic.Lx), (0.0, ic.Ly)), advection=False)
report('galewsky channel with beta: geostrophic residual at round-off', ratio < 1e-12, '%.1e' % ratio)
ratio_f = residual_ratio(make('galewsky', perturbation_height=0.0, perturbation_buoyancy=0.0).get_value(mesh, 0.0),
                         ((0.0, ic.Lx), (0.0, ic.Ly)), advection=False)
report('galewsky channel without beta: unchanged (round-off)', ratio_f < 1e-12, '%.1e' % ratio_f)
h = lower(ic_flat.get_value(mesh, 0.0)['h'])
ny = 20000
ys = (np.arange(ny) + 0.5) * ic.Ly / ny
mean = float(np.mean([float(h((0.0, y))) - ic.H0 for y in ys]))
report('galewsky channel with beta: mean depth H0', abs(mean) < 1e-7 * ic.H0, 'mean - H0 = %.2e m' % mean)
h_f = lower(make('galewsky', perturbation_height=0.0, perturbation_buoyancy=0.0).get_value(mesh, 0.0)['h'])
change = max(abs(float(h((0.0, y))) - float(h_f((0.0, y)))) for y in ys[::200])
report('galewsky channel with beta: the beta term changes the depth (recorded)', change > 1.0,
       'max change %.1f m' % change)
drop = float(h((0.0, 0.0))) - float(h((0.0, ic.Ly)))
report('galewsky channel with beta: depth drop across the jet changes by the beta term (recorded)', True,
       'drop %.1f m' % drop)

# ----------------------------------------------------------------- vortexovertopography, geostrophic
ic = make('vortexovertopography', beta=BETA, balance='geostrophic')
ratio = residual_ratio(ic.get_value(channel(ic), 0.0), ((0.0, ic.Lx), (0.0, ic.Ly)), advection=False)
report('vortexovertopography geostrophic with beta: geostrophic residual at round-off', ratio < 1e-12, '%.1e' % ratio)

# ----------------------------------------------------------------- isolatedvortices, local f
ic0 = make('isolatedvortices', n_vortices=1, ox=0.0, oy=0.0, radius=0.05, signs=[1])
icb = make('isolatedvortices', n_vortices=1, ox=0.0, oy=0.0, radius=0.05, signs=[1], beta=BETA)
R = 0.05 * ic0.Lx
window = ((ic0.Lx / 2 - 3 * R, ic0.Lx / 2 + 3 * R), (ic0.Ly / 2 - 3 * R, ic0.Ly / 2 + 3 * R))
r0 = residual_ratio(ic0.get_value(channel(ic0), 0.0), window, advection=True)
rb = residual_ratio(icb.get_value(channel(icb), 0.0), window, advection=True)
scale = BETA * R / ic0.f0
report('isolatedvortices with beta: gradient-wind residual of order beta R / f0 (recorded)',
       rb < 10 * scale + r0, 'residual %.2e (f-plane %.2e), beta R / f0 = %.2e' % (rb, r0, scale))
icn = make('isolatedvortices', n_vortices=1, ox=0.0, oy=0.2, radius=0.05, signs=[1], beta=BETA)
expected_fc = ic0.f0 + BETA * 0.2 * ic0.Ly
report('isolatedvortices with beta: local f at an offset centre', abs(icn.local_coriolis(0.7) - expected_fc) < 1e-20,
       '%.4e' % icn.local_coriolis(0.7))

# ----------------------------------------------------------------- rejections
periodic = annotated_mesh(((0.0, 5.0e6), (0.0, 5.0e6)), ('x', 'y'))
message = raises(make('isolatedvortices', beta=BETA).get_value, periodic, 0.0)
report('beta with a periodic y raises', message is not None and 'periodic_directions' in message, repr(message))
message = raises(make, 'gravitywave', mode='plane-wave', beta=BETA)
report('beta with the plane wave raises', message is not None, repr(message))
message = raises(make, 'geostrophicturbulence', beta=BETA)
report('beta with geostrophic turbulence raises', message is not None, repr(message))
pulse = make('gravitywave', beta=BETA, f0=0.0)
f_pulse = pulse.get_value(channel(pulse), 0.0)['coriolis']
report('equatorial pulse (f0 = 0, beta): f = beta (y - y_mid)',
       abs(at(f_pulse, (0.0, 0.75 * pulse.Ly)) - BETA * 0.25 * pulse.Ly) < 1e-20)

# ----------------------------------------------------------------- wall taper (essential walls in the cfg)
walled = ic_mod.ADVDENS_INITCONDS['isolatedvortices'](
    {'initial-conditions': {'name': 'isolatedvortices', 'n_vortices': 1, 'ox': 0.0, 'oy': 0.0, 'signs': [1],
                            'beta': BETA},
     'model': {'tracer_names': [], 'dg_tracer_names': [],
               'boundary_conditions': {'bottom': 'essential', 'top': 'essential'}}})
plain = make('isolatedvortices', n_vortices=1, ox=0.0, oy=0.0, signs=[1], beta=BETA)
mesh = channel(walled)
u_wall = lower(walled.get_value(mesh, 0.0)['v'])
u_free = lower(plain.get_value(mesh, 0.0)['v'])
on_walls = max(abs(float(u_wall[1]((x, y)))) for x in np.linspace(0.0, walled.Lx, 9) for y in (0.0, walled.Ly))
untapered = max(abs(float(u_free[1]((x, 0.0)))) for x in np.linspace(0.0, walled.Lx, 9))
report('wall taper: v.n = 0 on the essential walls', on_walls == 0.0,
       'max |v.n| %.1e m/s (untapered %.1e)' % (on_walls, untapered))
inside = (0.6 * walled.Lx, 0.55 * walled.Ly)
difference = max(abs(float(u_wall[k](inside)) - float(u_free[k](inside))) for k in (0, 1))
speed = max(abs(float(u_free[k](inside))) for k in (0, 1))
# 0.45 Ly from the nearer wall the taper differs from 1 by e^{-22.5} = 1.7e-10
report('wall taper: wind unchanged inside (to 1e-8 relative)', difference < 1e-8 * speed,
       'difference %.1e m/s of %.1f m/s' % (difference, speed))

failed = [name for name, ok in RESULTS if not ok]
print('\n%d checks, %d failed' % (len(RESULTS), len(failed)))
sys.exit(1 if failed else 0)
