"""Phase 3 pre-check of the new unit-test thresholds, without Firedrake (UFL stand-in of ``ufl_harness``).

The Phase 3 tests (``tests/unit/test_tswe_initial_conditions.py``) assert balance residuals against
thresholds set from check D2. This script evaluates the same ratios, ``‖residual‖ / ‖G‖`` in L2, with
a midpoint grid instead of quadrature, so the thresholds can be checked before the tests run in CI:

- the default ``isolatedvortices`` pair, λ ∈ {0, 0.8, 1}: below 3e-2;
- a single vortex of radius 0.02 (λ, sign variants): below 3e-3 (grid on a window of ±6R);
- ``vortexovertopography`` (default, centred on the seamount, anticyclone): below 1e-2;
- the smooth azimuthal mode: the single perturbed vortex matches across the periodic seams.

Run from the repository root:  python -I spikes/tswe_initial_conditions/check_phase3.py
"""
import math
import os
import sys

import numpy as np
import ufl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ufl_harness import MESH2, at, load, lower  # noqa: E402

ic_mod, H, T = load()
L = 5.0e6
RESULTS = []


def report(name, ok, note=''):
    """Record and print one check."""
    RESULTS.append((name, ok))
    print(('PASS' if ok else 'FAIL') + '  ' + name + ('   ' + note if note else ''))


def make(name, **ic):
    """Construct the named case from a cfg with exactly the given keys (no default offsets)."""
    section = {'name': name}
    section.update(ic)
    return ic_mod.ADVDENS_INITCONDS[name]({'initial-conditions': section,
                                           'model': {'tracer_names': [], 'dg_tracer_names': []}})


def periodic_mesh():
    """MESH2 seen as the doubly periodic box (no annotation: frame's default)."""
    return MESH2


def l2_ratio(fields, f, window, n=40):
    """‖(u·∇)u + f k×u + G‖ / ‖G‖ over a midpoint grid on window ((x0, x1), (y0, y1))."""
    u, h, S, B = fields['v'], fields['h'], fields['S'], fields['bottom_topography']
    G = H.thermal_pressure_force(h, S / h, B)
    r = lower(ufl.dot(u, ufl.nabla_grad(u)) + f * ufl.perp(u) + G)
    g = lower(G)
    (x0, x1), (y0, y1) = window
    num = den = 0.0
    for x in x0 + (np.arange(n) + 0.5) * (x1 - x0) / n:
        for y in y0 + (np.arange(n) + 0.5) * (y1 - y0) / n:
            num += float(r[0]((x, y))) ** 2 + float(r[1]((x, y))) ** 2
            den += float(g[0]((x, y))) ** 2 + float(g[1]((x, y))) ** 2
    return math.sqrt(num / den)


FULL = ((0.0, L), (0.0, L))

for lam in (0.0, 0.8, 1.0):
    ic = make('isolatedvortices', **{'lambda': lam})
    ratio = l2_ratio(ic.get_value(periodic_mesh(), 0.0), ic.f0, FULL)
    report('default pair, lambda = %.1f: below 3e-2' % lam, ratio < 3e-2, '%.2e' % ratio)

for lam, sign in ((0.0, 1), (0.8, 1), (1.0, 1), (0.8, -1)):
    ic = make('isolatedvortices', n_vortices=1, ox=0.0, oy=0.0, radius=0.02, signs=[sign], **{'lambda': lam})
    R = 0.02 * L
    window = ((L / 2 - 6 * R, L / 2 + 6 * R), (L / 2 - 6 * R, L / 2 + 6 * R))
    ratio = l2_ratio(ic.get_value(periodic_mesh(), 0.0), ic.f0, window)
    report('single vortex R = 0.02 L, lambda = %.1f, sign %+d: below 3e-3' % (lam, sign), ratio < 3e-3, '%.2e' % ratio)

for overrides in ({}, {'ox': 0.0, 'oy': 0.0}, {'sign': -1}):
    ic = make('vortexovertopography', **overrides)
    ratio = l2_ratio(ic.get_value(periodic_mesh(), 0.0), ic.f0, FULL)
    report('vortexovertopography %r: below 1e-2' % (overrides,), ratio < 1e-2, '%.2e' % ratio)

# the smooth azimuthal mode across the seams (the antipode of the vortex at (0.75 L, 0.5 L) is (0.25 L, 0))
ic = make('isolatedvortices', n_vortices=1, **{'lambda': 0.5, 'mode_amplitude': 0.1})
h = ic.get_value(periodic_mesh(), 0.0)['h']
worst = 0.0
for k in range(9):
    a = k / 8.0
    for p, q in (((0.0, a * L), (L, a * L)), ((a * L, 0.0), (a * L, L))):
        worst = max(worst, abs(at(h, p) - at(h, q)))
report('perturbed single vortex: h matches across both seams', worst < 1e-9 * ic.H0, 'max jump %.1e m' % worst)
centre = (0.75 * L, 0.5 * L)
ring = [at(h, (centre[0] + 1e3 * math.cos(t), centre[1] + 1e3 * math.sin(t))) for t in np.linspace(0, 2 * math.pi, 7)]
report('perturbed single vortex: smooth at the centre (1 km ring varies < 1e-6 m)', max(ring) - min(ring) < 1e-6,
       'variation %.1e m' % (max(ring) - min(ring)))

failed = [name for name, ok in RESULTS if not ok]
print('\n%d checks, %d failed' % (len(RESULTS), len(failed)))
sys.exit(1 if failed else 0)
