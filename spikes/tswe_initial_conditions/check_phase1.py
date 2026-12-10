"""Phase 1 check without Firedrake: the moisture refactor changes nothing at the defaults.

Loads ``dimswe.initial_conditions`` (this branch) and the same file from a reference commit (default
``main``) with a stand-in ``firedrake`` module built on pure UFL (fenics-ufl), so the IC expressions
can be built on a ``ufl.Mesh`` and compared structurally. Checks:

  1. at the default (no ``subsaturation``/``q0`` keys) every field of ``doublevortex``, ``TC2``,
     ``TC5``, ``densitywave`` and the 1D ``gaussian`` equals the reference expression, and the new
     moisture keys exist (``densitywave``/``gaussian`` gain ``Qv``, ``Qc``, ``Qr``);
  2. ``subsaturation`` and ``q0`` take effect: ``Qv`` scales by ``1 - ζ`` and by ``q0``;
  3. validation: ζ < 0 or ζ ≥ 1 raise, ζ > 0.1 warns, q0 ≤ 0 raises, an R-like symbolic ζ is accepted;
  4. ``ThermalShallowWaterIC``: parameter reading with defaults and ``null``, symbolic values kept,
     ``finish`` keys, ``frame`` on annotated and plain meshes, ``set_params``;
  5. helpers: ``thermogeostrophic_velocity`` with a number buoyancy, ``gradient_wind_vortex`` and
     ``check_vortex_positive``, ``balanced_sum``, the periodic offsets.

Run from the repository root:  python -I spikes/tswe_initial_conditions/check_phase1.py [ref]
"""
import importlib.util
import math
import os
import subprocess
import sys
import tempfile
import types
import warnings

import ufl
from ufl.finiteelement import AbstractFiniteElement
from ufl.pullback import identity_pullback
from ufl.sobolevspace import H1, L2

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
REF = sys.argv[1] if len(sys.argv) > 1 else 'main'
RESULTS = []


def report(name, ok, note=''):
    """Record and print one check."""
    RESULTS.append((name, ok))
    print(('PASS' if ok else 'FAIL') + '  ' + name + ('   ' + note if note else ''))


class Element(AbstractFiniteElement):
    """Minimal concrete UFL element (scalar or vector Lagrange, or R)."""

    def __init__(self, cell, degree, shape=(), real=False):
        self._cell, self._degree, self._shape, self._real = cell, degree, shape, real

    def __repr__(self):
        return 'Element(%r, %r, %r, %r)' % (self._cell, self._degree, self._shape, self._real)

    __str__ = __repr__

    def __eq__(self, other):
        return repr(self) == repr(other)

    def __hash__(self):
        return hash(repr(self))

    sobolev_space = property(lambda self: L2 if self._real else H1)
    pullback = property(lambda self: identity_pullback)
    embedded_superdegree = property(lambda self: self._degree)
    embedded_subdegree = property(lambda self: self._degree)
    cell = property(lambda self: self._cell)
    reference_value_shape = property(lambda self: self._shape)
    sub_elements = property(lambda self: [])


def make_fake_firedrake():
    """A ``firedrake`` stand-in: UFL operators plus inert placeholders for everything else."""
    fd = types.ModuleType('firedrake')
    for name in ('as_vector', 'exp', 'sin', 'cos', 'sqrt', 'SpatialCoordinate', 'CellNormal', 'cross', 'curl',
                 'div', 'dot', 'grad', 'inv', 'inner', 'conditional', 'ln', 'tanh', 'cosh', 'atan2', 'perp'):
        setattr(fd, name, getattr(ufl, name))
    fd.pi = math.pi
    fd.Constant = lambda v, *a, **k: ufl.as_ufl(v)

    class _Placeholder:
        def __init__(self, *a, **k):
            pass

    def __getattr__(name):
        return _Placeholder
    fd.__getattr__ = __getattr__
    return fd


def load_package(pkg_name, pkg_dir):
    """Import ``pkg_name`` from ``pkg_dir`` without running its __init__ (which imports Firedrake)."""
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [pkg_dir]
    sys.modules[pkg_name] = pkg
    return pkg


def import_module(pkg_name, module):
    """Import ``pkg_name.module`` from the package registered by ``load_package``."""
    return importlib.import_module(pkg_name + '.' + module)


sys.modules['firedrake'] = make_fake_firedrake()
# operators.py (imported by physics.py) pulls in much of the package; replace it with a stub
# and differential_forms (whose meshes import needs FInAT) is only used for tracers, which these
# cfgs don't set
for pkg_name in ('dimswe', 'dimswe_ref'):
    stub = types.ModuleType(pkg_name + '.operators')
    stub.ForcingBase = object
    sys.modules[pkg_name + '.operators'] = stub
    stub = types.ModuleType(pkg_name + '.differential_forms')
    stub.constant_form_proxy = None
    sys.modules[pkg_name + '.differential_forms'] = stub

# this branch
load_package('dimswe', os.path.join(ROOT, 'dimswe'))
ic_new = import_module('dimswe', 'initial_conditions')
helpers = import_module('dimswe', 'tswe_ic_helpers')
tswe = import_module('dimswe', 'tswe_initial_conditions')

# the reference: initial_conditions.py (and its local imports) from REF in a temporary package
ref_dir = tempfile.mkdtemp(prefix='dimswe_ref_')
for module in ('initial_conditions', 'physics', 'differential_forms', 'meshes', 'ufl_helpers'):
    src = subprocess.run(['git', '-C', ROOT, 'show', REF + ':dimswe/' + module + '.py'], capture_output=True, text=True)
    if src.returncode == 0:
        with open(os.path.join(ref_dir, module + '.py'), 'w') as fh:
            fh.write(src.stdout)
load_package('dimswe_ref', ref_dir)
ic_ref = import_module('dimswe_ref', 'initial_conditions')

mesh2 = ufl.Mesh(Element(ufl.quadrilateral, 1, (2,)))
mesh1 = ufl.Mesh(Element(ufl.interval, 1, (1,)))


def cfg(name, **ic):
    """A minimal cfg dict for an IC."""
    section = {'name': name, 'ox': 0.1, 'oy': 0.1}
    section.update(ic)
    return {'initial-conditions': section, 'model': {'tracer_names': [], 'dg_tracer_names': []}}


def build(module, cls, mesh, **ic):
    """Construct ``module.cls`` from a minimal cfg and return its ``get_value``."""
    ic_obj = getattr(module, cls)(cfg(cls, **ic))
    return ic_obj, ic_obj.get_value(mesh, 0.0)


def same_expr(a, b):
    """Structural equality of two UFL expressions (or numbers), up to free-index numbering.

    ``h * v`` gets fresh free indices each time it is built, so two identical constructions of
    ``m`` compare unequal unless the indices are renumbered first."""
    if isinstance(a, (int, float)) or isinstance(b, (int, float)):
        return a == b
    from ufl.algorithms.renumbering import renumber_indices
    return renumber_indices(ufl.as_ufl(a)) == renumber_indices(ufl.as_ufl(b))


def at(expr, point=(1.3e6, 2.1e6)):
    """Evaluate a scalar UFL expression of the spatial coordinate at a point."""
    return float(expr(point))


# ------------------------------------------------------------------ 1. defaults reproduce the reference
for cls, mesh, moist_before in [('DoubleVortex', mesh2, True), ('TC2', mesh2, True), ('TC5', mesh2, True),
                                ('DensityWave', mesh2, False), ('Gaussian', mesh1, False)]:
    _, new = build(ic_new, cls, mesh)
    _, ref = build(ic_ref, cls, mesh)
    same = all(k in new and same_expr(new[k], ref[k]) for k in ref)
    report('1. %s: every reference field is unchanged at the defaults' % cls, same,
           'fields: ' + ', '.join(sorted(ref)))
    report('1. %s: has Qv, Qc, Qr' % cls, all(k in new for k in ('Qv', 'Qc', 'Qr')),
           '' if moist_before else '(new for this case)')

# ------------------------------------------------------------------ 2. the knobs take effect
_, base = build(ic_new, 'DoubleVortex', mesh2)
_, sub = build(ic_new, 'DoubleVortex', mesh2, subsaturation=0.01)
qsat_part = base['Qv']
ok = (sub['Qv'] != base['Qv']) and ('0.99' in str(sub['Qv']))
report('2. subsaturation 0.01 gives Qv = 0.99 h qsat', ok)
_, q0 = build(ic_new, 'TC2', mesh2, q0=0.01)
_, q0_default = build(ic_new, 'TC2', mesh2)
report('2. q0 override reaches qsat: Qv(q0 = 0.01) / Qv(default 0.007) = 0.01/0.007',
       abs(at(q0['Qv']) / at(q0_default['Qv']) - 0.01 / 0.007) < 1e-12,
       'ratio %.12f' % (at(q0['Qv']) / at(q0_default['Qv'])))
report('2. subsaturation 0.01: Qv ratio 0.99 at a point', abs(at(sub['Qv']) / at(base['Qv']) - 0.99) < 1e-12)
R = ufl.FunctionSpace(mesh2, Element(ufl.quadrilateral, 0, (), real=True))
zeta_R = ufl.Coefficient(R)
obj, symbolic = build(ic_new, 'DoubleVortex', mesh2, subsaturation=zeta_R)
dQ = ufl.algorithms.expand_derivatives(ufl.derivative(symbolic['Qv'], zeta_R, ufl.as_ufl(1.0) + 0 * zeta_R))
report('3. a symbolic (R) subsaturation is accepted, and Qv depends on it',
       obj.subsaturation is zeta_R and not isinstance(dQ, ufl.constantvalue.Zero))

# ------------------------------------------------------------------ 3. validation
for bad in (-0.01, 1.0, 1.5):
    try:
        build(ic_new, 'TC2', mesh2, subsaturation=bad)
        report('3. subsaturation %r raises' % bad, False)
    except ValueError:
        report('3. subsaturation %r raises' % bad, True)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter('always')
    build(ic_new, 'TC2', mesh2, subsaturation=0.2)
report('3. subsaturation 0.2 warns', any('slightly' in str(w.message) for w in caught))
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter('always')
    build(ic_new, 'TC2', mesh2, subsaturation=0.05)
report('3. subsaturation 0.05 does not warn', not any('slightly' in str(w.message) for w in caught))
try:
    build(ic_new, 'DoubleVortex', mesh2, q0=0.0)
    report('3. q0 = 0 raises', False)
except ValueError:
    report('3. q0 = 0 raises', True)
_, null = build(ic_new, 'TC2', mesh2, subsaturation=None, q0=None)
_, dflt = build(ic_new, 'TC2', mesh2)
report('3. null keys mean the defaults', null['Qv'] == dflt['Qv'])
report('3. PARAMETER_BOUNDS on the existing classes',
       all(getattr(ic_new, c).PARAMETER_BOUNDS == {'subsaturation': (0.0, 1.0), 'q0': (0.0, math.inf)}
           for c in ('DoubleVortex', 'TC2', 'TC5', 'DensityWave', 'Gaussian')))


# ------------------------------------------------------------------ 4. ThermalShallowWaterIC
class Demo(tswe.ThermalShallowWaterIC):
    """A minimal case: a Gaussian bump in geostrophic balance, uniform buoyancy."""
    DEFAULTS = {'amplitude': 10.0, 'width': 0.1, 'Lx': 2.0e6}
    Q0_DEFAULT = 0.003

    def validate(self):
        if helpers.is_number(self.width) and self.width <= 0:
            raise ValueError('width must be positive')

    def get_value(self, mesh, t):
        xs = ufl.SpatialCoordinate(mesh)
        fr = self.frame(mesh)
        c = self.point(fr, 0.5, 0.5)
        r2 = helpers.periodic_distance2(xs, c, (self.Lx, self.Ly), fr.periodic)
        h = self.H0 + self.amplitude * ufl.exp(-r2 / (2 * (self.width * self.Lx) ** 2))
        u = helpers.thermogeostrophic_velocity(h, self.g, 0.0, self.f0)
        return self.finish(xs, t, h, u, self.g)


demo = Demo(cfg('demo', amplitude=None, width=0.2))
report('4. DEFAULTS read, null = default, cfg overrides',
       demo.amplitude == 10.0 and demo.width == 0.2 and demo.Lx == 2.0e6 and demo.Ly == 5.0e6)
report('4. domain and moisture attributes', demo.xc == 1.0e6 and demo.yc == 2.5e6 and demo.q0 == 0.003
       and demo.subsaturation == 0.0 and demo.t0 == 0.0 and demo.H0 == 750.0 and demo.g == 9.80616)
vals = demo.get_value(mesh2, 0.0)
report('4. finish returns every model key', set(vals) >= {'h', 'v', 'm', 'S', 'coriolis', 'bottom_topography', 'Qv', 'Qc', 'Qr'})
amp_R = ufl.Coefficient(R)
demo_sym = Demo(cfg('demo', amplitude=amp_R))
report('4. a symbolic parameter stays symbolic', demo_sym.amplitude is amp_R)
try:
    Demo(cfg('demo', width=-1.0))
    report('4. validate() runs', False)
except ValueError:
    report('4. validate() runs', True)
try:
    Demo(cfg('demo', Lx=amp_R))
    report('4. a symbolic Lx is rejected (the mesh needs numbers)', False)
except ValueError:
    report('4. a symbolic Lx is rejected (the mesh needs numbers)', True)
fr_plain = demo.frame(mesh2)
mesh2.domain_bounds = ((-1.0e6, 1.0e6), (-2.5e6, 2.5e6))
mesh2.periodic_directions = ('x',)
fr_annot = demo.frame(mesh2)
del mesh2.domain_bounds, mesh2.periodic_directions
report('4. frame: plain mesh = periodic box from the origin',
       fr_plain == tswe.Frame(0.0, 2.0e6, 0.0, 5.0e6, (True, True)))
report('4. frame: annotated channel mesh', fr_annot == tswe.Frame(-1.0e6, 1.0e6, -2.5e6, 2.5e6, (True, False))
       and demo.point(fr_annot, 0.5, 0.5) == (0.0, 0.0))
demo.set_params(cfg('demo', amplitude=3.0, subsaturation=0.02))
report('4. set_params re-reads parameters and moisture', demo.amplitude == 3.0 and demo.subsaturation == 0.02)

# ------------------------------------------------------------------ 5. helpers
xs = ufl.SpatialCoordinate(mesh2)
h_test = 750.0 + ufl.sin(xs[1] / 1e6)
try:
    u_num = helpers.thermogeostrophic_velocity(h_test, 9.8, 0.0, 1e-4)
    report('5. thermogeostrophic_velocity with a number buoyancy and B = 0', u_num.ufl_shape == (2,))
except Exception as exc:  # noqa: BLE001
    report('5. thermogeostrophic_velocity with a number buoyancy and B = 0', False, repr(exc))
v = helpers.gradient_wind_vortex((helpers.periodic_offset(xs[0], 1e6, 2e6), helpers.periodic_offset(xs[1], 1e6, 2e6)),
                                 helpers.periodic_distance2(xs, (1e6, 1e6), (2e6, 2e6)), 2e5, 5.0, 1e-4, 0.9, 750.0, 9.8)
report('5. gradient_wind_vortex returns h, s, u, Phi', set(v) == {'h', 's', 'u', 'Phi'} and v['u'].ufl_shape == (2,))
try:
    helpers.check_vortex_positive(2e5, -100.0, 1e-4, 0.0, 750.0, 9.8)
    report('5. check_vortex_positive rejects a too-strong anticyclone', False)
except ValueError:
    report('5. check_vortex_positive rejects a too-strong anticyclone', True)
helpers.check_vortex_positive(2e5, 5.0, 1e-4, 0.9, 750.0, 9.8)
helpers.check_vortex_positive(2e5, amp_R, 1e-4, 0.9, 750.0, 9.8)   # symbolic: skipped
report('5. check_vortex_positive accepts a moderate vortex and skips symbolic values', True)
terms = [ufl.cos(k * xs[0]) for k in range(1, 300)]
s_bal = helpers.balanced_sum(terms)
ufl.algorithms.expand_derivatives(ufl.grad(s_bal))   # would hit the recursion limit with sum()
report('5. balanced_sum of 299 terms differentiates', True)
off = helpers.periodic_offset(ufl.as_ufl(0.3), 0.0, 1.0)
report('5. periodic_offset is the signed 2π form', abs(float(off) - math.sin(2 * math.pi * 0.3) / (2 * math.pi)) < 1e-15)
report('5. periodic_offset2 on a non-periodic direction is the plain square',
       abs(float(helpers.periodic_offset2(ufl.as_ufl(0.3), 0.1, 1.0, periodic=False)) - 0.04) < 1e-15)

print()
failed = [n for n, ok in RESULTS if not ok]
print('%d checks, %d failed' % (len(RESULTS), len(failed)))
for n in failed:
    print('  FAILED: ' + n)
sys.exit(1 if failed else 0)
