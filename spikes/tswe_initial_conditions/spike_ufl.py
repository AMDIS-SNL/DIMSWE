"""Phase 0, check B: the plan's IC expressions in pure UFL (no Firedrake).

Checks, for TODO-thermal-sw-initial-conditions.md §2–§3:
  1. the UFL functions the plan uses exist and differentiate (perp, atan2, tanh, erf, ln, cosh;
     there is no sech);
  2. ``grad`` of IC expressions built from SpatialCoordinate lowers with ``apply_derivatives``
     (needed by the thermo-geostrophic helper);
  3. ``ufl.derivative`` of a functional of those velocities w.r.t. an R-space Coefficient (the
     ``ic-params`` path) lowers too, and is nonzero;
  4. expression size, lowering time and estimated quadrature degree against the number of Fourier
     modes of ``geostrophicturbulence`` (the TSFC compile time itself needs Firedrake: check D).

Run:  python -I spike_ufl.py
"""
import math
import sys
import time

import numpy as np
import ufl
from ufl.algorithms.apply_derivatives import apply_derivatives
from ufl.algorithms import estimate_total_polynomial_degree
from ufl.algorithms.apply_algebra_lowering import apply_algebra_lowering
from ufl.corealg.traversal import unique_pre_traversal
from ufl.finiteelement import AbstractFiniteElement
from ufl.pullback import identity_pullback
from ufl.sobolevspace import H1, L2

RESULTS = []


class Element(AbstractFiniteElement):
    """Minimal concrete element: scalar or vector, continuous Lagrange or a real ("R") space."""

    def __init__(self, cell, degree, shape=(), real=False):
        """Store the cell, degree, value shape, and whether this stands for an R space."""
        self._cell, self._degree, self._shape, self._real = cell, degree, shape, real

    def __repr__(self):
        return 'Element(%r, %r, %r, %r)' % (self._cell, self._degree, self._shape, self._real)

    def __str__(self):
        return repr(self)

    def __eq__(self, other):
        return repr(self) == repr(other)

    def __hash__(self):
        return hash(repr(self))

    @property
    def sobolev_space(self):
        return L2 if self._real else H1

    @property
    def pullback(self):
        return identity_pullback

    @property
    def embedded_superdegree(self):
        return self._degree

    @property
    def embedded_subdegree(self):
        return self._degree

    @property
    def cell(self):
        return self._cell

    @property
    def reference_value_shape(self):
        return self._shape

    @property
    def sub_elements(self):
        return []


def report(name, ok, note=''):
    """Record and print one check."""
    RESULTS.append((name, ok))
    print(('PASS' if ok else 'FAIL') + '  ' + name + ('   ' + note if note else ''))


def size(expr):
    """Number of unique nodes in a UFL expression DAG."""
    return sum(1 for _ in unique_pre_traversal(expr))


def lower(expr):
    """Apply algebra lowering and derivative expansion, as form compilers do first."""
    return apply_derivatives(apply_algebra_lowering(expr))


def contains_grad_of_nonterminal(expr):
    """True if a Grad applied to something other than a terminal survives lowering."""
    for node in unique_pre_traversal(expr):
        if isinstance(node, ufl.classes.Grad) and not isinstance(node.ufl_operands[0], (ufl.classes.Terminal, ufl.classes.Grad)):
            return True
    return False


cell = ufl.quadrilateral
mesh = ufl.Mesh(Element(cell, 1, (2,)))
X = ufl.SpatialCoordinate(mesh)
R_space = ufl.FunctionSpace(mesh, Element(cell, 0, (), real=True))
DG = ufl.FunctionSpace(mesh, Element(cell, 2, ()))
VDG = ufl.FunctionSpace(mesh, Element(cell, 2, (2,)))

g, H0, f0, Lx, Ly = 9.80616, 750.0, 6.147e-5, 5.0e6, 5.0e6


def grad_or_zero(e):
    """grad(e), or None when e is a plain number: ufl.grad cannot take a domain-less constant
    (a Phase 0 finding; the Phase 1 helper must do the same)."""
    return None if isinstance(e, (int, float)) else ufl.grad(e)


def G_force(h, s, B):
    """G = s grad(h + B) + (h/2) grad(s), skipping grad s for a uniform (plain-number) s."""
    G = s * ufl.grad(h + B)
    gs = grad_or_zero(s)
    return G if gs is None else G + h / 2 * gs


def tg_velocity(h, s, B, f):
    """§2.3 thermo-geostrophic velocity u = perp(G)/f."""
    return ufl.perp(G_force(h, s, B)) / f


# ------------------------------------------------------------------ 1. functions and their derivatives
p = ufl.Coefficient(R_space)
for name, fn in [('atan2', lambda a: ufl.atan2(a * X[1], X[0] + 1)), ('tanh', ufl.tanh), ('erf', ufl.erf),
                 ('ln', lambda a: ufl.ln(1 + a * a)), ('cosh', ufl.cosh), ('exp', ufl.exp)]:
    try:
        e = lower(ufl.diff(fn(p * X[0]), ufl.variable(p)) if False else ufl.grad(fn(p * X[0])))
        report('1. %s: grad lowers' % name, not contains_grad_of_nonterminal(e))
    except Exception as exc:  # noqa: BLE001 (report any failure)
        report('1. %s: grad lowers' % name, False, repr(exc))
report('1. no ufl.sech: Bickley jet must use 1/cosh^2', not hasattr(ufl, 'sech'))
try:
    v = ufl.perp(ufl.as_vector([X[0], X[1] ** 2]))
    report('1. perp on a 2-vector', v.ufl_shape == (2,))
except Exception as exc:  # noqa: BLE001
    report('1. perp on a 2-vector', False, repr(exc))
try:
    ufl.grad(ufl.as_ufl(9.8))
    report('1. grad of a plain constant fails (helper must skip it)', False, 'it did not fail')
except ValueError:
    report('1. grad of a plain constant fails (helper must skip it)', True)


# ------------------------------------------------------------------ 2. thermo-geostrophic helper on IC expressions
def periodic_sq(d, L):
    """Squared periodic offset: ((L/pi) sin(pi d/L))^2, L-periodic (§2.2)."""
    return (L / math.pi * ufl.sin(math.pi * d / L)) ** 2


def periodic_signed(d, L):
    """Signed periodic offset (L/2pi) sin(2 pi d/L): L-periodic, = d near 0 (§2.2 finding)."""
    return L / (2 * math.pi) * ufl.sin(2 * math.pi * d / L)


u0 = ufl.Coefficient(R_space)          # an ic-params parameter
Lj = 4.0e5
y1, y2 = Ly / 4, 3 * Ly / 4
bracket = ufl.tanh((X[1] - y1) / Lj) - ufl.tanh((X[1] - y2) / Lj)
h_gal = H0 - f0 * u0 * Lj / g * bracket
s_gal = g * (1 + 0.05 * H0 ** 2 / h_gal ** 2)
u_gal = tg_velocity(h_gal, s_gal, 0, f0)
lowered = lower(u_gal)
report('2. galewsky: grad of the Bickley depth lowers to an explicit expression',
       not contains_grad_of_nonterminal(lowered), 'nodes before/after: %d / %d' % (size(u_gal), size(lowered)))

# gradient-wind vortex with lambda (§2.3), periodic radius, velocity V/r * perp(signed offsets)
R0, Ro, lam = 2.5e5, 0.15, 0.8
V0 = Ro * f0 * R0
dx, dy = X[0] - Lx / 2, X[1] - Ly / 2
r2 = periodic_sq(dx, Lx) + periodic_sq(dy, Ly)
Phi = f0 * V0 * R0 * ufl.exp((1 - r2 / R0 ** 2) / 2) + V0 ** 2 / 2 * ufl.exp(1 - r2 / R0 ** 2)
Hinf = H0
h_v = Hinf - lam * Phi / g
P_v = g * Hinf ** 2 / 2 - Hinf * Phi + lam * Phi ** 2 / (2 * g)
s_v = 2 * P_v / h_v ** 2
V_over_r = V0 / R0 * ufl.exp((1 - r2 / R0 ** 2) / 2)
u_v = V_over_r * ufl.perp(ufl.as_vector([periodic_signed(dx, Lx), periodic_signed(dy, Ly)]))
report('2. vortex: velocity V/r perp(signed offsets) has no division by r',
       not any(isinstance(n, ufl.classes.Division) and size(n.ufl_operands[1]) > 3 for n in unique_pre_traversal(u_v)))
mode = ufl.cos(3 * ufl.atan2(periodic_signed(dy, Ly), periodic_signed(dx, Lx)))
report('2. vortex: atan2 mode perturbation lowers', not contains_grad_of_nonterminal(lower(ufl.grad(h_v * (1 + 0.01 * mode)))))
u_vg = tg_velocity(h_v, s_v, 0, f0)
report('2. vortex: geostrophic helper on (h, s) lowers', not contains_grad_of_nonterminal(lower(u_vg)),
       'nodes before/after: %d / %d' % (size(u_vg), size(lower(u_vg))))

# ------------------------------------------------------------------ 3. derivative w.r.t. an R Coefficient (ic-params)
w = ufl.TestFunction(VDG)
form = ufl.inner(u_gal, w) * ufl.dx(degree=6)
try:
    dform = apply_derivatives(apply_algebra_lowering(ufl.derivative(form, u0, ufl.TrialFunction(R_space))))
    ok = not dform.empty() and not contains_grad_of_nonterminal(dform.integrals()[0].integrand())
    report('3. derivative of a projection form of the galewsky velocity w.r.t. u0 (R) lowers, nonzero', ok)
except Exception as exc:  # noqa: BLE001
    report('3. derivative w.r.t. u0 (R)', False, repr(exc))
# ζ through moisture: Qv = (1 - zeta) h qsat(h, s)
zeta = ufl.Coefficient(R_space)
qsat = 0.002 * H0 / h_v * ufl.exp(20 * (1 - s_v / g))
Qv = (1 - zeta) * h_v * qsat
q = ufl.TestFunction(DG)
dQ = apply_derivatives(apply_algebra_lowering(ufl.derivative(Qv * q * ufl.dx(degree=6), zeta, ufl.TrialFunction(R_space))))
report('3. derivative of the Qv projection form w.r.t. subsaturation (R) lowers, nonzero', not dQ.empty())

# quadrature degree UFL estimates for the projection forms (Firedrake uses this unless told otherwise)
for name, expr, test in [('galewsky u', u_gal, ufl.TestFunction(VDG)), ('vortex h', h_v, q), ('vortex s', s_v, q),
                         ('vortex u (gradient wind)', u_v, ufl.TestFunction(VDG)), ('vortex Qv', Qv, q)]:
    deg = estimate_total_polynomial_degree(apply_derivatives(apply_algebra_lowering(ufl.inner(expr, test))))
    print('INFO  3. estimated quadrature degree, %-26s %d' % (name + ':', deg))

# ------------------------------------------------------------------ 4. Fourier-mode count for geostrophicturbulence
def balanced_sum(terms):
    """Sum UFL terms pairwise, so the expression tree has depth log2(N) rather than N.

    Python's sum() nests N additions, and UFL's recursive algorithms then exceed Python's recursion
    limit at N = 256 modes (a Phase 0 finding)."""
    while len(terms) > 1:
        terms = [terms[i] + terms[i + 1] if i + 1 < len(terms) else terms[i] for i in range(0, len(terms), 2)]
    return terms[0]


print('INFO  4. geostrophicturbulence: size and lowering time of u = tg_velocity(h, s) for N modes')
rng = np.random.default_rng(0)
rows = []
for N in (16, 32, 64, 128, 256, 512):
    ks = rng.integers(-10, 11, size=(N, 2))
    ph = rng.uniform(0, 2 * np.pi, N)
    eta = balanced_sum([float(1.0 / max(1, np.hypot(*k))) * ufl.cos(2 * math.pi * (int(k[0]) * X[0] / Lx + int(k[1]) * X[1] / Ly) + float(phi))
                        for k, phi in zip(ks, ph)])
    h_t = H0 + eta
    for buoy, s_t in [('balanced', g * (1 + 0.05 * H0 ** 2 / h_t ** 2)), ('uniform', g)]:
        t0 = time.perf_counter()
        lo = lower(tg_velocity(h_t, s_t, 0, f0))
        t1 = time.perf_counter()
        deg = estimate_total_polynomial_degree(lower(ufl.inner(tg_velocity(h_t, s_t, 0, f0), ufl.TestFunction(VDG))))
        rows.append((N, buoy, size(lo), t1 - t0, deg))
        print('INFO     N = %4d  buoyancy %-9s  lowered nodes %6d  lowering %.2f s  est. degree %d' % rows[-1])
report('4. with a balanced sum, 512 modes lower without hitting the recursion limit, linear in N',
       [r for r in rows if r[0] == 512 and r[1] == 'uniform'][0][2] / [r for r in rows if r[0] == 16 and r[1] == 'uniform'][0][2] < 40)

print()
failed = [n for n, ok in RESULTS if not ok]
print('%d checks, %d failed' % (len(RESULTS), len(failed)))
for n in failed:
    print('  FAILED: ' + n)
sys.exit(1 if failed else 0)
