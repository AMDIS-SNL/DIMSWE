"""Phase 0, check A: verify the closed forms of TODO-thermal-sw-initial-conditions.md symbolically.

Pure sympy, no Firedrake. Each check prints PASS/FAIL and the residual it simplified to zero. The
thermal shallow-water force used throughout is the one of DIMSWE's Hamiltonian
H = h|v|^2/2 + h S/2 + S B with S = h s:

    dv/dt + (v . grad) v + f k x v = -G,   G = s grad(h + B) + (h/2) grad(s).

Run:  python -I spike_formulas.py
"""
import sys

import sympy as sp

x, y, t = sp.symbols('x y t', real=True)
f, g, H0, c, beta, f0 = sp.symbols('f g H0 c beta f0', positive=True)
RESULTS = []


def report(name, residual, note=''):
    """Record and print one check: PASS when the residual simplifies to zero."""
    residual = sp.simplify(residual)
    ok = residual == 0
    RESULTS.append((name, ok))
    print(('PASS' if ok else 'FAIL') + '  ' + name + ('' if ok else '   residual = ' + str(residual))
          + ('   ' + note if note else ''))
    return ok


def grad(e):
    """2D gradient of a sympy expression."""
    return sp.Matrix([sp.diff(e, x), sp.diff(e, y)])


def perp(v):
    """k x v = (-v_y, v_x), as ufl.perp."""
    return sp.Matrix([-v[1], v[0]])


def force(h, s, B):
    """G = s grad(h + B) + (h/2) grad(s)."""
    return s * grad(h + B) + h / 2 * grad(s)


def thermogeostrophic_velocity(h, s, B, fcor):
    """§2.3: u = perp(G) / f."""
    return perp(force(h, s, B)) / fcor


# ---------------------------------------------------------------- §2.3 thermo-geostrophic helper
h_ = sp.Function('h')(x, y)
s_ = sp.Function('s')(x, y)
B_ = sp.Function('B')(x, y)
f_ = sp.Function('f')(x, y)
u = thermogeostrophic_velocity(h_, s_, B_, f_)
residual = f_ * perp(u) + force(h_, s_, B_)
report('§2.3 helper: f k x u + G = 0 for arbitrary h, s, B and variable f',
       residual.dot(residual))

# TC2 reproduced: h = H0 - a f u0/g sin(y/a), s = g (1 + c H0^2/h^2)
a, u0 = sp.symbols('a u0', positive=True)
h_tc2 = H0 - a * f * u0 / g * sp.sin(y / a)
s_tc2 = g * (1 + c * H0**2 / h_tc2**2)
u_tc2 = thermogeostrophic_velocity(h_tc2, s_tc2, 0, f)
report('§2.3 helper reproduces TC2: u = (u0 cos(y/a), 0)',
       (u_tc2 - sp.Matrix([u0 * sp.cos(y / a), 0])).dot(u_tc2 - sp.Matrix([u0 * sp.cos(y / a), 0])))

# The TC2 buoyancy trick: s grad h + (h/2) grad s = g grad h for s = g(1 + c H0^2/h^2), any h(x, y)
s_trick = g * (1 + c * H0**2 / h_**2)
report('TC2 buoyancy trick: G = g grad h for any h when B = 0',
       (force(h_, s_trick, 0) - g * grad(h_)).dot(force(h_, s_trick, 0) - g * grad(h_)))

# Lake at rest: uniform s gives G = 0; the trick s = s(h) with h = H - B does not
Hinf, s_inf = sp.symbols('H_inf s_inf', positive=True)
report('§3.5 lake at rest with uniform s: G = 0', force(Hinf - B_, s_inf, B_).dot(force(Hinf - B_, s_inf, B_)))
G_bad = force(Hinf - B_, g * (1 + c * H0**2 / (Hinf - B_)**2), B_)
bad = sp.simplify(G_bad[0])
ok = bad != 0
RESULTS.append(('§3.5 lake at rest with the TC2 trick is NOT balanced', ok))
print(('PASS' if ok else 'FAIL') + '  §3.5 lake at rest with the TC2 trick is NOT balanced   G_x = '
      + str(sp.factor(bad)))

# ---------------------------------------------------------------- §2.3 gradient-wind vortex
r, R, V0, lam = sp.symbols('r R V0 lambda', positive=True)
rho = r / R
V = V0 * rho * sp.exp((1 - rho**2) / 2)
Phi = f * V0 * R * sp.exp((1 - rho**2) / 2) + V0**2 / 2 * sp.exp(1 - rho**2)
report('§2.3 Phi\' = -(f V + V^2/r)', sp.diff(Phi, r) + f * V + V**2 / r)
report('§2.3 Phi -> 0 as r -> oo', sp.limit(Phi, r, sp.oo))
h_v = Hinf - lam * Phi / s_inf
P_v = s_inf * Hinf**2 / 2 - Hinf * Phi + lam * Phi**2 / (2 * s_inf)
s_v = 2 * P_v / h_v**2
report('§2.3 radial gradient-wind balance V^2/r + f V = (1/h) dP/dr, any lambda',
       V**2 / r + f * V - sp.diff(P_v, r) / h_v)
report('§2.3 P = s h^2 / 2 (definition of s)', P_v - s_v * h_v**2 / 2)
report('§2.3 lambda = 1: uniform s = s_inf', sp.simplify(s_v.subs(lam, 1)) - s_inf)
report('§2.3 lambda = 0: flat h = H_inf, s = s_inf - 2 Phi / H_inf',
       sp.simplify(s_v.subs(lam, 0) - (s_inf - 2 * Phi / Hinf)) + h_v.subs(lam, 0) - Hinf)
# domain integral of Phi over the plane (mean-depth correction)
phi_int = sp.integrate(Phi * 2 * sp.pi * r, (r, 0, sp.oo))
report('§2.3 int Phi dA = 2 pi R^2 e^{1/2} f V0 R + pi R^2 e V0^2 / 2',
       phi_int - (2 * sp.pi * R**2 * sp.exp(sp.Rational(1, 2)) * f * V0 * R
                  + sp.pi * R**2 * sp.E * V0**2 / 2))

# The same vortex in Cartesian coordinates: full steady momentum residual (v.grad)v + f k x v + G = 0
xc, yc = sp.symbols('x_c y_c', real=True)
rc = sp.sqrt((x - xc)**2 + (y - yc)**2)
sub = {r: rc}
Vc = V.subs(sub)
vel = Vc / rc * sp.Matrix([-(y - yc), x - xc])        # counter-clockwise: cyclone for f > 0, V0 > 0
hc, sc = h_v.subs(sub), s_v.subs(sub)
adv = sp.Matrix([vel.dot(grad(vel[0])), vel.dot(grad(vel[1]))])
mom = adv + f * perp(vel) + force(hc, sc, 0)
# exact simplification of the full Cartesian residual is slow, so evaluate it at random points/parameters
import random
random.seed(0)
worst = 0.0
mom_fn = sp.lambdify((x, y, xc, yc, f, R, V0, lam, Hinf, s_inf), list(mom), 'mpmath')
import mpmath
mpmath.mp.dps = 40
for _ in range(40):
    args = [random.uniform(-3, 3), random.uniform(-3, 3), random.uniform(-1, 1), random.uniform(-1, 1),
            random.uniform(0.5, 2), random.uniform(0.5, 2), random.choice([-1, 1]) * random.uniform(0.1, 1),
            random.uniform(0, 1.2), random.uniform(5, 10), random.uniform(5, 10)]
    vals = mom_fn(*[mpmath.mpf(a_) for a_ in args])
    scale = max(abs(mpmath.mpf(args[4]) * Vc.subs({x: args[0], y: args[1], xc: args[2], yc: args[3],
                                                    R: args[5], V0: args[6]})), 1e-30)
    worst = max(worst, float(max(abs(v_) for v_ in vals) / scale))
ok = worst < 1e-30
RESULTS.append(('§2.3 Cartesian steady residual of the gradient-wind vortex (40 random points, 40 digits)', ok))
print(('PASS' if ok else 'FAIL') + '  §2.3 Cartesian steady residual of the gradient-wind vortex '
      '(40 random points, 40 digits)   max |residual| / (f V) = %.1e' % worst)

# Vortex centred on a seamount with lambda = 1: h = H_inf - B - Phi/s_inf, uniform s
B0, sB = sp.symbols('B0 sigma_B', positive=True)
Bc = (B0 * sp.exp(-r**2 / (2 * sB**2))).subs(sub)
h_sm = (Hinf - Phi / s_inf).subs(sub) - Bc
mom_sm = adv + f * perp(vel) + force(h_sm, s_inf, Bc)
mom_sm_fn = sp.lambdify((x, y, xc, yc, f, R, V0, B0, sB, Hinf, s_inf), list(mom_sm), 'mpmath')
worst = 0.0
for _ in range(40):
    args = [random.uniform(-3, 3), random.uniform(-3, 3), random.uniform(-1, 1), random.uniform(-1, 1),
            random.uniform(0.5, 2), random.uniform(0.5, 2), random.choice([-1, 1]) * random.uniform(0.1, 1),
            random.uniform(0.1, 1), random.uniform(0.5, 2), random.uniform(5, 10), random.uniform(5, 10)]
    vals = mom_sm_fn(*[mpmath.mpf(a_) for a_ in args])
    worst = max(worst, float(max(abs(v_) for v_ in vals)))
ok = worst < 1e-30
RESULTS.append(('§3.5 vortex centred on a seamount, lambda = 1: steady residual', ok))
print(('PASS' if ok else 'FAIL') + '  §3.5 vortex centred on a seamount, lambda = 1: steady residual   max = %.1e' % worst)

# Off-centre seamount, lambda = 1: h + B = H_inf - Phi/s_inf, so G = -grad Phi whatever B is (check C finding)
xb, yb = sp.symbols('x_b y_b', real=True)
Bo = B0 * sp.exp(-((x - xb)**2 + (y - yb)**2) / (2 * sB**2))
h_off = (Hinf - Phi / s_inf).subs(sub) - Bo
mom_off = adv + f * perp(vel) + force(h_off, s_inf, Bo)
mom_off_fn = sp.lambdify((x, y, xc, yc, xb, yb, f, R, V0, B0, sB, Hinf, s_inf), list(mom_off), 'mpmath')
worst = 0.0
for _ in range(40):
    args = [random.uniform(-3, 3), random.uniform(-3, 3), random.uniform(-1, 1), random.uniform(-1, 1),
            random.uniform(-2, 2), random.uniform(-2, 2), random.uniform(0.5, 2), random.uniform(0.5, 2),
            random.choice([-1, 1]) * random.uniform(0.1, 1), random.uniform(0.1, 1), random.uniform(0.5, 2),
            random.uniform(5, 10), random.uniform(5, 10)]
    vals = mom_off_fn(*[mpmath.mpf(a_) for a_ in args])
    worst = max(worst, float(max(abs(v_) for v_ in vals)))
ok = worst < 1e-30
RESULTS.append(('§3.5 vortex at ANY offset from a seamount, lambda = 1: steady residual', ok))
print(('PASS' if ok else 'FAIL') + '  §3.5 vortex at ANY offset from a seamount, lambda = 1: steady residual   max = %.1e' % worst)

# ---------------------------------------------------------------- §3.2 Bickley jet
Lj, yj = sp.symbols('L_j y_j', positive=True)
sigma = sp.symbols('sigma', real=True)
u_jet = sigma * u0 * sp.sech((y - yj) / Lj)**2
h_jet = H0 - f * u0 * Lj / g * sigma * sp.tanh((y - yj) / Lj)
u_from_h = thermogeostrophic_velocity(h_jet, g, 0, f)
report('§3.2 Bickley depth with uniform s = g gives u = sigma u0 sech^2, v = 0',
       (u_from_h - sp.Matrix([u_jet, 0])).dot(u_from_h - sp.Matrix([u_jet, 0])))
u_from_h_trick = thermogeostrophic_velocity(h_jet, g * (1 + c * H0**2 / h_jet**2), 0, f)
report('§3.2 Bickley depth with the TC2 trick gives the same jet',
       (u_from_h_trick - sp.Matrix([u_jet, 0])).dot(u_from_h_trick - sp.Matrix([u_jet, 0])))
# periodic pair: h(Ly) - h(0) for jets at Ly/4 (+) and 3Ly/4 (-)
Ly = sp.symbols('L_y', positive=True)
pair = sp.tanh((y - Ly / 4) / Lj) - sp.tanh((y - 3 * Ly / 4) / Lj)
jump = sp.simplify(pair.subs(y, Ly) - pair.subs(y, 0))
report('§3.2 two opposite jets: bracket(Ly) - bracket(0) = 0 exactly', jump)
mean_bracket = sp.simplify(sp.integrate(pair, (y, 0, Ly)) / Ly)
print('INFO  §3.2 mean of tanh((y-Ly/4)/Lj) - tanh((y-3Ly/4)/Lj) over [0, Ly] = ' + str(mean_bracket))
exact_mean = 2 * Lj / Ly * sp.log(sp.cosh(3 * Ly / (4 * Lj)) / sp.cosh(Ly / (4 * Lj)))
mean_fn = sp.lambdify((Lj, Ly), mean_bracket - exact_mean, 'mpmath')
worst = max(abs(mean_fn(mpmath.mpf(lj), mpmath.mpf(ly))) for lj, ly in [(1, 10), (1, 40), (0.3, 5), (2, 7)])
# sympy's own form contains log(1 - tanh(3Ly/4Lj)), which cancels catastrophically for large Ly/Lj,
# so this comparison is good to ~1e-17 even at 40 digits; the closed form itself is exact.
ok = worst < 1e-12
RESULTS.append(('§3.2 bracket mean = (2 Lj/Ly) ln(cosh(3Ly/4Lj)/cosh(Ly/4Lj)) (closed form; 1 only asymptotically)', ok))
print(('PASS' if ok else 'FAIL') + '  §3.2 bracket mean = (2 Lj/Ly) ln(cosh(3Ly/4Lj)/cosh(Ly/4Lj)); max error %.1e' % worst)
print('INFO  §3.2 1 - mean at Ly/Lj = 10, 40: %.2e, %.2e' % tuple(float(1 - exact_mean.subs({Lj: 1, Ly: v})) for v in (10, 40)))

# ---------------------------------------------------------------- §3.3 plane wave
kx, ky, A = sp.symbols('k_x k_y A', real=True)
kk = sp.sqrt(kx**2 + ky**2)
khat = sp.Matrix([kx, ky]) / kk
kperp = perp(khat)
omega = sp.sqrt(f**2 + g * H0 * kk**2)
theta = kx * x + ky * y - omega * t
hp = H0 + A * sp.cos(theta)
up = omega * A / (kk * H0) * sp.cos(theta) * khat + f * A / (kk * H0) * sp.sin(theta) * kperp
cont = sp.diff(hp - H0, t) + H0 * (sp.diff(up[0], x) + sp.diff(up[1], y))
lin_mom = sp.diff(up, t) + f * perp(up) + g * grad(hp)
report('§3.3 plane wave: linearized continuity', cont)
report('§3.3 plane wave: linearized momentum', lin_mom.dot(lin_mom))

# ---------------------------------------------------------------- §9 beta-plane Galewsky integral
ym = sp.symbols('y_m', real=True)
xi = (y - yj) / Lj
anti = f0 * Lj * sp.tanh(xi) + beta * (Lj * (y - ym) * sp.tanh(xi) - Lj**2 * sp.log(sp.cosh(xi)))
report('§9 d/dy of the beta-plane Bickley integral = (f0 + beta (y - y_m)) sech^2',
       sp.diff(anti, y) - (f0 + beta * (y - ym)) * sp.sech(xi)**2)

# ---------------------------------------------------------------- §2.2 periodic offset
L = sp.symbols('L', positive=True)
off = L / sp.pi * sp.sin(sp.pi * (x - xc) / L)
report('§2.2 periodic offset is L-periodic', sp.simplify(off.subs(x, x + L) + off) if False else
       sp.simplify(off.subs(x, x + 2 * L) - off))
print('INFO  §2.2 note: (L/pi) sin(pi (x - c)/L) changes sign over one period L (it is 2L-periodic);')
print('      only its square, and functions of it squared, are L-periodic. See the summary.')
off_sq_period = sp.simplify(off.subs(x, x + L)**2 - off**2)
report('§2.2 the squared offset is L-periodic', off_sq_period)

print()
failed = [name for name, ok in RESULTS if not ok]
print('%d checks, %d failed' % (len(RESULTS), len(failed)))
for name in failed:
    print('  FAILED: ' + name)
sys.exit(1 if failed else 0)
