"""Phase 0, check C: napkin numbers for the *(P0)* defaults of TODO-thermal-sw-initial-conditions.md §3.

Pure numpy. For each case it evaluates the closed forms of the plan at candidate defaults and
prints the quantities that decide them: Rossby and Burger numbers, depth and buoyancy anomalies,
the saturation-humidity contrast they imply (qsat ∝ exp(20 (1 - s/g))), overlap between features,
periodic mismatch, mode counts and a CFL estimate against the double vortex setup
(cfg/mtswe-cf-physics.cfg: 50 x 50 cells, order 2, dt = 400 s).

Run:  python -I spike_defaults.py
"""
import math

import numpy as np

g, H0, f0, L = 9.80616, 750.0, 6.147e-5, 5.0e6
a_earth, Omega = 6.37122e6, 7.292e-5
c_grav = math.sqrt(g * H0)
Ld = c_grav / f0
dx_dof = L / 50 / 2                      # 50 cells, order 2 → dof spacing
print('Reference box: L = %.0f km, H0 = %.0f m, f0 = %.3e, c = sqrt(g H0) = %.1f m/s, Ld = %.0f km'
      % (L / 1e3, H0, f0, c_grav, Ld / 1e3))
print('Double vortex CFL: c dt / dx_dof = %.2f (dt = 400 s, dx_dof = %.0f km)' % (c_grav * 400 / dx_dof, dx_dof / 1e3))


def vortex(R, Ro, lam, sign=1.0, s_inf=g):
    """Centre values of the §2.3 gradient-wind vortex: V0, Phi(0), h(0)-H, s(0)/g - 1, qsat ratio."""
    V0 = sign * Ro * f0 * R
    phi0 = f0 * V0 * R * math.exp(0.5) + V0 ** 2 / 2 * math.exp(1.0)
    h0 = H0 - lam * phi0 / s_inf
    P0 = s_inf * H0 ** 2 / 2 - H0 * phi0 + lam * phi0 ** 2 / (2 * s_inf)
    s0 = 2 * P0 / h0 ** 2
    return V0, phi0, h0 - H0, s0 / g - 1, math.exp(-20 * (s0 / g - 1)) * H0 / h0


print('\n§3.1 isolatedvortices: centre anomalies (h - H0 in m, s/g - 1, qsat(0)/qsat(far))')
print('   R/km   Ro  lambda  sign    V0 m/s  Bu=(Ld/R)^2   dh m   ds/g    qsat ratio')
for R in (2.5e5, 5.0e5):
    for Ro in (0.15, 0.3, 0.5):
        for lam in (0.8, 0.9, 1.0):
            for sign in (1, -1):
                V0, phi0, dh, ds, qr = vortex(R, Ro, lam, sign)
                print('  %5.0f %4.2f  %4.2f  %+d   %7.2f   %8.1f   %7.1f  %+6.3f   %6.2f'
                      % (R / 1e3, Ro, lam, sign, V0, (Ld / R) ** 2, dh, ds, qr))
print('  -> separation of the pair at ox = 0.25: %.0f km; overlap factor exp(-d^2/(2R^2)) at R = 500 km: %.1e'
      % (0.5 * L / 1e3, math.exp(-(0.5 * L) ** 2 / (2 * 5e5 ** 2))))

print('\n§3.2 galewsky (planar analogue)')
fG = 2 * Omega * math.sin(math.pi / 4)
HG = 1.0e4
th0, th1 = math.pi / 7, math.pi / 2 - math.pi / 7
th = np.linspace(th0 + 1e-9, th1 - 1e-9, 200001)
prof = np.exp(1 / ((th - th0) * (th - th1)))
prof /= prof.max()
above = th[prof >= 0.5]
fwhm = (above[-1] - above[0]) * a_earth
Lj = fwhm / (2 * math.asinh(1.0))        # sech^2(z) = 1/2 at z = asinh(1)
print('  f0 at 45° = %.4e; c = %.0f m/s; Ld = %.0f km' % (fG, math.sqrt(g * HG), math.sqrt(g * HG) / fG / 1e3))
print('  Galewsky jet FWHM = %.0f km -> Bickley Lj = FWHM / (2 asinh 1) = %.0f km' % (fwhm / 1e3, Lj / 1e3))
print('  depth drop across one jet: 2 f0 u0 Lj / g = %.0f m (Galewsky: about 700 m between the jet flanks)'
      % (2 * fG * 80 * Lj / g))
Lx = 2 * math.pi * a_earth * math.cos(math.pi / 4)
for Ly in (Lx / 2, Lx):
    print('  Lx = %.0f km (45° circle), Ly = %.0f km: jets %.0f km apart, Ly/Lj = %.1f, periodic mismatch e^{-Ly/(2Lj)} = %.1e'
          % (Lx / 1e3, Ly / 1e3, Ly / 2e3, Ly / Lj, math.exp(-Ly / (2 * Lj))))
alpha, beta_ = 1 / 3, 1 / 15
print('  Galewsky bump widths: x = alpha a cos 45° = %.0f km, y = beta a = %.0f km' %
      (alpha * a_earth * math.cos(math.pi / 4) / 1e3, beta_ * a_earth / 1e3))
print('  CFL at 100 km cells order 2, dt = 400 s: (c + u0) dt / dx_dof = %.2f' % ((math.sqrt(g * HG) + 80) * 400 / 5e4))

print('\n§3.3 gravitywave')
for k in (1, 2):
    kk = 2 * math.pi * k / L
    om = math.sqrt(f0 ** 2 + c_grav ** 2 * kk ** 2)
    print('  plane wave n = %d: wavelength %.0f km, omega = %.3e, period %.1f h, omega/f0 = %.2f'
          % (k, L / k / 1e3, om, 2 * math.pi / om / 3600, om / f0))
print('  pulse: sigma = 0.05 L = %.0f km, A_h = 0.1 H0 = %.0f m; adjustment scale Ld/sigma = %.1f'
      % (0.05 * L / 1e3, 0.1 * H0, Ld / (0.05 * L)))

print('\n§3.4 geostrophicturbulence: modes in the half-plane shell, Rossby number at k0')
for kmin, k0, kmax, U in ((3, 6, 10, 10.0), (2, 4, 8, 5.0), (2, 3, 6, 5.0)):
    n = [(i, j) for i in range(-kmax, kmax + 1) for j in range(-kmax, kmax + 1)
         if kmin ** 2 <= i * i + j * j <= kmax ** 2 and (i > 0 or (i == 0 and j > 0))]
    ell = L / k0 / (2 * math.pi)
    print('  shell %d-%d (peak %d), U_rms %.0f m/s: %3d modes, Ro = U/(f0 L/2pi k0) = %.2f, eta ~ f0 U l / g = %.1f m'
          % (kmin, kmax, k0, U, len(n), U / (f0 * ell), f0 * U * ell / g))

print('\n§3.5 vortexovertopography')
print('  with lambda = 1 (uniform s): G = s grad(h + B) and h + B = H - Phi/s, so G = -grad(Phi) whatever B is:')
print('  the vortex is in exact gradient-wind balance at ANY offset from the topography (check A verifies it at 40 random points).')
for R, sB, off in ((2.5e5, 2.5e5, 5.0e5), (2.5e5, 4.0e5, 7.5e5), (5.0e5, 4.0e5, 1.0e6)):
    print('  R %.0f km, sigma_B %.0f km, offset %.0f km: overlap exp(-d^2 / (2 (R^2 + sigma_B^2))) = %.2e'
          % (R / 1e3, sB / 1e3, off / 1e3, math.exp(-off ** 2 / (2 * (R ** 2 + sB ** 2)))))
print('  topographic beta of the seamount flank: f0 B0 / (H0 sigma_B) = %.2e 1/(m s) (B0 = 0.1 H0, sigma_B = 250 km)'
      % (f0 * 0.1 / 2.5e5))
print('  compare planetary beta at 45°: %.2e 1/(m s)' % (2 * Omega * math.cos(math.pi / 4) / a_earth))
