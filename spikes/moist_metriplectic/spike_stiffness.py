"""Phase 0 spike (numpy): time-step limits of `threewaymetric`'s phase change, and the Newton count of
`threewayphysics`' saturation adjustment.

Plan: `plans/metriplectic-moist-tswe-plan.md` (project doc), section 13, phase 0. Results:
`results_stiffness.json` next to this script and the project doc
`plans/metriplectic-moist-tswe-phase0-results.md`.

The model is the pointwise phase-change ODE that the `[threewaymetric]` `LieSplit` stage integrates, in
buoyancy form at fixed depth and `ϖ = B_S` (the stage changes only `S` and the water species), with the
DIMSWE entropy:

    r   = k (q_sat(θ) − q_v) m(q_v, q_sat, q_c)       vapour production rate (j_cv / h)
    q_v' = r,   q_c' = −r,   θ' = (L/ϖ) r

with `m = w + (1 − w) m_c` the mobility switch of plan section 6.1 (`w`: condensing weight, a smoothstep
of width `q_w` in the supersaturation; `m_c`: condensate factor of scale `q_ε`, the "absolute" switch, or
of scale `κ (q_sat − q_v)_+ + q_ε`, the "relative" switch that this spike led to). Autoconversion
(`k_r ≈ 2.5e-6 /s`, `k_r dt ≈ 1e-3`) and rain evaporation (off by default; same structure as `cv`
with `k_rv`, `q_r`) are not stiff beyond what is shown for `cv`.

Studies:

1. method limits: β_R (linear stability on the negative real axis), the linear positivity limit z_+ (the
   largest z with R(−y) ≥ 0 on [0, z]) and the SSP coefficient C, for the methods a `[threewaymetric]`
   stage would use;
2. Jacobian scan: the largest eigenvalue of the ODE over sampled states, against the predictions:
   condensing `λ_c = c_w k/γ` (γ the moist-adiabatic factor, c_w = 16/9 from the condensing weight),
   evaporating thin cloud with the absolute switch `λ_e = k Δ/q_ε` (Δ = q_sat − q_v), and with the
   relative switch `λ ≤ k max(1/γ, 1/κ)` for any Δ and cloud;
3. nonlinear steps: the largest `k dt/γ` (condensing), `k dt Δ/q_ε` (evaporating, absolute switch) and
   `k dt` (evaporating, relative switch) for which one step, and 100 steps, of each method keep `q_c ≥ 0`
   and do not overshoot saturation;
4. the case table: for the moist example cfgs, the subcycle length these limits allow at `τ_cv = 600 s`,
   and the smallest `q_ε` for a given subcycle;
5. Newton count: iterations of `saturation_adjustment` to reach the exact projection to round-off,
   against the size of the initial super/subsaturation.

Runs without Firedrake (it loads the two pure modules by path):
    python spikes/moist_metriplectic/spike_stiffness.py
"""
import importlib.util
import json
import math
import os
import sys

import numpy as np
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


def _load(name):
    """Load ``dimswe/<name>.py`` without importing the Firedrake-dependent package ``__init__``."""
    spec = importlib.util.spec_from_file_location('_spike_' + name, os.path.join(ROOT, 'dimswe', name + '.py'))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


thermo = _load('thermodynamics')
rk = _load('rk_tableaux')

G = 9.80616
L_D = 10.0          # today's threewayphysics.L (the β² = g L_D heating)
ALPHA = 20.0
METHODS = ('Euler', 'SSPRK33', 'RK4', 'SSPRK63', 'SSPRK104')

# the moist example cases: (cfg, H0, q0, dt, time stepping of the moist stage today)
CASES = (
    ('mtswe-{cf,lp,h1}-physics.cfg (doublevortex)', 750.0, 0.002, 400.0),
    ('mtswe-vortexovertopography-physics.cfg', 750.0, 0.002, 200.0),
    ('TC2/TC5 (q0 = 0.007, H0 = 5960 m)', 5960.0, 0.007, 400.0),
)


def entropy_for(H0, q0):
    return thermo.DimsweEntropy(g=G, q0=q0, H0=H0, L=thermo.latent_energy_from_dimswe(L_D, G, H0), alpha=ALPHA)


# ---------------------------------------------------------------------------------------------- 1
def stability_polynomial(name):
    t = rk.EXPLICIT_TABLEAUX[name]
    return np.polynomial.Polynomial([float(c) for c in rk.stability_polynomial(t.A, t.b)])


def positivity_limit(name):
    """Largest z with R(−y) ≥ 0 for all y in [0, z] (linear positivity of a decaying mode)."""
    R = stability_polynomial(name)
    Rneg = np.polynomial.Polynomial([c * (-1) ** k for k, c in enumerate(R.coef)])
    roots = [r.real for r in Rneg.roots() if abs(r.imag) < 1e-10 and r.real > 1e-12]
    return min(roots) if roots else math.inf


def method_table():
    rows = {}
    for name in METHODS:
        t = rk.EXPLICIT_TABLEAUX[name]
        rows[name] = {
            'stages': len(t.b),
            'beta_R': rk.real_stability_limit(t.A, t.b),
            'positivity_limit': positivity_limit(name),
            'ssp_coefficient': rk.ssp_coefficient(t.A, t.b),
        }
    return rows


# ---------------------------------------------------------------------------------------------- ODE
class PhaseChange:
    """The `cv` phase-change ODE at fixed ϖ: y = (θ, q_v, q_c)."""

    def __init__(self, entropy, varpi, k, q_eps, q_w, kind='rational', kappa=None):
        self.entropy, self.varpi, self.k = entropy, varpi, k
        self.q_eps, self.q_w, self.kind, self.kappa = q_eps, q_w, kind, kappa
        self.heating = entropy.L / varpi

    def switch(self, qv, qsat, qc):
        w = thermo.condensing_weight(qv, qsat, self.q_w)
        scale = self.q_eps
        if self.kappa is not None:  # relative switch: scale κ (q_sat − q_v)_+ + q_ε
            scale = scale + self.kappa * np.maximum(qsat - qv, 0.)
        return w + (1. - w) * thermo.condensate_factor(np.maximum(qc, 0.), scale, self.kind)

    def rate(self, y):
        theta, qv, qc = y
        qsat = self.entropy.qsat(theta, self.varpi)
        return self.k * (qsat - qv) * self.switch(qv, qsat, qc)

    def f(self, y):
        r = self.rate(y)
        return np.array([self.heating * r, r, -r])

    def jacobian(self, y):
        J = np.empty((3, 3))
        for j in range(3):
            h = 1e-7 * max(abs(y[j]), 1e-6) if j else 1e-7 * abs(y[0])
            yp, ym = y.copy(), y.copy()
            yp[j] += h
            ym[j] -= h
            J[:, j] = (self.f(yp) - self.f(ym)) / (2 * h)
        return J

    def gamma(self, theta):
        return float(thermo.saturation_adjustment_gamma(self.entropy, theta, self.varpi))

    def rk_step(self, name, y, dt):
        t = rk.EXPLICIT_TABLEAUX[name]
        s = len(t.b)
        K = []
        for i in range(s):
            yi = y + dt * sum(t.A[i][j] * K[j] for j in range(i)) if i else y.copy()
            K.append(self.f(yi))
        return y + dt * sum(t.b[i] * K[i] for i in range(s))

    def equilibrium_side(self, y):
        theta, qv, _ = y
        return qv - self.entropy.qsat(theta, self.varpi)


def state(entropy, varpi, rel_supersaturation, qc, theta=None):
    """θ = g (so q_sat = q0 H0/(2ϖ)) unless given; q_v = (1 + δ) q_sat."""
    theta = G if theta is None else theta
    qsat = float(entropy.qsat(theta, varpi))
    return np.array([theta, (1. + rel_supersaturation) * qsat, qc]), qsat


# ---------------------------------------------------------------------------------------------- 2
def jacobian_scan(seed=20261219, samples=400):
    rng = np.random.default_rng(seed)
    out = {}
    for label, H0, q0, _dt in CASES:
        entropy = entropy_for(H0, q0)
        worst = {'condensing': 0.0, 'evaporating': 0.0, 'transition': 0.0}
        for _ in range(samples):
            varpi = H0 / 2 * rng.uniform(0.8, 1.2)
            theta = G * rng.uniform(0.97, 1.03)
            q_eps = q0 * 10 ** rng.uniform(-4, -1)
            q_w = q_eps * 10 ** rng.uniform(-4, 0)
            model = PhaseChange(entropy, varpi, 1.0, q_eps, q_w)
            qsat = float(entropy.qsat(theta, varpi))
            # condensing, well past the weight's transition
            y = np.array([theta, qsat + q_w * rng.uniform(1.5, 50), q0 * 10 ** rng.uniform(-3, 0)])
            lam = max(-np.linalg.eigvals(model.jacobian(y)).real)
            worst['condensing'] = max(worst['condensing'], lam * model.gamma(theta))
            # inside the weight's transition, no cloud: the c_w factor
            y = np.array([theta, qsat + q_w * rng.uniform(0.0, 1.0), 0.0])
            lam = max(-np.linalg.eigvals(model.jacobian(y)).real)
            worst['transition'] = max(worst['transition'], lam * model.gamma(theta))
            # evaporating a thin cloud: λ q_ε/Δ → 1
            delta = qsat * rng.uniform(0.01, 0.3)
            y = np.array([theta, qsat - delta, q_eps * 10 ** rng.uniform(-3, -1)])
            lam = max(-np.linalg.eigvals(model.jacobian(y)).real)
            worst['evaporating'] = max(worst['evaporating'], lam * q_eps / delta)
            # the same thin cloud with the relative switch (κ = 1): λ/k bounded independently of Δ
            for kappa in (1.0, 0.25):
                rel = PhaseChange(entropy, varpi, 1.0, q_eps, q_w, kappa=kappa)
                for qc in (0.0, q_eps * 1e-2, delta * 1e-2, delta * rng.uniform(0.1, 10)):
                    lam = max(-np.linalg.eigvals(rel.jacobian(np.array([theta, qsat - delta, qc]))).real)
                    key = 'relative, kappa=%g' % kappa
                    worst[key] = max(worst.get(key, 0.0), lam * min(rel.gamma(theta), kappa))
        out[label] = {
            'max lambda*gamma/k (condensing)': worst['condensing'],
            'max lambda*gamma/k (weight transition, no cloud)': worst['transition'],
            'max lambda*q_eps/(k*Delta) (evaporating thin cloud)': worst['evaporating'],
            'relative switch kappa=1: max lambda*min(gamma, kappa)/k (subsaturated, any cloud)':
                worst['relative, kappa=1'],
            'relative switch kappa=0.25: max lambda*min(gamma, kappa)/k (subsaturated, any cloud)':
                worst['relative, kappa=0.25'],
        }
    # c_w = max_s [S(s) + s S'(s)] for the smoothstep S, the scale-free transition factor
    s = np.linspace(0, 1, 100001)
    S = s ** 3 * (10 - 15 * s + 6 * s ** 2)
    dS = 30 * s ** 2 * (1 - s) ** 2
    out['c_w = max(S + s S\')'] = float(np.max(S + s * dS))
    return out


# ---------------------------------------------------------------------------------------------- 3
def largest_safe(test, lo=1e-3, hi=50.0, iters=60):
    """Largest z in [lo, hi] with test(y) true for all z' ≤ z (assumes one transition; checked on a grid)."""
    grid = np.geomspace(lo, hi, 400)
    ok = np.array([test(z) for z in grid])
    if ok.all():
        return hi
    first_bad = np.argmin(ok)
    if first_bad == 0:
        return 0.0
    a, b = grid[first_bad - 1], grid[first_bad]
    for _ in range(iters):
        m = 0.5 * (a + b)
        a, b = (m, b) if test(m) else (a, m)
    return a


def nonlinear_limits():
    H0, q0 = 750.0, 0.002
    entropy = entropy_for(H0, q0)
    varpi = H0 / 2
    out = {}
    for name in METHODS:
        row = {}
        # condensing: 5 % supersaturated, cloud present (m = 1), z = k dt / γ
        q_eps = 1e-4
        model = PhaseChange(entropy, varpi, 1.0, q_eps, 1e-3 * q_eps)
        y0, qsat = state(entropy, varpi, 0.05, 2 * q_eps)
        gamma = model.gamma(y0[0])

        def cond_ok(z, steps):
            dt = z * gamma
            y = y0.copy()
            for _ in range(steps):
                y = model.rk_step(name, y, dt)
                side = model.equilibrium_side(y)
                if not np.all(np.isfinite(y)) or side < -1e-9 * qsat or y[2] < 0:
                    return False
            return True

        row['condensing: max k dt/gamma, 1 step'] = largest_safe(lambda z: cond_ok(z, 1))
        row['condensing: max k dt/gamma, 100 steps'] = largest_safe(lambda z: cond_ok(z, 100))
        # evaporating thin cloud: 10 % subsaturated, q_c = q_ε/10, z = k dt Δ/q_ε
        for kind in ('rational', 'tanh'):
            model = PhaseChange(entropy, varpi, 1.0, q_eps, 1e-3 * q_eps, kind)
            y0, qsat = state(entropy, varpi, -0.10, 0.1 * q_eps)
            delta = qsat - y0[1]

            def evap_ok(z, steps):
                dt = z * q_eps / delta
                y = y0.copy()
                for _ in range(steps):
                    y = model.rk_step(name, y, dt)
                    if not np.all(np.isfinite(y)) or y[2] < 0 or y[2] > y0[2] * (1 + 1e-12):
                        return False
                return True

            row['evaporating (%s): max k dt Delta/q_eps, 1 step' % kind] = largest_safe(lambda z: evap_ok(z, 1))
            row['evaporating (%s): max k dt Delta/q_eps, 100 steps' % kind] = largest_safe(lambda z: evap_ok(z, 100))
        # relative switch (κ = 1): evaporation into air 10 % and 90 % subsaturated, cloud from 1e-3 Δ to 10 Δ;
        # z = k dt (the Δ-independent bound), q_c ≥ 0 and q_v ≤ q_sat (no overshoot)
        for sub in (0.10, 0.90):
            for qc_rel in (1e-3, 1e-1, 1.0, 10.0):
                model = PhaseChange(entropy, varpi, 1.0, 1e-7, 1e-7, 'rational', kappa=1.0)
                y0, qsat = state(entropy, varpi, -sub, 0.0)
                y0[2] = qc_rel * (qsat - y0[1])

                def rel_ok(z, steps):
                    y = y0.copy()
                    for _ in range(steps):
                        y = model.rk_step(name, y, z)
                        if not np.all(np.isfinite(y)) or y[2] < 0 or model.equilibrium_side(y) > 1e-9 * qsat:
                            return False
                    return True

                key = 'relative kappa=1, Delta=%g q_sat, q_c=%g Delta: max k dt, 100 steps' % (sub, qc_rel)
                row[key] = largest_safe(lambda z: rel_ok(z, 100))
        out[name] = row
    return out


# ---------------------------------------------------------------------------------------------- 4
def case_table(methods, tau_cv=600.0, rel_subsaturation=0.1):
    k = 1.0 / tau_cv
    out = {}
    for label, H0, q0, dt in CASES:
        entropy = entropy_for(H0, q0)
        varpi = H0 / 2
        gamma = float(thermo.saturation_adjustment_gamma(entropy, G, varpi))
        qsat = float(entropy.qsat(G, varpi))
        delta = rel_subsaturation * qsat
        row = {'gamma': gamma, 'q_sat': qsat, 'dt': dt, 'relaxation time gamma*tau_cv [s]': gamma * tau_cv}
        for name in ('SSPRK33', 'RK4', 'SSPRK63'):
            limit = min(methods[name]['beta_R'], methods[name]['positivity_limit'])
            c_w = 16. / 9.
            dt_cond = limit * gamma / (c_w * k)
            row[name] = {
                'max dt_sub, condensing [s]': dt_cond,
                'subcycles for dt, condensing': math.ceil(dt / dt_cond),
                'min q_eps at 4 subcycles (Delta = %.0f%% q_sat)' % (100 * rel_subsaturation):
                    k * (dt / 4) * delta / limit,
                'max dt_sub at q_eps = 1e-7 [s]': limit * 1e-7 / (k * delta),
                'relative switch kappa=1: max dt_sub [s]': limit / (k * max(c_w / gamma, 1.0)),
                'relative switch kappa=1: subcycles for dt': math.ceil(dt * k * max(c_w / gamma, 1.0) / limit),
            }
        out[label] = row
    return out


# ---------------------------------------------------------------------------------------------- 5
def newton_counts():
    out = {}
    for label, H0, q0, _dt in CASES:
        entropy = entropy_for(H0, q0)
        varpi = H0 / 2
        row = {}
        for delta in (1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.3, -0.05, -0.3):
            theta = G
            qsat = float(entropy.qsat(theta, varpi))
            qv = (1 + delta) * qsat
            qc = 10.0 * qsat  # enough cloud that evaporation is not capped
            heating = entropy.L / varpi

            def F(e):
                return qv - e - float(entropy.qsat(theta - heating * e, varpi))

            exact = brentq(F, -qc, qv, xtol=1e-300, rtol=4 * np.finfo(float).eps, maxiter=500)
            errors = []
            for n in range(1, 7):
                _, d_qv, _ = thermo.saturation_adjustment(entropy, theta, qv, qc, varpi, n)
                errors.append(abs(-d_qv - exact) / qsat)
            reached = next((n + 1 for n, e in enumerate(errors) if e <= 1e-15), None)
            row['%+g' % delta] = {'|eps_n - eps*|/q_sat, n=1..6': errors, 'iterations to 1e-15 q_sat': reached}
        out[label] = row
    return out


def main():
    methods = method_table()
    results = {
        'methods': methods,
        'jacobian_scan': jacobian_scan(),
        'nonlinear_limits (H0=750, q0=0.002; absolute switch q_eps=1e-4, q_w=1e-7)': nonlinear_limits(),
        'cases (tau_cv = 600 s, Delta = 10% q_sat)': case_table(methods),
        'newton_counts': newton_counts(),
    }
    path = os.path.join(HERE, 'results_stiffness.json')
    with open(path, 'w') as f:
        json.dump(results, f, indent=2, default=float)
    print(json.dumps(results, indent=2, default=float))
    print('written', path)


if __name__ == '__main__':
    main()
