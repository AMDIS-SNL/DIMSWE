"""Tests of dimswe.thermodynamics (plans/metriplectic-moist-tswe-plan.md, sections 2 and 12).

Pure numpy, plus UFL expressions built from constants and evaluated with ``float`` (no mesh, no
Firedrake solves), so every function is checked in both namespaces and the numpy values are the
twins of the UFL forms. The checks are mathematical facts:

- derivatives against finite differences, concavity, the inverse ``ϑ``;
- ``T η_θ = ϖ``; the affinities vanish at ``q_sat`` and equal ``−(1/T) Σ ν μ``;
- the DIMSWE entropy reproduces DIMSWE's saturation function for ``b = 0`` (and ``h + 2b`` with
  topography), with a linear condensation affinity;
- the saturation adjustment conserves energy and water exactly, converges quadratically to the
  constrained entropy maximiser, and its first step is today's ThreeWayPhysics step with
  ``β² = L/ϖ``; a fraction of it conserves the same and does not lower the entropy; it is what a
  finite-rate phase change makes in one step (``relaxation_factor``);
- the condensate switches vanish without condensate and stay in [0, 1];
- the configuration parser.
"""
import numpy as np
import pytest

from dimswe.thermodynamics import (DimsweEntropy, IdealGasEntropy, REACTIONS, build_entropy, buoyancy_density,
                                   check_entropy_range, condensate_factor, condensing_weight, entropy_density,
                                   latent_energies, latent_energy_change, latent_energy_from_dimswe,
                                   mobility_switch, parse_thermodynamics_config, relaxation_factor, saturation_adjustment,
                                   saturation_adjustment_gamma)

G, Q0, H0, L = 9.80616, 0.02, 750.0, 3.68e4

RNG = np.random.default_rng(20261219)


def dimswe_entropy(**kwargs):
    """The DIMSWE entropy with the double-vortex constants."""
    return DimsweEntropy(g=G, q0=Q0, H0=H0, L=L, **kwargs)


#: Ideal-gas vapour constant chosen so that q_sat = q_* exp(cL/(R_v ϖ θ)) ≈ 0.02 at ϖ = H0/2, θ = g (as for DIMSWE).
R_V = L / (np.log(20.0) * 0.5 * H0 * G)


def ideal_entropy():
    """An ideal-gas entropy whose saturation mixing ratio is of the DIMSWE order (≈ 0.02) at the reference."""
    return IdealGasEntropy(c=1.0, R_v=R_V, q_star=1e-3, L=L)


ENTROPIES = {'dimswe': dimswe_entropy, 'dimswe_scaled': lambda: dimswe_entropy(entropy_scale=3.0),
             'idealgas': ideal_entropy}


def states(n=200):
    """Random states near the DIMSWE reference: depth, topography, buoyancy, vapour (near saturation), cloud."""
    h = H0 * (1 + 0.1 * RNG.uniform(-1, 1, n))
    b = 50.0 * RNG.uniform(0, 1, n)
    varpi = 0.5 * h + b
    theta = G * (1 + 0.02 * RNG.uniform(-1, 1, n))
    return h, b, varpi, theta


def fd(f, x, step):
    """Central finite difference of f at x."""
    return (f(x + step) - f(x - step)) / (2 * step)


# ------------------------------------------------------------------------------------------
# the entropies
# ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", sorted(ENTROPIES))
def test_derivatives_match_finite_differences(name):
    """η_θ, η_θθ, η_m', η_m'' equal central differences of η_d, η_d', η_m, η_m'."""
    entropy = ENTROPIES[name]()
    _, _, varpi, theta = states()
    qv = entropy.qsat(theta, varpi) * RNG.uniform(0.5, 1.5, theta.size)
    np.testing.assert_allclose(entropy.eta_theta(theta), fd(entropy.eta_dry, theta, 1e-5), rtol=1e-8)
    np.testing.assert_allclose(entropy.eta_thetatheta(theta), fd(entropy.eta_dry_theta, theta, 1e-5), rtol=1e-6)
    np.testing.assert_allclose(entropy.eta_q('Qv', qv), fd(entropy.eta_moist, qv, 1e-8), rtol=1e-6)
    np.testing.assert_allclose(entropy.eta_moist_qvqv(qv), fd(entropy.eta_moist_qv, qv, 1e-8), rtol=1e-6)
    np.testing.assert_array_equal(entropy.eta_q('Qc', qv), 0.0)
    np.testing.assert_array_equal(entropy.eta_q('Qr', qv), 0.0)


@pytest.mark.parametrize("name", sorted(ENTROPIES))
def test_entropy_is_concave_and_increasing_in_buoyancy(name):
    """η_θ > 0, η_θθ < 0 and η_m'' < 0, so η is strictly concave in (θ, q_v) and T > 0."""
    entropy = ENTROPIES[name]()
    _, _, varpi, theta = states()
    qv = entropy.qsat(theta, varpi)
    assert np.all(entropy.eta_theta(theta) > 0)
    assert np.all(entropy.eta_thetatheta(theta) < 0)
    assert np.all(entropy.eta_moist_qvqv(qv) < 0)
    np.testing.assert_allclose(entropy.temperature(varpi, theta) * entropy.eta_theta(theta), varpi, rtol=1e-14)


@pytest.mark.parametrize("name", sorted(ENTROPIES))
def test_vartheta_inverts_eta(name):
    """ϑ(η(θ, q_v), q_v) = θ, and the densities round-trip: S → Eta → S."""
    entropy = ENTROPIES[name]()
    h, _, varpi, theta = states()
    qv = entropy.qsat(theta, varpi) * RNG.uniform(0.5, 1.5, theta.size)
    np.testing.assert_allclose(entropy.vartheta(entropy.eta(theta, qv), qv), theta, rtol=1e-12)
    S, Qv = h * theta, h * qv
    Eta = entropy_density(entropy, h, S, Qv)
    np.testing.assert_allclose(buoyancy_density(entropy, h, Eta, Qv), S, rtol=1e-12)


def test_dimswe_entropy_is_the_buoyancy_anomaly_to_first_order():
    """η_d = c(θ − g) + O((θ − g)²), with curvature −cα/g."""
    entropy = dimswe_entropy(entropy_scale=2.0)
    d = np.array([1e-3, 2e-3, 4e-3])
    remainder = entropy.eta_dry(G + d) - 2.0 * d
    np.testing.assert_allclose(remainder / d**2, -2.0 * 20.0 / (2 * G), rtol=1e-2)


def test_dry_entropy_has_no_moisture():
    """A dry entropy depends on no species and raises for moisture terms."""
    entropy = build_entropy(parse_thermodynamics_config({}, moist=False), g=G, moist=False)
    assert entropy.depends_on == ()
    assert entropy.eta(G * 1.01) == entropy.eta_dry(G * 1.01)
    with pytest.raises(ValueError, match="dry"):
        entropy.qsat(G, 1.0)
    assert dimswe_entropy().depends_on == ('Qv',)


# ------------------------------------------------------------------------------------------
# saturation and affinities
# ------------------------------------------------------------------------------------------

def dimswe_qsat_today(h, s, B):
    """Transcription of dimswe.physics.qsat at commit d663be0: q0 H0/(h + B) exp(20 (1 − s/g))."""
    return Q0 * H0 / (h + B) * np.exp(20. * (1. - s / G))


def test_dimswe_saturation_curve_is_dimswes_without_topography():
    """For b = 0 (2ϖ = h) q_sat is DIMSWE's function; with topography it uses h + 2b."""
    entropy = dimswe_entropy()
    h, b, varpi, theta = states()
    np.testing.assert_allclose(entropy.qsat(theta, 0.5 * h), dimswe_qsat_today(h, theta, 0.0), rtol=1e-14)
    np.testing.assert_allclose(entropy.qsat(theta, varpi), dimswe_qsat_today(h, theta, 2 * b), rtol=1e-14)


@pytest.mark.parametrize("name", sorted(ENTROPIES))
def test_affinities_vanish_at_saturation(name):
    """A_cv(q_sat) = A_rv(q_sat) = 0, A_cr = 0, and A_ρ = −(1/T) Σ ν μ."""
    entropy = ENTROPIES[name]()
    _, _, varpi, theta = states()
    qs = entropy.qsat(theta, varpi)
    for reaction in ('cv', 'rv'):
        np.testing.assert_allclose(entropy.affinity(reaction, varpi, theta, qs), 0.0,
                                   atol=1e-12 * np.max(np.abs(entropy.affinity(reaction, varpi, theta, 2 * qs))))
    qv = qs * RNG.uniform(0.5, 1.5, qs.size)
    np.testing.assert_array_equal(entropy.affinity('cr', varpi, theta, qv), 0.0)
    T = entropy.temperature(varpi, theta)
    for reaction, nu in REACTIONS.items():
        from_mu = -sum(n * entropy.chemical_potential(s, varpi, theta, qv) for s, n in nu.items()) / T
        np.testing.assert_allclose(entropy.affinity(reaction, varpi, theta, qv), from_mu, rtol=1e-12, atol=1e-15)
    # subsaturated air wants to evaporate (positive), supersaturated air to condense
    assert np.all(entropy.affinity('cv', varpi, theta, 0.9 * qs) > 0)
    assert np.all(entropy.affinity('cv', varpi, theta, 1.1 * qs) < 0)


def test_dimswe_affinity_is_linear():
    """A_cv = (2cL/(q0 H0))(q_sat − q_v), so Λ̄ A_cv = q_sat − q_v with the mobility scale."""
    for scale in (1.0, 3.0):
        entropy = dimswe_entropy(entropy_scale=scale)
        _, _, varpi, theta = states()
        qs = entropy.qsat(theta, varpi)
        qv = qs * RNG.uniform(0.5, 1.5, qs.size)
        affinity = entropy.affinity('cv', varpi, theta, qv)
        np.testing.assert_allclose(affinity, 2 * scale * L / (Q0 * H0) * (qs - qv), rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(entropy.mobility_scale(theta, varpi, qv) * affinity, qs - qv,
                                   rtol=1e-9, atol=1e-15)


def test_ideal_mobility_scale_is_linear_near_saturation():
    """For the ideal entropy Λ̄ A_cv = q_sat − q_v + O((q_v − q_sat)²)."""
    entropy = ideal_entropy()
    _, _, varpi, theta = states()
    qs = entropy.qsat(theta, varpi)
    for d in (1e-2, 1e-3):
        qv = qs * (1 + d)
        error = entropy.mobility_scale(theta, varpi, qv) * entropy.affinity('cv', varpi, theta, qv) - (qs - qv)
        assert np.max(np.abs(error / qs)) < d**2


def test_saturation_follows_clausius_clapeyron():
    """d ln q_sat/dT = (L_v − L_c)/(R T²) for the ideal entropy (with L_v − L_c = −L), at fixed ϖ."""
    entropy = ideal_entropy()
    _, _, varpi, theta = states()
    T = entropy.temperature(varpi, theta)
    dlnq_dtheta = entropy.qsat_theta(theta, varpi) / entropy.qsat(theta, varpi)
    dT_dtheta = varpi / entropy.c
    np.testing.assert_allclose(dlnq_dtheta / dT_dtheta, -L / (entropy.R_v * T**2), rtol=1e-12)


def test_latent_energies():
    """DIMSWE's convention: L_v = −L, L_c = L_r = 0; ΔL is −L for cv and rv, 0 for cr; the old L_D converts."""
    assert latent_energies(L) == {'Qv': -L, 'Qc': 0.0, 'Qr': 0.0}
    assert latent_energy_change('cv', L) == -L
    assert latent_energy_change('rv', L) == -L
    assert latent_energy_change('cr', L) == 0.0
    assert latent_energy_from_dimswe(10.0, G, H0) == pytest.approx(G * 10.0 * H0 / 2)


# ------------------------------------------------------------------------------------------
# saturation adjustment
# ------------------------------------------------------------------------------------------

def adjustment_cases(entropy, n=300):
    """Supersaturated, subsaturated with enough cloud, subsaturated with too little cloud, clear subsaturated."""
    _, _, varpi, theta = states(n)
    qs = entropy.qsat(theta, varpi)
    kind = RNG.integers(0, 4, n)
    qv = np.select([kind == 0, kind == 1, kind == 2, kind == 3],
                   [qs * RNG.uniform(1.0, 1.1, n), qs * RNG.uniform(0.9, 1.0, n),
                    qs * RNG.uniform(0.8, 0.9, n), qs * RNG.uniform(0.5, 1.0, n)])
    qc = np.select([kind == 0, kind == 1, kind == 2, kind == 3],
                   [qs * RNG.uniform(0, 0.1, n), qs * RNG.uniform(0.2, 0.3, n), qs * RNG.uniform(0, 0.02, n),
                    np.zeros(n)])
    return varpi, theta, qv, qc


def exact_projection(entropy, theta, qv, qc, varpi):
    """The constrained entropy maximiser on the energy line, by bisection on the (monotone) residual."""
    lo = -qc.copy()
    hi = qv.copy()
    heating = entropy.L / varpi
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        residual = qv - mid - entropy.qsat(theta - heating * mid, varpi)
        lo, hi = np.where(residual > 0, mid, lo), np.where(residual > 0, hi, mid)
    eps = 0.5 * (lo + hi)
    return -heating * eps, -eps, eps


@pytest.mark.parametrize("name", sorted(ENTROPIES))
@pytest.mark.parametrize("iterations", [1, 2, 3, 5])
def test_adjustment_conserves_energy_and_water(name, iterations):
    """ϖ dθ − L dq_v = 0 and dq_v + dq_c = 0 exactly, and q_c stays nonnegative, for any iteration count."""
    entropy = ENTROPIES[name]()
    varpi, theta, qv, qc = adjustment_cases(entropy)
    d_theta, d_qv, d_qc = saturation_adjustment(entropy, theta, qv, qc, varpi, iterations)
    scale = np.max(np.abs(varpi * d_theta))
    np.testing.assert_allclose(varpi * d_theta - L * d_qv, 0.0, atol=1e-12 * scale)
    np.testing.assert_array_equal(d_qv + d_qc, 0.0)
    assert np.all(qc + d_qc >= 0)


@pytest.mark.parametrize("name", sorted(ENTROPIES))
def test_adjustment_converges_quadratically_to_the_projection(name):
    """The Newton iterates converge to the constrained projection (KKT), quadratically, and raise η."""
    entropy = ENTROPIES[name]()
    varpi, theta, qv, qc = adjustment_cases(entropy)
    exact = exact_projection(entropy, theta, qv, qc, varpi)
    qs = entropy.qsat(theta, varpi)
    errors = []
    for iterations in (1, 2, 3, 4):
        result = saturation_adjustment(entropy, theta, qv, qc, varpi, iterations)
        errors.append(np.max(np.abs(result[1] - exact[1]) / qs))
    assert errors[3] < 1e-12
    assert errors[1] < 10 * errors[0]**2 / np.max(np.abs(qv - qs) / qs) + 1e-14
    # KKT: saturated where cloud remains, subsaturated where it is all gone, entropy raised
    d_theta, d_qv, d_qc = saturation_adjustment(entropy, theta, qv, qc, varpi, 4)
    qv1, qc1, theta1 = qv + d_qv, qc + d_qc, theta + d_theta
    qs1 = entropy.qsat(theta1, varpi)
    cloudy = qc1 > 1e-12 * qs
    np.testing.assert_allclose(qv1[cloudy], qs1[cloudy], rtol=1e-10)
    assert np.all(qv1[~cloudy] <= qs1[~cloudy] * (1 + 1e-10))
    assert np.all(entropy.eta(theta1, qv1) - entropy.eta(theta, qv) >= -1e-12 * np.abs(entropy.eta(theta, qv)))


@pytest.mark.parametrize("name", sorted(ENTROPIES))
def test_a_fraction_of_the_adjustment(name):
    """(r_c, r_e) scale condensation and evaporation; energy and water stay exact and the entropy does not decrease."""
    entropy = ENTROPIES[name]()
    varpi, theta, qv, qc = adjustment_cases(entropy)
    full = saturation_adjustment(entropy, theta, qv, qc, varpi, 3)
    for part, whole in zip(saturation_adjustment(entropy, theta, qv, qc, varpi, 3, relaxation=(1.0, 1.0)), full):
        np.testing.assert_array_equal(part, whole)
    condensing = full[2] > 0
    assert 0 < np.count_nonzero(condensing) < condensing.size
    for relaxation in ((0.8, 0.3), (0.0, 1.0), (1.0, 0.0)):
        d_theta, d_qv, d_qc = saturation_adjustment(entropy, theta, qv, qc, varpi, 3, relaxation=relaxation)
        np.testing.assert_allclose(d_qc, np.where(condensing, *relaxation) * full[2], rtol=1e-14)
        np.testing.assert_allclose(varpi * d_theta - L * d_qv, 0.0, atol=1e-12 * np.max(np.abs(varpi * full[0])))
        np.testing.assert_array_equal(d_qv + d_qc, 0.0)
        before = entropy.eta(theta, qv)
        assert np.all(entropy.eta(theta + d_theta, qv + d_qv) - before >= -1e-12 * np.abs(before))


def finite_rate_column(entropy, theta, qv, qc, varpi, k_cv, dt, q_eps, substeps=400):
    """The cloud made in dt by the pointwise phase change of threewaymetric (its rate and switch), by RK4."""
    def rates(state):
        """d(θ, q_v, q_c)/dt."""
        th, v, c = state
        excess = v - entropy.qsat(th, varpi)
        rate = k_cv * excess * mobility_switch(excess, 0.0, c, q_eps)
        return np.array([-L / varpi * rate, -rate, rate])

    state, step = np.array([theta, qv, qc], dtype=float), dt / substeps
    for _ in range(substeps):
        k1 = rates(state)
        k2 = rates(state + 0.5 * step * k1)
        k3 = rates(state + 0.5 * step * k2)
        state = state + step / 6. * (k1 + 2. * k2 + 2. * k3 + rates(state + step * k3))
    return state[2] - qc


@pytest.mark.parametrize("ratio", [0.3, 1.33, 5.3])
def test_relaxation_factor_is_what_a_finite_rate_makes_of_the_adjustment(ratio):
    """Condensation makes 1 − exp(−dt/(γτ)) of the adjustment in a step; evaporation less, the less the thinner the cloud.

    ratio is dt/τ. The states are those of a cloud edge: within 0.1 % of q0 of saturation.
    """
    entropy = dimswe_entropy()
    varpi, theta = 0.5 * H0, G * 1.01
    q_sat = float(entropy.qsat(theta, varpi))
    predicted = relaxation_factor(ratio, 1.0, float(saturation_adjustment_gamma(entropy, theta, varpi)))
    assert 0 < predicted < 1

    def factor(excess, cloud):
        """The share of the converged adjustment made at a finite rate."""
        full = saturation_adjustment(entropy, theta, q_sat + excess, cloud, varpi, 4)[2]
        return finite_rate_column(entropy, theta, q_sat + excess, cloud, varpi, 1.0, ratio, 5e-5 * Q0) / full

    assert factor(1e-3 * Q0, 0.0) == pytest.approx(predicted, rel=5e-3)
    thick, thin = factor(-1e-3 * Q0, 2e-2 * Q0), factor(-1e-3 * Q0, 2e-3 * Q0)
    assert 0 < thin < thick < predicted


def threewayphysics_step_today(h, s, B, qv, qc, beta2):
    """numpy transcription of ThreeWayPhysics.rhs phase change (d663be0) and one Euler step with tau_v = dt."""
    q_sat = dimswe_qsat_today(h, s, B)
    gamma_v = 1. / (1. + q_sat * 20. * beta2 / G)
    Dqv = np.maximum(0.0, gamma_v * (qv - q_sat))
    Dqc = np.minimum(qc, np.maximum(0., gamma_v * (q_sat - qv)))
    Sv = Dqc - Dqv
    return s + beta2 * Sv, qv + Sv, qc - Sv


def test_one_newton_step_is_todays_threewayphysics_with_d1():
    """With b = 0, one Newton step equals today's step with β² = L/ϖ (D1); D2 is void without topography."""
    entropy = dimswe_entropy()
    h, _, _, theta = states()
    varpi = 0.5 * h
    _, _, qv, qc = adjustment_cases(entropy, h.size)
    s1, qv1, qc1 = threewayphysics_step_today(h, theta, 0.0, qv, qc, L / varpi)
    d_theta, d_qv, d_qc = saturation_adjustment(entropy, theta, qv, qc, varpi, 1)
    np.testing.assert_allclose(theta + d_theta, s1, rtol=1e-15, atol=0)
    np.testing.assert_allclose(qv + d_qv, qv1, rtol=1e-13, atol=1e-18)
    np.testing.assert_allclose(qc + d_qc, qc1, rtol=1e-13, atol=1e-18)
    np.testing.assert_allclose(saturation_adjustment_gamma(entropy, theta, varpi),
                               1. / (1. + dimswe_qsat_today(h, theta, 0.0) * 20. * (L / varpi) / G), rtol=1e-14)


def test_adjustment_rejects_bad_iteration_counts():
    """newton_iterations must be a positive integer."""
    entropy = dimswe_entropy()
    for bad in (0, 1.5, -1):
        with pytest.raises(ValueError, match="newton_iterations"):
            saturation_adjustment(entropy, G, 0.01, 0.0, 400.0, bad)


# ------------------------------------------------------------------------------------------
# switches
# ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ['rational', 'tanh'])
def test_condensate_factor(kind):
    """m_c(0) = 0, m_c in [0, 1), increasing, near 1 for q_x ≫ q_eps."""
    q = np.concatenate([[0.0], np.logspace(-10, -2, 50)])
    m = condensate_factor(q, 1e-7, kind)
    assert m[0] == 0.0
    assert np.all((m >= 0) & (m <= 1)) and np.all(np.diff(m) >= 0)
    assert m[-1] > 0.99
    with pytest.raises(ValueError, match="switch"):
        condensate_factor(q, 1e-7, 'step')


def test_condensing_weight_is_a_c2_smoothstep():
    """w = 0 for q_v ≤ q_sat, 1 for q_v ≥ q_sat + q_eps, with zero first and second derivatives at both ends."""
    q_eps = 1e-6
    assert condensing_weight(0.9, 1.0, q_eps) == 0.0
    assert condensing_weight(1.0 + 2 * q_eps, 1.0, q_eps) == 1.0
    x = np.linspace(-0.5, 1.5, 2001)
    w = condensing_weight(x * q_eps, 0.0, q_eps)
    assert np.all((w >= 0) & (w <= 1)) and np.all(np.diff(w) >= 0)
    dw = np.gradient(w, x)
    assert abs(dw[np.argmin(abs(x))]) < 1e-5 and abs(dw[np.argmin(abs(x - 1))]) < 1e-5


@pytest.mark.parametrize("kind", ['rational', 'tanh'])
def test_mobility_switch_stops_evaporation_without_condensate(kind):
    """m = 0 exactly without condensate in subsaturated air, m = 1 when condensing, m in [0, 1] everywhere."""
    q_eps = 1e-7
    qs = 0.01
    qv = qs * RNG.uniform(0.5, 1.5, 500)
    qx = np.where(RNG.uniform(size=500) < 0.3, 0.0, RNG.uniform(0, 1e-3, 500))
    for relative in (0.0, 1.0):
        m = mobility_switch(qv, qs, qx, q_eps, kind, relative)
        assert np.all((m >= 0) & (m <= 1))
        np.testing.assert_array_equal(m[(qx == 0) & (qv <= qs)], 0.0)
        np.testing.assert_array_equal(m[qv >= qs + q_eps], 1.0)
    with pytest.raises(ValueError, match="relative"):
        mobility_switch(qv, qs, qx, q_eps, kind, -1.0)


def phase_change_rhs(entropy, varpi, k, q_eps, kind, relative):
    """The cv phase-change ODE of a [threewaymetric] stage at fixed ϖ: y = (θ, q_v, q_c)."""
    def f(y):
        theta, qv, qc = y
        qs = entropy.qsat(theta, varpi)
        r = k * (qs - qv) * mobility_switch(qv, qs, qc, q_eps, kind, relative)
        return np.array([L / varpi * r, r, -r])
    return f


def largest_decay_rate(f, y):
    J = np.empty((3, 3))
    for j in range(3):
        h = 1e-7 * (abs(y[j]) if j == 0 else max(abs(y[j]), 1e-6))
        e = np.zeros(3)
        e[j] = h
        J[:, j] = (f(y + e) - f(y - e)) / (2 * h)
    return max(-np.linalg.eigvals(J).real)


@pytest.mark.parametrize("kind", ['rational', 'tanh'])
def test_relative_switch_bounds_the_stiffness(kind):
    """Phase 0: λ_max ≤ k max(16/(9γ), 1/κ) with the relative switch; the absolute switch reaches k Δ/q_eps."""
    entropy = DimsweEntropy(g=G, q0=Q0, H0=H0, L=L)
    varpi, k, q_eps = 0.5 * H0, 1.0 / 600.0, 1e-7
    gamma = float(saturation_adjustment_gamma(entropy, G, varpi))
    qs = float(entropy.qsat(G, varpi))
    bound = k * max(16. / (9. * gamma), 1.0)
    f = phase_change_rhs(entropy, varpi, k, q_eps, kind, 1.0)
    for delta in (-0.5, -0.1, -0.01, 0.0, 0.3 * q_eps / qs, 0.7 * q_eps / qs, 0.05):
        for qc in (0.0, 1e-9, 1e-6, 1e-4, 1e-2):
            assert largest_decay_rate(f, np.array([G, (1 + delta) * qs, qc])) <= 1.01 * bound
    absolute = phase_change_rhs(entropy, varpi, k, q_eps, kind, 0.0)
    thin = np.array([G, 0.9 * qs, 1e-3 * q_eps])
    assert largest_decay_rate(absolute, thin) == pytest.approx(k * 0.1 * qs / q_eps, rel=0.05)


# ------------------------------------------------------------------------------------------
# UFL twins
# ------------------------------------------------------------------------------------------

def test_ufl_expressions_equal_the_numpy_values():
    """Every function, called with UFL constants, evaluates to its numpy value."""
    ufl = pytest.importorskip("ufl")
    point = dict(h=760.0, b=12.0, theta=G * 1.004, qv=0.019, qc=0.002, qx=3e-7)
    U = {key: ufl.as_ufl(value) for key, value in point.items()}
    varpi_n = 0.5 * point['h'] + point['b']
    varpi_u = 0.5 * U['h'] + U['b']
    for entropy in (dimswe_entropy(), ideal_entropy()):
        pairs = [
            (entropy.eta(U['theta'], U['qv']), entropy.eta(point['theta'], point['qv'])),
            (entropy.vartheta(entropy.eta(U['theta'], U['qv']), U['qv']), point['theta']),
            (entropy.temperature(varpi_u, U['theta']), entropy.temperature(varpi_n, point['theta'])),
            (entropy.qsat(U['theta'], varpi_u), entropy.qsat(point['theta'], varpi_n)),
            (entropy.affinity('cv', varpi_u, U['theta'], U['qv']),
             entropy.affinity('cv', varpi_n, point['theta'], point['qv'])),
            (entropy.chemical_potential('Qv', varpi_u, U['theta'], U['qv']),
             entropy.chemical_potential('Qv', varpi_n, point['theta'], point['qv'])),
        ]
        for iterations in (1, 3):
            ufl_result = saturation_adjustment(entropy, U['theta'], U['qv'], U['qc'], varpi_u, iterations)
            np_result = saturation_adjustment(entropy, point['theta'], point['qv'], point['qc'], varpi_n, iterations)
            pairs += list(zip(ufl_result, np_result))
        for expression, value in pairs:
            assert float(expression) == pytest.approx(float(value), rel=1e-13, abs=1e-300)
    for kind in ('rational', 'tanh'):
        assert float(mobility_switch(U['qv'], ufl.as_ufl(0.0195), U['qx'], 1e-7, kind)) == \
            pytest.approx(float(mobility_switch(point['qv'], 0.0195, point['qx'], 1e-7, kind)), rel=1e-13)
    assert float(condensing_weight(U['qv'], ufl.as_ufl(0.019 - 5e-8), 1e-7)) == \
        pytest.approx(float(condensing_weight(point['qv'], 0.019 - 5e-8, 1e-7)), rel=1e-12)


# ------------------------------------------------------------------------------------------
# configuration
# ------------------------------------------------------------------------------------------

def test_config_defaults_and_build():
    """model.entropy defaults to dimswe; L is required for moist models; the entropy is built from the IC constants."""
    config = parse_thermodynamics_config({'thermodynamics': {'L': L}})
    assert config.entropy == 'dimswe' and config.alpha == 20.0 and config.coeffs == ()
    entropy = build_entropy(config, g=G, q0=Q0, H0=H0)
    assert entropy == dimswe_entropy()
    with pytest.raises(ValueError, match="L_D"):
        parse_thermodynamics_config({})
    assert parse_thermodynamics_config({}, moist=False).L is None


def test_config_errors():
    """Unknown keys, nonpositive values, an unknown entropy, idealgas without constants, bad coefficients."""
    with pytest.raises(ValueError, match="unknown thermodynamics keys"):
        parse_thermodynamics_config({'thermodynamics': {'L': L, 'beta2': 1.0}})
    with pytest.raises(ValueError, match="positive"):
        parse_thermodynamics_config({'thermodynamics': {'L': -1.0}})
    with pytest.raises(ValueError, match="model.entropy"):
        parse_thermodynamics_config({'model': {'entropy': 'boltzmann'}, 'thermodynamics': {'L': L}})
    with pytest.raises(ValueError, match="idealgas needs"):
        parse_thermodynamics_config({'model': {'entropy': 'idealgas'}, 'thermodynamics': {'L': L}})
    with pytest.raises(ValueError, match="coeffs"):
        parse_thermodynamics_config({'thermodynamics': {'L': L, 'coeffs': ['gamma_r']}})
    with pytest.raises(ValueError, match="alpha belongs"):
        parse_thermodynamics_config({'model': {'entropy': 'idealgas'},
                                     'thermodynamics': {'L': L, 'R_v': R_V, 'q_star': 1e-3, 'coeffs': ['alpha']}})
    config = parse_thermodynamics_config({'model': {'entropy': 'idealgas'},
                                          'thermodynamics': {'L': L, 'R_v': R_V, 'q_star': 1e-3,
                                                             'treat_as_coeffs': True, 'coeffs': ['L']}})
    assert build_entropy(config, g=G) == ideal_entropy() and config.treat_as_coeffs


def test_entropy_range_check():
    """The DIMSWE inverse needs η − η_m < c g/α; violations raise, other entropies pass."""
    entropy = dimswe_entropy()
    _, _, varpi, theta = states()
    qv = entropy.qsat(theta, varpi)
    check_entropy_range(entropy, entropy.eta(theta, qv), qv)
    with pytest.raises(ValueError, match="domain"):
        check_entropy_range(entropy, entropy.max_dry_entropy + 0.1)
    with pytest.raises(ValueError, match="domain"):
        # an entropy no finite buoyancy reaches: eta - eta_m(0.02) = 0.1 + 0.98 > g/alpha = 0.49
        check_entropy_range(entropy, 0.1, 0.02)
    check_entropy_range(ideal_entropy(), 1e9)
