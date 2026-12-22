"""Tests of dimswe.onsager: the Onsager matrices of the thermoviscous bracket in triangular factors (pure numpy)."""
import numpy as np
import pytest

from dimswe.onsager import (BULK_REACTIONS, CHANNELS, SLOPE_NAMES, combine_forces, factor_transport_matrix, heat_mobility,
                            limited_bulk_coupling, limited_slopes, species_factors, split_scalar_matrix, transport_matrix,
                            vapour_mobility)
from dimswe.thermodynamics import DimsweEntropy, IdealGasEntropy

RNG = np.random.default_rng(20261222)
ENTROPIES = {'dimswe': DimsweEntropy(g=1.0, q0=1.0, H0=1.0, L=0.01, alpha=20.0),
             'idealgas': IdealGasEntropy(c=1.0, R_v=0.01, q_star=0.05, L=0.01)}
ROTATION = np.array([[0.0, -1.0], [1.0, 0.0]])


def rotate_transpose(vector):
    """``J_⊥ᵀ`` on a vector of the plane."""
    return ROTATION.T @ vector


def random_factors(size=2.0):
    """Random diagonal and slopes."""
    return (dict(zip(CHANNELS, RNG.uniform(0.1, 1.0, 4))), dict(zip(SLOPE_NAMES, RNG.uniform(-size, size, 6))),
            dict(zip(SLOPE_NAMES, RNG.uniform(-size, size, 6))))


def test_any_slopes_give_an_admissible_matrix():
    for _ in range(50):
        K, K_odd = transport_matrix(*random_factors())
        np.testing.assert_allclose(K, K.T, atol=1e-13)
        np.testing.assert_allclose(K_odd, -K_odd.T, atol=1e-13)
        assert np.linalg.eigvalsh(K + 1j * K_odd)[0] > 0
        # the 8 x 8 operator on (species, plane) is the same statement in real form
        block = np.kron(K, np.eye(2)) + np.kron(K_odd, ROTATION)
        np.testing.assert_allclose(block, block.T, atol=1e-13)
        assert np.linalg.eigvalsh(block)[0] > 0


def test_every_admissible_matrix_has_slopes():
    for _ in range(50):
        half = RNG.normal(size=(4, 4)) + 1j * RNG.normal(size=(4, 4))
        matrix = half @ half.conj().T + 0.1 * np.eye(4)
        K, K_odd = transport_matrix(*factor_transport_matrix(matrix.real, matrix.imag))
        np.testing.assert_allclose(K + 1j * K_odd, matrix, rtol=1e-11, atol=1e-11)


def test_combined_forces_give_the_quadratic_form_of_the_matrix():
    for _ in range(20):
        diagonal, slopes, odd_slopes = random_factors()
        K, K_odd = transport_matrix(diagonal, slopes, odd_slopes)
        X, Y = RNG.normal(size=(2, 4, 2))
        direct = sum(X[a] @ (K[a, b] * np.eye(2) + K_odd[a, b] * ROTATION) @ Y[b] for a in range(4) for b in range(4))
        left, right = (combine_forces(dict(zip(CHANNELS, force)), slopes, odd_slopes, rotate_transpose) for force in (X, Y))
        assert sum(diagonal[c] * left[c] @ right[c] for c in CHANNELS) == pytest.approx(direct, rel=1e-12)


def test_missing_forces_and_slopes_are_zero():
    force = np.array([1.0, 2.0])
    combined = combine_forces({'v': force}, {'v_theta': 0.5, 'c_v': 3.0, 'r_v': 0.0}, {}, rotate_transpose)
    np.testing.assert_allclose(combined['theta'], 0.5 * force)
    assert combined['v'] is force and combined['c'] is None and combined['r'] is None


@pytest.mark.parametrize('call', [lambda: combine_forces({}, {'theta_v': 1.0}, {}, None), lambda: transport_matrix({'x': 1.0}),
                                  lambda: transport_matrix({'theta': -1.0}), lambda: limited_bulk_coupling({'vc': 1.0}, {}),
                                  lambda: factor_transport_matrix(np.diag([1.0, 1.0, 1.0, -1.0])),
                                  lambda: factor_transport_matrix(np.eye(4), np.ones((4, 4))),
                                  lambda: split_scalar_matrix(np.zeros((2, 2)))])
def test_bad_input_is_rejected(call):
    with pytest.raises(ValueError):
        call()


def test_scalar_matrix_splits_into_bulk_channel_and_reactions():
    for _ in range(50):
        half = RNG.normal(size=(4, 4))
        matrix = half @ half.T
        bulk, coupling, reactions = split_scalar_matrix(matrix)
        a = np.append(coupling, 1.0)
        rebuilt = bulk * np.outer(a, a)
        rebuilt[:3, :3] += reactions
        np.testing.assert_allclose(rebuilt, matrix, atol=1e-12)
        assert np.linalg.eigvalsh(reactions)[0] > -1e-12


def test_couplings_vanish_with_the_species_they_act_on():
    factors = species_factors({'v': 1.0, 'c': 0.0, 'r': -1e-9}, 0.01)
    assert factors['c'] == 0 and factors['r'] == 0 and 0.98 < factors['v'] < 1
    slopes = limited_slopes(dict.fromkeys(SLOPE_NAMES, 2.0), factors)
    assert all((slopes[name] == 0) == (name[0] in 'cr') for name in SLOPE_NAMES)
    assert all(value == 0 for value in limited_bulk_coupling(dict.fromkeys(BULK_REACTIONS, 5.0), factors).values())
    # linear near zero, so a flux driven by another gradient cannot empty a cell faster than exponentially
    small = species_factors({'c': np.array([1e-6, 2e-6])}, 0.01)['c']
    assert small[1] / small[0] == pytest.approx(2.0, rel=1e-3)


@pytest.mark.parametrize('name', ENTROPIES)
def test_mobilities_are_the_stated_diffusivities(name):
    """``J_θ = −h κ (∇θ − (η_θ/η_θθ) ∇ln ϖ)`` and ``J_v = −h D_v ∇q_v``, with the forces from finite differences."""
    entropy, x, eps = ENTROPIES[name], np.linspace(0, 1, 7), 1e-5
    theta, varpi, qv = (lambda x: 1 + 0.03 * np.sin(5 * x)), (lambda x: 0.5 + 0.1 * np.cos(3 * x)), (lambda x: 0.7 + 0.2 * np.sin(4 * x))

    def slope(f):
        """Central difference at x."""
        return (f(x + eps) - f(x - eps)) / (2 * eps)

    h, kappa, D_v = 1.2, 0.3, 0.2
    heat_force = varpi(x) * slope(lambda y: 1 / entropy.temperature(varpi(y), theta(y)))
    flux = heat_mobility(entropy, h, theta(x), kappa) * heat_force
    ratio = entropy.eta_theta(theta(x)) / entropy.eta_thetatheta(theta(x))
    np.testing.assert_allclose(flux, -h * kappa * (slope(theta) - ratio * slope(lambda y: np.log(varpi(y)))), rtol=1e-6, atol=1e-8)
    if name == 'dimswe':
        np.testing.assert_allclose(-ratio, 1 / 20.0, rtol=1e-13)  # g/α
        # the paper's K_θθ = h κ T²/ϖ² agrees at θ = g for κ = κ_θ g/α
        T = entropy.temperature(0.5, 1.0)
        assert heat_mobility(entropy, h, 1.0, kappa) == pytest.approx(h * (kappa / 20.0) * T ** 2 / 0.5 ** 2, rel=1e-13)
    vapour_force = slope(lambda y: entropy.eta_moist_qv(qv(y)))
    np.testing.assert_allclose(vapour_mobility(entropy, h, qv(x), D_v) * vapour_force, -h * D_v * slope(qv), rtol=1e-6, atol=1e-8)
