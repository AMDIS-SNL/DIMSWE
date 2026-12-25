"""Tests for dimswe/ml/rates.py: the feature sets of the learned moist-physics rates.

These need only JAX, not Firedrake main; the dimswe package itself imports Firedrake, so they
are skipped without it. The rates inside a model are tested in tests/unit/test_neural_physics.py.
"""

import numpy as np
import pytest

pytest.importorskip("firedrake")
pytest.importorskip("jax")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import scipy.optimize  # noqa: E402

from dimswe.ml.networks import load_params, save_params  # noqa: E402
from dimswe.ml.rates import FEATURE_SETS, PhysicsRate, capped_changes, physics_network  # noqa: E402
from dimswe.neural_physics import FEATURE_SETS as CONFIG_FEATURE_SETS  # noqa: E402

pytestmark = pytest.mark.jax

# one state (qv, qc, qr, s, h, q_sat, b), and scales that are not 1, so that a missing one shows
STATE = np.array([1.602, 0.03, 0.01, 10.3, 0.9, 1.6, 0.05])
Q0, H0, G = 2.0, 0.5, 9.8


def rate(features, component=0, mode='rates', rate_scale=0.1, scales=(Q0, H0, G), hidden=(4,)):
    """One rate on a small network of a feature set."""
    network = physics_network(mode, hidden=hidden, features=features)
    return PhysicsRate(network, component, mode, rate_scale, *scales, feature_set=features)


def network_inputs(function, state):
    """What the first layer of the rate's network sees: the features after the network's shift and scale."""
    network = function.network
    return (np.asarray(function.features(jnp.asarray(state))) - network.input_shift) / network.input_scale


def test_configuration_and_network_offer_the_same_feature_sets():
    """The configuration module repeats the names, since it must parse without JAX."""
    assert tuple(CONFIG_FEATURE_SETS) == tuple(FEATURE_SETS)


def test_plain_inputs():
    """The plain features: mixing ratios over q0, s/g - 1, h/H0 - 1 and b/H0, with no further scaling."""
    qv, qc, qr, s, h, q_sat, b = STATE
    expected = [qv / Q0, qc / Q0, qr / Q0, s / G - 1, h / H0 - 1, q_sat / Q0, b / H0]
    assert np.allclose(network_inputs(rate('plain'), STATE), expected, rtol=1e-14)


def test_scaled_inputs():
    """The scaled features: the supersaturation in place of qv, and every input over its typical size."""
    qv, qc, qr, s, h, q_sat, b = STATE
    expected = [(qv - q_sat) / Q0 / 1e-3, qc / Q0 / 1e-2, qr / Q0 / 1e-2, (s / G - 1) / 0.05, (h / H0 - 1) / 0.1,
                q_sat / Q0 - 1, b / H0 / 0.1]
    assert np.allclose(network_inputs(rate('scaled'), STATE), expected, rtol=1e-11)


def test_plain_network_is_unchanged():
    """The default network has no input normalization, so weights files written before this option still load."""
    assert physics_network('rates', hidden=(4,)) == physics_network('rates', hidden=(4,), features='plain')
    config = physics_network('rates', hidden=(4,)).config()
    assert config['input_shift'] == [0.0] * 7 and config['input_scale'] == [1.0] * 7


@pytest.mark.parametrize("saved, loaded", [('plain', 'scaled'), ('scaled', 'plain')])
def test_weights_do_not_load_into_the_other_feature_set(tmp_path, saved, loaded):
    """Both sets have the same number of weights, so only the saved configuration can tell them apart."""
    network, other = (physics_network('rates', hidden=(4,), features=name) for name in (saved, loaded))
    assert network.n_params == other.n_params
    path = str(tmp_path / 'weights.npz')
    theta = network.init_params(0)
    save_params(path, network, theta)
    assert np.array_equal(load_params(path, network), theta)
    with pytest.raises(ValueError, match="different network"):
        load_params(path, other)


def test_invalid_feature_sets():
    """Unknown sets, and a rate whose network belongs to the other set, are rejected."""
    with pytest.raises(ValueError, match="features must be one of"):
        physics_network('rates', features='raw')
    for network, feature_set, match in (('plain', 'raw', "feature_set must be one of"), ('plain', 'scaled', "input scaling"),
                                        ('scaled', 'plain', "input scaling")):
        with pytest.raises(ValueError, match=match):
            PhysicsRate(physics_network('rates', features=network), 0, 'rates', 0.1, Q0, H0, G, feature_set=feature_set)


def test_capped_changes():
    """Evaporation takes at most the cloud, condensation at most the vapour, rain at most the cloud that is left."""
    dt = 0.5
    cases = [  # C, E, A, qv, qc -> net, rain
        (0.2, 0.1, 0.01, 1.0, 1.0, 0.1, 0.01),   # nothing capped
        (0.0, 9.0, 0.3, 1.0, 0.1, -0.2, 0.0),    # all cloud evaporates, nothing is left to rain
        (0.1, 9.0, 0.3, 1.0, 0.0, 0.0, 0.0),     # no cloud: E > C changes nothing
        (9.0, 0.0, 9.0, 1.0, 0.0, 2.0, 2.0),     # all vapour condenses and rains out
    ]
    for *arguments, net, rain in cases:
        assert np.allclose(capped_changes(*arguments, dt), (net, rain), atol=1e-14), arguments


def moist_points(n=1000, seed=0):
    """States like those the physics stage sees in a double vortex, with the rates of one Newton step.

    Half of the points are cloudy and within about 4e-4 of saturation; the others are clear and mostly
    subsaturated by about 2e-3. Returns (points, net phase change after the cap on evaporation, target rates).
    """
    dt, gamma = 0.0137, 1 / 1.4
    rng = np.random.default_rng(seed)
    h = 1.03 - 0.14 * rng.uniform(size=n) ** 2
    s = 1.0 + 0.05 * rng.uniform(size=n) ** 2
    q_sat = np.exp(20 * (1 - s)) / h
    cloudy = rng.uniform(size=n) < 0.5
    qc = np.where(cloudy, rng.uniform(0, 0.015, n), 0.0)
    qr = np.where(qc > 0.005, rng.uniform(0, 0.01, n), 0.0)
    excess = np.where(cloudy, rng.normal(0, 4e-4, n), rng.normal(-2e-3, 2e-3, n))
    points = np.stack([q_sat + excess, qc, qr, s, h, q_sat, np.zeros(n)], axis=1)
    condensation, evaporation = np.maximum(0, gamma * excess / dt), np.maximum(0, -gamma * excess / dt)

    def net(C, E):
        """Condensation minus evaporation, which takes at most the cloud that is there."""
        return C - np.minimum(E, C + qc / dt)

    return points, net, (condensation, evaporation)


def fitted_error(features, maxiter=300):
    """Relative RMS error of the net phase change after an offline fit of condensation and evaporation."""
    points, net, targets = moist_points()
    z = jnp.asarray(points)
    functions = [jax.vmap(rate(features, component=k, scales=(1.0, 1.0, 1.0), hidden=(16, 16)), in_axes=(0, None))
                 for k in range(2)]

    @jax.jit
    @jax.value_and_grad
    def loss(theta):
        """Mean squared misfit of both rates."""
        return sum(jnp.mean(((f(z, theta) - target) / 0.1) ** 2) for f, target in zip(functions, targets))

    theta0 = physics_network('rates', hidden=(16, 16), features=features).init_params(0)
    result = scipy.optimize.minimize(lambda x: tuple(np.asarray(v, dtype=float) for v in loss(x)), theta0, jac=True,
                                     method='L-BFGS-B', options={'maxiter': maxiter, 'ftol': 1e-15, 'gtol': 1e-12})
    learned, exact = net(*(np.asarray(f(z, result.x)) for f in functions)), net(*targets)
    return float(np.sqrt(np.mean((learned - exact) ** 2) / np.mean(exact ** 2)))


def test_scaled_features_make_the_phase_change_learnable():
    """With the same fit, the scaled features resolve the net phase change and the plain ones do not."""
    scaled, plain = fitted_error('scaled'), fitted_error('plain')
    print(f"relative error of the net phase change: scaled {scaled:.3f}, plain {plain:.3f}")
    assert scaled < 0.1
    assert plain > 5 * scaled
