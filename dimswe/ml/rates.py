"""Learned moist-physics rates (plans/jax-nn-plan.md section 5).

``PhysicsRate`` is one output of the network of ``NeuralThreeWayPhysics``
(dimswe.neural_physics): the condensation, evaporation or autoconversion rate (or its correction)
at one point, as a pointwise JAX function r_k(z, theta) of

    z = (qv, qc, qr, s, h, q_sat, b)

with qv, qc, qr the mixing ratios, s = S/h, h the depth, q_sat the analytic saturation mixing
ratio (computed in UFL and passed in, so the network learns a correction, not the
thermodynamics) and b the topography. The features are nondimensionalized with the fixed scales
q0, H0 and g, in one of two sets (FEATURE_SETS):

- 'plain': ``(qv/q0, qc/q0, qr/q0, s/g - 1, h/H0 - 1, q_sat/q0, b/H0)``;
- 'scaled': ``((qv - q_sat)/q0, qc/q0, qr/q0, s/g - 1, h/H0 - 1, q_sat/q0, b/H0)``, which the network then
  divides by SCALED_INPUT_SCALE (after SCALED_INPUT_SHIFT). The phase change depends on qv - q_sat, which is
  about 1e-3 q0 or less in a flow, while qv and q_sat are both about q0. A network of the plain features has to
  find that difference by itself, and does not in practice. The scales are typical sizes in the shallow-water
  test cases. They are fixed constants, not measured from data.

The shift and scale of the 'scaled' set are the network's own input normalization, so they are saved in its
weights file, and weights of one set cannot be loaded into a network of the other.

The three rates share one network (one weights vector) with three outputs; each rate is its own
scalar pointwise function (and so its own operator), which keeps every operator scalar:

- mode 'residual': r_k is the raw output N_k; the physics multiplies the analytic rate by
  exp(N_k), so the rate stays nonnegative and starts at the analytic one with a zero last layer;
- mode 'rates': r_k = rate_scale * softplus(N_k), a nonnegative rate.
"""

import dataclasses

from .jax_setup import import_jax

jax = import_jax()
import jax.numpy as jnp  # noqa: E402

from .networks import MLP  # noqa: E402

RATE_NAMES = ('condensation', 'evaporation', 'autoconversion')
N_FEATURES = 7  # qv, qc, qr, s, h, q_sat, b
MODES = ('residual', 'rates')
FEATURE_SETS = ('plain', 'scaled')

# Input normalization of the 'scaled' features, in their order: supersaturation (qv - q_sat)/q0, cloud, rain,
# buoyancy, depth, saturation mixing ratio (about 1, so shifted), topography.
SCALED_INPUT_SHIFT = (0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0)
SCALED_INPUT_SCALE = (1.0e-3, 1.0e-2, 1.0e-2, 0.05, 0.1, 1.0, 0.1)


def nondimensional_features(z, feature_set, q0, H0, g):
    """The nondimensional inputs of a moist-physics network at one point (before the network's own shift and scale).

    Args:
        z: (qv, qc, qr, s, h, q_sat, b).
        feature_set: 'plain' or 'scaled' (see the module docstring).
        q0, H0, g: the fixed scales.
    """
    qv, qc, qr, s, h, q_sat, b = (z[i] for i in range(N_FEATURES))
    vapour = (qv - q_sat) if feature_set == 'scaled' else qv
    return jnp.stack([vapour / q0, qc / q0, qr / q0, s / g - 1.0, h / H0 - 1.0, q_sat / q0, b / H0])


def input_normalization(feature_set):
    """The network's input shift and scale for a feature set, as keyword arguments of MLP (none for 'plain')."""
    if feature_set not in FEATURE_SETS:
        raise ValueError("features must be one of " + str(FEATURE_SETS) + ", got " + repr(feature_set))
    return {'input_shift': SCALED_INPUT_SHIFT, 'input_scale': SCALED_INPUT_SCALE} if feature_set == 'scaled' else {}


@dataclasses.dataclass(frozen=True)
class PhysicsRate:
    """One rate of the physics network at one point, r_k(z, theta).

    Attributes:
        network: the MLP with N_FEATURES inputs and 3 outputs (shared by the three rates).
        component: index of the rate (see RATE_NAMES).
        mode: 'residual' (raw output, used as exp(N) by the physics) or 'rates' (nonnegative rate).
        rate_scale: scale of the 'rates' output (unused for 'residual').
        q0, H0, g: the fixed feature scales.
        feature_set: 'plain' or 'scaled' (see the module docstring); must be that of the network.
    """

    network: object
    component: int
    mode: str
    rate_scale: float
    q0: float
    H0: float
    g: float
    feature_set: str = 'plain'

    def __post_init__(self):
        """Check the mode, the component, the feature set and the network signature."""
        if self.mode not in MODES:
            raise ValueError("mode must be one of " + str(MODES) + ", got " + repr(self.mode))
        if not 0 <= self.component < len(RATE_NAMES):
            raise ValueError("component must be 0, 1 or 2")
        if self.network.n_inputs != N_FEATURES or tuple(self.network.out_shape) != (len(RATE_NAMES),):
            raise ValueError("the physics network takes " + str(N_FEATURES) + " features and has 3 outputs")
        if self.feature_set not in FEATURE_SETS:
            raise ValueError("feature_set must be one of " + str(FEATURE_SETS) + ", got " + repr(self.feature_set))
        # the raw 'scaled' features are tiny, so a network without their normalization would hardly see them
        if (self.feature_set == 'scaled') != (tuple(self.network.input_scale) == SCALED_INPUT_SCALE):
            raise ValueError("the network's input scaling is not that of the " + self.feature_set + " features; "
                             "build it with physics_network(..., features=" + repr(self.feature_set) + ")")

    def features(self, z):
        """The nondimensional network inputs at one point (before the network's own shift and scale)."""
        return nondimensional_features(z, self.feature_set, self.q0, self.H0, self.g)

    def __call__(self, z, theta):
        """The rate (or the residual exponent) of this component at one point."""
        output = self.network(self.features(z), theta)[self.component]
        if self.mode == 'rates':
            return self.rate_scale * jax.nn.softplus(output)
        return output


def capped_changes(condensation, evaporation, autoconversion, qv, qc, dt):
    """The net phase change and the autoconversion that one step really makes, from the raw rates.

    The caps of ``NeuralThreeWayPhysics.rates``, in JAX for the offline fit: condensation takes at most the
    vapour, evaporation at most the cloud (with that condensed in the step), and autoconversion at most the
    cloud left after the phase change. The arguments may be arrays.

    Args:
        condensation, evaporation, autoconversion: the nonnegative rates C, E and A.
        qv, qc: mixing ratios of vapour and cloud before the step.
        dt: the time step.

    Returns:
        (C - E, A) after the caps: the change of vapour is ``-(C - E)`` and that of rain ``A``.
    """
    condensation = jnp.minimum(condensation, jnp.maximum(0.0, qv / dt))
    evaporation = jnp.minimum(evaporation, condensation + qc / dt)
    net = condensation - evaporation
    return net, jnp.minimum(autoconversion, jnp.maximum(0.0, qc / dt + net))


def physics_network(mode, hidden=(32, 32), activation='tanh', features='plain'):
    """The MLP of the physics rates: N_FEATURES inputs, 3 outputs, a zero last layer for 'residual'.

    Args:
        mode: 'residual' or 'rates'.
        hidden: hidden-layer widths.
        activation: name of a smooth activation.
        features: the feature set, 'plain' (no input normalization) or 'scaled' (SCALED_INPUT_SHIFT and
            SCALED_INPUT_SCALE).
    """
    if mode not in MODES:
        raise ValueError("mode must be one of " + str(MODES) + ", got " + repr(mode))
    return MLP(n_inputs=N_FEATURES, hidden=tuple(hidden), n_outputs=len(RATE_NAMES), scalar_output=False,
               activation=activation, zero_last_layer=(mode == 'residual'), **input_normalization(features))
