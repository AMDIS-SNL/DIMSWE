"""Free moist-physics sources: the network of ``BlackBoxPhysics`` (dimswe.black_box_physics).

``PhysicsSource`` is one output of one network with four independent outputs, the sources of buoyancy, vapour, cloud
and rain per unit mass and time, as a pointwise JAX function of the features of the learned rates (dimswe.ml.rates)::

    s_k(z, theta) = scale_k N_k(z; theta),   z = (qv, qc, qr, s, h, q_sat, b)

Nothing relates the four outputs, so neither water nor energy is conserved, unlike with the learned rates. The scale is
``rate_scale`` for water and ``rate_scale * heating_scale`` for the buoyancy, which changes by ``L/B_S`` (0.02 at rest
with the default latent energy) times the condensed water. The last layer starts at zero: an untrained black box does
nothing.
"""

import dataclasses

from .jax_setup import import_jax

jax = import_jax()

from .networks import MLP  # noqa: E402
from .rates import N_FEATURES, input_normalization, nondimensional_features  # noqa: E402

#: the densities with a source, in the order of the network's outputs
SOURCE_NAMES = ('S', 'Qv', 'Qc', 'Qr')


@dataclasses.dataclass(frozen=True)
class PhysicsSource:
    """One source of the black box at one point, per unit mass and time.

    Attributes:
        network: the MLP with N_FEATURES inputs and one output per source (source_network).
        component: index of the source (SOURCE_NAMES).
        scale: factor of the network output.
        q0, H0, g: the fixed feature scales.
        feature_set: 'plain' or 'scaled' (dimswe.ml.rates); must be that of the network.
    """

    network: object
    component: int
    scale: float
    q0: float
    H0: float
    g: float
    feature_set: str = 'scaled'

    def __post_init__(self):
        """Check the component and that the network belongs to these features and sources."""
        if not 0 <= self.component < len(SOURCE_NAMES):
            raise ValueError("component must be 0 to " + str(len(SOURCE_NAMES) - 1))
        if self.network.n_inputs != N_FEATURES or tuple(self.network.out_shape) != (len(SOURCE_NAMES),):
            raise ValueError("the black box takes " + str(N_FEATURES) + " features and has " + str(len(SOURCE_NAMES))
                             + " outputs")
        expected = input_normalization(self.feature_set).get('input_scale', (1.0,) * N_FEATURES)
        if tuple(self.network.input_scale) != tuple(expected):
            raise ValueError("the network's input scaling is not that of the " + self.feature_set + " features")

    def __call__(self, z, theta):
        """The source of this component at one point."""
        features = nondimensional_features(z, self.feature_set, self.q0, self.H0, self.g)
        return self.scale * self.network(features, theta)[self.component]


def source_network(hidden=(32, 32), activation='tanh', features='scaled'):
    """The MLP of the black box: N_FEATURES inputs, one output per source, a zero last layer.

    Args:
        hidden: hidden-layer widths.
        activation: name of a smooth activation.
        features: the feature set, 'plain' or 'scaled' (dimswe.ml.rates).
    """
    return MLP(n_inputs=N_FEATURES, hidden=tuple(hidden), n_outputs=len(SOURCE_NAMES), scalar_output=False,
               activation=activation, zero_last_layer=True, **input_normalization(features))
