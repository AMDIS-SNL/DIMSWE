"""Learned mobilities of the metric bracket ``threewaymetric`` (plan ``metriplectic-moist-tswe-plan.md`` 9.2).

``MobilityFactor`` is one output of the mobility network: a positive factor ``f_ρ(z)`` that multiplies the
analytic mobility of reaction ρ (``cv`` or ``rv``),

    Λ_ρ = Λ̄ k_ρ h m_ρ · f_ρ(z),

so the learned mobility keeps everything that makes the bracket thermodynamically consistent: ``Λ_ρ ≥ 0``
(energy conservation and the second law hold for any weights) and the switch ``m_ρ`` (evaporation stops with
the condensate). The features are the pointwise state

    z = (q_v, q_c, q_r, θ, h, q_sat, b),

nondimensionalized with the fixed scales q0, H0 and g as
``(h/H0 − 1, θ/g − 1, q_v/q0, q_c/q0, q_r/q0, (q_sat − q_v)/q0, b/H0)``. The two factors share one network with
two outputs (one weights vector); each factor is its own scalar pointwise function, so each is its own operator.

- mode 'residual': ``f = exp(N_ρ)``; with a zero last layer the bracket starts at the analytic one;
- mode 'rates': ``f = softplus(N_ρ)``, a free positive factor.
"""

import dataclasses

from .jax_setup import import_jax

jax = import_jax()
import jax.numpy as jnp  # noqa: E402

from .networks import MLP  # noqa: E402

REACTION_NAMES = ('cv', 'rv')
N_FEATURES = 7  # qv, qc, qr, theta, h, q_sat, b
MODES = ('residual', 'rates')


@dataclasses.dataclass(frozen=True)
class MobilityFactor:
    """The mobility factor of one reaction at one point, f_ρ(z, weights).

    Attributes:
        network: the MLP with N_FEATURES inputs and one output per reaction.
        component: index of the reaction (see REACTION_NAMES).
        mode: 'residual' (exp of the output) or 'rates' (softplus of the output).
        q0, H0, g: the fixed feature scales.
    """

    network: object
    component: int
    mode: str
    q0: float
    H0: float
    g: float

    def __post_init__(self):
        """Check the mode, the component and the network signature."""
        if self.mode not in MODES:
            raise ValueError("mode must be one of " + str(MODES) + ", got " + repr(self.mode))
        if not 0 <= self.component < len(REACTION_NAMES):
            raise ValueError("component must be 0 (cv) or 1 (rv)")
        if self.network.n_inputs != N_FEATURES or tuple(self.network.out_shape) != (len(REACTION_NAMES),):
            raise ValueError("the mobility network takes " + str(N_FEATURES) + " features and has "
                             + str(len(REACTION_NAMES)) + " outputs")

    def features(self, z):
        """The nondimensional network inputs at one point."""
        qv, qc, qr, theta, h, q_sat, b = (z[i] for i in range(N_FEATURES))
        return jnp.stack([h / self.H0 - 1.0, theta / self.g - 1.0, qv / self.q0, qc / self.q0, qr / self.q0,
                          (q_sat - qv) / self.q0, b / self.H0])

    def __call__(self, z, weights):
        """The positive mobility factor of this reaction at one point."""
        output = self.network(self.features(z), weights)[self.component]
        if self.mode == 'rates':
            return jax.nn.softplus(output)
        return jnp.exp(output)


def mobility_network(mode, hidden=(16, 16), activation='tanh'):
    """The MLP of the mobility factors: N_FEATURES inputs, one output per reaction, zero last layer for 'residual'."""
    if mode not in MODES:
        raise ValueError("mode must be one of " + str(MODES) + ", got " + repr(mode))
    return MLP(n_inputs=N_FEATURES, hidden=tuple(hidden), n_outputs=len(REACTION_NAMES), scalar_output=False,
               activation=activation, zero_last_layer=(mode == 'residual'))
