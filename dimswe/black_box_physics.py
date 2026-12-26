"""Black-box moist physics: four free learned sources (forcing term ``blackboxphysics``).

``BlackBoxPhysics`` replaces ``threewayphysics`` by a network whose outputs are the sources of ``S``, ``Qv``, ``Qc`` and
``Qr`` themselves (dimswe.ml.sources). It is the unconstrained counterpart of the learned rates (dimswe.neural_physics):

- the inputs and the hidden layers are the same,
- but water and moist energy are not conserved, and there are no caps, so vapour, cloud and rain can become negative.

Conservation can only be asked for in training, with the ``penalties`` of the optimization workflow
(workflows/penalties.py). An untrained black box does nothing (zero last layer).

Buoyancy form only (H1, CF and LP). Parsing the block needs no JAX; building the term needs Firedrake main
(dimswe.ml.compat).
"""

import dataclasses

from firedrake import inner

from .neural_physics import NeuralThreeWayPhysics, check_network_entries

BLOCK_NAME = 'blackboxphysics'


@dataclasses.dataclass(frozen=True)
class BlackBoxConfig:
    """The parsed ``blackboxphysics`` block.

    Attributes:
        hidden: hidden-layer widths.
        activation: MLP activation.
        seed: seed of the weight initialization (when weights_file is None).
        weights_file: .npz written by dimswe.ml.networks.save_params, or None.
        quadrature_degree: degree of the physics quadrature (None: 2 * order + 2).
        rate_scale: scale of the water sources, per unit mass. A constant, not tied to the time step.
        heating_scale: scale of the buoyancy source relative to rate_scale.
        features: the network's inputs, 'plain' or 'scaled' (dimswe.ml.rates).
    """

    hidden: tuple = (32, 32)
    activation: str = 'tanh'
    seed: int = 0
    weights_file: str = None
    quadrature_degree: int = None
    rate_scale: float = 0.1
    heating_scale: float = 0.02
    features: str = 'scaled'

    # what ThreeWayPhysics reads from its configuration: a black box has no such coefficients
    treat_as_coeffs = False
    newton_iterations = 1
    k_r = None
    q_p = None


_FIELDS = tuple(field.name for field in dataclasses.fields(BlackBoxConfig))


def parse_black_box_config(parameters):
    """Parse and check the ``blackboxphysics`` block of a configuration.

    Args:
        parameters: the nested configuration dict.

    Returns:
        BlackBoxConfig.

    Raises:
        ValueError: missing block, unknown keys, invalid values, or a model in entropy form.
    """
    if BLOCK_NAME not in parameters:
        raise ValueError("the forcing term " + BLOCK_NAME + " needs a '" + BLOCK_NAME + "' block")
    if (parameters.get('model') or {}).get('thermo_variable') == 'entropy':
        raise ValueError(BLOCK_NAME + " gives the source of S, so it needs model.thermo_variable: buoyancy")
    block = {name: value for name, value in (parameters[BLOCK_NAME] or {}).items() if value is not None}
    unknown = sorted(set(block) - set(_FIELDS))
    if unknown:
        raise ValueError("unknown " + BLOCK_NAME + " keys " + str(unknown) + "; allowed: " + str(list(_FIELDS)))
    check_network_entries(block, BLOCK_NAME)
    return BlackBoxConfig(**block)


class BlackBoxPhysics(NeuralThreeWayPhysics):
    """Moist physics with four independent learned sources (forcing term ``blackboxphysics``).

    Reuses the thermodynamic state, the physics measure and the network set-up of NeuralThreeWayPhysics, but none of
    its structure. Its arguments are the same.
    """

    name = BLOCK_NAME

    # --- configuration and network -------------------------------------------------------------

    def parse_config(self, parameters):
        """Parse the ``blackboxphysics`` block."""
        return parse_black_box_config(parameters)

    def optimizable_coefficients(self):
        """No scalar coefficients: the network weights are the only parameters."""
        return ()

    def make_network(self):
        """The network with one output per source."""
        from .ml.sources import source_network
        return source_network(hidden=self.config.hidden, activation=self.config.activation, features=self.config.features)

    def output_functions(self):
        """{name: source} of the four pointwise JAX functions s_k(z, theta) per unit mass, in SOURCE_NAMES order.

        The model's operators, the offline fit (workflows/pretrain_nn.py) and the penalties
        (workflows/penalties.py) all use these.
        """
        from .ml.sources import SOURCE_NAMES, PhysicsSource
        scales = {name: self.rate_scale * (self.config.heating_scale if name == 'S' else 1.0) for name in SOURCE_NAMES}
        return {name: PhysicsSource(self.network, k, scales[name], self.q0, self.H0, self.g,
                                    feature_set=self.config.features) for k, name in enumerate(SOURCE_NAMES)}

    # --- sources --------------------------------------------------------------------------------

    def rates(self, xvars, coeff):
        """Not defined: a black box has sources, not rates."""
        raise NotImplementedError(self.name + " has free sources instead of rates")

    def rhs(self, xvars, t, coeff, xhats):
        """The four learned sources times ``h`` as one integrand on the point-space measure (negated: ``M ẋ + rhs = 0``)."""
        entropy, h, varpi, theta, qv, qc, qr = self.thermo_state(xvars, coeff)
        features = (qv, qc, qr, theta, h, entropy.qsat(theta, varpi), self.hamiltonian.bottom_topography)
        integrand = sum(inner(xhats[name], h * operator(*features, self.weights))
                        for name, operator in zip(self.output_functions(), self.rate_operators))
        return -integrand * self.physics_dx
