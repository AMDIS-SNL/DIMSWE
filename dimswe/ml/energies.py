"""Learned energy densities of the thermal shallow-water layer (plans/jax-nn-plan.md section 4).

``LearnedEnergyDensity`` is the pointwise JAX function e_theta(h, S[, b]) evaluated by the learned
Hamiltonian (dimswe.neural_hamiltonians) at the quadrature points. It depends on the layer
depth h and the buoyancy-height S only (and on the topography b when the whole potential energy
is learned); it never sees the velocity or the momentum, so the kinetic energy and its
functional derivative stay analytic.

The density is ``energy_scale * network(features(h, S[, b]), theta)`` with fixed, untrained
features:

- MLP (residual or full): ``(h / H0, S / (g h)[, b / H0])``, the nondimensional depth, the
  buoyancy S/h in units of g and the nondimensional topography;
- ICNN: ``(h / H0, S / (g H0)[, b / H0])``. These are affine in (h, S), so a network that is
  convex in its first two inputs gives a density convex in (h, S), whose Hessian is then positive
  semidefinite (a hyperbolic linearization). b is a non-convex conditioning input.

The network's own (affine) normalization centres the first two features at 1 with the
configured spread. energy_scale is g H0^2, the scale of the analytic internal energy hS/2.

In entropy form, ``LearnedEntropyEnergyDensity`` is the analogue on the operands (h, Eta[, Qv][, b])
(plan ``metriplectic-moist-tswe-plan.md`` section 8.1): a learned equation of state ϖ h g N(η, q_v), or the
whole thermodynamic energy.

Functional derivatives are the feature derivatives of the same pointwise function
(``PointwiseKernels.feature_derivative``), so the learned B_h, B_S and the second derivatives used
by the adjoint are all exact derivatives of the learned energy.
"""

import dataclasses

from .jax_setup import import_jax

jax = import_jax()
import jax.numpy as jnp  # noqa: E402

from .networks import ICNN, MLP  # noqa: E402


@dataclasses.dataclass(frozen=True)
class LearnedEnergyDensity:
    """The pointwise learned energy density e(z, theta) with z = (h, S[, b]).

    Attributes:
        network: a dimswe.ml.networks.PointwiseNetwork with n_inputs = len(z) and a scalar
            output.
        reference_depth: H0, the depth scale.
        reference_buoyancy: g, the buoyancy scale (S/h for the MLP features, S/H0 for the ICNN).
        affine_features: use the ICNN features (affine in h and S) instead of the MLP features.
    """

    network: object
    reference_depth: float
    reference_buoyancy: float
    affine_features: bool = False

    def __post_init__(self):
        """Check the scales and the network signature."""
        if self.reference_depth <= 0 or self.reference_buoyancy <= 0:
            raise ValueError("reference_depth and reference_buoyancy must be positive")
        if self.network.n_inputs not in (2, 3):
            raise ValueError("the energy network takes (h, S) or (h, S, b), got " + str(self.network.n_inputs) + " inputs")
        if tuple(self.network.out_shape) != ():
            raise ValueError("the energy network must have a scalar output")

    @property
    def n_features(self):
        """Number of feature operands: 2 for (h, S), 3 for (h, S, b)."""
        return self.network.n_inputs

    @property
    def energy_scale(self):
        """g H0^2, the scale of the analytic internal energy hS/2."""
        return self.reference_buoyancy * self.reference_depth ** 2

    def features(self, z):
        """Return the nondimensional network inputs at one point (before the network's own normalization)."""
        h, S = z[0], z[1]
        H0, g = self.reference_depth, self.reference_buoyancy
        buoyancy = S / (g * H0) if self.affine_features else S / (g * h)
        features = [h / H0, buoyancy]
        if self.n_features == 3:
            features.append(z[2] / H0)
        return jnp.stack(features)

    def __call__(self, z, theta):
        """Return the learned energy density at one point.

        Args:
            z: (h, S) or (h, S, b), shape (n_features,).
            theta: flat network parameters.
        """
        return self.energy_scale * self.network(self.features(z), theta)


def energy_network(architecture, with_topography, hidden=(32, 32), activation='tanh', feature_scale=0.1):
    """Build the network of a learned energy density.

    Args:
        architecture: 'residual' (MLP with a zero last layer, so the correction starts at zero),
            'mlp' (MLP, random initialization) or 'icnn' (convex in the first two features).
        with_topography: add b / H0 as a third input (energy_part 'potential').
        hidden: hidden-layer widths.
        activation: MLP activation (the ICNN always uses softplus).
        feature_scale: spread of the first two features around 1 (the normalization divides
            feature - 1 by it); the topography feature is divided by it as well.

    Returns:
        (network, affine_features) for LearnedEnergyDensity.
    """
    n_inputs = 3 if with_topography else 2
    shift = (1.0, 1.0, 0.0)[:n_inputs]
    scale = (float(feature_scale),) * n_inputs
    if architecture == 'icnn':
        return ICNN(n_inputs=n_inputs, n_convex=2, hidden=tuple(hidden), input_shift=shift, input_scale=scale), True
    if architecture in ('residual', 'mlp'):
        network = MLP(n_inputs=n_inputs, hidden=tuple(hidden), n_outputs=1, scalar_output=True,
                      activation=activation, zero_last_layer=(architecture == 'residual'),
                      input_shift=shift, input_scale=scale)
        return network, False
    raise ValueError("unknown architecture " + repr(architecture))


# --- entropy form (plan metriplectic-moist-tswe-plan.md section 8.1) ------------------------------

ENTROPY_ENERGY_PARTS = ('equation_of_state', 'potential')


@dataclasses.dataclass(frozen=True)
class LearnedEntropyEnergyDensity:
    """The pointwise learned energy density in entropy form, a function of the raw operands.

    Operands ``z = (h, Eta[, Qv][, b])``: ``Qv`` for moist models, ``b`` for ``equation_of_state`` (it enters
    ``ϖ = h/2 + b``) and for ``potential`` with topography. Taking raw operands, every functional derivative
    (``B_h``, ``B_Eta``, ``B_Qv``) is a plain feature derivative of this one function.

    - ``equation_of_state``: Ripa's structure is kept, the network models the buoyancy as a function of the
      specific entropy and vapour, ``e = ϖ h g N(η/η_s, q_v/q0)`` with ``η = Eta/h``, ``q_v = Qv/h``. The residual
      architecture adds it to the analytic ``ϖ h ϑ``, so ``ϑ_θ = ϑ + ε g N``; ``icnn`` is convex in ``η``.
    - ``potential``: the whole thermodynamic energy ``e = g H0² N(features)``, with features
      ``(h/H0, η/η_s, q_v/q0[, b/H0])`` or, for ``icnn`` (convex in ``(h, Eta, Qv)``), the affine features
      ``(h/H0, Eta/(η_s H0), Qv/(q0 H0)[, b/H0])``.

    ``η_s = g/α`` is the DIMSWE entropy's natural scale (``η`` itself can be near zero, so it is not divided by).

    Attributes:
        network: a dimswe.ml.networks.PointwiseNetwork with a scalar output.
        energy_part: 'equation_of_state' or 'potential'.
        reference_depth: H0.
        reference_buoyancy: g.
        entropy_scale: η_s.
        moisture_scale: q0 for moist models, None for dry ones (no Qv operand).
        with_topography: 'potential' only: b/H0 is a network input.
        affine_features: the icnn features of 'potential' (affine in the densities).
    """

    network: object
    energy_part: str
    reference_depth: float
    reference_buoyancy: float
    entropy_scale: float
    moisture_scale: float = None
    with_topography: bool = False
    affine_features: bool = False

    def __post_init__(self):
        """Check the part, the scales and the network signature."""
        if self.energy_part not in ENTROPY_ENERGY_PARTS:
            raise ValueError("energy_part must be one of " + str(ENTROPY_ENERGY_PARTS))
        if min(self.reference_depth, self.reference_buoyancy, self.entropy_scale) <= 0:
            raise ValueError("the reference scales must be positive")
        if self.moisture_scale is not None and self.moisture_scale <= 0:
            raise ValueError("moisture_scale must be positive")
        if self.network.n_inputs != self.n_inputs:
            raise ValueError("the network takes " + str(self.network.n_inputs) + " inputs, the "
                             + self.energy_part + " density gives " + str(self.n_inputs))
        if tuple(self.network.out_shape) != ():
            raise ValueError("the energy network must have a scalar output")

    @property
    def moist(self):
        """True when Qv is an operand."""
        return self.moisture_scale is not None

    @property
    def has_topography_operand(self):
        """True when b is an operand (equation_of_state always: ϖ = h/2 + b)."""
        return self.energy_part == 'equation_of_state' or self.with_topography

    @property
    def operand_names(self):
        """The operands in order: h, Eta[, Qv][, b]."""
        names = ['h', 'Eta']
        if self.moist:
            names.append('Qv')
        if self.has_topography_operand:
            names.append('b')
        return tuple(names)

    @property
    def n_features(self):
        """Number of operands (the PointwiseKernels feature count)."""
        return len(self.operand_names)

    @property
    def n_inputs(self):
        """Number of network inputs."""
        if self.energy_part == 'equation_of_state':
            return 2 if self.moist else 1
        return 2 + int(self.moist) + int(self.with_topography)

    def features(self, z):
        """The nondimensional network inputs at one point (before the network's own normalization)."""
        h, Eta = z[0], z[1]
        Qv = z[2] if self.moist else None
        b = z[-1] if self.has_topography_operand else None
        H0, eta_s = self.reference_depth, self.entropy_scale
        if self.energy_part == 'equation_of_state':
            features = [Eta / h / eta_s]
            if self.moist:
                features.append(Qv / h / self.moisture_scale)
            return jnp.stack(features)
        if self.affine_features:
            features = [h / H0, Eta / (eta_s * H0)]
            if self.moist:
                features.append(Qv / (self.moisture_scale * H0))
        else:
            features = [h / H0, Eta / h / eta_s]
            if self.moist:
                features.append(Qv / h / self.moisture_scale)
        if self.with_topography:
            features.append(b / H0)
        return jnp.stack(features)

    def __call__(self, z, theta):
        """The learned energy density at one point.

        Args:
            z: the operands (h, Eta[, Qv][, b]).
            theta: flat network parameters.
        """
        output = self.network(self.features(z), theta)
        g = self.reference_buoyancy
        if self.energy_part == 'equation_of_state':
            h, b = z[0], z[-1]
            return (h / 2. + b) * h * g * output
        return g * self.reference_depth ** 2 * output


def entropy_energy_network(architecture, energy_part, moist, with_topography=False, hidden=(32, 32),
                           activation='tanh', feature_scale=0.1):
    """Build the network of an entropy-form learned energy.

    Args:
        architecture: 'residual' (MLP, zero last layer), 'mlp' or 'icnn'.
        energy_part: 'equation_of_state' or 'potential'.
        moist: the model has Qv (an extra input).
        with_topography: 'potential' only: b/H0 as a (conditioning) input.
        hidden: hidden-layer widths.
        activation: MLP activation (the ICNN uses softplus).
        feature_scale: spread of the features around their centres (1 for h/H0 and q_v/q0, 0 for the
            entropy and the topography), the network's normalization.

    Returns:
        (network, affine_features) for LearnedEntropyEnergyDensity.
    """
    if energy_part == 'equation_of_state':
        shift = (0.0, 1.0)[:1 + int(moist)]
        n_convex = 1
    elif energy_part == 'potential':
        shift = (1.0, 0.0) + ((1.0,) if moist else ()) + ((0.0,) if with_topography else ())
        n_convex = 2 + int(moist)
    else:
        raise ValueError("unknown entropy-form energy_part " + repr(energy_part))
    n_inputs = len(shift)
    scale = (float(feature_scale),) * n_inputs
    if architecture == 'icnn':
        network = ICNN(n_inputs=n_inputs, n_convex=n_convex, hidden=tuple(hidden), input_shift=shift,
                       input_scale=scale)
        return network, energy_part == 'potential'
    if architecture in ('residual', 'mlp'):
        network = MLP(n_inputs=n_inputs, hidden=tuple(hidden), n_outputs=1, scalar_output=True,
                      activation=activation, zero_last_layer=(architecture == 'residual'),
                      input_shift=shift, input_scale=scale)
        return network, False
    raise ValueError("unknown architecture " + repr(architecture))
