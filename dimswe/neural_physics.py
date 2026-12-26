"""Three-way moist physics with learned rates (plans/jax-nn-plan.md section 5).

``NeuralThreeWayPhysics`` is the forcing term ``neuralthreewayphysics``, configured by the block of
the same name. It keeps the structure of ``ThreeWayPhysics`` exactly; a network only supplies the
three nonnegative rates, condensation C, evaporation E and autoconversion A:

- ``mode: residual`` (default): the analytic rates times exp(N_k), with N the network output
  (zero last layer, so the model starts at the analytic physics). The analytic rates are those of one
  Newton step of ``threewayphysics``: condensation ``γ (q_v − q_sat)_+/dt``, evaporation
  ``γ (q_sat − q_v)_+/dt`` (``γ`` the moist-adiabatic factor) and autoconversion ``k_r (q_c − q_p)_+``.
  The scalar coefficients k_r and q_p are available (``treat_as_coeffs``).
- ``mode: rates``: the network gives the rates directly, ``rate_scale * softplus(N_k)``; there are no
  scalar coefficients (the latent energy ``L`` belongs to the ``thermodynamics`` block).

The network's features are qv, qc, qr, s = S/h, h, the model's q_sat and b, or with ``features: scaled`` the
supersaturation qv - q_sat in place of qv and every input divided by its typical size (dimswe.ml.rates).
Then, in UFL and outside the network:

- caps: ``C <- min(C, max(0, qv/dt))``, ``E <- min(E, C + qc/dt)``, ``A <- min(A, q_c⁺/dt)`` with
  ``q_c⁺ = q_c + dt (C − E)`` the cloud after the phase change, so one Euler step of length dt keeps
  qv >= 0 and qc >= 0 (residual mode computes autoconversion from ``q_c⁺``, as ``threewayphysics``);
- the antisymmetric sources ``Sv = E - C``, ``Sc = C - E - A``, ``Sr = A`` and the S source
  ``h (L/B_S) (E − C)`` with the discrete ``B_S`` (as ``threewayphysics``), as one integrand on one measure
  (the point space's). So water and the moist energy are conserved by each physics step for any network.
  The second law is not guaranteed: only ``threewaymetric`` (plan section 6) has it by construction.

Both thermodynamic forms (CF, LP): in entropy form (``model.thermo_variable: entropy``) θ is computed from
``Eta`` and the ``Eta`` source is the entropy change of the step, ``h [η(θ + dθ, q_v + dq_v) − η(θ, q_v)]/dt``, as in
``threewayphysics``. On H1 (buoyancy form) the point space is built on the H1 spaces.

Configuration parsing has no JAX dependency; building the term needs Firedrake main
(dimswe.ml.compat), and fails with IncompatibleFiredrakeError elsewhere.
"""

import dataclasses

import ufl
from firedrake import FunctionSpace, exp, inner

from .physics import COEFFS, ThreeWayPhysics, check_removed_keys
from .thermodynamics import saturation_adjustment_gamma

BLOCK_NAME = 'neuralthreewayphysics'
MODES = ('residual', 'rates')
FEATURE_SETS = ('plain', 'scaled')  # as dimswe.ml.rates.FEATURE_SETS (this module parses without JAX)


@dataclasses.dataclass(frozen=True)
class NeuralPhysicsConfig:
    """The parsed ``neuralthreewayphysics`` block.

    Attributes:
        mode: 'residual' or 'rates'.
        hidden: hidden-layer widths.
        activation: MLP activation.
        seed: seed of the weight initialization (when weights_file is None).
        weights_file: .npz written by dimswe.ml.networks.save_params, or None.
        treat_as_coeffs: the scalar coefficients (k_r, q_p; residual mode) are optimizable.
        k_r: autoconversion rate, 1/s (residual mode).
        q_p: autoconversion threshold (residual mode).
        quadrature_degree: degree of the physics quadrature (None: 2 * order + 2).
        rate_scale: scale of the rates in rates mode (None: q0 / dt).
        features: the network's inputs, 'plain' or 'scaled' (dimswe.ml.rates).
    """

    mode: str = 'residual'
    hidden: tuple = (32, 32)
    activation: str = 'tanh'
    seed: int = 0
    weights_file: str = None
    treat_as_coeffs: bool = True
    k_r: float = None
    q_p: float = None
    quadrature_degree: int = None
    rate_scale: float = None
    features: str = 'plain'

    @property
    def coeff_names(self):
        """The scalar coefficients this mode uses, in ThreeWayPhysics order (none in rates mode)."""
        return COEFFS if self.mode == 'residual' else ()

    @property
    def newton_iterations(self):
        """One Newton step (the analytic residual-mode rates)."""
        return 1

    @property
    def coeffs(self):
        """All of the mode's coefficients are optimizable with treat_as_coeffs."""
        return ()


_FIELDS = tuple(field.name for field in dataclasses.fields(NeuralPhysicsConfig))


def check_network_entries(block, block_name):
    """Check and convert (in place) the entries that the blocks of all moist-physics networks have.

    These are ``features``, ``hidden``, ``seed``, ``quadrature_degree`` and the scales of the outputs.

    Args:
        block: the cfg block (a copy; it is changed).
        block_name: its name, for the messages.

    Raises:
        ValueError: an unknown feature set, a scale that is not positive, or empty hidden layers.
    """
    if block.get('features', FEATURE_SETS[0]) not in FEATURE_SETS:
        raise ValueError(block_name + ".features must be one of " + str(FEATURE_SETS) + ", got " + repr(block['features']))
    for name in ('rate_scale', 'heating_scale'):
        if block.get(name) is not None:
            block[name] = float(block[name])
            if not block[name] > 0:
                raise ValueError(block_name + "." + name + " must be positive")
    if 'hidden' in block:
        block['hidden'] = tuple(int(width) for width in block['hidden'])
        if not block['hidden'] or min(block['hidden']) < 1:
            raise ValueError(block_name + ".hidden must be a nonempty list of positive widths")
    for name in ('seed', 'quadrature_degree'):
        if block.get(name) is not None:
            block[name] = int(block[name])


def parse_neural_physics_config(parameters):
    """Parse and check the ``neuralthreewayphysics`` block of a configuration.

    Args:
        parameters: the nested configuration dict.

    Returns:
        NeuralPhysicsConfig.

    Raises:
        ValueError: missing block or values, unknown keys, or invalid values.
    """
    if BLOCK_NAME not in parameters:
        raise ValueError("the forcing term " + BLOCK_NAME + " needs a '" + BLOCK_NAME + "' block")
    block = dict(parameters[BLOCK_NAME] or {})
    check_removed_keys(block, BLOCK_NAME)
    unknown = sorted(set(block) - set(_FIELDS))
    if unknown:
        raise ValueError("unknown " + BLOCK_NAME + " keys " + str(unknown) + "; allowed: " + str(list(_FIELDS)))
    mode = block.get('mode', 'residual')
    if mode not in MODES:
        raise ValueError(BLOCK_NAME + ".mode must be one of " + str(MODES) + ", got " + repr(mode))
    required = COEFFS if mode == 'residual' else ()
    missing = [name for name in required if block.get(name) is None]
    if missing:
        raise ValueError(BLOCK_NAME + " needs " + str(missing) + " in mode " + mode)
    for name in COEFFS:
        if block.get(name) is not None:
            block[name] = float(block[name])
    if 'treat_as_coeffs' in block:
        block['treat_as_coeffs'] = bool(block['treat_as_coeffs'])
    check_network_entries(block, BLOCK_NAME)
    return NeuralPhysicsConfig(**block)


class NeuralThreeWayPhysics(ThreeWayPhysics):
    """ThreeWayPhysics with rates from a network (forcing term ``neuralthreewayphysics``).

    Reuses the thermodynamic state, the discrete ``B_S``, dt and the coefficient handling of
    ThreeWayPhysics; the physics measure is the point space's (the same rule as
    ThreeWayPhysics.get_physics_measure: the GLL rule with lumped mass, else degree
    ``quadrature_degree``, default 2 * order + 2).

    Args:
        parameters: nested config dict; reads ``timestepping.dt``, ``neuralthreewayphysics.*`` and
            ``spatial-discretization.lump_mass``.
        vars: variable-set object (must expose 'h', 'S', 'Qv', 'Qc', 'Qr').
        spaces: Firedrake spaces object (may be None).
        initcond: initial-condition object; provides g, q0, H0 (feature scales).
        hamiltonian, thermodynamics, derivatives: as ThreeWayPhysics.
    """

    name = BLOCK_NAME

    def __init__(self, parameters, vars, spaces, initcond, hamiltonian=None, thermodynamics=None,
                 derivatives='projected'):
        """Parse the block, then (with spaces) build the network, weights, point space and operators."""
        ThreeWayPhysics.__init__(self, parameters, vars, None, initcond, hamiltonian=hamiltonian,
                                 thermodynamics=thermodynamics, derivatives=derivatives)
        self.spaces = spaces
        config = self.config
        self.g = initcond.g
        self.q0 = initcond.q0
        self.H0 = initcond.H0
        self.rate_scale = config.rate_scale if config.rate_scale is not None else self.q0 / self.dt
        if spaces is None:
            return

        from .ml.compat import check_learned_components_support
        check_learned_components_support()
        from .ml.kernels import PointwiseKernels
        from .ml.networks import load_params
        from .ml.point_spaces import get_point_space
        from .ml.pointwise_operator import operator_factory
        from .ml.rates import N_FEATURES
        from .ml.weights import set_weights, weights_function

        mesh = spaces.mesh
        self.dx = spaces.dx
        lump_mass = parameters['spatial-discretization']['lump_mass']
        self.point_space = get_point_space(spaces, lump_mass, config.quadrature_degree)
        self.physics_dx = self.point_space.measure
        self.coeff_spaces = {name: FunctionSpace(mesh, 'R', 0) for name in self.coeff_names}

        self.network = self.make_network()
        self.weights = weights_function(mesh, self.network.n_params, name=self.name + '_weights')
        if config.weights_file is not None:
            set_weights(self.weights, load_params(config.weights_file, self.network))
        else:
            set_weights(self.weights, self.network.init_params(config.seed))
        # one scalar operator per output (rate), all on the same weights
        self.rate_operators = []
        for output_name, function in self.output_functions().items():
            kernels = PointwiseKernels(function, N_FEATURES, (), 'physics_' + output_name)
            self.rate_operators.append(operator_factory(kernels, self.point_space))

    # --- configuration and parameters ----------------------------------------------------------

    def parse_config(self, parameters):
        """Parse the ``neuralthreewayphysics`` block."""
        return parse_neural_physics_config(parameters)

    def optimizable_coefficients(self):
        """The mode's coefficients (k_r, q_p in residual mode) when ``treat_as_coeffs``."""
        return tuple(self.config.coeff_names) if self.config.treat_as_coeffs else ()

    def set_timestep(self, dt):
        """Use the time step actually taken (dt_type: cfl) for the rates and the caps.

        The rates-mode ``rate_scale`` does not follow: it is part of the network's definition (its outputs
        are rates in units of rate_scale), fixed when the network was built, so that a weights file means
        the same rates whatever step a later run takes.

        Args:
            dt: the time step (a positive float).
        """
        super().set_timestep(dt)

    def make_network(self):
        """The network of the three rates."""
        from .ml.rates import physics_network
        return physics_network(self.config.mode, hidden=self.config.hidden, activation=self.config.activation,
                               features=self.config.features)

    def output_functions(self):
        """{name: function} of the network's outputs as pointwise JAX functions, one operator each: the three rates."""
        from .ml.rates import RATE_NAMES
        return dict(zip(RATE_NAMES, self.rate_functions()))

    def rate_functions(self):
        """The three rates as pointwise JAX functions r_k(z, theta) (dimswe.ml.rates.PhysicsRate), in RATE_NAMES order.

        The model's operators and the offline fit (workflows/pretrain_nn.py) both use these, so a fit always has
        the features and scales of the model it is for.
        """
        from .ml.rates import RATE_NAMES, PhysicsRate
        return [PhysicsRate(self.network, k, self.config.mode, self.rate_scale, self.q0, self.H0, self.g,
                            feature_set=self.config.features) for k in range(len(RATE_NAMES))]

    def get_network_weights(self):
        """The network's weights."""
        return [('weights', self.weights)]

    def save_weights(self, path):
        """Save the current weights with the network configuration (dimswe.ml.networks.save_params)."""
        from .ml.networks import save_params
        from .ml.weights import get_weights
        save_params(path, self.network, get_weights(self.weights))

    # --- rates and sources ----------------------------------------------------------------

    def analytic_rates(self, xvars, coeff):
        """Condensation and evaporation rates of one ``threewayphysics`` Newton step (before the caps).

        Returns (C, E, varpi, q_sat, theta), C and E per unit mass and time: ``γ (q_v − q_sat)_+/dt`` and
        ``γ (q_sat − q_v)_+/dt``, so ``C − E`` is the first Newton step of the saturation adjustment.
        """
        entropy, h, varpi, theta, qv, qc, _ = self.thermo_state(xvars, coeff)
        q_sat = entropy.qsat(theta, varpi)
        gamma = saturation_adjustment_gamma(entropy, theta, varpi)
        condensation = ufl.max_value(0.0, gamma * (qv - q_sat) / self.dt)
        evaporation = ufl.max_value(0.0, gamma * (q_sat - qv) / self.dt)
        return condensation, evaporation, varpi, q_sat, theta

    def rates(self, xvars, coeff):
        """Return the capped rates (C, E, A) and the heating factor L/B_S as UFL expressions.

        Residual mode: the analytic rates times exp(N_k); rates mode: the network rates. Caps:
        ``C <= max(0, qv/dt)``, ``E <= C + qc/dt``, then autoconversion from the cloud left after the phase
        change, ``q_c⁺ = q_c + dt (C − E) >= 0``: residual mode ``k_r (q_c⁺ − q_p)_+ exp(N_A)``, capped by
        ``q_c⁺/dt``. With a zero last layer this is ``threewayphysics`` with ``newton_iterations: 1``.
        """
        h = xvars['h']
        qv, qc, qr = xvars['Qv'] / h, xvars['Qc'] / h, xvars['Qr'] / h
        condensation, evaporation, varpi, q_sat, theta = self.analytic_rates(xvars, coeff)
        b = self.hamiltonian.bottom_topography
        outputs = [operator(qv, qc, qr, theta, h, q_sat, b, self.weights) for operator in self.rate_operators]
        if self.config.mode == 'residual':
            C, E = condensation * exp(outputs[0]), evaporation * exp(outputs[1])
        else:
            C, E, A = outputs
        # one Euler step keeps qv >= 0 and qc >= 0: evaporation takes at most the cloud present plus the
        # cloud condensed in the step, so the net rate is max(C - E, -qc/dt), the cap of the adjustment
        # (threewayphysics: ε = max(ε, -q_c))
        C = ufl.min_value(C, ufl.max_value(0.0, qv / self.dt))
        E = ufl.min_value(E, C + qc / self.dt)
        qc_adjusted = qc + self.dt * (C - E)
        if self.config.mode == 'residual':
            k_r, q_p = self._coefficient('k_r', coeff), self._coefficient('q_p', coeff)
            A = k_r * ufl.max_value(0.0, qc_adjusted - q_p) * exp(outputs[2])
        A = ufl.min_value(A, ufl.max_value(0.0, qc_adjusted / self.dt))
        heating = self.thermodynamics.latent_energy(coeff) / varpi
        return C, E, A, heating

    def rhs(self, xvars, t, coeff, xhats):
        """The moist-physics sources with the learned rates.

        Sv = E - C, Sc = C - E - A, Sr = A and the S source h (L/B_S)(E - C), or in entropy form the Eta source
        h [η(θ + dt (L/ϖ) Sv, q_v + dt Sv) − η(θ, q_v)]/dt, as one integrand on the point-space measure (negated,
        as in ThreeWayPhysics).
        """
        h = xvars['h']
        C, E, A, heating = self.rates(xvars, coeff)
        Sv = E - C
        Sr = A
        Sc = C - E - A
        # the increment of one step, dq_v = dt Sv and dθ = dt (L/ϖ) Sv, as ThreeWayPhysics turns it into the S or
        # Eta source
        entropy, _, _, theta, qv, _, _ = self.thermo_state(xvars, coeff)
        thermo = self.thermo_source(xvars, coeff, self.dt * heating * Sv, self.dt * Sv, entropy, h, theta,
                                    qv) / self.dt
        integrand = (inner(xhats['Qv'], h * Sv) + inner(xhats['Qr'], h * Sr) + inner(xhats['Qc'], h * Sc)
                     + inner(xhats[self.thermo_variable], thermo))
        return -integrand * self.physics_dx
