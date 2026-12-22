"""Thermal shallow-water Hamiltonians with a learned potential or internal energy (plans/jax-nn-plan.md section 4).

``NeuralThermalShallowWater_Hamiltonian_CF`` and ``_LP`` subclass the analytic CF and LP
Hamiltonians, reusing their variable sets, aux variables, spaces and topography. They are selected
with ``model.hamiltonian: tswe-nn`` (or ``mtswe-nn``) in a metriplectic model, configured by a
``neural_hamiltonian`` block.

Only the potential or the internal energy is learned, never the kinetic energy. With the
analytic density ``K + hS/2 + S b`` (``K = h|v|^2/2`` for CF, ``|m|^2/(2h)`` for LP):

- ``energy_part: internal``: the network replaces hS/2; S b stays analytic;
- ``energy_part: potential``: the network replaces hS/2 + S b, with b a fixed input feature.

The learned density e_theta (dimswe.ml.energies) depends on h and S (and b) only, so dH/dv = h v
(CF) and dH/dm = m/h (LP) are exactly analytic; only B_h and B_S get learned parts,
dE/dh and dE/dS, which are feature derivatives of the same pointwise function.

Architectures:

- ``residual`` (default): analytic part + eps * e_theta, with e_theta starting at zero (a zero
  last layer), so the model starts exactly at the analytic one. eps is ``residual_scale``, an
  optimizable coefficient with ``treat_as_coeffs``.
- ``mlp``: e_theta is the whole learned part.
- ``icnn``: like mlp, with e_theta convex in (h, S).

Measures: the learned terms are evaluated at the quadrature points of a point space (the
physics measure dx_P, as for ThreeWayPhysics) and integrated with dx_P, both in the energy and in
the projections of B_h and B_S, while the analytic terms keep spaces.dx. So the projected B is the
exact discrete variational derivative of the discrete energy, and the brackets conserve it.

On CF/LP the functional derivatives are projected (aux B_h, B_S). On the H1 model (advdens-cf-h1, plan
``metriplectic-moist-tswe-plan.md`` section 8.2), which takes gradients of pointwise B expressions, the
analytic parts stay pointwise and only the learned parts are projected into the CG spaces of h and S
(``LearnedDerivativeProjections``: aux ``dB_h``, ``dB_S``). For CG states this projection paired with a CG
direction is exactly the derivative of the discrete learned energy, so H1 keeps its energy behaviour.

Configuration parsing has no JAX dependency; building a Hamiltonian needs Firedrake main
(dimswe.ml.compat), and fails with IncompatibleFiredrakeError elsewhere.
"""

import dataclasses

import numpy as np
from firedrake import FunctionSpace, inner

from .hamiltonians import (ThermalShallowWater_Hamiltonian_CF, ThermalShallowWater_Hamiltonian_LP,
                           ThermalShallowWaterEntropy_Hamiltonian_CF, ThermalShallowWaterEntropy_Hamiltonian_LP)

BLOCK_NAME = 'neural_hamiltonian'
ENERGY_PARTS = ('internal', 'potential', 'equation_of_state')
#: energy parts by thermodynamic form ('S': buoyancy, 'Eta': entropy; plan metriplectic-moist-tswe-plan.md 8.1)
FORM_ENERGY_PARTS = {'S': ('internal', 'potential'), 'Eta': ('equation_of_state', 'potential')}
DEFAULT_ENERGY_PART = {'S': 'internal', 'Eta': 'equation_of_state'}
ARCHITECTURES = ('residual', 'mlp', 'icnn')


@dataclasses.dataclass(frozen=True)
class NeuralHamiltonianConfig:
    """The parsed ``neural_hamiltonian`` block.

    Attributes:
        energy_part: buoyancy form: 'internal' (learn hS/2) or 'potential' (learn hS/2 + S b); entropy form:
            'equation_of_state' (learn the buoyancy ϑ(η, q_v) in ϖ h ϑ) or 'potential' (learn ϖ h ϑ).
        thermo_variable: the model's form, 'S' (buoyancy) or 'Eta' (entropy).
        architecture: 'residual', 'mlp' or 'icnn'.
        hidden: hidden-layer widths.
        activation: MLP activation (see dimswe.ml.networks.ACTIVATIONS).
        seed: seed of the weight initialization (when weights_file is None).
        residual_scale: eps of the residual architecture.
        weights_file: .npz written by dimswe.ml.networks.save_params, or None.
        treat_as_coeffs: residual_scale is an optimizable coefficient (residual architecture).
        quadrature_degree: degree of the point space (None: as ThreeWayPhysics).
        reference_depth: H0 of the features and the energy scale.
        reference_buoyancy: g of the features and the energy scale.
        feature_scale: spread of the normalized features.
        reference_entropy: η_s of the entropy-form features (None: g/α of the DIMSWE entropy, c of the ideal gas).
        reference_moisture: q0 of the entropy-form features (None: the initial condition's q0).
    """

    energy_part: str = 'internal'
    thermo_variable: str = 'S'
    architecture: str = 'residual'
    hidden: tuple = (32, 32)
    activation: str = 'tanh'
    seed: int = 0
    residual_scale: float = 1.0e-2
    weights_file: str = None
    treat_as_coeffs: bool = True
    quadrature_degree: int = None
    reference_depth: float = None
    reference_buoyancy: float = None
    feature_scale: float = 0.1
    reference_entropy: float = None
    reference_moisture: float = None

    @property
    def entropy_form(self):
        """True in entropy form (model.thermo_variable: entropy)."""
        return self.thermo_variable == 'Eta'

    @property
    def is_residual(self):
        """True for the residual architecture (analytic part plus a scaled correction)."""
        return self.architecture == 'residual'

    @property
    def learns_topography(self):
        """True if the network replaces the topographic potential (and takes b as input): energy_part potential."""
        return self.energy_part == 'potential'

    @property
    def has_coeff(self):
        """True if residual_scale is an optimizable coefficient."""
        return self.is_residual and self.treat_as_coeffs


_FIELDS = tuple(field.name for field in dataclasses.fields(NeuralHamiltonianConfig) if field.name != 'thermo_variable')


def parse_neural_hamiltonian_config(parameters, initcond=None, thermo_variable=None):
    """Parse and check the ``neural_hamiltonian`` block of a configuration.

    reference_depth and reference_buoyancy default to the initial condition's H0 and g when it
    has them (as DoubleVortex does); otherwise they must be given. The energy parts depend on the
    thermodynamic form: ``internal`` (default) and ``potential`` in buoyancy form, ``equation_of_state``
    (default) and ``potential`` in entropy form (``internal`` would mix a learned temperature with an
    analytic topographic term).

    Args:
        parameters: the nested configuration dict.
        initcond: the initial-condition object, for the reference scales.
        thermo_variable: 'S' or 'Eta' (None: from model.thermo_variable).

    Returns:
        NeuralHamiltonianConfig.

    Raises:
        ValueError: missing block, unknown keys (the learned energy takes no velocity or momentum
            features, so there is no feature option), or invalid values.
    """
    if BLOCK_NAME not in parameters:
        raise ValueError("model.hamiltonian tswe-nn/mtswe-nn needs a '" + BLOCK_NAME + "' block")
    block = dict(parameters[BLOCK_NAME] or {})
    unknown = sorted(set(block) - set(_FIELDS))
    if unknown:
        raise ValueError("unknown " + BLOCK_NAME + " keys " + str(unknown) + "; allowed: " + str(list(_FIELDS))
                         + ". The learned energy depends on h and S (and b for energy_part potential) only; "
                         "the kinetic energy is never learned.")
    if thermo_variable is None:
        from .moist_thermodynamics import thermo_variable_name
        thermo_variable = thermo_variable_name(parameters)
    block['thermo_variable'] = thermo_variable
    allowed = FORM_ENERGY_PARTS[thermo_variable]
    block.setdefault('energy_part', DEFAULT_ENERGY_PART[thermo_variable])
    if block['energy_part'] not in allowed:
        if block['energy_part'] in ENERGY_PARTS:
            form = 'entropy' if thermo_variable == 'Eta' else 'buoyancy'
            raise ValueError(BLOCK_NAME + ".energy_part " + block['energy_part'] + " is not available in " + form
                             + " form (model.thermo_variable; equation_of_state is the entropy form on CF/LP); use one "
                             "of " + str(allowed))
        raise ValueError(BLOCK_NAME + ".energy_part must be one of " + str(allowed) + ", got "
                         + repr(block.get('energy_part')))
    if block.get('architecture', 'residual') not in ARCHITECTURES:
        raise ValueError(BLOCK_NAME + ".architecture must be one of " + str(ARCHITECTURES) + ", got "
                         + repr(block.get('architecture')))
    for name, attribute in (('reference_depth', 'H0'), ('reference_buoyancy', 'g')):
        if block.get(name) is None:
            if initcond is None or not hasattr(initcond, attribute):
                raise ValueError(BLOCK_NAME + "." + name + " is needed (the initial condition has no " + attribute + ")")
            block[name] = getattr(initcond, attribute)
        block[name] = float(block[name])
        if block[name] <= 0:
            raise ValueError(BLOCK_NAME + "." + name + " must be positive")
    if 'hidden' in block:
        block['hidden'] = tuple(int(width) for width in block['hidden'])
        if not block['hidden'] or min(block['hidden']) < 1:
            raise ValueError(BLOCK_NAME + ".hidden must be a nonempty list of positive widths")
    for name, kind in (('seed', int), ('residual_scale', float), ('feature_scale', float), ('treat_as_coeffs', bool)):
        if name in block:
            block[name] = kind(block[name])
    if block.get('feature_scale', 0.1) <= 0:
        raise ValueError(BLOCK_NAME + ".feature_scale must be positive")
    if block.get('quadrature_degree') is not None:
        block['quadrature_degree'] = int(block['quadrature_degree'])
    for name in ('reference_entropy', 'reference_moisture'):
        if block.get(name) is not None:
            block[name] = float(block[name])
            if block[name] <= 0:
                raise ValueError(BLOCK_NAME + "." + name + " must be positive")
    return NeuralHamiltonianConfig(**block)


H1_AUX_NAMES = ('dB_h', 'dB_S')


class LearnedDerivativeProjections:
    """The H1 aux of a learned Hamiltonian: CG projections of the learned parts of B_h and B_S.

    ``(q, dB_a)_dx = (q, eps de/da)_dxP`` for every q in the space of ``a`` (``a = h, S``), with dx the
    model's measure (diagonal with ``lump_mass``) and dx_P the learned energy's point-space measure. It has
    the functional interface the dynamics and the statistics use for projected derivatives
    (``get_aux_vars_list``, ``get_spacelist``, ``compute_dfdx_expressions``).

    Args:
        hamiltonian: the learned Hamiltonian (its ``learned_derivatives`` and variable set).
    """

    name = BLOCK_NAME

    def __init__(self, hamiltonian):
        """Keep the Hamiltonian whose learned parts are projected."""
        self.hamiltonian = hamiltonian

    def get_aux_vars_list(self):
        """['dB_h', 'dB_S']."""
        return list(H1_AUX_NAMES)

    def get_spacelist(self):
        """The spaces of h and S (CG on H1), in the order of get_aux_vars_list."""
        vars = self.hamiltonian.vars
        spaces = dict(zip(vars.get_varlist(), vars.get_spacelist()))
        return [spaces['h'], spaces['S']]

    def compute_dfdx_expressions(self, xvars, t, coeff, xhats, expressions):
        """The projection equations of dB_h and dB_S (lhs on dx, rhs on the point-space measure)."""
        dx, dxP = self.hamiltonian.spaces.dx, self.hamiltonian.point_space.measure
        learned = dict(zip(H1_AUX_NAMES, self.hamiltonian.learned_derivatives(xvars, coeff)))
        for name in H1_AUX_NAMES:
            expressions[name] = [inner(xhats[name], xvars[name]) * dx, inner(xhats[name], learned[name]) * dxP]


class _NeuralThermalShallowWaterHamiltonian:
    """Learned potential/internal energy shared by the CF and LP Hamiltonians (a mixin).

    Subclasses define the analytic kinetic parts: ``_kinetic_density(state)`` and
    ``_kinetic_derivatives(state)``, returning (flux name, flux expression, kinetic part of B_h).
    """

    def _setup_learned_energy(self, parameters, initcond, h1=False):
        """Parse the configuration and, with spaces, build the network, weights and point space.

        With h1 (the advdens-cf-h1 model) the learned parts of B_h, B_S are the aux dB_h, dB_S of
        ``h1_derivatives`` and the raw derivatives add them to the pointwise analytic parts.
        """
        self.name = BLOCK_NAME
        self.config = parse_neural_hamiltonian_config(parameters, initcond)
        self.h1_derivatives = LearnedDerivativeProjections(self) if h1 else None
        if self.spaces is None:
            return
        from .ml.compat import check_learned_components_support
        check_learned_components_support()
        from .ml.energies import LearnedEnergyDensity, energy_network
        from .ml.kernels import PointwiseKernels
        from .ml.networks import load_params
        from .ml.point_spaces import get_point_space
        from .ml.pointwise_operator import operator_factory
        from .ml.weights import set_weights, weights_function

        config = self.config
        network, affine = energy_network(config.architecture, config.learns_topography, hidden=config.hidden,
                                         activation=config.activation, feature_scale=config.feature_scale)
        self.network = network
        self.density = LearnedEnergyDensity(network, config.reference_depth, config.reference_buoyancy,
                                            affine_features=affine)
        mesh = self.spaces.mesh
        self.weights = weights_function(mesh, network.n_params, name=BLOCK_NAME + '_weights')
        if config.weights_file is not None:
            set_weights(self.weights, load_params(config.weights_file, network))
        else:
            set_weights(self.weights, network.init_params(config.seed))
        lump_mass = parameters['spatial-discretization'].get('lump_mass', False)
        self.point_space = get_point_space(self.spaces, lump_mass, config.quadrature_degree)
        # one set of kernels: the energy, and its h and S derivatives as feature derivatives of it,
        # so the chain rule through the energy operator gives exactly the B operators
        kernels = PointwiseKernels(self.density, self.density.n_features, (), 'learned_energy')
        self._energy_operator = operator_factory(kernels, self.point_space)
        self._dh_operator = operator_factory(kernels.feature_derivative(0), self.point_space)
        self._dS_operator = operator_factory(kernels.feature_derivative(1), self.point_space)
        self.scale_space = FunctionSpace(mesh, 'R', 0) if config.has_coeff else None

    # --- parameters -----------------------------------------------------------------------

    def has_coeff(self):
        """True if residual_scale is an optimizable coefficient."""
        return self.config.has_coeff

    def get_coeff(self):
        """[['residual_scale', R space]] when it is a coefficient, else []."""
        return [['residual_scale', self.scale_space]] if self.has_coeff() else []

    def set_coeffs(self, parameters, coeff):
        """Assign residual_scale from the neural_hamiltonian block (or its default)."""
        if self.has_coeff():
            coeff['residual_scale'].assign(float(parameters.get('residual_scale', self.config.residual_scale)))

    def get_coeff_bounds(self):
        """residual_scale is unbounded (the network's sign is arbitrary)."""
        if not self.has_coeff():
            return np.array([]), np.array([])
        return np.array([-np.inf]), np.array([np.inf])

    def get_coeff_scaling_factors(self):
        """The absolute value of the configured residual_scale (1 if it is zero)."""
        if not self.has_coeff():
            return np.array([])
        return np.array([abs(self.config.residual_scale) or 1.0])

    def get_network_weights(self):
        """The energy network's weights."""
        return [('weights', self.weights)]

    def save_weights(self, path):
        """Save the current weights with the network configuration (dimswe.ml.networks.save_params)."""
        from .ml.networks import save_params
        from .ml.weights import get_weights
        save_params(path, self.network, get_weights(self.weights))

    # --- the learned part -----------------------------------------------------------------

    def _features(self, state):
        """The feature operands (h, S[, b]) of the learned operators."""
        features = (state['h'], state['S'])
        if self.config.learns_topography:
            features = features + (self.bottom_topography,)
        return features

    def _scale(self, coeff):
        """eps for the residual architecture (the coefficient, or the configured value), else 1."""
        if not self.config.is_residual:
            return 1.0
        if self.config.treat_as_coeffs and coeff is not None:
            return coeff['residual_scale']
        return self.config.residual_scale

    def learned_density(self, state, coeff):
        """The learned energy density term, eps * e_theta (an operator on the point space)."""
        return self._scale(coeff) * self._energy_operator(*self._features(state), self.weights)

    def learned_derivatives(self, state, coeff):
        """The learned parts of (B_h, B_S): eps * de/dh and eps * de/dS (point-space operators)."""
        operands = self._features(state) + (self.weights,)
        scale = self._scale(coeff)
        return scale * self._dh_operator(*operands), scale * self._dS_operator(*operands)

    # --- the analytic part of the modelled energy -----------------------------------------

    def _analytic_modelled_density(self, h, S):
        """The analytic part of the modelled energy (hS/2, + S b for potential) kept by residual, else None."""
        if not self.config.is_residual:
            return None
        density = inner(h, S) / 2.
        if self.config.learns_topography:
            density = density + inner(S, self.bottom_topography)
        return density

    def _analytic_potential_density(self, h, S):
        """All analytic potential terms: the kept modelled part and, for internal, S b."""
        density = self._analytic_modelled_density(h, S)
        if not self.config.learns_topography:
            topographic = inner(S, self.bottom_topography)
            density = topographic if density is None else density + topographic
        return density

    def _analytic_potential_derivatives(self, h, S):
        """Analytic potential parts of (B_h, B_S); either may be None (no analytic term)."""
        B_h = S / 2. if self.config.is_residual else None
        B_S = h / 2. if self.config.is_residual else None
        if self.config.is_residual or not self.config.learns_topography:
            B_S = self.bottom_topography if B_S is None else B_S + self.bottom_topography
        return B_h, B_S

    # --- Hamiltonian interface ------------------------------------------------------------

    def compute_total_energy(self, state, coeff=None):
        """Not available as one density: the learned part lives on another measure (use total_energy_form)."""
        raise NotImplementedError("the learned Hamiltonian's energy has parts on two measures; use total_energy_form")

    def total_energy_form(self, state, coeff, dx):
        """Total energy: analytic kinetic, potential and latent terms on dx plus the learned term on dx_P."""
        density = self._kinetic_density(state) + self.latent_energy_density(state, coeff)
        analytic = self._analytic_potential_density(state['h'], state['S'])
        if analytic is not None:
            density = density + analytic
        return density * dx + self.learned_density(state, coeff) * self.point_space.measure

    def energy_statistic_names(self):
        """The modelled energy part as an extra statistic ('internal_energy' or 'potential_energy')."""
        return [self.config.energy_part + '_energy']

    def energy_statistic_forms(self, state, coeff, dx):
        """The modelled energy part (analytic part kept by residual plus the learned term) as a 0-form."""
        form = self.learned_density(state, coeff) * self.point_space.measure
        analytic = self._analytic_modelled_density(state['h'], state['S'])
        if analytic is not None:
            form = analytic * dx + form
        return {self.config.energy_part + '_energy': form}

    def compute_dfdx_expressions(self, xvars, t, coeff, xhats, expressions):
        """Projections of the flux and of B_h, B_S, with the learned terms on dx_P.

        For a test function q of the B_h space, the rhs is
        (q, kinetic part + analytic potential part)_dx + (q, eps de/dh)_dx_P = dH[q] in the h
        direction, so the projected B_h is the discrete variational derivative (same for B_S).
        """
        dx, dxP = self.spaces.dx, self.point_space.measure
        h, S = xvars['h'], xvars['S']
        flux_name, flux, B_h_kinetic = self._kinetic_derivatives(xvars)
        B_h_analytic, B_S_analytic = self._analytic_potential_derivatives(h, S)
        B_h_learned, B_S_learned = self.learned_derivatives(xvars, coeff)
        if B_h_analytic is not None:
            B_h_kinetic = B_h_kinetic + B_h_analytic
        flux_hat, B_h_hat, B_S_hat = xhats[flux_name], xhats['B_h'], xhats['B_S']
        B_h_rhs = inner(B_h_hat, B_h_kinetic) * dx + inner(B_h_hat, B_h_learned) * dxP
        B_S_rhs = inner(B_S_hat, B_S_learned) * dxP
        if B_S_analytic is not None:
            B_S_rhs = inner(B_S_hat, B_S_analytic) * dx + B_S_rhs
        expressions[flux_name] = [inner(flux_hat, xvars[flux_name]) * dx, inner(flux_hat, flux) * dx]
        expressions['B_h'] = [inner(B_h_hat, xvars['B_h']) * dx, B_h_rhs]
        expressions['B_S'] = [inner(B_S_hat, xvars['B_S']) * dx, B_S_rhs]

    def compute_raw_dfdx_expressions(self, xvars, t, coeff, expressions):
        """Store the raw flux (CF ``F = h v``) or velocity (LP ``u = m / h``), and on H1 also B_h, B_S.

        The kinetic energy is never learned, so the momentum derivative is the analytic one and
        is available pointwise; the natural boundary conditions of dimswe.metriplectic_bcs read
        only this entry. On CF/LP ``B_h`` and ``B_S`` are not stored: their learned parts live at
        quadrature points and exist only as projections (compute_dfdx_expressions), so a caller
        that needs raw density derivatives gets a KeyError for them. On H1 they are the pointwise
        analytic parts plus the projected learned parts, the aux ``dB_h``, ``dB_S`` (read from xvars).
        """
        flux_name, flux, B_h_kinetic = self._kinetic_derivatives(xvars)
        expressions[flux_name] = flux
        if self.h1_derivatives is None:
            return
        B_h_analytic, _ = self._analytic_potential_derivatives(xvars['h'], xvars['S'])
        B_h = B_h_kinetic + xvars['dB_h']
        expressions['B_h'] = B_h if B_h_analytic is None else B_h + B_h_analytic
        expressions['B_S'] = self.raw_B_S(xvars)

    def raw_B_S(self, xvars):
        """On H1, the discrete ``B_S``: its pointwise analytic part plus the projected learned part ``dB_S``.

        Both lie in the S space (CG): ``h/2 + b`` (residual), ``b`` (internal) or 0 (potential), plus dB_S.
        This is the energy derivative the H1 moist physics heats with.
        """
        _, B_S_analytic = self._analytic_potential_derivatives(xvars['h'], xvars['S'])
        return xvars['dB_S'] if B_S_analytic is None else B_S_analytic + xvars['dB_S']


class NeuralThermalShallowWater_Hamiltonian_CF(_NeuralThermalShallowWaterHamiltonian, ThermalShallowWater_Hamiltonian_CF):
    """Curl-form TSWE Hamiltonian with a learned potential or internal energy.

    Kinetic energy ``h|v|^2/2`` with ``F = h v`` and the kinetic part ``|v|^2/2`` of B_h, all analytic.

    Args:
        vars: CF variable set.
        spaces: the DIMSWE spaces (or None during symbolic tracing).
        parameters: the configuration (reads 'neural_hamiltonian' and 'spatial-discretization').
        initcond: initial-condition object (default reference scales).
        h1: build it for the H1 model (advdens-cf-h1): learned parts of B_h, B_S as CG aux dB_h, dB_S.
    """

    def __init__(self, vars, spaces, parameters, initcond=None, h1=False):
        """Build the analytic CF Hamiltonian, then the learned energy."""
        ThermalShallowWater_Hamiltonian_CF.__init__(self, vars, spaces)
        self._setup_learned_energy(parameters, initcond, h1=h1)

    def _kinetic_density(self, state):
        """The kinetic energy density ``h|v|^2/2``."""
        return state['h'] * inner(state['v'], state['v']) / 2.

    def _kinetic_derivatives(self, state):
        """The flux and kinetic part of B_h: ``('F', h v, |v|^2/2)``."""
        v = state['v']
        return 'F', state['h'] * v, inner(v, v) / 2.


class NeuralThermalShallowWater_Hamiltonian_LP(_NeuralThermalShallowWaterHamiltonian, ThermalShallowWater_Hamiltonian_LP):
    """Lie-Poisson TSWE Hamiltonian with a learned potential or internal energy.

    Kinetic energy ``|m|^2/(2h)`` with ``u = m/h`` and the kinetic part ``-|m|^2/(2h^2)`` of B_h, all analytic.

    Args:
        vars: LP variable set.
        spaces: the DIMSWE spaces (or None during symbolic tracing).
        parameters: the configuration (reads 'neural_hamiltonian' and 'spatial-discretization').
        initcond: initial-condition object (default reference scales).
    """

    def __init__(self, vars, spaces, parameters, initcond=None):
        """Build the analytic LP Hamiltonian, then the learned energy."""
        ThermalShallowWater_Hamiltonian_LP.__init__(self, vars, spaces)
        self._setup_learned_energy(parameters, initcond)

    def _kinetic_density(self, state):
        """The kinetic energy density ``|m|^2/(2h)``."""
        return inner(state['m'], state['m']) / (2. * state['h'])

    def _kinetic_derivatives(self, state):
        """The velocity and kinetic part of B_h: ``('u', m/h, -|m|^2/(2h^2))``."""
        m, h = state['m'], state['h']
        return 'u', m / h, -inner(m, m) / (2. * inner(h, h))


# --- entropy form (CF, LP; plan metriplectic-moist-tswe-plan.md section 8.1) ----------------------

ENTROPY_DERIVATIVES = ('B_h', 'B_Eta', 'B_Qv')


def entropy_reference_scale(thermodynamics):
    """η_s of the entropy-form features: ``c g/α`` (the DIMSWE entropy's supremum of η_d) or ``c`` (ideal gas)."""
    entropy = thermodynamics.entropy
    scale = getattr(entropy, 'max_dry_entropy', None)
    return float(scale) if scale is not None else float(entropy.c)


class _NeuralThermalShallowWaterEntropyHamiltonian(_NeuralThermalShallowWaterHamiltonian):
    """Learned thermodynamic energy in entropy form, shared by CF and LP (a mixin before the analytic class).

    The energy is kinetic + ``ϖ h ϑ`` + latent, with ``ϖ = h/2 + b``; the network (dimswe.ml.energies,
    ``LearnedEntropyEnergyDensity``) replaces or corrects the thermodynamic part ``ϖ h ϑ(Eta/h, Qv/h)``:

    - ``equation_of_state`` (default): the buoyancy ``ϑ`` is learned with Ripa's structure kept, ``ε ϖ h g N(η, q_v)``;
    - ``potential``: the whole ``ϖ h ϑ``, as ``ε g H0² N(h, η, q_v[, b])``.

    ``residual`` keeps the analytic ``ϖ h ϑ`` and adds the correction; ``mlp``/``icnn`` replace it. The kinetic and
    latent (``−L Q_v``) energies stay analytic. The learned parts of ``B_h``, ``B_Eta`` and (moist) ``B_Qv`` are
    feature derivatives of the one density, projected on the point-space measure, so the projected derivatives are
    the discrete variational derivatives of the discrete energy, as in buoyancy form. Learning ``H`` in entropy form
    learns the temperature ``T = B_Eta`` and the vapour potential ``μ_v = B_Qv``, hence the saturation curve that
    ``threewaymetric`` relaxes to.
    """

    def _setup_learned_energy(self, parameters, initcond, h1=False):
        """Parse the configuration (entropy form) and, with spaces, build the network, weights and operators."""
        self.name = BLOCK_NAME
        self.config = parse_neural_hamiltonian_config(parameters, initcond, thermo_variable='Eta')
        self.h1_derivatives = None
        if self.spaces is None:
            return
        from .ml.compat import check_learned_components_support
        check_learned_components_support()
        from .ml.energies import LearnedEntropyEnergyDensity, entropy_energy_network
        from .ml.kernels import PointwiseKernels
        from .ml.networks import load_params
        from .ml.point_spaces import get_point_space
        from .ml.pointwise_operator import operator_factory
        from .ml.weights import set_weights, weights_function

        config = self.config
        thermodynamics = self.thermodynamics
        moist = bool(thermodynamics.moist)
        moisture = config.reference_moisture or (float(thermodynamics.q0) if moist else None)
        network, affine = entropy_energy_network(config.architecture, config.energy_part, moist,
                                                 with_topography=config.learns_topography, hidden=config.hidden,
                                                 activation=config.activation, feature_scale=config.feature_scale)
        self.network = network
        self.density = LearnedEntropyEnergyDensity(network, config.energy_part, config.reference_depth,
                                                   config.reference_buoyancy,
                                                   config.reference_entropy or entropy_reference_scale(thermodynamics),
                                                   moisture_scale=moisture if moist else None,
                                                   with_topography=config.learns_topography, affine_features=affine)
        mesh = self.spaces.mesh
        self.weights = weights_function(mesh, network.n_params, name=BLOCK_NAME + '_weights')
        if config.weights_file is not None:
            set_weights(self.weights, load_params(config.weights_file, network))
        else:
            set_weights(self.weights, network.init_params(config.seed))
        lump_mass = parameters['spatial-discretization'].get('lump_mass', False)
        self.point_space = get_point_space(self.spaces, lump_mass, config.quadrature_degree)
        kernels = PointwiseKernels(self.density, self.density.n_features, (), 'learned_entropy_energy')
        self._energy_operator = operator_factory(kernels, self.point_space)
        # B_h, B_Eta[, B_Qv]: derivatives with respect to the operands h, Eta[, Qv] (the first ones)
        names = ENTROPY_DERIVATIVES[:2 + int(moist)]
        self._derivative_operators = {name: operator_factory(kernels.feature_derivative(k), self.point_space)
                                      for k, name in enumerate(names)}
        self.scale_space = FunctionSpace(mesh, 'R', 0) if config.has_coeff else None

    # --- the learned part -----------------------------------------------------------------

    def _features(self, state):
        """The operands (h, Eta[, Qv][, b]) of the learned operators."""
        operands = {'h': state['h'], 'Eta': state['Eta'], 'Qv': state.get('Qv'), 'b': self.bottom_topography}
        return tuple(operands[name] for name in self.density.operand_names)

    def learned_derivatives(self, state, coeff):
        """The learned parts {B_h, B_Eta[, B_Qv]}: eps times the operand derivatives (point-space operators)."""
        operands = self._features(state) + (self.weights,)
        scale = self._scale(coeff)
        return {name: scale * operator(*operands) for name, operator in self._derivative_operators.items()}

    # --- the analytic part ----------------------------------------------------------------

    def _analytic_thermo(self, state, coeff):
        """The analytic thermodynamic energy ϖ h ϑ and its derivatives {B_h, B_Eta[, B_Qv]} (residual only), else None.

        From ThermalShallowWaterEntropy_Hamiltonian_Mixin: ``B_h = (h + b) θ − T η (+ T η_qv q_v)``, ``B_Eta = T``,
        ``B_Qv = −T η_qv`` (without the latent part).
        """
        if not self.config.is_residual:
            return None, None
        entropy, h, varpi, eta, qv, theta = self._thermo_state(state, coeff)
        T = entropy.temperature(varpi, theta)
        derivatives = {'B_h': (h + self.bottom_topography) * theta - T * eta, 'B_Eta': T}
        if entropy.moist:
            eta_qv = entropy.eta_q('Qv', qv)
            derivatives['B_h'] = derivatives['B_h'] + T * eta_qv * qv
            derivatives['B_Qv'] = -T * eta_qv
        return varpi * h * theta, derivatives

    def _analytic_modelled_density(self, h, S):
        """Not used in entropy form (see _analytic_thermo)."""
        raise NotImplementedError

    # --- Hamiltonian interface ------------------------------------------------------------

    def total_energy_form(self, state, coeff, dx):
        """Kinetic, latent and (residual) analytic ϖ h ϑ on dx, plus the learned term on dx_P."""
        density = self._kinetic_density(state) + self.latent_energy_density(state, coeff)
        analytic, _ = self._analytic_thermo(state, coeff)
        if analytic is not None:
            density = density + analytic
        return density * dx + self.learned_density(state, coeff) * self.point_space.measure

    def energy_statistic_names(self):
        """The modelled thermodynamic energy ϖ h ϑ (internal and topographic) as 'potential_energy'."""
        return ['potential_energy']

    def energy_statistic_forms(self, state, coeff, dx):
        """The modelled energy (analytic ϖ h ϑ kept by residual plus the learned term) as a 0-form."""
        form = self.learned_density(state, coeff) * self.point_space.measure
        analytic, _ = self._analytic_thermo(state, coeff)
        if analytic is not None:
            form = analytic * dx + form
        return {'potential_energy': form}

    def compute_dfdx_expressions(self, xvars, t, coeff, xhats, expressions):
        """Projections of the flux and of B_h, B_Eta[, B_Qv], with the learned terms on dx_P.

        For a test function q of the B_a space, the rhs is (q, analytic part)_dx + (q, eps de/da)_dx_P = dH[q] in
        the direction of a, so each projected B is the discrete variational derivative. B_Qv has the latent part
        −L (analytic) in every architecture.
        """
        dx, dxP = self.spaces.dx, self.point_space.measure
        flux_name, flux, B_h_kinetic = self._kinetic_derivatives(xvars)
        _, analytic = self._analytic_thermo(xvars, coeff)
        analytic = dict(analytic or {})
        analytic['B_h'] = B_h_kinetic + analytic['B_h'] if 'B_h' in analytic else B_h_kinetic
        if 'B_Qv' in self._derivative_operators:
            latent = -self.thermodynamics.latent_energy(coeff)
            analytic['B_Qv'] = latent + analytic['B_Qv'] if 'B_Qv' in analytic else latent
        learned = self.learned_derivatives(xvars, coeff)
        expressions[flux_name] = [inner(xhats[flux_name], xvars[flux_name]) * dx, inner(xhats[flux_name], flux) * dx]
        for name, learned_part in learned.items():
            rhs = inner(xhats[name], learned_part) * dxP
            if name in analytic:
                rhs = inner(xhats[name], analytic[name]) * dx + rhs
            expressions[name] = [inner(xhats[name], xvars[name]) * dx, rhs]

    def compute_raw_dfdx_expressions(self, xvars, t, coeff, expressions):
        """The raw flux (F or u) only: the learned B's exist only as projections (see the buoyancy-form class)."""
        flux_name, flux, _ = self._kinetic_derivatives(xvars)
        expressions[flux_name] = flux


class NeuralThermalShallowWaterEntropy_Hamiltonian_CF(_NeuralThermalShallowWaterEntropyHamiltonian,
                                                      ThermalShallowWaterEntropy_Hamiltonian_CF):
    """Curl-form TSWE Hamiltonian in entropy form with a learned thermodynamic energy.

    Args:
        vars: CF variable set in entropy form.
        spaces: the DIMSWE spaces (or None during symbolic tracing).
        parameters: the configuration (reads 'neural_hamiltonian' and 'spatial-discretization').
        initcond: initial-condition object (default reference scales).
        thermodynamics: the model's ModelThermodynamics (required: the analytic part and the feature scales).
    """

    def __init__(self, vars, spaces, parameters, initcond=None, thermodynamics=None):
        """Build the analytic entropy-form CF Hamiltonian, then the learned energy."""
        ThermalShallowWaterEntropy_Hamiltonian_CF.__init__(self, vars, spaces, thermodynamics)
        self._setup_learned_energy(parameters, initcond)


class NeuralThermalShallowWaterEntropy_Hamiltonian_LP(_NeuralThermalShallowWaterEntropyHamiltonian,
                                                      ThermalShallowWaterEntropy_Hamiltonian_LP):
    """Lie-Poisson TSWE Hamiltonian in entropy form with a learned thermodynamic energy.

    Args: as NeuralThermalShallowWaterEntropy_Hamiltonian_CF (LP variable set).
    """

    def __init__(self, vars, spaces, parameters, initcond=None, thermodynamics=None):
        """Build the analytic entropy-form LP Hamiltonian, then the learned energy."""
        ThermalShallowWaterEntropy_Hamiltonian_LP.__init__(self, vars, spaces, thermodynamics)
        self._setup_learned_energy(parameters, initcond)
