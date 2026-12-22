"""Metric (symmetric) bracket operators for thermodynamically compatible dissipation.

This module provides the metric bracket classes used in the metriplectic framework,
where dissipation is modeled by a symmetric positive-semi-definite bracket that
satisfies a degeneracy condition with respect to the entropy functional.

The main base class is ``ThermodynamicallyCompatibleViscousRegularization_Base``,
with LP and CF specializations.  ``DissipativeMaxwell`` is a stub for future use.
These classes are passed as ``metric_brackets`` to ``MetriplecticDynamics``.
"""
from .parameters import overall_solver_parameters
from .hamiltonians import pointwise_B_S, pointwise_B_S_aux_names
from .nondimensional import is_nondimensional
from .operators import BracketBase, ForcingBase

class ThermodynamicallyCompatibleViscousRegularization_Base(BracketBase):
    """Base class for thermodynamically compatible viscous regularization brackets.

    Provides the shared initialization logic for metric brackets that are
    compatible with the second law of thermodynamics: the bracket is symmetric
    and degenerates on the entropy functional so that entropy is non-decreasing.

    Args:
        spaces: Firedrake spaces object (or ``None`` during symbolic tracing).
        vars: variable-set object; reads ``vars.density_names`` and
            ``vars.entropy_name`` to identify the relevant fields.
        regularization_type: string controlling the regularization variant;
            currently only ``'const'`` (constant coefficient) is used.
    """

    def __init__(self, spaces, vars, regularization_type='const'):
        self.spaces = spaces
        self.vars = vars
        self.density_names = vars.density_names
        self.entropy_name = vars.entropy_name
        self.regularization_type = regularization_type

class ThermodynamicallyCompatibleViscousRegularization_LP(ThermodynamicallyCompatibleViscousRegularization_Base):
    """Lie-Poisson (LP) variant of the thermodynamically compatible viscous regularization.

    Inherits all behavior from ``ThermodynamicallyCompatibleViscousRegularization_Base``.
    Not yet implemented; ``rhs`` returns ``0.0`` via the base-class default.
    """
    pass

class ThermodynamicallyCompatibleViscousRegularization_CF(ThermodynamicallyCompatibleViscousRegularization_Base):
    """Curl-form (CF) variant of the thermodynamically compatible viscous regularization.

    Inherits all behavior from ``ThermodynamicallyCompatibleViscousRegularization_Base``.
    Not yet implemented; ``rhs`` returns ``0.0`` via the base-class default.
    """
    pass

class DissipativeMaxwell(BracketBase):
    """Metric bracket stub for dissipative Maxwell (electromagnetic) systems.

    Not yet implemented; all methods inherit the no-op defaults from ``BracketBase``.
    """
    pass


# ------------------------------------------------------------------------------------------------
# threewaymetric: the metriplectic phase change of the moist thermal shallow-water model
# ------------------------------------------------------------------------------------------------

import dataclasses
import math
import warnings

import numpy as np

THREEWAYMETRIC = 'threewaymetric'
#: optimizable coefficients (the block's keys), their scales for the optimizer
THREEWAYMETRIC_COEFFS = ('k_cv', 'k_rv', 'k_r', 'q_p')
_TWM_SCALES = {'k_cv': 1.0 / 600.0, 'k_rv': 1.0 / 3600.0, 'k_r': 2.5e-6, 'q_p': 1e-4}
#: defaults of the block's keys that have a unit, in the units of dimswe.nondimensional (the double vortex's rates and
#: thresholds, rounded): they replace the dimensional defaults of ThreeWayMetricConfig in a nondimensional run
NONDIMENSIONAL_DEFAULTS = {'k_cv': 100.0, 'k_r': 0.15, 'q_p': 0.05, 'switch_scale': 5e-5}
#: _TWM_SCALES in the units of dimswe.nondimensional
_NONDIMENSIONAL_TWM_SCALES = {'k_cv': 100.0, 'k_rv': 16.0, 'k_r': 0.15, 'q_p': 0.05}
#: largest k dt (relaxation rate times substep) of the explicit methods: min(real-axis limit, linear
#: positivity limit), Phase 0 results (plans/metriplectic-moist-tswe-phase0-results.md)
STIFFNESS_LIMITS = {'Euler': 1.0, 'SSPRK33': 1.6, 'RK4': 2.78, 'SSPRK63': 7.2, 'SSPRK104': 9.38}


@dataclasses.dataclass(frozen=True)
class ThreeWayMetricConfig:
    """The parsed ``threewaymetric`` block (plan section 11).

    Attributes:
        k_cv: condensation/evaporation rate (1/s).
        k_rv: rain-evaporation rate (1/s; 0 switches it off).
        k_r: autoconversion rate (1/s).
        q_p: autoconversion threshold.
        switch: condensate factor, 'rational' or 'tanh'.
        switch_scale: q_eps of the mobility switch (width of the condensing weight, floor of the condensate scale).
        switch_relative: κ >= 0 of the relative condensate scale κ (q_sat − q_v)_+ + q_eps.
        quadrature_degree: degree of the single physics measure (None: 2 * order + 2).
        treat_as_coeffs: the rates and the threshold (or the subset ``coeffs``) are optimizable.
        coeffs: subset of ('k_cv', 'k_rv', 'k_r', 'q_p'); empty: all.
        mobility: the learned mobility network (MobilityNetworkConfig) or None (analytic mobilities).
    """

    k_cv: float = 1.0 / 600.0
    k_rv: float = 0.0
    k_r: float = 2.5e-6
    q_p: float = 1e-4
    switch: str = 'rational'
    switch_scale: float = 1e-7
    switch_relative: float = 1.0
    quadrature_degree: int = None
    treat_as_coeffs: bool = False
    coeffs: tuple = ()
    mobility: object = None


@dataclasses.dataclass(frozen=True)
class MobilityNetworkConfig:
    """``threewaymetric.networks.mobility``: the learned mobility factors (dimswe.ml.mobilities).

    Attributes:
        mode: 'residual' (factor exp(N), starts at the analytic mobility) or 'rates' (factor softplus(N)).
        hidden: hidden-layer widths.
        activation: MLP activation.
        seed: seed of the weight initialization (when weights_file is None).
        weights_file: .npz written by dimswe.ml.networks.save_params, or None.
    """

    mode: str = 'residual'
    hidden: tuple = (16, 16)
    activation: str = 'tanh'
    seed: int = 0
    weights_file: str = None


_MOBILITY_KEYS = tuple(field.name for field in dataclasses.fields(MobilityNetworkConfig))
_TWM_KEYS = tuple(field.name for field in dataclasses.fields(ThreeWayMetricConfig) if field.name != 'mobility') + ('networks',)


def parse_mobility_network(networks):
    """Parse ``threewaymetric.networks`` ({mobility: {...}} or empty) into a MobilityNetworkConfig or None."""
    networks = dict(networks or {})
    unknown = sorted(set(networks) - {'mobility'})
    if unknown:
        raise ValueError(THREEWAYMETRIC + ".networks has unknown entries " + str(unknown) + "; allowed: ['mobility']")
    block = networks.get('mobility')
    if block is None:
        return None
    block = dict(block)
    unknown = sorted(set(block) - set(_MOBILITY_KEYS))
    if unknown:
        raise ValueError("unknown " + THREEWAYMETRIC + ".networks.mobility keys " + str(unknown) + "; allowed: "
                         + str(list(_MOBILITY_KEYS)))
    if block.get('mode', 'residual') not in ('residual', 'rates'):
        raise ValueError(THREEWAYMETRIC + ".networks.mobility.mode must be residual or rates, got " + repr(block['mode']))
    if 'hidden' in block:
        block['hidden'] = tuple(int(width) for width in block['hidden'])
        if not block['hidden'] or min(block['hidden']) < 1:
            raise ValueError(THREEWAYMETRIC + ".networks.mobility.hidden must be a nonempty list of positive widths")
    if 'seed' in block:
        block['seed'] = int(block['seed'])
    return MobilityNetworkConfig(**block)


def parse_threewaymetric_config(parameters):
    """Parse and check the ``threewaymetric`` block (absent: all defaults).

    Raises:
        ValueError: unknown keys, negative rates, a bad switch, unknown coefficients, a bad mobility network.
    """
    from .thermodynamics import SWITCHES
    block = dict(parameters.get(THREEWAYMETRIC) or {})
    if is_nondimensional(parameters):
        block = dict(NONDIMENSIONAL_DEFAULTS, **block)
    unknown = sorted(set(block) - set(_TWM_KEYS))
    if unknown:
        raise ValueError("unknown " + THREEWAYMETRIC + " keys " + str(unknown) + "; allowed: " + str(list(_TWM_KEYS)))
    for name in ('k_cv', 'k_rv', 'k_r', 'q_p', 'switch_relative'):
        if name in block:
            block[name] = float(block[name])
            if not (math.isfinite(block[name]) and block[name] >= 0):
                raise ValueError(THREEWAYMETRIC + "." + name + " must be >= 0, got " + repr(block[name]))
    if 'switch_scale' in block:
        block['switch_scale'] = float(block['switch_scale'])
        if not block['switch_scale'] > 0:
            raise ValueError(THREEWAYMETRIC + ".switch_scale must be positive")
    if block.get('switch', 'rational') not in SWITCHES:
        raise ValueError(THREEWAYMETRIC + ".switch must be one of " + str(SWITCHES) + ", got " + repr(block['switch']))
    block['mobility'] = parse_mobility_network(block.pop('networks', None))
    block['treat_as_coeffs'] = bool(block.get('treat_as_coeffs', False))
    block['coeffs'] = tuple(block.get('coeffs') or ())
    bad = [name for name in block['coeffs'] if name not in THREEWAYMETRIC_COEFFS]
    if bad:
        raise ValueError(THREEWAYMETRIC + ".coeffs may contain " + str(list(THREEWAYMETRIC_COEFFS)) + ", got " + str(bad))
    if block.get('quadrature_degree') is not None:
        block['quadrature_degree'] = int(block['quadrature_degree'])
    return ThreeWayMetricConfig(**block)


def stiffness_check(parameters, config, entropy, H0, g, name=THREEWAYMETRIC):
    """Warn when the stage that integrates ``threewaymetric`` exceeds the Phase 0 time-step rule.

    The rule is ``k dt_sub · max(16/(9γ), 1/κ) ≤ z_max(method)``, with γ the moist-adiabatic factor at rest
    (θ = g, ϖ = H0/2), κ = ``switch_relative`` (no 1/κ term for κ = 0, whose bound is k Δ/q_eps instead) and
    z_max from STIFFNESS_LIMITS (methods not listed are not checked).

    Returns:
        The ratio (k dt_sub max(...))/z_max, or None when the stage or its method is not known.
    """
    from .thermodynamics import saturation_adjustment_gamma
    stepping = parameters.get('timestepping') or {}
    if stepping.get('method') != 'LieSplit':
        return None
    termlist = stepping.get('termlist') or []
    for k, terms in enumerate(termlist):
        terms = terms if isinstance(terms, (list, tuple)) else [terms]
        if name in terms:
            method = stepping['timestepper_list'][k]
            substeps = (stepping.get('subcycle_list') or [1] * len(termlist))[k]
            break
    else:
        return None
    if method not in STIFFNESS_LIMITS or not isinstance(stepping.get('dt'), (int, float)):
        return None
    dt_sub = float(stepping['dt']) / substeps
    gamma = float(saturation_adjustment_gamma(entropy, g, H0 / 2.))
    rate = max(config.k_cv, config.k_rv)
    factor = 16. / (9. * gamma)
    if config.switch_relative > 0:
        factor = max(factor, 1. / config.switch_relative)
    ratio = rate * dt_sub * factor / STIFFNESS_LIMITS[method]
    if ratio > 1:
        warnings.warn(name + ": k dt_sub max(16/(9 gamma), 1/kappa) = " + format(ratio * STIFFNESS_LIMITS[method], '.3g')
                      + " exceeds the limit " + str(STIFFNESS_LIMITS[method]) + " of " + method
                      + "; use more subcycles (at least " + str(math.ceil(substeps * ratio)) + ")", stacklevel=2)
    return ratio


class ThreeWayMetricBracket(BracketBase):
    """The metriplectic phase change of ``mtswe`` (metric bracket ``threewaymetric``; plan section 6).

    For the reactions ``cv`` (cloud ⇌ vapour) and ``rv`` (rain → vapour) with stoichiometry ν and the mobility
    ``Λ_ρ = Λ̄ k_ρ h m_ρ f_ρ ≥ 0`` (Λ̄ from the entropy, m the switch of plan 6.1, f_ρ = 1 or the positive factor of
    the learned mobility network ``networks.mobility``, dimswe.ml.mobilities), the bracket is

        (F, G) = Σ_ρ ∫ Λ_ρ X_ρ[F] X_ρ[G],

    with the thermodynamic force X_ρ that annihilates the energy:

    - buoyancy form: ``X_ρ[F] = Σ_α ν_α δF/δQ_α − ΔL_ρ δF/δS / B_S`` (``ΔL_ρ = Σ ν L_α = −L``);
    - entropy form: ``X_ρ[F] = Σ_α ν_α δF/δQ_α − (Σ_α ν_α μ_α / T) δF/δEta``, with ``T = B_Eta``, ``μ_v = B_Qv``
      and ``μ_c = μ_r = 0``.

    The evolution is ``ẋ = (x, S)``: the affinity ``A_ρ = X_ρ[S]`` uses the discrete entropy derivatives
    (``dSdS``, ``dSdQv`` in buoyancy form; ``δS/δEta = 1`` in entropy form) and the discrete energy derivatives
    (``B_S``; ``B_Eta``, ``B_Qv``). So, before time discretization: ``(H, ·) = 0`` to round-off,
    ``Ṡ = Σ ∫ Λ A² ≥ 0`` and water is conserved. Autoconversion ``c → r`` has zero affinity (``L_c = L_r``, η
    independent of ``q_c``, ``q_r``) and is carried as a neutral source ``h k_r (q_c − q_p)_+`` (smoothed by the
    switch's smoothstep).

    All terms are one integrand on one measure (``quadrature_degree``, or the GLL rule with ``lump_mass``).

    Args:
        parameters: the configuration (``threewaymetric`` block, ``spatial-discretization``, ``timestepping``).
        spaces: the model's spaces (None during symbolic tracing).
        vars: the variable set (CF or LP; buoyancy or entropy form).
        hamiltonian: the model's Hamiltonian (its aux ``B_S`` or ``B_Eta``, ``B_Qv`` are read).
        thermodynamics: the model's ModelThermodynamics (must be moist).
        entropy_functional: the model's MoistEntropy (its aux are read in buoyancy form).
        initcond: the initial condition (``g``, ``H0`` for the time-step check).
    """

    name = THREEWAYMETRIC

    def __init__(self, parameters, spaces, vars, hamiltonian, thermodynamics, entropy_functional, initcond=None):
        """Parse the block, check the time step, set up the measure and the coefficient spaces."""
        if thermodynamics is None or not thermodynamics.moist:
            raise ValueError(THREEWAYMETRIC + " needs a moist model (hamiltonian mtswe)")
        self.config = config = parse_threewaymetric_config(parameters)
        self.spaces = spaces
        self.vars = vars
        self.hamiltonian = hamiltonian
        self.thermodynamics = thermodynamics
        self.entropy_functional = entropy_functional
        self.thermo_variable = vars.entropy_name
        self.k_cv, self.k_rv, self.k_r, self.q_p = config.k_cv, config.k_rv, config.k_r, config.q_p
        self.coeff_names = tuple(config.coeffs or THREEWAYMETRIC_COEFFS) if config.treat_as_coeffs else ()
        self.treat_as_coeffs = bool(self.coeff_names)
        self.coeff_scale = _NONDIMENSIONAL_TWM_SCALES if is_nondimensional(parameters) else _TWM_SCALES
        if initcond is not None:
            self.time_step_ratio = stiffness_check(parameters, config, thermodynamics.entropy,
                                                   float(initcond.H0), float(initcond.g))
        self.network = None
        if spaces is not None:
            from firedrake import FunctionSpace
            from .physics import physics_measure
            self.physics_dx = physics_measure(parameters, spaces, config.quadrature_degree)
            self.coeff_spaces = {name: FunctionSpace(spaces.mesh, 'R', 0) for name in self.coeff_names}
            if config.mobility is not None:
                self._build_mobility_network(parameters, spaces, initcond)

    def _build_mobility_network(self, parameters, spaces, initcond):
        """The learned mobility factors (Firedrake main): network, weights and one operator per reaction.

        The operators live on the physics measure's point space, which then becomes the bracket's measure (the
        same rule: GLL with lump_mass, else degree quadrature_degree).
        """
        from .ml.compat import check_learned_components_support
        check_learned_components_support()
        from .ml.kernels import PointwiseKernels
        from .ml.mobilities import N_FEATURES, REACTION_NAMES, MobilityFactor, mobility_network
        from .ml.networks import load_params
        from .ml.point_spaces import get_point_space
        from .ml.pointwise_operator import operator_factory
        from .ml.weights import set_weights, weights_function

        config = self.config.mobility
        if initcond is None:
            raise ValueError(THREEWAYMETRIC + ".networks.mobility needs the initial condition (feature scales)")
        lump_mass = parameters['spatial-discretization']['lump_mass']
        self.point_space = get_point_space(spaces, lump_mass, self.config.quadrature_degree)
        self.physics_dx = self.point_space.measure
        self.network = mobility_network(config.mode, hidden=config.hidden, activation=config.activation)
        self.weights = weights_function(spaces.mesh, self.network.n_params, name=THREEWAYMETRIC + '_mobility_weights')
        if config.weights_file is not None:
            set_weights(self.weights, load_params(config.weights_file, self.network))
        else:
            set_weights(self.weights, self.network.init_params(config.seed))
        scales = (float(self.thermodynamics.q0), float(initcond.H0), float(initcond.g))
        self.mobility_operators = {}
        for k, reaction in enumerate(REACTION_NAMES):
            factor = MobilityFactor(self.network, k, config.mode, *scales)
            kernels = PointwiseKernels(factor, N_FEATURES, (), 'mobility_' + reaction)
            self.mobility_operators[reaction] = operator_factory(kernels, self.point_space)

    # --- network weights ------------------------------------------------------------------

    def get_network_weights(self):
        """The mobility network's weights (none without a network)."""
        return [('mobility', self.weights)] if self.network is not None else []

    def get_networks(self):
        """{'mobility': network} (empty without a network)."""
        return {'mobility': self.network} if self.network is not None else {}

    def save_weights(self, path):
        """Save the mobility weights with the network configuration (dimswe.ml.networks.save_params)."""
        from .ml.networks import save_params
        from .ml.weights import get_weights
        save_params(path, self.network, get_weights(self.weights))

    def mobility_factor(self, reaction, xvars, theta, qsat):
        """The learned factor f_ρ of a reaction's mobility (1 without a network).

        The operands are the pointwise state (q_v, q_c, q_r, θ, h, q_sat, b) with the model's own θ and q_sat (so
        the same in both thermodynamic forms) and the Hamiltonian's topography b.
        """
        if self.network is None:
            return 1.0
        h = xvars['h']
        qv, qc, qr = xvars['Qv'] / h, xvars['Qc'] / h, xvars['Qr'] / h
        return self.mobility_operators[reaction](qv, qc, qr, theta, h, qsat, self.hamiltonian.bottom_topography,
                                                 self.weights)

    # --- aux variables it reads -----------------------------------------------------------

    def discrete_B_S(self, xvars):
        """The discrete energy derivative ``B_S``: the Hamiltonian's projected aux (CF/LP)."""
        return xvars['B_S']

    def derivative_sources(self):
        """[(functional, aux names)]: the projected derivatives the bracket reads, by functional.

        The entropy-production statistic projects them itself (it has only the state).
        """
        return [(self.hamiltonian, self.hamiltonian_aux_names()), (self.entropy_functional, self.entropy_aux_names())]

    def hamiltonian_aux_names(self):
        """The energy derivatives read: ``B_S`` (buoyancy) or ``B_Eta``, ``B_Qv`` (entropy form)."""
        return ['B_S'] if self.thermo_variable == 'S' else ['B_Eta', 'B_Qv']

    def entropy_aux_names(self):
        """The entropy derivatives read (the MoistEntropy aux: ``dSdS``, ``dSdQv`` in buoyancy form)."""
        return list(self.entropy_functional.get_aux_vars_list())

    # --- coefficients ---------------------------------------------------------------------

    def has_coeff(self):
        """True when some rates or the threshold are optimizable."""
        return self.treat_as_coeffs

    def get_coeff(self):
        """[name, R space] for each optimizable coefficient."""
        return [[name, self.coeff_spaces[name]] for name in self.coeff_names]

    def set_coeffs(self, parameters, coeff):
        """Assign the optimizable coefficients from the block (a dict; defaults where a key is absent)."""
        for name in self.coeff_names:
            coeff[name].assign(float(parameters.get(name, getattr(self.config, name))))

    def get_coeff_bounds(self):
        """Bounds ``[0, inf)``: a rate of 0 switches its process off."""
        n = len(self.coeff_names)
        return np.zeros(n), np.full(n, np.inf)

    def get_coeff_scaling_factors(self):
        """Typical sizes of the coefficients, in the units of the run."""
        return np.array([self.coeff_scale[name] for name in self.coeff_names])

    def _coefficient(self, name, coeff):
        """A coefficient: its Function when optimizable, else the block's value."""
        if name in self.coeff_names and coeff:
            return coeff[name]
        return getattr(self, name)

    # --- the bracket ----------------------------------------------------------------------

    def state(self, xvars, coeff):
        """Pointwise (entropy, h, θ, ϖ, q_v, q_c, q_r) at a state."""
        entropy = self.thermodynamics.entropy_for(coeff)
        h = xvars['h']
        qv, qc, qr = xvars['Qv'] / h, xvars['Qc'] / h, xvars['Qr'] / h
        if self.thermo_variable == 'S':
            theta, varpi = xvars['S'] / h, self.discrete_B_S(xvars)
        else:
            theta = entropy.vartheta(xvars['Eta'] / h, qv)
            varpi = h / 2. + self.hamiltonian.bottom_topography
        return entropy, h, theta, varpi, qv, qc, qr

    def reactions(self, xvars, coeff):
        """For each reaction with a nonzero rate: (name, condensate name, rate coefficient)."""
        reactions = [('cv', 'Qc', self._coefficient('k_cv', coeff))]
        if 'k_rv' in self.coeff_names or self.k_rv > 0:
            reactions.append(('rv', 'Qr', self._coefficient('k_rv', coeff)))
        return reactions

    def force(self, xvars, coeff, reaction, condensate, test):
        """``X_ρ[F]`` for a functional with derivatives ``test`` (a dict of the state's test functions or values)."""
        L = self.thermodynamics.latent_energy(coeff)
        if self.thermo_variable == 'S':
            # Σ ν δF/δQ − ΔL δF/δS / B_S with ΔL = −L
            return test['Qv'] - test[condensate] + L * test['S'] / self.discrete_B_S(xvars)
        # Σ ν δF/δQ − (Σ ν μ / T) δF/δEta, μ_v = B_Qv and μ_c = μ_r = 0
        return test['Qv'] - test[condensate] - xvars['B_Qv'] / xvars['B_Eta'] * test['Eta']

    def entropy_test(self, xvars):
        """The entropy's derivatives as a 'test' dict: (dSdS, dSdQv) in buoyancy form, (1, 0) in entropy form."""
        if self.thermo_variable == 'S':
            return {'S': xvars['dSdS'], 'Qv': xvars['dSdQv'], 'Qc': 0., 'Qr': 0.}
        return {'Eta': 1., 'Qv': 0., 'Qc': 0., 'Qr': 0.}

    def terms(self, xvars, coeff):
        """[(Λ_ρ A_ρ, reaction, condensate)] and the autoconversion flux j_cr, as UFL expressions."""
        from .thermodynamics import condensing_weight, mobility_switch
        entropy, h, theta, varpi, qv, qc, qr = self.state(xvars, coeff)
        qsat = entropy.qsat(theta, varpi)
        scale = entropy.mobility_scale(theta, varpi, qv)
        condensates = {'Qc': qc, 'Qr': qr}
        entropy_test = self.entropy_test(xvars)
        fluxes = []
        for reaction, condensate, rate in self.reactions(xvars, coeff):
            switch = mobility_switch(qv, qsat, condensates[condensate], self.config.switch_scale,
                                     self.config.switch, self.config.switch_relative)
            mobility = scale * rate * h * switch * self.mobility_factor(reaction, xvars, theta, qsat)
            affinity = self.force(xvars, coeff, reaction, condensate, entropy_test)
            fluxes.append((mobility * affinity, reaction, condensate))
        k_r, q_p = self._coefficient('k_r', coeff), self._coefficient('q_p', coeff)
        autoconversion = h * k_r * (qc - q_p) * condensing_weight(qc, q_p, self.config.switch_scale)
        return fluxes, autoconversion

    def rhs(self, xvars, t, coeff, xhats):
        """``−(x̂, S)`` plus the autoconversion source, as one integrand on one measure (``M ẋ + rhs = 0``)."""
        fluxes, autoconversion = self.terms(xvars, coeff)
        integrand = autoconversion * (xhats['Qr'] - xhats['Qc'])
        for flux, reaction, condensate in fluxes:
            integrand = integrand + flux * self.force(xvars, coeff, reaction, condensate, xhats)
        return -integrand * self.physics_dx

    def entropy_production(self, xvars, coeff):
        """The integrand of ``(S, S) = Σ Λ A²`` (needs the aux values in xvars)."""
        production = 0
        entropy_test = self.entropy_test(xvars)
        for flux, reaction, condensate in self.terms(xvars, coeff)[0]:
            production = production + flux * self.force(xvars, coeff, reaction, condensate, entropy_test)
        return production


class ThreeWayMetricPhysics(ThreeWayMetricBracket, ForcingBase):
    """``threewaymetric`` on the H1 model (``advdens-cf-h1``, buoyancy form), as a forcing term (plan section 6.3).

    The same bracket as ThreeWayMetricBracket, with the H1 discrete derivatives:

    - ``B_S = h/2 + b`` pointwise. On H1, ``h``, ``S`` and the Hamiltonian's ``b`` are CG of one degree, so this
      ``B_S`` lies in the ``S`` space: it is the discrete energy derivative, and energy is exact (Phase 0, §4);
    - the entropy derivatives ``dSdS`` (CG, the ``S`` space) and ``dSdQv`` (DG1, the ``Qv`` space) are aux
      variables owned by this term (the H1 dynamics has no entropy functional).

    Its tendencies touch ``S``, ``Qv``, ``Qc``, ``Qr`` only: it is a ``LieSplit`` stage of its own,
    ``[threewaymetric]``, next to ``dg1limiter``. Arguments as ThreeWayMetricBracket.
    """

    def discrete_B_S(self, xvars):
        """``h/2 + b`` with the Hamiltonian's (CG) topography, plus ``dB_S`` with a learned energy (pointwise_B_S)."""
        return pointwise_B_S(self.hamiltonian, xvars)

    def hamiltonian_aux_names(self):
        """``['dB_S']`` with a learned energy (its projected learned part), else none: the H1 derivatives are
        pointwise."""
        return pointwise_B_S_aux_names(self.hamiltonian)

    def derivative_sources(self):
        """The entropy derivatives (this term's aux) and, with a learned energy, the learned part ``dB_S``."""
        sources = [(self.entropy_functional, self.entropy_aux_names())]
        if self.hamiltonian_aux_names():
            sources.append((self.hamiltonian.h1_derivatives, self.hamiltonian_aux_names()))
        return sources

    def get_aux_vars_list(self):
        """The entropy derivatives ``dSdS``, ``dSdQv`` (owned by this term on H1)."""
        return self.entropy_aux_names()

    def get_spacelist(self):
        """The spaces of ``S`` (CG) and ``Qv`` (DG1)."""
        return self.entropy_functional.get_spacelist()

    def compute_aux_expressions(self, x, t, coeff, xhats, expressions):
        """The L2 projections of the entropy derivatives."""
        self.entropy_functional.compute_dfdx_expressions(x, t, coeff, xhats, expressions)

    def set_timestep(self, dt):
        """Nothing depends on dt (finite rates); kept for the forcing-term interface."""
        pass
