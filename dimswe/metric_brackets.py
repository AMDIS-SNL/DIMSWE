"""Metric (symmetric) bracket operators for thermodynamically compatible dissipation.

This module provides the metric bracket classes used in the metriplectic framework,
where dissipation is modeled by a symmetric positive-semi-definite bracket that
satisfies a degeneracy condition with respect to the entropy functional.

- ``ThreeWayMetricBracket`` (CF, LP) and ``ThreeWayMetricPhysics`` (H1): the moist phase change ``threewaymetric``;
- ``ThermoViscousMetricBracket`` (CF, LP) and ``ThermoViscousMetricPhysics`` (H1): viscosity, conduction and diffusion,
  ``thermoviscousmetric``;
- ``DissipativeMaxwell``: a stub for future use;
- the wave-speed penalties of LP, ``wavespeedmetric``, are in ``dimswe.wave_speed_metric``;
- fourth-order viscosity and conduction, ``hyperthermoviscousmetric``, are in ``dimswe.hyperthermoviscous``.

These classes are passed as ``metric_brackets`` to ``MetriplecticDynamics`` (on H1 as forcing terms). Each one also
gives its entropy production by process (``production_processes``, ``entropy_production_forms``) and the projected
derivatives it reads (``derivative_sources``) to the statistics.
"""
from .parameters import overall_solver_parameters
from .hamiltonians import pointwise_B_S, pointwise_B_S_aux_names
from .meshes import cartesian_velocity_degree, is_surface_mesh, surface_mesh_degree
from .network_config import parse_network_config
from .nondimensional import transport_report
from .onsager import BULK_REACTIONS, species_factors
from .operators import BracketBase, ForcingBase, FunctionalBase
from .thermoviscous import (BULK_COEFFS, DIAGONAL_COEFFS, EDDY_COEFFS, EDDY_DIFFUSIVITIES, POSITIVE_COEFFS, THERMOVISCOUSMETRIC,
                            THERMOVISCOUS_COEFFS, check_thermoviscous_setup, coupling_report, diffusive_time_step, eddy_viscosity,
                            lie_split_stage, parse_thermoviscous_config, resolve_velocity, rule_degree, surface_stiffness_factors,
                            warn_if_unstable, water_limiter_advice)
from .ufl_helpers import ufl_attribute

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
_TWM_SCALES = {'k_cv': 100.0, 'k_rv': 16.0, 'k_r': 0.15, 'q_p': 0.05, 's_rv_cv': 1.0, 's_cr_cv': 1.0, 's_cr_rv': 1.0}
#: slopes ``s_a_b``: reaction a runs with the driven flux of reaction b in this ratio (a later than b in cv, rv, cr)
REACTION_SLOPES = {'s_rv_cv': ('rv', 'cv'), 's_cr_cv': ('cr', 'cv'), 's_cr_rv': ('cr', 'rv')}
#: largest k dt (relaxation rate times substep) of the explicit methods: min(real-axis limit, linear
#: positivity limit), Phase 0 results (plans/metriplectic-moist-tswe-phase0-results.md)
STIFFNESS_LIMITS = {'Euler': 1.0, 'SSPRK33': 1.6, 'RK4': 2.78, 'SSPRK63': 7.2, 'SSPRK104': 9.38}


@dataclasses.dataclass(frozen=True)
class ThreeWayMetricConfig:
    """The parsed ``threewaymetric`` block (plan section 11), in the units of ``dimswe.nondimensional``.

    The default rates and thresholds are typical of the double vortex on a 5000 km box (1/(600 s) for ``k_cv``).

    Attributes:
        k_cv: condensation/evaporation rate (c/L).
        k_rv: rain-evaporation rate (c/L; 0 switches it off).
        k_r: autoconversion rate (c/L).
        q_p: autoconversion threshold (q0).
        s_rv_cv, s_cr_cv, s_cr_rv: coupling between the reactions (any real number; 0: none). The affinity of cv then also
            drives rv and cr, and that of rv drives cr, in these ratios (see ThreeWayMetricBracket).
        coupling_scale: q_s (q0) of the factors q/(q + q_s) that switch a coupled reaction off with the water it needs.
        switch: condensate factor, 'rational' or 'tanh'.
        switch_scale: q_eps (q0) of the mobility switch (width of the condensing weight, floor of the condensate scale).
        switch_relative: κ >= 0 of the relative condensate scale κ (q_sat − q_v)_+ + q_eps.
        quadrature_degree: degree of the single physics measure (None: 2 * order + 2).
        treat_as_coeffs: the rates and the threshold (or the subset ``coeffs``) are optimizable.
        coeffs: subset of ('k_cv', 'k_rv', 'k_r', 'q_p', 's_rv_cv', 's_cr_cv', 's_cr_rv'); empty: the first four and
            the nonzero slopes.
        mobility: the learned mobility network (PointwiseNetworkConfig) or None (analytic mobilities).
    """

    k_cv: float = 100.0
    k_rv: float = 0.0
    k_r: float = 0.15
    q_p: float = 0.05
    s_rv_cv: float = 0.0
    s_cr_cv: float = 0.0
    s_cr_rv: float = 0.0
    coupling_scale: float = 0.01
    switch: str = 'rational'
    switch_scale: float = 5e-5
    switch_relative: float = 1.0
    quadrature_degree: int = None
    treat_as_coeffs: bool = False
    coeffs: tuple = ()
    mobility: object = None

    @property
    def coeff_names(self):
        """The optimizable coefficients, in parameter order (empty without ``treat_as_coeffs``)."""
        if not self.treat_as_coeffs:
            return ()
        return self.coeffs or THREEWAYMETRIC_COEFFS + tuple(name for name in REACTION_SLOPES if getattr(self, name) != 0)

    def active(self, name):
        """True when a rate or slope takes part in the forms: it is nonzero or optimizable."""
        return getattr(self, name) != 0 or name in self.coeff_names


_TWM_KEYS = tuple(field.name for field in dataclasses.fields(ThreeWayMetricConfig) if field.name != 'mobility') + ('networks',)


def parse_threewaymetric_config(parameters):
    """Parse and check the ``threewaymetric`` block (absent: all defaults).

    Raises:
        ValueError: unknown keys, negative rates, a bad switch, unknown coefficients, a bad mobility network.
    """
    from .thermodynamics import SWITCHES
    block = dict(parameters.get(THREEWAYMETRIC) or {})
    unknown = sorted(set(block) - set(_TWM_KEYS))
    if unknown:
        raise ValueError("unknown " + THREEWAYMETRIC + " keys " + str(unknown) + "; allowed: " + str(list(_TWM_KEYS)))
    for name in ('k_cv', 'k_rv', 'k_r', 'q_p', 'switch_relative'):
        if name in block:
            block[name] = float(block[name])
            if not (math.isfinite(block[name]) and block[name] >= 0):
                raise ValueError(THREEWAYMETRIC + "." + name + " must be >= 0, got " + repr(block[name]))
    for name in REACTION_SLOPES:
        if name in block:
            block[name] = float(block[name])
            if not math.isfinite(block[name]):
                raise ValueError(THREEWAYMETRIC + "." + name + " must be finite, got " + repr(block[name]))
    for name in ('switch_scale', 'coupling_scale'):
        if name in block:
            block[name] = float(block[name])
            if not block[name] > 0:
                raise ValueError(THREEWAYMETRIC + "." + name + " must be positive")
    if block.get('switch', 'rational') not in SWITCHES:
        raise ValueError(THREEWAYMETRIC + ".switch must be one of " + str(SWITCHES) + ", got " + repr(block['switch']))
    block['mobility'] = parse_network_config(THREEWAYMETRIC, 'mobility', block.pop('networks', None))
    block['treat_as_coeffs'] = bool(block.get('treat_as_coeffs', False))
    block['coeffs'] = tuple(block.get('coeffs') or ())
    allowed = THREEWAYMETRIC_COEFFS + tuple(REACTION_SLOPES)
    bad = [name for name in block['coeffs'] if name not in allowed]
    if bad:
        raise ValueError(THREEWAYMETRIC + ".coeffs may contain " + str(list(allowed)) + ", got " + str(bad))
    if block.get('quadrature_degree') is not None:
        block['quadrature_degree'] = int(block['quadrature_degree'])
    config = ThreeWayMetricConfig(**block)
    for name, (_, driving) in REACTION_SLOPES.items():
        if name in config.coeff_names and not config.active('k_' + driving):
            raise ValueError(THREEWAYMETRIC + ": " + name + " has no effect while k_" + driving + " = 0, because it acts through "
                             "that reaction; set k_" + driving + " or optimize it too")
    return config


def stiffness_check(parameters, config, entropy, H0, g, name=THREEWAYMETRIC):
    """Warn when the stage that integrates ``threewaymetric`` exceeds the Phase 0 time-step rule.

    The rule is ``k dt_sub · max(16/(9γ), 1/κ) ≤ z_max(method)``, with γ the moist-adiabatic factor at rest
    (θ = g, ϖ = H0/2), k = max(k_cv, k_rv), κ = ``switch_relative`` (no 1/κ term for κ = 0, whose bound is k Δ/q_eps instead) and
    z_max from STIFFNESS_LIMITS (methods not listed are not checked). A coupled reaction rv responds to the same excess of
    vapour as cv, so its slope raises ``k_cv`` to ``k_cv (1 + |s_rv_cv|)²``. ``c → r`` does not change the affinities.

    Returns:
        The ratio (k dt_sub max(...))/z_max, or None when the stage or its method is not known.
    """
    from .thermodynamics import saturation_adjustment_gamma
    stage = lie_split_stage(parameters, name)
    if stage is None:
        return None
    method, substeps = stage
    stepping = parameters['timestepping']
    if method not in STIFFNESS_LIMITS or not isinstance(stepping.get('dt'), (int, float)):
        return None
    dt_sub = float(stepping['dt']) / substeps
    gamma = float(saturation_adjustment_gamma(entropy, g, H0 / 2.))
    rate = max(config.k_cv * (1. + abs(config.s_rv_cv)) ** 2, config.k_rv)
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
    ``Ṡ = Σ ∫ Λ A² ≥ 0`` and water is conserved.

    The reactions can be coupled: slopes ``s_ab`` replace the force of reaction b by ``Z_b = X_b + Σ_a s_ab χ_a X_a``, the sum over
    the reactions a after b in the order cv, rv, cr. The bracket stays a sum of squares ``Λ_b Z_b[F] Z_b[G]``, so
    energy, water and the sign of the entropy production are as before for any slopes. χ_a, the product of ``q/(q + q_s)`` of
    the two species of reaction a (``coupling_scale``), switches the coupling off where there is nothing to convert.
    Coupling to the viscous pressure belongs to ``thermoviscousmetric`` (its coefficients ``a_ρ``).

    Autoconversion ``c → r`` has zero affinity (``L_c = L_r``, η
    independent of ``q_c``, ``q_r``) and is carried as a neutral source ``h k_r (q_c − q_p)_+`` (smoothed by the
    switch's smoothstep).

    The switch m compares vapour and saturation through the same discrete affinity (``Λ̄ A`` is ``q_sat − q_v`` for the
    DIMSWE entropy, up to the projections). So a point evaporates only in proportion to its condensate, and
    without condensate not at all. This keeps the cell means of cloud and rain non-negative, up to undershoots inside a
    cell between the Runge-Kutta stages (none or below 1e-7 in the example runs).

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
        self.slopes = tuple(name for name, (_, driving) in REACTION_SLOPES.items() if config.active(name) and config.active('k_' + driving))
        self.coeff_names = config.coeff_names
        self.treat_as_coeffs = bool(self.coeff_names)
        self.coeff_scale = _TWM_SCALES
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
        self.mobility_factors = {}  # the pointwise functions, which dimswe.ml.metric_stage evaluates outside of forms
        self.mobility_operators = {}
        for k, reaction in enumerate(REACTION_NAMES):
            factor = self.mobility_factors[reaction] = MobilityFactor(self.network, k, config.mode, *scales)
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
        """The entropy derivatives read (the MoistEntropy aux ``dSdS``, ``dSdQv`` in buoyancy form)."""
        return [name for name in self.entropy_functional.get_aux_vars_list() if name != 'dSdh']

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
        """Bounds ``[0, inf)`` of the rates and the threshold (a rate of 0 switches its process off), none of the slopes."""
        lower = np.array([-np.inf if name in REACTION_SLOPES else 0.0 for name in self.coeff_names])
        return lower, np.full(len(self.coeff_names), np.inf)

    def get_coeff_scaling_factors(self):
        """Typical sizes of the coefficients, in the units of the run."""
        return np.array([self.coeff_scale[name] for name in self.coeff_names])

    def _coefficient(self, name, coeff):
        """A coefficient: its Function when optimizable, else the block's value."""
        if name in self.coeff_names and coeff:
            return coeff[name]
        return getattr(self.config, name)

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

    def coupled_force(self, xvars, coeff, reaction, condensate, test):
        """The force ``Z_b[F]`` of a reaction's channel: its own force and those of the reactions coupled to it.

        Arguments as for ``force``. Without slopes it is ``force`` itself.
        """
        total = self.force(xvars, coeff, reaction, condensate, test)
        for name in self.slopes:
            driven, driving = REACTION_SLOPES[name]
            if driving != reaction:
                continue
            factors = species_factors({a: xvars['Q' + a] / xvars['h'] for a in BULK_REACTIONS[driven]}, self.config.coupling_scale)
            slope = self._coefficient(name, coeff) * math.prod(factors.values())
            # c → r converts neither vapour nor latent heat: its force is the difference of the two derivatives
            total = total + slope * (test['Qr'] - test['Qc'] if driven == 'cr' else self.force(xvars, coeff, driven, 'Qr', test))
        return total

    def entropy_test(self, xvars):
        """The entropy's derivatives as a 'test' dict: (dSdS, dSdQv) in buoyancy form, (1, 0) in entropy form."""
        if self.thermo_variable == 'S':
            return {'S': xvars['dSdS'], 'Qv': xvars['dSdQv'], 'Qc': 0., 'Qr': 0.}
        return {'Eta': 1., 'Qv': 0., 'Qc': 0., 'Qr': 0.}

    def terms(self, xvars, coeff):
        """[(Λ_ρ Z_ρ[S], reaction, condensate)] and the autoconversion flux j_cr, as UFL expressions."""
        from .thermodynamics import condensing_weight, mobility_switch
        entropy, h, theta, varpi, qv, qc, qr = self.state(xvars, coeff)
        qsat = entropy.qsat(theta, varpi)
        scale = entropy.mobility_scale(theta, varpi, qv)
        condensates = {'Qc': qc, 'Qr': qr}
        entropy_test = self.entropy_test(xvars)
        fluxes = []
        for reaction, condensate, rate in self.reactions(xvars, coeff):
            affinity = self.coupled_force(xvars, coeff, reaction, condensate, entropy_test)
            # The switch reads the supersaturation of the discrete affinity, −Λ̄ A, not the pointwise q_v − q_sat: A is
            # built from projected derivatives, so the two can differ in sign near saturation, and the mobility of
            # condensation (m = 1, whatever the cloud) would then evaporate cloud that is not there. With slopes A is the coupled
            # force: the reaction evaporates exactly where that is positive.
            supersaturation = -scale * affinity
            switch = mobility_switch(supersaturation, 0.0, condensates[condensate], self.config.switch_scale,
                                     self.config.switch, self.config.switch_relative)
            mobility = scale * rate * h * switch * self.mobility_factor(reaction, xvars, theta, qsat)
            fluxes.append((mobility * affinity, reaction, condensate))
        k_r, q_p = self._coefficient('k_r', coeff), self._coefficient('q_p', coeff)
        autoconversion = h * k_r * (qc - q_p) * condensing_weight(qc, q_p, self.config.switch_scale)
        return fluxes, autoconversion

    def rhs(self, xvars, t, coeff, xhats):
        """``−(x̂, S)`` plus the autoconversion source, as one integrand on one measure (``M ẋ + rhs = 0``)."""
        fluxes, autoconversion = self.terms(xvars, coeff)
        integrand = autoconversion * (xhats['Qr'] - xhats['Qc'])
        for flux, reaction, condensate in fluxes:
            integrand = integrand + flux * self.coupled_force(xvars, coeff, reaction, condensate, xhats)
        return -integrand * self.physics_dx

    def entropy_production(self, xvars, coeff):
        """The integrand of ``(S, S) = Σ Λ A²`` (needs the aux values in xvars)."""
        production = 0
        entropy_test = self.entropy_test(xvars)
        for flux, reaction, condensate in self.terms(xvars, coeff)[0]:
            production = production + flux * self.coupled_force(xvars, coeff, reaction, condensate, entropy_test)
        return production

    def production_processes(self):
        """The processes whose entropy production is recorded separately when a model has several."""
        return ('phase_change',)

    def entropy_production_forms(self, xvars, coeff):
        """``{process: form}`` of the entropy production (see production_processes)."""
        return {'phase_change': self.entropy_production(xvars, coeff) * self.physics_dx}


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
        """The entropy derivatives ``dSdS``, ``dSdQv`` (on H1 owned by the metric terms that read them)."""
        return self.entropy_aux_names()

    def shared_aux_names(self):
        """The aux variables other metric terms of the H1 model may own as well (one entropy, one equation each)."""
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


# ------------------------------------------------------------------------------------------------
# thermoviscousmetric: viscosity, conduction and diffusion of the thermal shallow-water models
# ------------------------------------------------------------------------------------------------

#: size of a coefficient that starts at 0, for the optimizer (diffusivities in units of c L)
_SMALL_DIFFUSIVITY = 1e-5


#: Name of the dependent aux variable of the viscosity in terms of ``v``: the tendency of the velocity (ThermoViscousMetricBracket).
VISCOUS_MOMENTUM = 'momentum_viscous'


class ThermoViscousMetricBracket(BracketBase):
    """Viscosity, heat conduction and vapour diffusion as a metric bracket (``thermoviscousmetric``; CF and LP).

    The bracket is a sum of squares with interior-penalty facet terms (dimswe.dissipative_forms),

        (F, G) = 2∫ ν h T D[F]:D[G] + ∫ λ h T Z_b[F] Z_b[G] + ∫ D_θ Z_θ[F]·Z_θ[G] + ∫ D_v Z_v[F]·Z_v[G],

        Z_b = tr D + Σ_ρ a_ρ N_ρ,    Z_θ = X_θ + s_vθ X_v + s_cθ X_c + s_rθ X_r,    Z_v = X_v + s_cv X_c + s_rv X_r,

    whose forces annihilate the energy, and the evolution is ``ẋ = (x, S)``. Without the cross effects ``s``, ``a`` the fluxes are

    - ``τ = h (2ν D(u) + λ (∇·u) I)``;
    - ``J_θ = −h κ (∇θ − (η_θ/η_θθ) ∇ln ϖ)``: conduction acts on the temperature, which contains the depth;
    - ``J_v = −h D_v ∇q_v``.

    Before time discretization energy and total water are exact, momentum on LP too, and entropy production is
    non-negative for any coefficients ``>= 0``. Cloud and rain can diffuse as well (``D_c``, ``D_r``): their fluxes
    ``−h D ∇q`` change neither energy nor entropy, and are added outside the bracket.

    The cross effects (dimswe.onsager), each multiplied by factors that vanish with the water it moves (``coupling_scale``):

    - a slope ``s_a_b`` adds ``s_ab`` times the flux of channel b to the flux of a (``s_v_theta``: heat conduction carries
      vapour; by symmetry the vapour gradient then drives heat). Its odd partner ``o_a_b`` adds the same flux rotated by
      a right angle. Odd transport is proportional to the Coriolis parameter; the coefficients are its values at the
      Coriolis parameter of the run, which is constant for every initial condition;
    - ``a_ρ`` couples the reactions ``cv``, ``rv``, ``cr`` to the viscous pressure ``p = λ h (−∇·u + T Σ a_ρ A_ρ)``: the
      reaction runs at the rate ``a_ρ p``. With ``a_cv < 0`` convergence condenses.

    With ``C_s`` the viscosity has a part that grows with the strain rate, ``ν_t = (C_s Δ)² S`` (Smagorinsky,
    dimswe.thermoviscous.eddy_viscosity), with Δ the spacing of the nodes, and with ``Pr_t`` and ``Sc_t`` the diffusivities
    of buoyancy and of the three kinds of water get ``ν_t/Pr_t`` and ``ν_t/Sc_t``.

    With ``networks.transport`` the coefficients are functions of the state (``coefficients``), learned by a network. Everything above
    holds for any weights.

    On H1 it is ThermoViscousMetricPhysics. It works for ``tswe`` (viscosity and conduction) and ``mtswe``, in buoyancy and
    entropy form (the same operator in two sets of variables) and with a learned Hamiltonian, whose discrete derivatives it reads. Like every division by
    a discrete energy derivative, it needs ``B_S > 0`` (``B_Eta > 0``), so ``h > 0``.

    **Velocity.** On CF the momentum density's derivative is ``F/h``, with ``F = P(h v)``, tested with ``v̂/h``. With ``velocity: U`` the stress is that
    of ``v`` itself. The form ``B(z)`` tested with ``z`` in place of ``v̂/h`` then gives the tendency ``P`` of the velocity by the solve ``(h z, P) = B(z)``, the
    dependent aux variable ``momentum_viscous``. Energy stays exact, because ``(F, P) = (h v, P) = B(v)``, which the heating returns.

    **Surfaces.** CF and H1 use ``velocity: U``, LP reads its velocity ``u`` anyway. The strain rate is the tangential one of dimswe.surface_viscosity. On spheres
    solid-body rotation about any axis has no friction and viscosity conserves the angular momentum, to round-off: on CF the strain is measured relative to the
    local rotation of the flow, on H1 and LP it is that of tangential Cartesian velocities, which contain the rotations. The odd slopes are multiplied by ``f/2Ω``.

    Walls are closed to heat and water. The velocity slips freely along them, or with ``walls: no-slip`` it vanishes. The conditions that
    the space of the velocity does not contain, the tangential one and on LP the normal one, are imposed weakly by the boundary terms of
    dissipative_forms (``wall_part``), and the work of the friction becomes heat. There is no viscous or diffusive flux through natural and open essential faces.

    Args:
        parameters: the configuration (``thermoviscousmetric`` block, ``spatial-discretization``, ``timestepping``).
        spaces: the model's spaces (None during symbolic tracing).
        vars: the variable set (CF or LP; buoyancy or entropy form).
        hamiltonian: the model's Hamiltonian (its velocity and thermodynamic derivatives are read).
        thermodynamics: the model's ModelThermodynamics (dry or moist).
        entropy_functional: the model's MoistEntropy (its aux are read in buoyancy form).
        initcond: the initial condition (its flow numbers, for ``Re``).
        boundary: the model's BoundaryData or H1Boundary (None: a periodic mesh).

    Raises:
        ValueError: an invalid block or a model it does not support (dimswe.thermoviscous), or a
            ``LieSplit`` without an entry for the bracket.
    """

    name = THERMOVISCOUSMETRIC

    def __init__(self, parameters, spaces, vars, hamiltonian, thermodynamics, entropy_functional, initcond, boundary=None):
        """Parse and check the block, choose the derivatives to read, set up measures and coefficient spaces."""
        flow = getattr(initcond, 'flow', None)
        self.config = config = parse_thermoviscous_config(parameters, flow)
        self.spaces = spaces
        self.vars = vars
        self.hamiltonian = hamiltonian
        self.thermodynamics = thermodynamics
        self.entropy_functional = entropy_functional
        self.flow = flow
        self.parameters = parameters
        self.moist = thermodynamics.moist
        self.thermo_variable = vars.entropy_name
        self.formulation, self.velocity_name, self.velocity_derivative = self._layout(vars)
        disc = parameters['spatial-discretization']
        self.order, self.dim = disc['order'], parameters['mesh']['dim']
        # every family is the Q complex on intervals
        self.family = disc.get('family', 'Q') if self.dim > 1 else 'Q'
        self.degree = rule_degree(self.formulation, self.order, self.family)
        check_thermoviscous_setup(config, self.moist, self.dim, flow.coriolis > 0, self.formulation, self.order, self.family,
                                  walls=boundary is not None and boundary.has_walls)
        if parameters['timestepping']['method'] == 'LieSplit' and lie_split_stage(parameters, self.name) is None:
            raise ValueError('model.metric_bracket lists ' + self.name + ', but no entry of timestepping.termlist advances it')
        # the part of the velocity that the bracket sets to 0 at the walls: what its space does not
        walls = boundary is not None and boundary.has_walls
        weak = walls and boundary.constrained_variable is None
        self.wall_part = None if not walls else 'full' if weak and config.no_slip else 'normal' if weak else 'tangential' if config.no_slip else None
        self.coeff_names = config.coeffs
        self.viscous = config.active('nu') or config.active('lam')
        on_surface = spaces is not None and is_surface_mesh(spaces.mesh)
        # the viscous stress of v, with a solve for its tendency, or of the energy derivative
        self.uses_v = resolve_velocity(config, self.formulation, on_surface) == 'U' and self.viscous
        self.velocity_source = self.velocity_name if self.uses_v else self.velocity_derivative
        self.surface, self.odd_profile = None, 1.0
        # the water densities whose functional derivatives enter: the vapour channel, slopes and coupled reactions
        slopes = config.couplings('s_') + config.couplings('o_')
        carried = {name[0] for name in slopes} | {a for name in config.couplings('a_') for a in BULK_REACTIONS[name]}
        self.species = tuple(a for a in ('v', 'c', 'r') if a in carried or (a == 'v' and config.active('D_v')))
        self.time_step = None
        self.network = None
        if spaces is not None:
            from firedrake import FacetNormal, FunctionSpace
            from .dissipative_forms import bracket_measures
            mesh = spaces.mesh
            self.measures = bracket_measures(mesh, self.degree, () if self.wall_part is None else boundary.wall_faces)
            self.normal = FacetNormal(mesh)
            if on_surface:
                self._set_up_surface(mesh)
            self.coeff_spaces = {name: FunctionSpace(mesh, 'R', 0) for name in self.coeff_names}
            self.cell_size = smallest_cell_size(mesh)
            # Δ² of the eddy viscosity: the squared spacing of the nodes in each cell
            self.width_squared = node_spacing_squared(mesh, self.degree) if config.eddy else None
            if config.network is not None:
                self._build_network(mesh)
            if parameters['timestepping'].get('dt_type', 'direct') == 'direct':
                self.set_timestep(parameters['timestepping'].get('dt'))

    def _set_up_surface(self, mesh):
        """The strain rate on a surface, on spheres with the discrete rotations it is measured against, and the profile of the odd slopes."""
        from firedrake import Function
        from .surface_viscosity import CartesianStrain, SurfaceStrain, is_sphere, rotation_fields
        if self.formulation == 'cf':
            fields = rotation_fields(self.velocity_space(), self.degree) if self.viscous and is_sphere(mesh) else None
            self.surface, self.rotation_free = SurfaceStrain(mesh, self.normal, fields), fields is not None
        else:
            # nodally tangential velocities on a sphere, which contain the rotations if the mesh has no higher degree
            self.surface = CartesianStrain(mesh, self.normal)
            self.rotation_free = self.viscous and surface_mesh_degree(self.parameters) <= cartesian_velocity_degree(self.parameters)
        if self.config.couplings('o_'):
            self.odd_profile = Function(self.spaces.CG, name='odd_slope_profile')

    def initialize(self, varexpr):
        """Set the profile of the odd slopes on a surface, ``f/2Ω``, from the Coriolis parameter of the initial condition."""
        if self.surface is not None and self.config.couplings('o_'):
            self.odd_profile.interpolate(varexpr['coriolis'] / self.flow.coriolis)

    #: True when solid-body rotation has no friction (viscosity on a sphere). The initial velocity of CF is then projected with a direct solve.
    rotation_free = False

    def velocity_space(self):
        """The space of the prognostic velocity or momentum."""
        return self.vars.momentum.space(self.spaces)

    def _build_network(self, mesh):
        """The network of the learned coefficients (Firedrake main), its weights and its operator.

        It is evaluated at the nodes of a discontinuous space (NodalPointSpace), which are the quadrature points of the bracket in
        the cells and on the facets. So the weights of the form are positive where the argument for its sign needs them.
        """
        from .ml.compat import check_learned_components_support
        check_learned_components_support()
        from .ml.networks import load_params
        from .ml.point_spaces import nodal_point_space
        from .ml.pointwise_operator import network_operator
        from .ml.transport_coefficients import transport_network
        from .ml.weights import set_weights, weights_function
        config = self.config.network
        self.network = transport_network(config, self.moist)
        self.weights = weights_function(mesh, self.network.n_params, name=self.name + '_transport_weights')
        set_weights(self.weights, self.network.init_params(config.seed) if config.weights_file is None
                    else load_params(config.weights_file, self.network))
        self.network_outputs = network_operator(self.network, nodal_point_space(mesh, self.degree), name='transport')

    #: True where the mass matrix is lumped (H1): ``(h z, P)`` is then a division by the depth at the nodes, which ``rhs`` does
    divides_at_nodes = False
    #: names of the derivatives that do not jump between cells (dimswe.dissipative_forms.FunctionalDerivatives)
    continuous = frozenset()

    @staticmethod
    def _layout(vars):
        """(formulation, velocity variable, aux variable of its energy derivative): CF has ``v`` and ``F``, LP ``m`` and ``u``."""
        momentum = vars.momentum
        return 'cf' if momentum.name == 'v' else 'lp', momentum.name, momentum.dfdx_name

    @property
    def stiffness_key(self):
        """The formulation in STIFFNESS_CONSTANTS (the DG densities' eigenvalues do not depend on ``lump_mass``).

        On triangles CF has its own constants for the velocity spaces RT (family ``P-``) and BDM (``P+``).
        """
        if self.family == 'Q':
            return self.formulation
        return 'cf-bdm' if self.formulation == 'cf' and self.family == 'P+' else self.formulation + '-triangle'

    # --- the time step --------------------------------------------------------------------

    def set_timestep(self, dt):
        """Check the time step against the stability limit of the diffusive terms (a warning beyond it).

        The model calls it again when ``dt_type: cfl`` has computed the step.
        """
        config = self.config.with_eddy_viscosity(self.typical_eddy_viscosity())
        self.time_step = diffusive_time_step(self.parameters, config, self.stiffness_key, self.degree, self.cell_size, dt,
                                             self.thermodynamics.entropy, self.stiffness_factors())
        network = self.config.network
        warn_if_unstable(self.time_step, *((network.max_factor, network.power) if network is not None and network.bounded else ()))

    def stiffness_factors(self):
        """The factors of the four constants in the time-step rule: 1 on flat meshes (dimswe.thermoviscous.surface_stiffness_factors)."""
        if self.surface is None:
            return 1.0, 1.0, 1.0, 1.0
        mesh = self.spaces.mesh
        return surface_stiffness_factors(self.stiffness_key, self.cell_size, ufl_attribute(mesh.ufl_cell(), 'cellname') == 'quadrilateral',
                                         mesh.coordinates.function_space().ufl_element().degree())

    def typical_eddy_viscosity(self):
        """``(C_s Δ)² S`` for the smallest cell and the strain rate ``Fr/ℓ*`` of the initial flow (0 without a velocity scale).

        The time-step check uses it. The strain rate changes during a run: the statistic ``eddy_viscosity_max`` records the largest value.
        """
        Fr = getattr(self.flow, 'Fr', None)
        if not self.config.values['C_s'] or not isinstance(Fr, (int, float)):
            return 0.0
        return eddy_viscosity(self.config.values['C_s'], (self.cell_size / self.degree) ** 2, (Fr / self.flow.flow_length) ** 2)

    def setup_report(self):
        """Lines for the setup log: the coefficients, their numbers and the time-step ratio."""
        values = {name: self.config.values[name] for name in DIAGONAL_COEFFS if self.config.active(name)}
        if self.config.eddy:
            # without the constant part a coefficient that only has an eddy part is not listed
            values = {name: value for name, value in values.items() if value}
        lines = transport_report(self.flow, values, self.cell_size) + coupling_report(self.config, self.thermodynamics.entropy)
        if self.surface is not None and self.viscous:
            lines.append(self.name + (': on a sphere solid-body rotation has no friction' if self.rotation_free else
                                      ': the surface is not a sphere about the origin, so the friction of its rigid motions vanishes only as the mesh is refined'
                                      if self.formulation == 'cf' else
                                      ': mesh.degree is above the degree of the velocity, so the friction of solid-body rotation vanishes only as the mesh is refined'))
        if self.config.eddy:
            numbers = [name + ' = ' + format(self.config.values[name], '.4g') for name in EDDY_COEFFS if self.config.values[name]]
            lines.append('eddy viscosity (C_s Delta)^2 S: ' + ', '.join(numbers) + '; ' + format(self.typical_eddy_viscosity(), '.3g')
                         + ' c L at the strain rate Fr/l* of the initial flow')
        if self.time_step is not None:
            lines.append(self.name + ': ' + str(self.time_step))
        if self.config.network is not None:
            lines.append(self.name + ': a network changes ' + ', '.join(self.config.network.outputs) + ' (the values above are the scalars)')
        return lines + water_limiter_advice(self.parameters, self.config, self.thermo_variable != 'S')

    def flow_constants(self, flow):
        """What the bracket takes from the flow numbers of the initial condition: ``ν`` when ``Re`` gives it.

        It is fixed when the model is built, so a model cannot be used with an initial condition that gives another value
        (Model.get_initial_expressions and the joint optimization of several truth runs check this).

        Args:
            flow: FlowNumbers of an initial condition; ``Fr`` may be symbolic.

        Returns:
            ``{name: value}``, empty when ``nu`` is given directly.
        """
        viscosity = self.config.flow_viscosity(flow)
        return {} if viscosity is None else {self.name + '.nu (from Re)': viscosity}

    # --- network weights ------------------------------------------------------------------

    def get_network_weights(self):
        """The weights of the learned coefficients (none without a network)."""
        return [('transport', self.weights)] if self.network is not None else []

    def get_networks(self):
        """``{'transport': network}`` (empty without a network)."""
        return {'transport': self.network} if self.network is not None else {}

    def save_weights(self, path):
        """Save the weights with the network configuration (dimswe.ml.networks.save_params)."""
        from .ml.networks import save_params
        from .ml.weights import get_weights
        save_params(path, self.network, get_weights(self.weights))

    # --- aux variables it reads -----------------------------------------------------------

    @property
    def dissipative(self):
        """True when the bracket itself acts (cloud and rain diffusion are outside it)."""
        return self.viscous or self.config.active('kappa') or self.config.active('D_v')

    def hamiltonian_aux_names(self):
        """The energy derivatives read: ``F`` or ``u`` with viscosity (not with ``velocity: U``), ``B_S`` (or ``B_Eta``, and ``B_Qv`` when moist)."""
        if not self.dissipative:
            return []
        names = [self.velocity_derivative] if self.viscous and not self.uses_v else []
        if self.thermo_variable == 'S':
            return names + ['B_S']
        return names + ['B_Eta'] + (['B_Qv'] if self.config.reads_vapour else [])

    def entropy_aux_names(self):
        """The entropy derivatives read: ``dSdS`` and, when the vapour's enters, ``dSdQv`` (none in entropy form)."""
        if self.thermo_variable != 'S' or not self.dissipative:
            return []
        return ['dSdS'] + (['dSdQv'] if self.config.reads_vapour else [])

    def derivative_sources(self):
        """[(functional, aux names)]: the projected derivatives the bracket reads, for the statistics."""
        return [(self.hamiltonian, self.hamiltonian_aux_names()), (self.entropy_functional, self.entropy_aux_names())]

    # --- coefficients ---------------------------------------------------------------------

    def has_coeff(self):
        """True when some coefficients are optimizable."""
        return bool(self.coeff_names)

    def get_coeff(self):
        """[name, R space] for each optimizable coefficient."""
        return [[name, self.coeff_spaces[name]] for name in self.coeff_names]

    def set_coeffs(self, parameters, coeff):
        """Assign the optimizable coefficients: the block's entry (a dict), or the parsed value (``Re``, a tied λ)."""
        for name in self.coeff_names:
            value = parameters.get(name)
            coeff[name].assign(self.config.values[name] if value is None else float(value))

    def get_coeff_bounds(self):
        """``[0, ∞)`` for viscosities, diffusivities and ``C_s``, ``[0.05, ∞)`` for ``Pr_t``, ``Sc_t``, none for slopes and couplings."""
        return self.config.bounds()

    def get_coeff_scaling_factors(self):
        """The sizes of the configured values as scales for the optimizer.

        Where one is 0: a small diffusivity, a slope of 1, and the ``a`` that converts one unit of q0 per unit of convergence.
        """
        return np.array([self._scale(name) for name in self.coeff_names])

    def _scale(self, name):
        """The size of a coefficient: its configured value, or a default where that is 0."""
        if self.config.values[name] != 0:
            return abs(self.config.values[name])
        if name in DIAGONAL_COEFFS:
            return _SMALL_DIFFUSIVITY
        if name == 'C_s':
            return 0.1
        return 1.0 / (self.config.values['lam'] or _SMALL_DIFFUSIVITY) if name in BULK_COEFFS else 1.0

    def _coefficient(self, name, coeff):
        """A coefficient: its Function when optimizable, else the block's value (a tied λ is ``2ν``)."""
        if name == 'lam' and self.config.bulk_tied:
            return 2.0 * self._coefficient('nu', coeff)
        if name in self.coeff_names and coeff:
            return coeff[name]
        return self.config.values[name]

    def coefficients(self, xvars, coeff):
        """``{name: value}`` of every coefficient at a state: the scalars, changed by the network where there is one.

        The network multiplies viscosities, diffusivities and ``C_s``, ``Pr_t``, ``Sc_t`` by a positive factor and adds to slopes and
        couplings (dimswe.ml.transport_coefficients). The viscosity and the diffusivities are returned with their eddy parts,
        and a tied λ follows the whole ν.
        """
        tied = self.config.bulk_tied
        values = {name: self._coefficient(name, coeff) for name in THERMOVISCOUS_COEFFS if not (tied and name == 'lam')}
        if self.network is not None:
            from firedrake import exp, ln, tanh
            outputs = self.network_outputs(*self.network_features(xvars, coeff), self.weights)
            for i, name in enumerate(self.config.network.outputs):
                if name not in POSITIVE_COEFFS:
                    values[name] = values[name] + self._scale(name) * outputs[i]
                elif self.config.network.mode == 'rates':
                    values[name] = values[name] * ln(1.0 + exp(outputs[i]))
                else:
                    # between 1/max_factor and max_factor, and exp(N) for small N
                    limit = math.log(self.config.network.max_factor)
                    values[name] = values[name] * exp(limit * tanh(outputs[i] / limit))
        if self.config.eddy:
            eddy = self.eddy_viscosity(xvars, values['C_s'])
            values['nu'] = values['nu'] + eddy
            for number, names in EDDY_DIFFUSIVITIES.items():
                if self.config.active(number):
                    values.update({name: values[name] + eddy / values[number] for name in names})
        if tied:
            values['lam'] = 2.0 * values['nu']
        return values

    def eddy_viscosity(self, xvars, constant):
        """``ν_t = (C_s Δ)² S`` at a state, from the discrete velocity inside each cell (dimswe.thermoviscous.eddy_viscosity).

        On a facet each side has its own value. The jump of the velocity between cells does not enter S.
        """
        from firedrake import inner, sqrt
        from .dissipative_forms import trace
        strain = self._strain_rate(xvars)
        return eddy_viscosity(constant, self.width_squared, 2.0 * inner(strain, strain) - trace(strain) ** 2, sqrt)

    def network_features(self, xvars, coeff):
        """The inputs of the network (dimswe.ml.transport_coefficients), as pointwise expressions of the state.

        They are those of pointwise_state_features and, with ``strain_features``, the invariants of the strain rate.
        """
        from firedrake import inner, ln
        from .dissipative_forms import trace
        features = pointwise_state_features(xvars, self.thermodynamics.entropy_for(coeff), self.hamiltonian.bottom_topography, self.thermo_variable,
                                            self.moist)
        if self.config.network.strain_features:
            strain = self._strain_rate(xvars)
            features += [ln(1.0 + inner(strain, strain)), ln(1.0 + trace(strain) ** 2)]
        return features

    # --- the bracket ----------------------------------------------------------------------

    def discrete_B_S(self, xvars):
        """The discrete energy derivative of ``S`` (buoyancy form): the projected aux ``B_S``."""
        return xvars['B_S']

    def _velocity(self, member, h):
        """``δF/δM`` (M the momentum density) from the derivative in the prognostic variable: ``v = M/h`` on CF and H1.

        With ``velocity: U`` the slots hold ``δF/δM`` itself: ``v`` and the test function of ``momentum_viscous``.
        """
        return member if self.formulation == 'lp' or self.uses_v else member / h

    def _strain_rate(self, xvars):
        """The strain rate of the state's velocity that the stress and everything that depends on it are made from."""
        from .dissipative_forms import strain_rate
        velocity = self._velocity(xvars[self.velocity_source], xvars['h'])
        return strain_rate(velocity) if self.surface is None else self.surface.strain(velocity)

    def _slot(self, values, h):
        """The FunctionalDerivatives of a dict of derivatives keyed by state variable (test functions or aux)."""
        from .dissipative_forms import FunctionalDerivatives
        velocity = values.get(self.velocity_name)
        species = {a: values['Q' + a] for a in ('v', 'c', 'r') if values.get('Q' + a) is not None}
        return FunctionalDerivatives(None if velocity is None else self._velocity(velocity, h), values.get(self.thermo_variable), species,
                                     self.continuous)

    def _entropy_slot(self, xvars):
        """The entropy's derivatives: ``dSdS``, ``dSdQv`` in buoyancy form, 1 in entropy form."""
        if self.thermo_variable == 'S':
            return self._slot({'S': xvars['dSdS'], 'Qv': xvars.get('dSdQv') if self.config.reads_vapour else None}, xvars['h'])
        return self._slot({'Eta': 1.0}, xvars['h'])

    def channels(self, xvars, coeff):
        """The Channel list at a state (with its aux values): only the processes that are on."""
        return self._channels(xvars, coeff, self.coefficients(xvars, coeff))

    def _channels(self, xvars, coeff, values):
        """As ``channels``, for given values of the coefficients (``coefficients``)."""
        from .dissipative_forms import ThermoviscousForces
        from .onsager import heat_mobility, limited_bulk_coupling, limited_slopes, vapour_mobility
        entropy = self.thermodynamics.entropy_for(coeff)
        h, on, couplings = xvars['h'], self.config.active, self.config.couplings
        qv = xvars['Qv'] / h if self.moist else None
        energy = {self.velocity_name: xvars[self.velocity_source] if self.viscous else None}
        if self.thermo_variable == 'S':
            # H_Qv = −L is constant in space, so it drives no flux, but it enters the affinities of the reactions
            theta, conversion, uniform = xvars['S'] / h, None, ('v', 'c', 'r')
            energy['S'] = self.discrete_B_S(xvars)
            energy['Qv'] = -self.thermodynamics.latent_energy(coeff) if couplings('a_') else None
            temperature = entropy.temperature(energy['S'], theta)
        else:
            theta, uniform = entropy.vartheta(xvars['Eta'] / h, qv), ('c', 'r')
            conversion = (entropy.eta_theta(theta), entropy.eta_q('Qv', qv) if self.moist else None)
            energy.update(Eta=xvars['B_Eta'], Qv=xvars['B_Qv'] if self.config.reads_vapour else None)
            temperature = xvars['B_Eta']
        forces = ThermoviscousForces(self._slot(energy, h), self.normal, uniform, conversion, self.surface, self.odd_profile)
        factors = {}
        if self.config.coupled:
            # cross fluxes and coupled rates vanish with the water they carry
            factors = species_factors({a: xvars['Q' + a] / h for a in ('v', 'c', 'r')}, self.config.coupling_scale)
        bulk = limited_bulk_coupling({name: values['a_' + name] for name in couplings('a_')}, factors)
        channels = forces.viscous_channels(2.0 * values['nu'] * h * temperature if on('nu') else None,
                                           values['lam'] * h * temperature if on('lam') else None, bulk, self.wall_part)
        diagonal = {}
        if on('kappa'):
            diagonal['theta'] = heat_mobility(entropy, h, theta, values['kappa'])
        if on('D_v'):
            diagonal['v'] = vapour_mobility(entropy, h, qv, values['D_v'])
        slopes, odd_slopes = (limited_slopes({name: values[prefix + name] for name in couplings(prefix)}, factors)
                              for prefix in ('s_', 'o_'))
        return channels + forces.transport_channels(diagonal, slopes, odd_slopes)

    def rhs(self, xvars, t, coeff, xhats):
        """``−(x̂, S)`` plus the neutral diffusion of cloud and rain (``M ẋ + rhs = 0``)."""
        from firedrake import inner
        from .dissipative_forms import dissipative_form, neutral_diffusion_form
        # with every coefficient 0 the stage needs a form that changes nothing
        form = 0 if self.config.dissipates else _zero_form(xvars['h'], xhats['h'], self.measures.dx)
        values = self.coefficients(xvars, coeff) if self.config.dissipates else {}
        if self.dissipative:
            tests = {name: xhats[name] for name in (self.velocity_name, self.thermo_variable) + tuple('Q' + a for a in self.species)}
            if self.uses_v:
                tendency = xvars[VISCOUS_MOMENTUM] / xvars['h'] if self.divides_at_nodes else xvars[VISCOUS_MOMENTUM]
                form = form + inner(tests.pop(self.velocity_name), tendency) * self.spaces.dx
            form = form - dissipative_form(self._channels(xvars, coeff, values), self._slot(tests, xvars['h']), self._entropy_slot(xvars),
                                           self.measures, self.config.penalty)
        for name, density in (('D_c', 'Qc'), ('D_r', 'Qr')):
            if self.config.active(name):
                form = form + neutral_diffusion_form(xhats[density], xvars[density], xvars['h'], values[name],
                                                     self.normal, self.measures, self.config.penalty)
        return form

    def get_dependent_aux(self):
        """``momentum_viscous`` with ``velocity: U`` (class docstring), else nothing."""
        return [(VISCOUS_MOMENTUM, self.velocity_space())] if self.uses_v else []

    def compute_dependent_aux_expressions(self, xvars, t, coeff, hats, expressions):
        """Add ``(h z, P) = −B(z)``, with the sign of ``rhs``: B is the viscous part of ``(·, S)`` tested with ``z``.

        With ``divides_at_nodes`` it is ``(z, h P) = −B(z)`` for the field ``h P``, whose operator does not change.
        """
        if not self.uses_v:
            return
        from firedrake import inner
        from .dissipative_forms import dissipative_form
        z, h = hats[VISCOUS_MOMENTUM], xvars['h']
        viscous = [channel for channel in self.channels(xvars, coeff) if channel.name in ('shear', 'bulk')]
        form = dissipative_form(viscous, self._slot({self.velocity_name: z}, h), self._entropy_slot(xvars), self.measures, self.config.penalty)
        weight = 1.0 if self.divides_at_nodes else h
        expressions[VISCOUS_MOMENTUM] = [inner(z, weight * xvars[VISCOUS_MOMENTUM]) * self.spaces.dx, -form]

    # --- statistics -----------------------------------------------------------------------

    def production_processes(self):
        """The processes that produce entropy: among ``shear``, ``bulk``, ``heat`` and ``water``."""
        return tuple(process for process, name in (('shear', 'nu'), ('bulk', 'lam'), ('heat', 'kappa'), ('water', 'D_v'))
                     if self.config.active(name))

    def monitored_derivatives(self):
        """``('dSdS',)`` with viscosity in buoyancy form: the statistics record its smallest value.

        The discrete viscous stress is ``(dSdS/η_θ) h (2 ν D + λ (∇·u) I)`` with ``dSdS = P(η_θ)``. The projection of the positive
        ``η_θ`` could become negative where the buoyancy is badly under-resolved. Entropy production is non-negative even
        there, but the stress would then accelerate the shear.
        """
        return ('dSdS',) if self.viscous and self.thermo_variable == 'S' else ()

    def monitored_maxima(self, xvars, coeff):
        """``{'eddy_viscosity': (expression, space)}`` with ``C_s``: the statistics record its largest value at the space's nodes.

        The space is the discontinuous one of the bracket's degree, with nodes on the edges of the cells. With a learned ``C_s`` it is the value of the scalar.
        """
        if not self.config.eddy:
            return {}
        from firedrake import FunctionSpace
        return {'eddy_viscosity': (self.eddy_viscosity(xvars, self._coefficient('C_s', coeff)),
                                   FunctionSpace(self.spaces.mesh, 'DG', self.degree, variant='equispaced'))}

    def monitored_maxima_names(self):
        """The names of ``monitored_maxima``."""
        return ('eddy_viscosity',) if self.config.eddy else ()

    def entropy_production_forms(self, xvars, coeff):
        """``{process: form}``: each channel's part of ``(S, S)``, facet terms included (each one >= 0).

        Empty when no process produces entropy (only ``D_c`` or ``D_r``, or every coefficient 0): then the bracket reads
        no derivatives either (``derivative_sources``).
        """
        if not self.dissipative:
            return {}
        from .dissipative_forms import dissipative_form
        entropy = self._entropy_slot(xvars)
        return {channel.name: dissipative_form([channel], entropy, entropy, self.measures, self.config.penalty)
                for channel in self.channels(xvars, coeff)}


class MassFluxProjection(FunctionalBase):
    """``F_v = P(h v)``: the discrete derivative of the energy in the H1 velocity, as an aux variable.

    With ``H = ∫ h|v|²/2 + ...`` the derivative of the discrete energy in ``v`` is the L2 projection of ``h v`` into the
    CG velocity space, in the model's measure. The H1 dynamics uses ``h v`` itself, which is not a member of that space; a
    bracket that must annihilate the energy needs the projection.

    Args:
        spaces: the model's spaces (None during symbolic tracing).
    """

    name = 'F_v'

    def __init__(self, spaces):
        """Store the spaces."""
        self.spaces = spaces

    def get_aux_vars_list(self):
        """``['F_v']``."""
        return [self.name]

    def get_spacelist(self):
        """The CG velocity space."""
        return [self.spaces.CGV] if self.spaces is not None else []

    def compute_dfdx_expressions(self, xvars, t, coeff, xhats, expressions):
        """``(F̂, F_v) = (F̂, h v)``: a diagonal solve with ``lump_mass``."""
        from firedrake import inner
        dx, test = self.spaces.dx, xhats[self.name]
        expressions[self.name] = [inner(test, xvars[self.name]) * dx, inner(test, xvars['h'] * xvars['v']) * dx]


class ThermoViscousMetricPhysics(ThermoViscousMetricBracket, ForcingBase):
    """``thermoviscousmetric`` on the H1 model (``advdens-cf-h1``, buoyancy form), as a forcing term.

    The same bracket as ThermoViscousMetricBracket, with the H1 discrete derivatives:

    - the velocity ``F_v/h`` with ``F_v = P(h v)`` (MassFluxProjection), an aux variable of this term. With ``v`` itself
      the viscous heating would match the loss of kinetic energy only up to the discretization error. On spheres it is ``v``, with
      the solve for ``momentum_viscous`` that keeps the energy exact (``velocity: U`` of the base class);
    - ``B_S = h/2 + b`` pointwise, which lies in the CG ``S`` space (plus ``dB_S`` with a learned energy);
    - ``dSdS`` and ``dSdQv``, aux variables shared with ``threewaymetric`` when both brackets are on.

    ``v``, ``h`` and ``S`` are continuous, so viscosity and conduction have no facet terms: they are the Galerkin form.
    The DG1 water keeps the interior-penalty terms. It is a ``LieSplit`` stage of its own, next to ``dg1limiter`` and
    ``hyperviscosity``. Arguments as ThermoViscousMetricBracket.
    """

    continuous = frozenset(('velocity', 'thermal'))

    def __init__(self, parameters, spaces, vars, hamiltonian, thermodynamics, entropy_functional, initcond, boundary=None):
        """As ThermoViscousMetricBracket, with the projection of ``h v``."""
        self.lumped = bool(parameters['spatial-discretization'].get('lump_mass', False))
        self.mass_flux = MassFluxProjection(spaces)
        super().__init__(parameters, spaces, vars, hamiltonian, thermodynamics, entropy_functional, initcond, boundary)

    @staticmethod
    def _layout(vars):
        """H1 has the velocity ``v`` and the projected mass flux ``F_v``."""
        return 'h1', 'v', MassFluxProjection.name

    @property
    def divides_at_nodes(self):
        """With ``lump_mass`` the nodes are the points of the model's measure."""
        return self.lumped

    def velocity_space(self):
        """The CG velocity space."""
        return self.spaces.CGV

    @property
    def _reads_mass_flux(self):
        """Whether ``F_v`` is read: with viscosity, unless the stress is that of ``v``."""
        return self.viscous and not self.uses_v

    @property
    def stiffness_key(self):
        """``'h1-lumped'`` with ``lump_mass``: the lumped CG mass gives much smaller largest eigenvalues."""
        return 'h1-lumped' if self.lumped else super().stiffness_key

    def discrete_B_S(self, xvars):
        """``h/2 + b`` with the Hamiltonian's (CG) topography, plus ``dB_S`` with a learned energy (pointwise_B_S)."""
        return pointwise_B_S(self.hamiltonian, xvars)

    def hamiltonian_aux_names(self):
        """``['dB_S']`` with a learned energy, else none: the other H1 energy derivatives are pointwise or owned here."""
        return pointwise_B_S_aux_names(self.hamiltonian) if self.dissipative else []

    def derivative_sources(self):
        """``F_v``, the entropy derivatives and, with a learned energy, ``dB_S``, for the statistics."""
        sources = [(self.mass_flux, [self.mass_flux.name] if self._reads_mass_flux else []), (self.entropy_functional, self.entropy_aux_names())]
        if self.hamiltonian_aux_names():
            sources.append((self.hamiltonian.h1_derivatives, self.hamiltonian_aux_names()))
        return sources

    def get_aux_vars_list(self):
        """``F_v`` with viscosity (not on spheres), and the entropy derivatives read."""
        return ([self.mass_flux.name] if self._reads_mass_flux else []) + self.entropy_aux_names()

    def shared_aux_names(self):
        """The aux variables other metric terms of the H1 model may own as well (one entropy, one mass flux, one equation each)."""
        return self.get_aux_vars_list()

    def get_spacelist(self):
        """The spaces of ``get_aux_vars_list``: CG vector, then those of ``S`` and ``Qv``."""
        entropy_spaces = dict(zip(self.entropy_functional.get_aux_vars_list(), self.entropy_functional.get_spacelist()))
        return (self.mass_flux.get_spacelist() if self._reads_mass_flux else []) + [entropy_spaces[name] for name in self.entropy_aux_names()]

    def compute_aux_expressions(self, x, t, coeff, xhats, expressions):
        """The L2 projections of ``h v`` and of the entropy derivatives."""
        if self._reads_mass_flux:
            self.mass_flux.compute_dfdx_expressions(x, t, coeff, xhats, expressions)
        self.entropy_functional.compute_dfdx_expressions(x, t, coeff, xhats, expressions, names=self.entropy_aux_names())


def pointwise_state_features(xvars, entropy, topography, thermo_variable, moist):
    """The features ``(h − 1, θ − 1, q_v, q_c, q_r, q_sat − q_v, b)`` of learned coefficients (without water when dry), as expressions of the state.

    They use the pointwise ``ϖ = h/2 + b``, so the same state has the same coefficients in both thermodynamic forms.

    Args:
        xvars: dict of the state.
        entropy: the model's MoistEntropy.
        topography: ``b``.
        thermo_variable: ``'S'`` or ``'Eta'``.
        moist: whether the model has water.
    """
    h, b = xvars['h'], topography
    qv = xvars['Qv'] / h if moist else None
    theta = xvars['S'] / h if thermo_variable == 'S' else entropy.vartheta(xvars['Eta'] / h, qv)
    features = [h - 1.0, theta - 1.0]
    if moist:
        features += [qv, xvars['Qc'] / h, xvars['Qr'] / h, entropy.qsat(theta, h / 2.0 + b) - qv]
    return features + [b]


def _zero_form(depth, test, dx):
    """A form that assembles to zero. It contains the state, so its derivatives in the state are forms too."""
    from firedrake import Constant
    return Constant(0.0) * depth * test * dx


def node_spacing_squared(mesh, degree):
    """``Δ²`` in each cell, a DG0 Function: the squared spacing of the nodes of polynomials of a degree.

    ``Δ = (cell volume)^(1/dimension)/degree``, on triangles the leg of a right isosceles triangle of the cell's volume over the degree
    (as in smallest_cell_size).
    """
    from firedrake import CellVolume, Function, FunctionSpace
    triangles = ufl_attribute(mesh.ufl_cell(), 'cellname') == 'triangle'
    squared = Function(FunctionSpace(mesh, 'DG', 0), name='node_spacing_squared').interpolate(CellVolume(mesh))
    data = squared.dat.data
    data[...] = ((2.0 if triangles else 1.0) * data) ** (2.0 / ufl_attribute(mesh, 'topological_dimension')) / degree ** 2
    return squared


def smallest_cell_size(mesh):
    """The smallest cell spacing of a mesh: the uniform spacings DIMSWE sets on periodic boxes, else the smallest
    (cell volume)^(1/dimension). On triangles it is the smallest leg of a right isosceles triangle with the volume of the cell."""
    triangles = ufl_attribute(mesh.ufl_cell(), 'cellname') == 'triangle'
    spacings = [getattr(mesh, name) for name in ('dx', 'dy', 'dz') if isinstance(getattr(mesh, name, None), (int, float)) and not triangles]
    if spacings:
        return min(spacings)
    from firedrake import CellVolume, Function, FunctionSpace
    volume = Function(FunctionSpace(mesh, 'DG', 0)).interpolate(CellVolume(mesh))
    with volume.dat.vec_ro as values:
        return ((2.0 if triangles else 1.0) * values.min()[1]) ** (1.0 / ufl_attribute(mesh, 'topological_dimension'))
