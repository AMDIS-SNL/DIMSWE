"""Thermodynamics of the moist thermal shallow-water equations (plans/metriplectic-moist-tswe-plan.md, section 2).

This module holds everything pointwise about the moist thermodynamics of the Ripa-form thermal
shallow-water model, whose energy is ``H = ∫ |M|²/2h + ϖ S + Σ L_α Q_α`` with ``ϖ = h/2 + b``
(DIMSWE's ``B_S``) and ``S`` the buoyancy density (``s = S/h``, written ``θ`` below):

- the specific entropies ``η(θ, q_v)`` (:class:`DimsweEntropy`, :class:`IdealGasEntropy`), their
  derivatives and their inverse ``ϑ(η, q_v)`` in ``θ``;
- the temperature ``T = ϖ/η_θ``, the chemical potentials ``μ_α = L_α − T η_{q_α}`` and the affinities
  ``A_ρ = Σ_α ν^ρ_α (η_{q_α} − L_α/T)`` of the reactions ``cv`` (cloud ⇌ vapour), ``rv`` (rain → vapour)
  and ``cr`` (cloud → rain);
- the saturation mixing ratio ``q_sat(θ, ϖ)``, the zero of the condensation affinity, and the
  energy-conserving saturation adjustment (:func:`saturation_adjustment`) by Newton steps;
- the conversions between the buoyancy density ``S`` and the entropy density ``Eta = h η``;
- the condensate switches of the ``threewaymetric`` mobilities;
- the ``thermodynamics`` configuration block.

Latent energies follow DIMSWE's sign convention, ``L_v = −L``, ``L_c = L_r = 0`` with ``L > 0``:
condensation lowers the buoyancy, and the energy it removes from ``ϖ S`` is stored as latent energy.

Every function works on numpy values (floats or arrays), on JAX arrays and on UFL expressions alike: the math
namespace is picked from the arguments, so the numpy results are exact twins of the UFL forms
used in the model, and the JAX ones can be differentiated in a network's weights. Neither numpy nor UFL inputs need Firedrake, and UFL is imported only when an
argument is a UFL expression.

The DIMSWE-compatible entropy, the saturation adjustment and the relation of today's
ThreeWayPhysics to them are derived in the working note *Metriplectic moist thermal shallow water
in Ripa's form* (2026-12-18).
"""

import dataclasses
import math
import sys

import numpy as np

#: The water species, in the order of the variable sets.
SPECIES = ('Qv', 'Qc', 'Qr')

#: Stoichiometry ν^ρ_α of the reactions, forward direction: cv is evaporation (cloud to vapour),
#: rv rain evaporation, cr autoconversion (cloud to rain). Species not listed have ν = 0.
REACTIONS = {
    'cv': {'Qv': 1, 'Qc': -1},
    'rv': {'Qv': 1, 'Qr': -1},
    'cr': {'Qc': -1, 'Qr': 1},
}

#: Entropies selectable as ``model.entropy``.
ENTROPIES = ('dimswe', 'idealgas')

#: Condensate switches selectable as ``threewaymetric.switch``.
SWITCHES = ('rational', 'tanh')


# --------------------------------------------------------------------------------------------
# math namespaces: numpy for numbers and arrays, UFL for UFL expressions, JAX for JAX arrays
# --------------------------------------------------------------------------------------------

class _NumpyMath:
    """numpy versions of the elementary functions used in this module."""
    exp = staticmethod(np.exp)
    ln = staticmethod(np.log)
    sqrt = staticmethod(np.sqrt)
    tanh = staticmethod(np.tanh)
    max_value = staticmethod(np.maximum)
    min_value = staticmethod(np.minimum)

    @staticmethod
    def where_lt(a, b, x, y):
        """x where a < b, else y."""
        return np.where(np.asarray(a) < np.asarray(b), x, y)


class _UflMath:
    """UFL versions of the elementary functions used in this module (UFL imported on first use)."""

    def __init__(self):
        """Import UFL and bind its functions."""
        import ufl
        self._ufl = ufl
        self.exp = ufl.exp
        self.ln = ufl.ln
        self.sqrt = ufl.sqrt
        self.tanh = ufl.tanh
        self.max_value = ufl.max_value
        self.min_value = ufl.min_value

    def where_lt(self, a, b, x, y):
        """x where a < b, else y (a UFL conditional)."""
        return self._ufl.conditional(self._ufl.lt(a, b), x, y)


class _JaxMath:
    """JAX versions of the elementary functions used in this module (built once a JAX array is seen)."""

    def __init__(self):
        """Bind the functions of jax.numpy."""
        import jax.numpy as jnp
        self._jnp = jnp
        self.exp = jnp.exp
        self.ln = jnp.log
        self.sqrt = jnp.sqrt
        self.tanh = jnp.tanh
        self.max_value = jnp.maximum
        self.min_value = jnp.minimum

    def where_lt(self, a, b, x, y):
        """x where a < b, else y."""
        return self._jnp.where(self._jnp.asarray(a) < self._jnp.asarray(b), x, y)


_NUMPY_MATH = _NumpyMath()
_UFL_MATH = None
_JAX_MATH = None


def _is_ufl(value):
    """True if value is a UFL expression (False without UFL installed)."""
    try:
        from ufl.core.expr import Expr
    except ImportError:  # pragma: no cover - UFL is always present with Firedrake
        return False
    return isinstance(value, Expr)


def _is_jax(value):
    """True if value is a JAX array or a traced one. JAX is not imported: without it there are no such values."""
    jax = sys.modules.get('jax')
    return jax is not None and isinstance(value, jax.Array)


def math_for(*values):
    """Return the math namespace for these values: UFL if any is a UFL expression, JAX if any is a JAX array, else numpy.

    Args:
        *values: the arguments of a thermodynamic function (numbers, numpy or JAX arrays, or UFL expressions).

    Returns:
        An object with ``exp``, ``ln``, ``tanh``, ``max_value``, ``min_value`` and ``where_lt``.
    """
    global _UFL_MATH, _JAX_MATH
    if any(_is_ufl(value) for value in values):
        if _UFL_MATH is None:
            _UFL_MATH = _UflMath()
        return _UFL_MATH
    if any(_is_jax(value) for value in values):
        if _JAX_MATH is None:
            _JAX_MATH = _JaxMath()
        return _JAX_MATH
    return _NUMPY_MATH


# --------------------------------------------------------------------------------------------
# latent energies and reactions
# --------------------------------------------------------------------------------------------

def latent_energies(L):
    """Latent energies per unit of each water density, in DIMSWE's convention.

    Args:
        L: the latent energy ``L = L_c − L_v > 0`` (m²/s²).

    Returns:
        dict ``{'Qv': −L, 'Qc': 0, 'Qr': 0}``.
    """
    return {'Qv': -L, 'Qc': 0.0, 'Qr': 0.0}


def latent_energy_change(reaction, L):
    """``ΔL_ρ = Σ_α L_α ν^ρ_α`` of a reaction: −L for ``cv`` and ``rv``, 0 for ``cr``.

    Args:
        reaction: ``'cv'``, ``'rv'`` or ``'cr'``.
        L: the latent energy.

    Returns:
        ΔL_ρ (same type as L).
    """
    latent = latent_energies(L)
    return sum(nu * latent[name] for name, nu in REACTIONS[reaction].items())


def latent_energy_from_dimswe(L_D, g, H0):
    """Convert the old ``threewayphysics.L`` (heating ``β² = g L_D``) to the latent energy ``L``.

    The old heating ``ds = β² dq_v`` equals the energy-conserving heating ``ds = (L/ϖ) dq_v`` at the
    reference ``ϖ0 = H0/2``, so ``L = g L_D H0/2``.

    Args:
        L_D: the old ``threewayphysics.L``.
        g: gravitational acceleration of the initial condition.
        H0: reference depth of the initial condition.

    Returns:
        The latent energy L (m²/s²).
    """
    return g * L_D * H0 / 2.


# --------------------------------------------------------------------------------------------
# entropies
# --------------------------------------------------------------------------------------------

def _check_positive(obj, name, owner):
    """Raise unless ``obj.<name>`` is a positive number or a UFL value (an optimizable coefficient)."""
    value = getattr(obj, name)
    if _is_ufl(value):
        return
    if value is None or not value > 0:
        raise ValueError(owner + " needs a positive " + name + ", got " + repr(value))


class MoistEntropy:
    """A specific entropy ``η(θ, q_v) = η_d(θ) + η_m(q_v)`` with its thermodynamics.

    Subclasses define the dry part (``eta_dry`` and its first two derivatives, ``vartheta_dry``, its
    inverse), the moist part (``eta_moist`` and two derivatives) and the saturation mixing ratio
    (``qsat``, ``qsat_theta``, ``mobility_scale``). The entropy does not depend on ``q_c`` or ``q_r``, so
    autoconversion has zero affinity and only vapour enters the affinities.

    Attributes:
        L: latent energy ``L = L_c − L_v``.
        moist: False for a dry entropy (no ``η_m``; the moist methods raise).
    """

    L = None
    moist = True

    # --- species ------------------------------------------------------------------------

    @property
    def depends_on(self):
        """The water species the entropy depends on: ``('Qv',)``, or ``()`` for a dry entropy."""
        return ('Qv',) if self.moist else ()

    def _check_moist(self):
        """Raise for a dry entropy asked for moisture terms."""
        if not self.moist:
            raise ValueError(type(self).__name__ + " is dry (moist=False); it has no moisture terms")

    # --- the entropy and its derivatives ------------------------------------------------

    def eta(self, theta, qv=None):
        """Specific entropy ``η = η_d(θ) + η_m(q_v)`` (``η_d`` alone for a dry entropy or ``qv=None``)."""
        if qv is None or not self.moist:
            return self.eta_dry(theta)
        return self.eta_dry(theta) + self.eta_moist(qv)

    def eta_theta(self, theta):
        """``∂η/∂θ = η_d'(θ)``, positive."""
        return self.eta_dry_theta(theta)

    def eta_thetatheta(self, theta):
        """``∂²η/∂θ² = η_d''(θ)``, negative (concavity)."""
        return self.eta_dry_thetatheta(theta)

    def eta_q(self, species, qv):
        """``∂η/∂q_α``: ``η_m'(q_v)`` for vapour, 0 for cloud and rain.

        Args:
            species: ``'Qv'``, ``'Qc'`` or ``'Qr'``.
            qv: vapour mixing ratio.
        """
        if species not in SPECIES:
            raise ValueError("unknown species " + repr(species) + "; expected one of " + str(SPECIES))
        if species == 'Qv' and self.moist:
            return self.eta_moist_qv(qv)
        return 0.0 * qv if qv is not None else 0.0

    def vartheta(self, eta, qv=None):
        """The buoyancy ``θ = ϑ(η, q_v)``: the inverse of ``η`` in ``θ`` at fixed ``q_v``."""
        dry = eta if (qv is None or not self.moist) else eta - self.eta_moist(qv)
        return self.vartheta_dry(dry)

    # --- temperature, chemical potentials, affinities -------------------------------------

    def temperature(self, varpi, theta):
        """``T = ϖ/η_θ`` (positive for ``ϖ > 0``).

        Args:
            varpi: thermal potential ``ϖ = δH/δS`` (``h/2 + b``, or a learned or projected ``B_S``).
            theta: buoyancy ``s = S/h``.
        """
        return varpi / self.eta_theta(theta)

    def chemical_potential(self, species, varpi, theta, qv):
        """``μ_α = L_α − T η_{q_α}``."""
        return latent_energies(self.L)[species] - self.temperature(varpi, theta) * self.eta_q(species, qv)

    def affinity(self, reaction, varpi, theta, qv):
        """Affinity ``A_ρ = Σ_α ν^ρ_α (η_{q_α} − L_α/T) = −(1/T) Σ_α ν^ρ_α μ_α`` (zero for ``cr``).

        A positive affinity drives the reaction forward (evaporation for ``cv`` and ``rv``).

        Args:
            reaction: ``'cv'``, ``'rv'`` or ``'cr'``.
            varpi: thermal potential.
            theta: buoyancy.
            qv: vapour mixing ratio.
        """
        self._check_moist()
        latent = latent_energies(self.L)
        inverse_temperature = self.eta_theta(theta) / varpi
        return sum(nu * (self.eta_q(name, qv) - latent[name] * inverse_temperature)
                   for name, nu in REACTIONS[reaction].items())

    # --- saturation ---------------------------------------------------------------------

    def qsat(self, theta, varpi):
        """Saturation mixing ratio: the zero of the condensation affinity ``A_cv`` in ``q_v``."""
        raise NotImplementedError

    def qsat_theta(self, theta, varpi):
        """``∂q_sat/∂θ`` at fixed ``ϖ``."""
        raise NotImplementedError

    def mobility_scale(self, theta, varpi, qv):
        """Positive ``Λ̄`` with ``Λ̄ A_cv ≈ q_sat − q_v`` near saturation (exact for the DIMSWE entropy)."""
        raise NotImplementedError

    def vapour_at_humidity(self, eta, varpi, humidity, newton_iterations=8):
        """The vapour ``q_v`` of a state of given specific entropy at relative humidity ``r``.

        Solves ``q_v = r q_sat(ϑ(η, q_v), ϖ)``: the buoyancy depends on the vapour at fixed entropy (through
        ``η_m``), so the vapour of an entropy-supplied initial condition is implicit. This base version takes
        ``newton_iterations`` unrolled Newton steps from ``q_v = r q_sat(ϑ_d(η), ϖ)`` (the dry buoyancy); the
        DIMSWE entropy overrides it with its closed form.

        Args:
            eta: specific entropy (number, array or UFL expression).
            varpi: thermal potential ``h/2 + b``.
            humidity: relative humidity ``r = 1 − ζ`` (``ζ`` the subsaturation), above 1 for a supersaturated state.
            newton_iterations: Newton steps of the base version.

        Returns:
            The vapour mixing ratio (same kind as the arguments).
        """
        self._check_moist()
        qv = humidity * self.qsat(self.vartheta_dry(eta), varpi)
        for _ in range(newton_iterations):
            theta = self.vartheta(eta, qv)
            # d theta/d q_v at fixed eta is -eta_q/eta_theta
            dtheta = -self.eta_moist_qv(qv) / self.eta_theta(theta)
            residual = qv - humidity * self.qsat(theta, varpi)
            qv = qv - residual / (1. - humidity * self.qsat_theta(theta, varpi) * dtheta)
        return qv


@dataclasses.dataclass(frozen=True)
class DimsweEntropy(MoistEntropy):
    """The entropy whose saturation curve is DIMSWE's (plan section 2, note "DIMSWE-compatible entropy").

    ``η_d(θ) = c (g/α)(1 − e^{−α(θ−g)/g})`` and ``η_m(q_v) = −c L q_v²/(q0 H0)``, so that

    - ``η_θ = c e^{−α(θ−g)/g}``, ``T = ϖ e^{α(θ−g)/g}/c``;
    - the condensation affinity is linear, ``A_cv = (2cL/(q0 H0))(q_sat − q_v)``;
    - ``q_sat = q0 H0 e^{α(1−θ/g)}/(2ϖ)``, which is DIMSWE's ``q0 H0 e^{20(1−s/g)}/(h + B)`` for ``b = 0`` and
      ``α = 20`` (with topography, ``2ϖ = h + 2b`` replaces ``h + b``).

    Within separable entropies this is the only one with that saturation curve, up to the overall
    scale ``c`` (``entropy_scale``), which multiplies ``η`` and divides ``T``, and additive constants. To
    first order, ``η_d ≈ c (θ − g)``: the entropy anomaly is the buoyancy anomaly.

    Attributes:
        g: gravitational acceleration (the reference buoyancy).
        q0: reference saturation mixing ratio of the initial condition.
        H0: reference depth of the initial condition.
        L: latent energy.
        alpha: saturation exponent (DIMSWE: 20).
        entropy_scale: the overall scale c of η (default 1).
        moist: False for the dry entropy ``η_d`` alone (used by ``tswe`` in entropy form).
    """

    g: float
    q0: float = None
    H0: float = None
    L: float = None
    alpha: float = 20.0
    entropy_scale: float = 1.0
    moist: bool = True

    def __post_init__(self):
        """Check the constants (numbers only: L and alpha may be UFL coefficients when optimizable)."""
        for name in ('g', 'alpha', 'entropy_scale'):
            _check_positive(self, name, "DimsweEntropy")
        if self.moist:
            for name in ('q0', 'H0', 'L'):
                _check_positive(self, name, "the moist DimsweEntropy")

    def _decay(self, theta):
        """``e^{−α(θ−g)/g}``."""
        return math_for(theta).exp(-self.alpha * (theta - self.g) / self.g)

    @property
    def max_dry_entropy(self):
        """Supremum ``c g/α`` of ``η_d`` (as θ → ∞); ``ϑ`` is defined below it."""
        return self.entropy_scale * self.g / self.alpha

    def eta_dry(self, theta):
        """``η_d = c (g/α)(1 − e^{−α(θ−g)/g})``."""
        return self.max_dry_entropy * (1. - self._decay(theta))

    def eta_dry_theta(self, theta):
        """``η_d' = c e^{−α(θ−g)/g}``."""
        return self.entropy_scale * self._decay(theta)

    def eta_dry_thetatheta(self, theta):
        """``η_d'' = −c (α/g) e^{−α(θ−g)/g}``."""
        return -self.entropy_scale * self.alpha / self.g * self._decay(theta)

    def vartheta_dry(self, eta_dry):
        """Inverse of ``η_d``: ``θ = g − (g/α) ln(1 − η_d/(c g/α))``, for ``η_d < c g/α``."""
        return self.g - self.g / self.alpha * math_for(eta_dry).ln(1. - eta_dry / self.max_dry_entropy)

    def eta_moist(self, qv):
        """``η_m = −c L q_v²/(q0 H0)``."""
        self._check_moist()
        return -self.entropy_scale * self.L * qv * qv / (self.q0 * self.H0)

    def eta_moist_qv(self, qv):
        """``η_m' = −2 c L q_v/(q0 H0)``."""
        self._check_moist()
        return -2. * self.entropy_scale * self.L * qv / (self.q0 * self.H0)

    def eta_moist_qvqv(self, qv):
        """``η_m'' = −2 c L/(q0 H0)`` (constant, returned with the shape of qv)."""
        self._check_moist()
        return -2. * self.entropy_scale * self.L / (self.q0 * self.H0) + 0. * qv

    def qsat(self, theta, varpi):
        """``q_sat = q0 H0 e^{α(1−θ/g)}/(2ϖ)``."""
        self._check_moist()
        return self.q0 * self.H0 * math_for(theta, varpi).exp(self.alpha * (1. - theta / self.g)) / (2. * varpi)

    def qsat_theta(self, theta, varpi):
        """``∂q_sat/∂θ = −(α/g) q_sat``."""
        return -self.alpha / self.g * self.qsat(theta, varpi)

    def mobility_scale(self, theta, varpi, qv):
        """``Λ̄ = q0 H0/(2 c L)``, so that ``Λ̄ A_cv = q_sat − q_v`` exactly."""
        self._check_moist()
        return self.q0 * self.H0 / (2. * self.entropy_scale * self.L)

    def vapour_at_humidity(self, eta, varpi, humidity, newton_iterations=None):
        """Closed form of ``q_v = r q_sat(ϑ(η, q_v), ϖ)`` for the DIMSWE entropy.

        With ``η_s = c g/α``, ``e^{α(1−ϑ/g)} = 1 − (η − η_m)/η_s``, so ``q_sat = A (1 − (η − η_m)/η_s)`` with
        ``A = q0 H0/(2ϖ)``, and ``η_m = −c L q_v²/(q0 H0)`` makes the condition the quadratic
        ``k q_v² + q_v − r A a = 0``, ``a = 1 − η/η_s``, ``k = r A c L/(q0 H0 η_s)``. Its positive root is written
        ``2 r A a/(1 + sqrt(1 + 4 k r A a))`` (no cancellation). Needs ``η < η_s`` (``a > 0``).

        Args:
            eta: specific entropy.
            varpi: thermal potential ``h/2 + b``.
            humidity: relative humidity ``r = 1 − ζ``.
            newton_iterations: unused (the solution is exact).
        """
        self._check_moist()
        A = self.q0 * self.H0 / (2. * varpi)
        rAa = humidity * A * (1. - eta / self.max_dry_entropy)
        k = humidity * A * self.entropy_scale * self.L / (self.q0 * self.H0 * self.max_dry_entropy)
        return 2. * rAa / (1. + math_for(eta, varpi, humidity).sqrt(1. + 4. * k * rAa))


@dataclasses.dataclass(frozen=True)
class IdealGasEntropy(MoistEntropy):
    """Ideal-gas-type entropy: ``η = c ln θ − R_v q_v (ln(q_v/q_*) − 1)``.

    ``T = ϖ θ/c``; the condensation affinity is ``A_cv = −R_v ln(q_v/q_sat)`` with the Clausius-Clapeyron-type
    ``q_sat = q_* exp(c L/(R_v ϖ θ))``.

    Attributes:
        c: heat-capacity-like constant of the dry part.
        R_v: vapour gas-constant-like constant of the mixing entropy.
        q_star: reference mixing ratio of the mixing entropy.
        L: latent energy.
        moist: False for the dry entropy ``c ln θ`` alone.
    """

    c: float = 1.0
    R_v: float = None
    q_star: float = None
    L: float = None
    moist: bool = True

    def __post_init__(self):
        """Check the constants (numbers only: L may be a UFL coefficient when optimizable)."""
        _check_positive(self, 'c', "IdealGasEntropy")
        if self.moist:
            for name in ('R_v', 'q_star', 'L'):
                _check_positive(self, name, "the moist IdealGasEntropy")

    def eta_dry(self, theta):
        """``η_d = c ln θ`` (θ > 0)."""
        return self.c * math_for(theta).ln(theta)

    def eta_dry_theta(self, theta):
        """``η_d' = c/θ``."""
        return self.c / theta

    def eta_dry_thetatheta(self, theta):
        """``η_d'' = −c/θ²``."""
        return -self.c / (theta * theta)

    def vartheta_dry(self, eta_dry):
        """Inverse of ``η_d``: ``θ = exp(η_d/c)``."""
        return math_for(eta_dry).exp(eta_dry / self.c)

    def eta_moist(self, qv):
        """``η_m = −R_v q_v (ln(q_v/q_*) − 1)`` (q_v > 0)."""
        self._check_moist()
        return -self.R_v * qv * (math_for(qv).ln(qv / self.q_star) - 1.)

    def eta_moist_qv(self, qv):
        """``η_m' = −R_v ln(q_v/q_*)``."""
        self._check_moist()
        return -self.R_v * math_for(qv).ln(qv / self.q_star)

    def eta_moist_qvqv(self, qv):
        """``η_m'' = −R_v/q_v``."""
        self._check_moist()
        return -self.R_v / qv

    def qsat(self, theta, varpi):
        """``q_sat = q_* exp(c L/(R_v ϖ θ))``."""
        self._check_moist()
        return self.q_star * math_for(theta, varpi).exp(self.c * self.L / (self.R_v * varpi * theta))

    def qsat_theta(self, theta, varpi):
        """``∂q_sat/∂θ = −q_sat c L/(R_v ϖ θ²)``."""
        return -self.qsat(theta, varpi) * self.c * self.L / (self.R_v * varpi * theta * theta)

    def mobility_scale(self, theta, varpi, qv):
        """``Λ̄ = q_sat/R_v``: ``Λ̄ A_cv = −q_sat ln(q_v/q_sat) ≈ q_sat − q_v`` near saturation."""
        return self.qsat(theta, varpi) / self.R_v


# --------------------------------------------------------------------------------------------
# buoyancy <-> entropy densities
# --------------------------------------------------------------------------------------------

def entropy_density(entropy, h, S, Qv=None):
    """Entropy density ``Eta = h η(S/h, Q_v/h)`` from the buoyancy density.

    Args:
        entropy: a MoistEntropy.
        h: depth.
        S: buoyancy density.
        Qv: vapour density (None for a dry entropy).

    Returns:
        The entropy density (numpy value or UFL expression).
    """
    qv = None if Qv is None else Qv / h
    return h * entropy.eta(S / h, qv)


def buoyancy_density(entropy, h, Eta, Qv=None):
    """Buoyancy density ``S = h ϑ(Eta/h, Q_v/h)`` from the entropy density (closed form for both entropies).

    Args:
        entropy: a MoistEntropy.
        h: depth.
        Eta: entropy density.
        Qv: vapour density (None for a dry entropy).

    Returns:
        The buoyancy density (numpy value or UFL expression).
    """
    qv = None if Qv is None else Qv / h
    return h * entropy.vartheta(Eta / h, qv)


# --------------------------------------------------------------------------------------------
# saturation adjustment (the fast-relaxation limit)
# --------------------------------------------------------------------------------------------

def saturation_adjustment(entropy, theta, qv, qc, varpi, newton_iterations=1, relaxation=None):
    """Energy-conserving saturation adjustment by Newton steps (plan section 2; note, "one Newton step").

    Finds the condensed amount ε of the projection of ``(θ, q_v, q_c)`` at fixed ``ϖ`` onto
    ``{q_c ≥ 0, q_v ≤ q_sat, q_c (q_sat − q_v) = 0}`` that keeps the energy ``ϖθ − L q_v`` and the water
    ``q_v + q_c``: the zero of ``F(ε) = q_v − ε − q_sat(θ − (L/ϖ) ε, ϖ)``, by ``newton_iterations`` Newton steps
    from ε = 0, then limited by the cloud, ``ε ≥ −q_c`` (the KKT corner: if the cloud cannot saturate the
    air, it all evaporates).

    ``F`` is decreasing and concave in ε for both entropies, so every Newton iterate lies on the
    same side of the root, the iteration converges monotonically and quadratically, and the cloud
    limit applied after it gives the exact constrained projection in the limit. One step gives
    ``ε = γ (q_v − q_sat)`` with ``γ = 1/(1 − (L/ϖ) ∂q_sat/∂θ)``, which is DIMSWE's ``γ_v`` with ``β² = L/ϖ``.

    Args:
        entropy: a moist MoistEntropy (provides q_sat, its θ-derivative and L).
        theta: buoyancy before the adjustment.
        qv: vapour mixing ratio before.
        qc: cloud mixing ratio before (≥ 0).
        varpi: thermal potential (the discrete ``B_S``).
        newton_iterations: number of Newton steps (≥ 1). The steps are unrolled, so UFL inputs give
            one differentiable expression.
        relaxation: ``(r_c, r_e)``, the fractions of the adjustment made when condensing (``ε > 0``) and when
            evaporating, in [0, 1]; None: all of it. The conserved quantities do not depend on them, since they
            scale ε. The entropy still does not decrease: it is concave along the adjustment and largest at its end.

    Returns:
        ``(d_theta, d_qv, d_qc)``, the increments of the adjustment: ``d_qv = −ε``, ``d_qc = ε``,
        ``d_theta = −(L/ϖ) ε``. Energy ``ϖ d_theta − L d_qv`` and water ``d_qv + d_qc`` are zero exactly.
    """
    entropy._check_moist()
    if int(newton_iterations) != newton_iterations or newton_iterations < 1:
        raise ValueError("newton_iterations must be an integer >= 1, got " + repr(newton_iterations))
    xp = math_for(theta, qv, qc, varpi)
    heating = entropy.L / varpi
    eps = 0. * qv
    for _ in range(int(newton_iterations)):
        theta_k = theta - heating * eps
        residual = qv - eps - entropy.qsat(theta_k, varpi)
        slope = -1. + heating * entropy.qsat_theta(theta_k, varpi)
        eps = eps - residual / slope
    # the cloud limit: evaporate at most the cloud there is
    eps = xp.max_value(eps, -qc)
    if relaxation is not None:
        condensing, evaporating = relaxation
        eps = condensing * xp.max_value(eps, 0.) - evaporating * xp.max_value(-eps, 0.)
    return -heating * eps, -eps, eps


def relaxation_factor(dt, tau, gamma):
    """The fraction ``1 − exp(−dt/(γτ))`` of the saturation adjustment that a finite-rate phase change makes in ``dt``.

    Near saturation the excess ``q_v − q_sat`` decays at the rate ``1/(γτ)``: with the relaxation time ``τ = 1/k_cv`` of
    ``threewaymetric`` and the moist-adiabatic factor γ (``saturation_adjustment_gamma``), since latent heating
    moves ``q_sat`` towards ``q_v``. It is exact for condensation with fixed γ. Evaporation is slower than this where the
    cloud is thin, because the bracket's switch reduces its rate.

    Args:
        dt: the time step.
        tau: relaxation time of the vapour, in the unit of dt.
        gamma: moist-adiabatic factor, in (0, 1].
    """
    return 1. - np.exp(-dt / (gamma * tau))


def saturation_adjustment_gamma(entropy, theta, varpi):
    """The moist-adiabatic factor ``γ = 1/(1 − (L/ϖ) ∂q_sat/∂θ)`` (DIMSWE's ``γ_v`` with ``β² = L/ϖ``)."""
    return 1. / (1. - entropy.L / varpi * entropy.qsat_theta(theta, varpi))


# --------------------------------------------------------------------------------------------
# condensate switches of the threewaymetric mobilities (plan section 6.1)
# --------------------------------------------------------------------------------------------

def condensate_factor(qx, q_eps, kind='rational'):
    """The factor ``m_c(q_x)`` that stops evaporation of a missing condensate.

    Both kinds are 0 at ``q_x = 0`` and tend to 1 for ``q_x ≫ q_eps``. (A tanh step centred at ``q_eps``
    would not vanish at 0, so it would evaporate condensate that is not there.)

    Args:
        qx: condensate mixing ratio (cloud for ``cv``, rain for ``rv``), ≥ 0.
        q_eps: scale of the factor, > 0 (``mobility_switch`` passes ``κ (q_sat − q_v)_+ + switch_scale``).
        kind: ``'rational'`` (``q_x/(q_x + q_eps)``) or ``'tanh'`` (``tanh(q_x/q_eps)``).

    Returns:
        ``m_c`` in [0, 1).
    """
    if kind not in SWITCHES:
        raise ValueError("unknown switch " + repr(kind) + "; expected one of " + str(SWITCHES))
    xp = math_for(qx)
    qx = xp.max_value(qx, 0. * qx)
    if kind == 'rational':
        return qx / (qx + q_eps)
    return xp.tanh(qx / q_eps)


def condensing_weight(qv, qsat, q_eps):
    """Weight of the condensing branch: a C² smoothstep in the supersaturation, exactly 0 when subsaturated.

    ``w = S(clip((q_v − q_sat)/q_eps, 0, 1))`` with ``S(x) = 6x⁵ − 15x⁴ + 10x³``: 0 for ``q_v ≤ q_sat``,
    1 for ``q_v ≥ q_sat + q_eps``, twice continuously differentiable in between.

    Args:
        qv: vapour mixing ratio.
        qsat: saturation mixing ratio.
        q_eps: switch scale, > 0.

    Returns:
        w in [0, 1].
    """
    xp = math_for(qv, qsat)
    x = (qv - qsat) / q_eps
    x = xp.min_value(xp.max_value(x, 0. * x), 1. + 0. * x)
    return x * x * x * (10. + x * (-15. + 6. * x))


def mobility_switch(qv, qsat, qx, q_eps, kind='rational', relative=1.0):
    """Switch ``m = w + (1 − w) m_c`` of the phase-change mobility (plan section 6.1).

    ``m = 1`` when condensing (``q_v ≥ q_sat + q_eps``) and ``m = m_c(q_x)`` when subsaturated, so that
    evaporation stops with the condensate; ``m = 0`` exactly for ``q_x = 0`` and ``q_v ≤ q_sat``. Always in
    [0, 1], so the mobility stays nonnegative.

    The condensate factor's scale is ``κ (q_sat − q_v)_+ + q_eps`` (``κ = relative``). With ``κ > 0`` a cloud
    much thinner than the subsaturation ``Δ = q_sat − q_v`` evaporates at the rate ``(k/κ) q_x`` rather than
    ``k Δ q_x/q_eps``, so the stiffness of the phase-change ODE is bounded by ``k max(16/(9γ), 1/κ)``
    whatever ``Δ`` and ``q_eps`` (Phase 0 results). ``κ = 0`` is the absolute switch, whose stiffness
    ``k Δ/q_eps`` needs a time step of about ``2 q_eps/(k Δ)``.

    Args:
        qv: vapour mixing ratio. Only ``qv - qsat`` matters: ``threewaymetric`` passes the supersaturation of its
            discrete affinity and ``qsat = 0``, so that the switch and the rate change sign at the same points.
        qsat: saturation mixing ratio.
        qx: condensate mixing ratio of the reaction (cloud or rain).
        q_eps: switch scale: the width of the condensing weight and the floor of the condensate scale.
        kind: condensate factor, ``'rational'`` or ``'tanh'``.
        relative: κ ≥ 0, the condensate scale per unit subsaturation.

    Returns:
        m in [0, 1].
    """
    if not relative >= 0:
        raise ValueError("relative (kappa) must be >= 0, got " + repr(relative))
    xp = math_for(qv, qsat, qx)
    w = condensing_weight(qv, qsat, q_eps)
    scale = q_eps
    if relative:
        subsaturation = qsat - qv
        scale = scale + relative * xp.max_value(subsaturation, 0. * subsaturation)
    return w + (1. - w) * condensate_factor(qx, scale, kind)


# --------------------------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------------------------

BLOCK_NAME = 'thermodynamics'


@dataclasses.dataclass(frozen=True)
class ThermodynamicsConfig:
    """The ``thermodynamics`` block, with ``model.entropy``.

    Attributes:
        entropy: ``'dimswe'`` or ``'idealgas'`` (``model.entropy``, default ``'dimswe'``).
        L: latent energy ``L = L_c − L_v`` (m²/s²), required for moist models.
        alpha: saturation exponent of the DIMSWE entropy.
        entropy_scale: overall scale of the DIMSWE entropy (only changes the unit of T).
        c: dry constant of the ideal-gas entropy.
        R_v: vapour constant of the ideal-gas entropy.
        q_star: reference mixing ratio of the ideal-gas entropy.
        treat_as_coeffs: ``L`` and ``alpha`` (the ones listed in ``coeffs``) are optimizable.
        coeffs: the optimizable subset of ``('L', 'alpha')``.
    """

    entropy: str = 'dimswe'
    L: float = None
    alpha: float = 20.0
    entropy_scale: float = 1.0
    c: float = 1.0
    R_v: float = None
    q_star: float = None
    treat_as_coeffs: bool = False
    coeffs: tuple = ()


_CONFIG_KEYS = tuple(field.name for field in dataclasses.fields(ThermodynamicsConfig) if field.name != 'entropy')
_COEFFICIENTS = ('L', 'alpha')


def parse_thermodynamics_config(parameters, moist=True):
    """Parse ``model.entropy`` and the ``thermodynamics`` block.

    Args:
        parameters: the nested configuration dict.
        moist: True for moist models (``mtswe``), which need ``L``.

    Returns:
        ThermodynamicsConfig.

    Raises:
        ValueError: unknown entropy, unknown keys, missing or nonpositive values, unknown coefficients.
    """
    entropy = (parameters.get('model') or {}).get('entropy', 'dimswe')
    if entropy not in ENTROPIES:
        raise ValueError("model.entropy must be one of " + str(ENTROPIES) + ", got " + repr(entropy))
    block = dict(parameters.get(BLOCK_NAME) or {})
    unknown = sorted(set(block) - set(_CONFIG_KEYS))
    if unknown:
        raise ValueError("unknown " + BLOCK_NAME + " keys " + str(unknown) + "; allowed: " + str(list(_CONFIG_KEYS)))
    for name in ('L', 'alpha', 'entropy_scale', 'c', 'R_v', 'q_star'):
        if block.get(name) is not None:
            block[name] = float(block[name])
            if not math.isfinite(block[name]) or block[name] <= 0:
                raise ValueError(BLOCK_NAME + "." + name + " must be positive, got " + repr(block[name]))
    if moist and block.get('L') is None:
        raise ValueError(BLOCK_NAME + ".L (the latent energy, m^2/s^2) is required for moist models; to convert "
                         "the old threewayphysics.L (L_D), use L = g * L_D * H0 / 2")
    if moist and entropy == 'idealgas':
        missing = [name for name in ('R_v', 'q_star') if block.get(name) is None]
        if missing:
            raise ValueError("model.entropy idealgas needs " + BLOCK_NAME + "." + str(missing))
    block['treat_as_coeffs'] = bool(block.get('treat_as_coeffs', False))
    block['coeffs'] = tuple(block.get('coeffs') or ())
    bad = [name for name in block['coeffs'] if name not in _COEFFICIENTS]
    if bad:
        raise ValueError(BLOCK_NAME + ".coeffs may contain " + str(list(_COEFFICIENTS)) + ", got " + str(bad))
    if entropy == 'idealgas' and 'alpha' in block['coeffs']:
        raise ValueError(BLOCK_NAME + ".coeffs: alpha belongs to the dimswe entropy, not idealgas")
    return ThermodynamicsConfig(entropy=entropy, **block)


def build_entropy(config, g, q0=None, H0=None, moist=True, L=None, alpha=None):
    """Build the entropy selected by a ThermodynamicsConfig.

    Args:
        config: ThermodynamicsConfig.
        g: gravitational acceleration of the initial condition (the reference buoyancy).
        q0: reference saturation mixing ratio of the initial condition (DIMSWE entropy, moist).
        H0: reference depth of the initial condition (DIMSWE entropy, moist).
        moist: False for the dry entropy (``tswe`` in entropy form).
        L: overrides ``config.L`` (e.g. a UFL coefficient when L is optimizable).
        alpha: overrides ``config.alpha`` (likewise).

    Returns:
        A DimsweEntropy or IdealGasEntropy.
    """
    L = config.L if L is None else L
    alpha = config.alpha if alpha is None else alpha
    if config.entropy == 'dimswe':
        if not moist:
            return DimsweEntropy(g=g, alpha=alpha, entropy_scale=config.entropy_scale, moist=False)
        return DimsweEntropy(g=g, q0=q0, H0=H0, L=L, alpha=alpha, entropy_scale=config.entropy_scale)
    if not moist:
        return IdealGasEntropy(c=config.c, moist=False)
    return IdealGasEntropy(c=config.c, R_v=config.R_v, q_star=config.q_star, L=L)


def check_entropy_range(entropy, eta, qv=None):
    """Raise if a numeric entropy is outside the domain of the DIMSWE entropy's inverse ``ϑ``.

    The DIMSWE dry entropy is bounded above by ``c g/α``; ``ϑ`` needs ``η − η_m(q_v) < c g/α``. Numbers
    and arrays only (UFL values are not checked); other entropies always pass.

    Args:
        entropy: a MoistEntropy.
        eta: specific entropy (number or array).
        qv: vapour mixing ratio (number or array), or None.

    Raises:
        ValueError: when the margin is not positive somewhere.
    """
    if not isinstance(entropy, DimsweEntropy) or _is_ufl(eta) or _is_ufl(qv):
        return
    dry = np.asarray(eta, dtype=float)
    if qv is not None and entropy.moist:
        dry = dry - np.asarray(entropy.eta_moist(np.asarray(qv, dtype=float)))
    margin = entropy.max_dry_entropy - np.max(dry)
    if not margin > 0:
        raise ValueError("specific entropy outside the domain of the DIMSWE entropy: eta - eta_m must stay "
                         "below c g/alpha = " + repr(entropy.max_dry_entropy) + " (margin " + repr(margin) + ")")
