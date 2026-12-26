"""Three-way moist physics: the thermodynamically consistent fast-relaxation limit (``threewayphysics``).

``ThreeWayPhysics`` is the forcing term ``threewayphysics`` of the ``mtswe`` models, configured by the
block of the same name. It is the fast-relaxation (instantaneous saturation adjustment) limit of the
metriplectic phase change (plan ``plans/metriplectic-moist-tswe-plan.md`` section 7.1; the theory note,
"fast-relaxation limit"):

- condensation/evaporation: the energy-conserving saturation adjustment of
  :func:`dimswe.thermodynamics.saturation_adjustment`, by ``newton_iterations`` unrolled Newton steps
  (1: one step, the structure of the former ThreeWayPhysics; more: the converged projection). It heats
  by ``L/B_S`` with the **discrete** ``B_S`` (the projected aux on CF/LP, the pointwise ``h/2 + b`` on H1),
  so each physics step conserves the moist energy ``∫ B_S S − L Q_v`` to round-off;
- ``r_c`` and ``r_e`` (default 1) are the fractions of that adjustment made in a step when condensing and when
  evaporating. A finite-rate phase change of relaxation time ``τ`` makes about ``1 − exp(−dt/(γτ))`` of it
  (:func:`dimswe.thermodynamics.relaxation_factor`), so they let the fast limit imitate one; they depend on the time step;
- autoconversion ``c -> r`` at the physical rate ``k_r (q_c − q_p)_+`` (1/s), after the adjustment;
- in entropy form (``model.thermo_variable: entropy``) the ``Eta`` source is the entropy change of the same
  step, ``h [η(θ⁺, q_v⁺) − η(θ, q_v)]/dt``, so both forms give the same state pointwise.

The increments are turned into rates over ``timestepping.dt`` (``set_timestep`` follows a CFL step):
integrate the term with ``Euler`` and one subcycle in its own ``LieSplit`` stage, as before.

The former keys ``L`` (now ``thermodynamics.L``), ``gamma_r`` and ``qprecip`` raise with their replacement.
"""

import dataclasses

import numpy as np
import ufl
from firedrake import FunctionSpace, exp, inner

from .hamiltonians import pointwise_B_S, pointwise_B_S_aux_names
from .operators import ForcingBase
from .thermodynamics import saturation_adjustment

BLOCK_NAME = 'threewayphysics'
#: coefficient names (the block's keys) and their scales for the optimizer
COEFFS = ('k_r', 'q_p')
#: the fractions of the saturation adjustment made per step: coefficients only when named in ``coeffs``
RELAXATION_FACTORS = ('r_c', 'r_e')
_COEFF_LOWER = {'k_r': 0.0, 'q_p': 0.0, 'r_c': 0.0, 'r_e': 0.0}
_COEFF_UPPER = {'k_r': np.inf, 'q_p': np.inf, 'r_c': 1.0, 'r_e': 1.0}
_COEFF_SCALE = {'k_r': 0.15, 'q_p': 0.05, 'r_c': 1.0, 'r_e': 1.0}
#: keys of the former ThreeWayPhysics, with the replacement each error message names
REMOVED_KEYS = {
    'L': "the latent energy moved to thermodynamics.L (energy units): L = L_v q0/(g H0), which is q0 L_D/2 for the old L_D",
    'gamma_r': "autoconversion is a rate now: k_r = gamma_r / dt (c/Lx)",
    'qprecip': "renamed q_p",
}


def qsat(h, s, B, q0, H0, g, alpha=20.):
    """Saturation mixing ratio of the DIMSWE entropy, ``q0 H0 e^{α(1 − s/g)} / (h + 2B)``.

    This is ``DimsweEntropy.qsat(s, ϖ)`` at ``ϖ = h/2 + B``. It equals the former DIMSWE curve
    ``q0 H0 e^{20(1 − s/g)}/(h + B)`` without topography; with topography the consistent depth is
    ``h + 2B`` (plan section 4, risk "Topography").

    Args:
        h: depth.
        s: buoyancy ``S/h``.
        B: bottom topography.
        q0, H0, g: the initial condition's reference humidity, depth and gravity.
        alpha: the saturation exponent (``thermodynamics.alpha``, default 20).

    Returns:
        UFL expression (or number).
    """
    return q0 * H0 / (h + 2. * B) * exp(alpha * (1. - s / g))


@dataclasses.dataclass(frozen=True)
class ThreeWayPhysicsConfig:
    """The parsed ``threewayphysics`` block.

    Attributes:
        newton_iterations: Newton steps of the saturation adjustment per physics step (any integer >= 1).
        k_r: autoconversion rate (1/s).
        q_p: autoconversion threshold (cloud mixing ratio).
        quadrature_degree: degree of the physics quadrature (None: 2 * order + 2).
        r_c, r_e: fractions of the saturation adjustment made per step when condensing and evaporating, in [0, 1].
        treat_as_coeffs: k_r and q_p (or those named in ``coeffs``) are optimizable.
        coeffs: the optimizable subset of ``('k_r', 'q_p', 'r_c', 'r_e')`` (empty: k_r and q_p).
    """

    newton_iterations: int = 1
    k_r: float = None
    q_p: float = None
    r_c: float = 1.0
    r_e: float = 1.0
    quadrature_degree: int = None
    treat_as_coeffs: bool = False
    coeffs: tuple = ()


_CONFIG_KEYS = tuple(field.name for field in dataclasses.fields(ThreeWayPhysicsConfig))


def check_removed_keys(block, block_name):
    """Raise for the keys of the former moist physics, naming the replacement."""
    for key, replacement in REMOVED_KEYS.items():
        if key in block:
            raise ValueError(block_name + "." + key + " was removed: " + replacement)


def parse_threewayphysics_config(parameters):
    """Parse and check the ``threewayphysics`` block.

    Raises:
        ValueError: removed or unknown keys, missing or negative k_r/q_p, r_c/r_e outside [0, 1], a bad iteration
            count, unknown coefficients.
    """
    block = dict(parameters.get(BLOCK_NAME) or {})
    check_removed_keys(block, BLOCK_NAME)
    unknown = sorted(set(block) - set(_CONFIG_KEYS))
    if unknown:
        raise ValueError("unknown " + BLOCK_NAME + " keys " + str(unknown) + "; allowed: " + str(list(_CONFIG_KEYS)))
    for name in ('k_r', 'q_p'):
        if block.get(name) is None:
            raise ValueError(BLOCK_NAME + "." + name + " is required")
        block[name] = float(block[name])
        if not block[name] >= 0:
            raise ValueError(BLOCK_NAME + "." + name + " must be >= 0, got " + repr(block[name]))
    for name in RELAXATION_FACTORS:
        block[name] = float(block.get(name, 1.0))
        if not 0.0 <= block[name] <= 1.0:
            raise ValueError(BLOCK_NAME + "." + name + " must be in [0, 1], got " + repr(block[name]))
    iterations = block.get('newton_iterations', 1)
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
        raise ValueError(BLOCK_NAME + ".newton_iterations must be an integer >= 1, got " + repr(iterations))
    block['newton_iterations'] = iterations
    block['treat_as_coeffs'] = bool(block.get('treat_as_coeffs', False))
    block['coeffs'] = tuple(block.get('coeffs') or ())
    allowed = COEFFS + RELAXATION_FACTORS
    bad = [name for name in block['coeffs'] if name not in allowed]
    if bad:
        raise ValueError(BLOCK_NAME + ".coeffs may contain " + str(list(allowed)) + ", got " + str(bad))
    return ThreeWayPhysicsConfig(**block)


def physics_measure(parameters, spaces, quadrature_degree=None):
    """The single quadrature measure of all moist-physics sources.

    The vapour, cloud, rain and thermodynamic sources cancel pointwise (water; the moist energy), so they
    must share one quadrature rule. A lumped-mass measure is already one fixed (GLL) scheme and is used as
    is; otherwise a fixed degree is attached (default 2 * order + 2).
    """
    if parameters['spatial-discretization']['lump_mass']:
        return spaces.dx
    degree = 2 * spaces.order + 2 if quadrature_degree is None else quadrature_degree
    return spaces.dx(degree=degree)


class ThreeWayPhysics(ForcingBase):
    """The consistent fast-limit moist physics (forcing term ``threewayphysics``; module docstring).

    Args:
        parameters: nested config dict; reads ``timestepping.dt``, the ``threewayphysics`` block and
            ``spatial-discretization.lump_mass``.
        vars: the variable set (``h``, ``S`` or ``Eta``, ``Qv``, ``Qc``, ``Qr``); ``vars.entropy_name`` is the form.
        spaces: Firedrake spaces object (None for symbolic use).
        initcond: initial-condition object (unused; kept for the forcing-term interface).
        hamiltonian: the model's Hamiltonian (its ``bottom_topography`` gives the pointwise ``B_S``).
        thermodynamics: the model's ModelThermodynamics (entropy, ``L``); must be moist.
        derivatives: ``'projected'`` (CF/LP buoyancy form: read the aux ``B_S``) or ``'raw'`` (H1, and the
            entropy form: ``h/2 + b`` pointwise).
    """

    name = BLOCK_NAME
    coeff_order = COEFFS

    def __init__(self, parameters, vars, spaces, initcond=None, hamiltonian=None, thermodynamics=None,
                 derivatives='projected'):
        """Parse the block and set up the coefficient spaces and the physics measure."""
        self.vars = vars
        self.spaces = spaces
        self.config = self.parse_config(parameters)
        if thermodynamics is None or not thermodynamics.moist:
            raise ValueError(self.name + " needs a moist model (hamiltonian mtswe) and its thermodynamics block")
        if derivatives not in ('projected', 'raw'):
            raise ValueError("derivatives must be 'projected' or 'raw', got " + repr(derivatives))
        self.hamiltonian = hamiltonian
        self.thermodynamics = thermodynamics
        self.thermo_variable = getattr(vars, 'entropy_name', 'S')
        if self.thermo_variable == 'Eta' and getattr(getattr(hamiltonian, 'config', None), 'entropy_form', False):
            # the fast-limit step converts with the analytic equation of state and ϖ = h/2 + b; a learned
            # entropy-form energy has its own T and μ_v, so this step would not conserve the model's energy
            raise ValueError(self.name + " uses the analytic equation of state, which a learned entropy-form "
                             "Hamiltonian replaces; use model.metric_bracket: threewaymetric, which relaxes to the learned "
                             "saturation through B_Eta and B_Qv, or model.thermo_variable: buoyancy")
        self.derivatives = derivatives
        self.dt = parameters['timestepping']['dt']
        self.newton_iterations = self.config.newton_iterations
        self.k_r, self.q_p = self.config.k_r, self.config.q_p
        # learned rates (dimswe.neural_physics) have a configuration of their own, without these
        self.r_c, self.r_e = (getattr(self.config, name, 1.0) for name in RELAXATION_FACTORS)
        self.coeff_names = self.optimizable_coefficients()
        self.treat_as_coeffs = bool(self.coeff_names)
        self.coeff_scale = _COEFF_SCALE
        if spaces is not None:
            self.dx = spaces.dx
            self.physics_dx = self.get_physics_measure(parameters)
            self.coeff_spaces = {name: FunctionSpace(spaces.mesh, 'R', 0) for name in self.coeff_names}

    # --- configuration --------------------------------------------------------------------

    def parse_config(self, parameters):
        """Parse this term's block (``threewayphysics``)."""
        return parse_threewayphysics_config(parameters)

    def optimizable_coefficients(self):
        """The optimizable coefficients: ``coeffs`` (default all of k_r, q_p) when ``treat_as_coeffs``."""
        if not self.config.treat_as_coeffs:
            return ()
        return tuple(self.config.coeffs or self.coeff_order)

    def get_physics_measure(self, parameters):
        """The single quadrature measure of the sources (physics_measure)."""
        return physics_measure(parameters, self.spaces, self.config.quadrature_degree)

    def set_timestep(self, dt):
        """Use the time step actually taken (dt_type: cfl) to turn increments into rates.

        run_model calls this (through Model.set_timestep) after the model is built; the rhs forms are built
        later, by the time stepper, so they see the new value.

        Args:
            dt: the time step (a positive float).
        """
        self.dt = dt

    def hamiltonian_aux_names(self):
        """The Hamiltonian aux read for the discrete ``B_S``.

        ``['B_S']`` on CF/LP in buoyancy form (the projected derivative); on H1 ``['dB_S']`` with a learned energy
        (the projected learned part, ``pointwise_B_S``); none otherwise.
        """
        if self.derivatives == 'projected' and self.thermo_variable == 'S':
            return ['B_S']
        if self.derivatives == 'raw':
            return pointwise_B_S_aux_names(self.hamiltonian)
        return []

    # --- coefficients ---------------------------------------------------------------------

    def has_coeff(self):
        """True when some coefficients are optimizable."""
        return self.treat_as_coeffs

    def get_coeff(self):
        """[name, R space] for each optimizable coefficient."""
        return [[name, self.coeff_spaces[name]] for name in self.coeff_names]

    def set_coeffs(self, parameters, coeff):
        """Assign the optimizable coefficients from the block (a dict)."""
        for name in self.coeff_names:
            coeff[name].assign(float(parameters.get(name, getattr(self, name))))

    def get_coeff_bounds(self):
        """Bounds: ``[0, inf)`` for k_r and q_p (a rate of 0 switches autoconversion off), ``[0, 1]`` for r_c and r_e."""
        return (np.array([_COEFF_LOWER[name] for name in self.coeff_names]),
                np.array([_COEFF_UPPER[name] for name in self.coeff_names]))

    def get_coeff_scaling_factors(self):
        """Typical sizes of the coefficients, in the units of the run."""
        return np.array([self.coeff_scale[name] for name in self.coeff_names])

    def _coefficient(self, name, coeff):
        """A coefficient: its Function when optimizable, else the block's value."""
        if name in self.coeff_names and coeff:
            return coeff[name]
        return getattr(self, name)

    def relaxation(self, coeff):
        """``(r_c, r_e)`` for the saturation adjustment, or None when all of it is made (no coefficients, both 1)."""
        if not set(RELAXATION_FACTORS) & set(self.coeff_names) and self.r_c == self.r_e == 1.0:
            return None
        return tuple(self._coefficient(name, coeff) for name in RELAXATION_FACTORS)

    # --- thermodynamic state --------------------------------------------------------------

    def varpi(self, xvars):
        """The discrete ``B_S``: the aux on CF/LP in buoyancy form, else pointwise (``pointwise_B_S``: ``h/2 + b``,
        plus the projected learned part on H1 with a learned energy)."""
        if self.derivatives == 'projected' and self.thermo_variable == 'S':
            return xvars['B_S']
        return pointwise_B_S(self.hamiltonian, xvars)

    def thermo_state(self, xvars, coeff):
        """(entropy, h, ϖ, θ, q_v, q_c, q_r) at a state, in either form."""
        entropy = self.thermodynamics.entropy_for(coeff)
        h = xvars['h']
        qv, qc, qr = xvars['Qv'] / h, xvars['Qc'] / h, xvars['Qr'] / h
        if self.thermo_variable == 'Eta':
            theta = entropy.vartheta(xvars['Eta'] / h, qv)
        else:
            theta = xvars['S'] / h
        return entropy, h, self.varpi(xvars), theta, qv, qc, qr

    def increments(self, xvars, coeff):
        """Per-step increments ``(dθ, dq_v, dq_c, dq_r)`` of one physics step, and the entropy and state.

        The saturation adjustment (its fraction r_c or r_e) conserves ``ϖ θ − L q_v`` and water; autoconversion then moves
        ``min(k_r (q_c⁺ − q_p)_+ dt, q_c⁺)`` from cloud to rain, so ``q_c`` stays nonnegative.

        Returns:
            (dtheta, dqv, dqc, dqr, entropy, h, theta, qv)
        """
        entropy, h, varpi, theta, qv, qc, _ = self.thermo_state(xvars, coeff)
        dtheta, dqv, dqc = saturation_adjustment(entropy, theta, qv, qc, varpi, self.newton_iterations,
                                                 relaxation=self.relaxation(coeff))
        qc_adjusted = qc + dqc
        k_r, q_p = self._coefficient('k_r', coeff), self._coefficient('q_p', coeff)
        rain = ufl.min_value(k_r * ufl.max_value(qc_adjusted - q_p, 0.0) * self.dt, qc_adjusted)
        return dtheta, dqv, dqc - rain, rain, entropy, h, theta, qv

    def thermo_source(self, xvars, coeff, dtheta, dqv, entropy, h, theta, qv):
        """The thermodynamic density's increment: ``h dθ`` (buoyancy) or ``h Δη`` (entropy form)."""
        if self.thermo_variable == 'Eta':
            return h * (entropy.eta(theta + dtheta, qv + dqv) - entropy.eta(theta, qv))
        return h * dtheta

    def rhs(self, xvars, t, coeff, xhats):
        """The moist-physics sources as one integrand on one measure (negated: ``M ẋ + rhs = 0``).

        Rates are the increments of one physics step over dt. Water (``Qv + Qc + Qr``) is conserved
        pointwise, and in buoyancy form ``∫ B_S Ṡ − L ∫ Q̇_v`` vanishes on the physics measure.

        Args:
            xvars: dict of state (and aux) functions.
            t: current time (unused).
            coeff: dict of coefficient Functions.
            xhats: dict of test functions.
        """
        dtheta, dqv, dqc, dqr, entropy, h, theta, qv = self.increments(xvars, coeff)
        thermo = self.thermo_source(xvars, coeff, dtheta, dqv, entropy, h, theta, qv)
        integrand = (inner(xhats['Qv'], h * dqv) + inner(xhats['Qc'], h * dqc) + inner(xhats['Qr'], h * dqr)
                     + inner(xhats[self.thermo_variable], thermo))
        return -integrand / self.dt * self.physics_dx

    def linear_rhs(self, const_state, xvars, xhats):
        """Not implemented: raises NotImplementedError."""
        raise NotImplementedError
