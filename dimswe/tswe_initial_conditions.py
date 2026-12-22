"""Base class for 2D thermal shallow-water (TSWE) initial conditions.

``ThermalShallowWaterIC`` is the contract the new TSWE cases of TODO-thermal-sw-initial-conditions.md
§3 follow (Phase 2 adds the cases here). A case declares its cfg keys and defaults in ``DEFAULTS``,
and its ``get_value`` builds only the depth ``h``, velocity ``u``, buoyancy ``s = S/h``,
topography ``B`` and Coriolis parameter ``f``; ``finish`` fills in everything else the models
need: ``m = h u``, ``S = h s``, ``coriolis``, ``bottom_topography``, the moisture fields at the
configured saturation (``Qv``, ``Qc``, ``Qr``) and the tracers.

Every numeric cfg key is read without Python-side branching on its value, so
``ParametricInitialCondition`` can replace any of them with an R-space Function and differentiate
the initial state with respect to it (the ``ic-params`` optimization target). Range checks run in
``validate`` and only on plain numbers.

Every TSWE initial condition exposes ``g``, ``H0`` and ``q0``, which ``ThreeWayPhysics`` and the moist
diagnostics read, even when it is run with a dry model.

Every case also reads ``beta``: with ``beta`` nonzero the Coriolis parameter is the β-plane
``f = f0 + beta (y - y_mid)``, with ``y_mid`` the middle of the domain in ``y``. A β-plane is not
periodic in ``y``, so it needs a mesh with walls there (``mesh.periodic_directions: [x]``); plan §9.

Every case has two forms with the same formulas. The dimensional one uses the SI constants and defaults
of the class. The nondimensional one (``nondimensional: true``; ``dimswe.nondimensional``) is in
gravity-wave units: ``g = H0 = q0 = Lx = 1``, and the Coriolis parameter and the velocity scale come from
two of ``Bu``, ``Ro`` and ``Fr``, built on the case's flow length. A case declares it with
``FLOW_DEFAULTS``, ``flow_length`` and, where its other keys have units, ``MODEL_UNIT_DEFAULTS``.

The cases (plan §3):

- ``IsolatedVortices`` (``isolatedvortices``): one or two well-separated vortices in gradient-wind
  balance, with a depth/buoyancy split λ and an optional azimuthal mode to seed instability.
- ``Galewsky`` (``galewsky``): a planar analogue of Galewsky et al. (2004): balanced Bickley jets
  (two opposite jets on a doubly periodic box, one in a walled channel) and a depth and/or buoyancy
  bump.
- ``GravityWave`` (``gravitywave``): a depth and/or buoyancy pulse released from rest, or a
  small-amplitude inertia-gravity plane wave (an exact solution of the linearized equations).
- ``GeostrophicTurbulence`` (``geostrophicturbulence``): a seeded random field in thermo-geostrophic
  balance.
- ``VortexOverTopography`` (``vortexovertopography``): a vortex next to a seamount or ridge, over a lake
  at rest.
"""
import math
from collections import namedtuple

import numpy as np
import ufl
from firedrake import SpatialCoordinate

from .initial_conditions import IC2D
from .nondimensional import check_positive_depth, is_nondimensional, read_flow_numbers, require_rotation
from .tswe_ic_helpers import (MOISTURE_PARAMETER_BOUNDS, balanced_sum, check_vortex_positive,
                              gaussian_mean, ic_section, is_number, lambda_split, log_cosh, log_cosh_integral, moist_fields,
                              periodic_distance2, periodic_offset, periodic_offset2, read_ic_parameters,
                              read_moisture_parameters, thermogeostrophic_velocity, vortex_phi,
                              vortex_phi_mean, vortex_velocity, warn_rank0)

#: The 2D faces of ``boundary_conditions.FACE_LOCATIONS`` as (axis, side): axis 0 = x, 1 = y; side 0 = low.
#: Kept here so the initial conditions do not import the boundary module (a unit test checks they agree).
WALL_FACES = {'left': (0, 0), 'right': (0, 1), 'bottom': (1, 0), 'top': (1, 1)}

#: Bounds of the domain and which directions are periodic, as seen by ``get_value``.
Frame = namedtuple('Frame', ['x0', 'x1', 'y0', 'y1', 'periodic'])


#: values of initial-conditions.thermo_input (ThermalShallowWaterIC.finish)
THERMO_INPUTS = ('buoyancy', 'entropy')


class ThermalShallowWaterIC(IC2D):
    """Base class for 2D thermal shallow-water initial conditions.

    Class attributes a case sets:

    - ``DEFAULTS``: dict of the case's cfg keys (in ``initial-conditions``) and their defaults. Each
      becomes an attribute of the instance. A cfg value of ``null`` means the default.
    - ``Q0_DEFAULT``: the case's reference saturation humidity (``initial-conditions.q0`` overrides it).
    - ``PARAMETER_BOUNDS``: default bounds of the case's parameters for the ``ic-params`` target;
      ``subsaturation`` is bounded to [0, 1] and ``q0`` to [0, inf) for every case.
    - ``g``, ``H0``, ``f0``: gravity, reference depth and Coriolis parameter (those of the double
      vortex by default), unless ``DEFAULTS`` makes them configurable.
    - ``LX``, ``LY``: domain size (the 5000 km box of the double vortex by default), unless
      ``DEFAULTS`` has ``Lx``/``Ly``.
    - For the nondimensional form: ``FLOW_DEFAULTS``, the default ``Bu`` and ``Ro`` (``Bu`` alone for a case that
      starts from rest); the method ``flow_length``; and ``MODEL_UNIT_DEFAULTS``, the case's keys and defaults in
      model units, when they differ from ``DEFAULTS``. ``self.flow`` then holds the ``FlowNumbers``.

    Shared cfg keys, read for every case:

    - ``subsaturation`` (ζ, default 0 = saturated): initial vapour ``Qv = (1 - ζ) h qsat``, so the
      initial relative humidity is ``1 - ζ`` everywhere. ζ must be in [0, 1); above 0.1 a warning
      says it is no longer slightly subsaturated.
    - ``q0`` (default ``Q0_DEFAULT``).
    - ``beta`` (default 0): the β-plane ``f = f0 + beta (y - y_mid)`` (``coriolis``). A nonzero
      ``beta`` needs a mesh that is not periodic in ``y``. Cases whose balance uses ``f`` use the
      variable ``f`` where it has a closed form, and the local ``f`` at a vortex centre otherwise.
    - ``thermo_input`` (default ``buoyancy``): ``entropy`` reads the case's buoyancy profile ``s`` as a
      profile of the dry specific entropy, ``η = η_d(s)`` (the entropy anomaly equals the buoyancy anomaly to
      first order), and supplies the entropy density ``Eta = h η`` instead of ``S`` (``finish``). The vapour is
      then the one at relative humidity ``1 − ζ`` and that entropy (``vapour_at_humidity``), and the buoyancy
      follows from the model's entropy: moisture makes the state warmer than ``s`` where ``η_m < 0``.

    Args:
        params: the full cfg dict.
    """
    DEFAULTS = {}
    #: keys every case reads, besides its ``DEFAULTS`` and the moisture keys
    SHARED_DEFAULTS = {'beta': 0.0, 'thermo_input': 'buoyancy'}
    Q0_DEFAULT = 0.002
    PARAMETER_BOUNDS = dict(MOISTURE_PARAMETER_BOUNDS)
    #: the class has a nondimensional form (``initial_conditions.get_advdens_initcond`` checks it)
    NONDIMENSIONAL = True
    MODEL_UNIT_DEFAULTS = None
    FLOW_DEFAULTS = {}
    g = 9.80616
    H0 = 750.0
    f0 = 6.147e-5
    LX = 5000. * 1000.
    LY = 5000. * 1000.

    def __init__(self, params):
        """Read the case's parameters and set the domain.

        Args:
            params: the full cfg dict.
        """
        IC2D.__init__(self, params)
        self.t0 = 0.
        self.read_parameters(params)

    # ----------------------------------------------------------------- parameters and domain
    def read_parameters(self, params):
        """Read ``DEFAULTS`` keys and the moisture keys from the cfg, set the domain, and validate.

        Called by the constructor and by ``set_params``.

        Args:
            params: the full cfg dict.
        """
        self.parameters = params
        self.nondimensional = is_nondimensional(params)
        if self.nondimensional:
            self.g, self.H0, self.LX, self.LY = 1.0, 1.0, 1.0, 1.0
        for key, value in read_ic_parameters(params, dict(self.SHARED_DEFAULTS, **self.case_defaults())).items():
            setattr(self, key, value)
        self.subsaturation, self.q0 = read_moisture_parameters(params, self.Q0_DEFAULT)
        _check_choice('thermo_input', self.thermo_input, THERMO_INPUTS)
        self.set_domain()
        if self.nondimensional:
            self.set_flow(params)
        self.validate()

    def case_defaults(self):
        """The case's cfg keys and defaults, in SI units or in model units (``MODEL_UNIT_DEFAULTS``)."""
        if self.nondimensional and self.MODEL_UNIT_DEFAULTS is not None:
            return self.MODEL_UNIT_DEFAULTS
        return self.DEFAULTS

    def flow_length(self):
        """The flow length of ``Bu`` and ``Ro`` as a fraction of ``Lx`` (nondimensional form).

        It sets the Coriolis parameter, so it must be a plain number.
        """
        raise NotImplementedError(type(self).__name__ + ' declares no flow length')

    def set_flow(self, params):
        """Read ``Bu``, ``Ro`` and ``Fr`` and set the Coriolis parameter ``f0`` (nondimensional form).

        Cases with a velocity scale of their own also set it here from ``self.flow.Fr``.

        Args:
            params: the full cfg dict.
        """
        section = ic_section(params)
        self.flow = read_flow_numbers(section, self.flow_length(), self.FLOW_DEFAULTS, self.case_name())
        self.f0 = self.flow.coriolis
        self.Bu, self.Ro, self.Fr = self.flow.Bu, self.flow.Ro, self.flow.Fr

    def case_name(self):
        """The case's cfg name, for messages."""
        return str(ic_section(self.parameters).get('name', type(self).__name__))

    def set_params(self, params):
        """Re-read every parameter from a new cfg (``Model.initialize`` with new IC parameters).

        Args:
            params: the full cfg dict.
        """
        self.read_parameters(params)

    def set_domain(self):
        """Set ``Lx``, ``Ly``, ``xc``, ``yc`` and the background ``const_state``.

        The domain is ``LX`` × ``LY`` unless the case's ``DEFAULTS`` made ``Lx``/``Ly`` configurable
        (they are then already attributes). The mesh builder reads these before the mesh exists, so
        they must be plain numbers.

        Raises:
            ValueError: ``Lx`` or ``Ly`` is not a positive number.
        """
        defaults = self.case_defaults()
        if 'Lx' not in defaults:
            self.Lx = self.LX
        if 'Ly' not in defaults:
            self.Ly = self.LY
        for name in ('Lx', 'Ly'):
            value = getattr(self, name)
            if not (is_number(value) and value > 0):
                raise ValueError('initial-conditions.%s must be a positive number, got %r' % (name, value))
        self.xc = 0.5 * self.Lx
        self.yc = 0.5 * self.Ly
        self.const_state = {'h': self.H0, 'S': self.g * self.H0, 'u': 0., 'm': 0.}

    def validate(self):
        """Check the case's parameters; subclasses override it. Check only plain numbers (``is_number``)."""

    # ----------------------------------------------------------------- geometry
    def frame(self, mesh):
        """Return the domain bounds and periodic directions of ``mesh``.

        Uses the ``domain_bounds`` and ``periodic_directions`` that ``meshes.annotate_mesh`` attaches;
        a mesh without them is taken to be the fully periodic box ``[0, Lx] × [0, Ly]``.

        Args:
            mesh: Firedrake mesh.

        Returns:
            ``Frame(x0, x1, y0, y1, periodic)``, with ``periodic`` a pair of bools.
        """
        bounds = getattr(mesh, 'domain_bounds', None)
        if bounds is None:
            bounds = ((0., self.Lx), (0., self.Ly))
        directions = getattr(mesh, 'periodic_directions', ('x', 'y'))
        return Frame(bounds[0][0], bounds[0][1], bounds[1][0], bounds[1][1],
                     ('x' in directions, 'y' in directions))

    @staticmethod
    def point(frame, fx, fy):
        """Return the point at fractions ``(fx, fy)`` of the domain, e.g. (0.5, 0.5) for the centre.

        Positions given as fractions are right on periodic meshes (which start at the origin) and on
        bounded ones (which are centred on ``(xc, yc)``).

        Args:
            frame: from ``frame``.
            fx, fy: fractions of the domain (numbers or UFL values).

        Returns:
            (x, y).
        """
        return (frame.x0 + fx * (frame.x1 - frame.x0), frame.y0 + fy * (frame.y1 - frame.y0))

    # ----------------------------------------------------------------- Coriolis parameter
    def has_beta(self):
        """True unless ``beta`` is a plain 0 (a UFL ``beta`` from ``ParametricInitialCondition`` counts
        as nonzero, since its value may change)."""
        return not (is_number(self.beta) and self.beta == 0)

    def coriolis(self, xs, frame):
        """Return the Coriolis parameter: ``f0``, or the β-plane ``f0 + beta (y - y_mid)``.

        Args:
            xs: ``SpatialCoordinate`` of the mesh.
            frame: from ``frame``.

        Returns:
            number or UFL expression.

        Raises:
            ValueError: ``beta`` is nonzero and the mesh is periodic in ``y`` (``f`` would jump at the
                seam).
        """
        if not self.has_beta():
            return self.f0
        if frame.periodic[1]:
            raise ValueError('initial-conditions.beta: a beta-plane is not periodic in y; use a mesh '
                             'with walls in y (mesh.periodic_directions: [x])')
        return self.f0 + self.beta * (xs[1] - 0.5 * (frame.y0 + frame.y1))

    def local_coriolis(self, fy):
        """Return the β-plane ``f`` at the fraction ``fy`` of the domain in ``y`` (``f0`` at the middle).

        Used for the balance of a vortex centred there, and in ``validate`` (before the mesh exists).

        Args:
            fy: fraction of the domain in ``y`` (number or UFL value).

        Returns:
            number or UFL value.
        """
        if not self.has_beta():
            return self.f0
        return self.f0 + self.beta * (fy - 0.5) * self.Ly

    def vortex_speed(self, R):
        """The peak speed ``V0`` of a vortex of radius ``R``: ``Ro f0 R``, or ``Fr`` in the nondimensional form.

        The two are the same number in model units, but ``Fr`` also exists without rotation.
        """
        return self.flow.Fr if self.nondimensional else self.Ro * self.f0 * R

    # ----------------------------------------------------------------- walls
    #: e-folding width of the wall taper, as a fraction of the domain length normal to the wall
    WALL_TAPER_WIDTH = 0.02

    def essential_walls(self):
        """Return the essential (wall) faces of the cfg as (axis, side) pairs: axis 0 = x, 1 = y; side 0 =
        the low face, 1 = the high face. Read from ``model.boundary_conditions``; empty without walls.

        Returns:
            list of (axis, side).
        """
        bcs = (self.parameters.get('model') or {}).get('boundary_conditions') or {}
        walls = [str(name).strip().lower() for name, bc in bcs.items() if str(bc).strip().lower() == 'essential']
        return [WALL_FACES[name] for name in walls if name in WALL_FACES]

    def taper_at_walls(self, u, xs, frame):
        """Make the normal velocity vanish exactly on the essential walls of the cfg.

        CF essential faces are walls only (``metriplectic_bcs.BoundaryData.check_walls``), so the
        initial ``u·n`` must be zero there. A vortex's Gaussian tail is exponentially small at a wall
        but not zero (``V0 · 5 e^{-12}`` ≈ 3e-4 m/s at five radii). The normal component is multiplied
        by ``1 - exp(-d/ℓ)`` per wall, with ``d`` the distance to it and ``ℓ = WALL_TAPER_WIDTH × L``,
        which is exactly 0 on the wall and differs from 1 by less than ``e^{-5}`` beyond ``5ℓ`` (a tenth of
        the domain), where the vortex wind is already tiny. Without walls ``u`` is returned unchanged.

        Args:
            u: velocity (UFL 2-vector).
            xs: ``SpatialCoordinate``.
            frame: from ``frame``.

        Returns:
            UFL 2-vector.
        """
        walls = self.essential_walls()
        if not walls:
            return u
        bounds = ((frame.x0, frame.x1), (frame.y0, frame.y1))
        factors = [1.0, 1.0]
        for axis, side in walls:
            low, high = bounds[axis]
            distance = xs[axis] - low if side == 0 else high - xs[axis]
            factors[axis] = factors[axis] * (1. - ufl.exp(-distance / (self.WALL_TAPER_WIDTH * (high - low))))
        return ufl.as_vector([factors[0] * u[0], factors[1] * u[1]])

    # ----------------------------------------------------------------- assembling the fields
    def finish(self, xs, t, h, u, s=None, B=0.0, f=None, eta=None):
        """Assemble the full initial-condition dict from the case's primitive fields.

        A case supplies the buoyancy ``s`` or the specific entropy ``eta`` (exactly one). With the buoyancy
        and ``thermo_input: entropy``, ``s`` is read as a dry entropy profile, ``eta = η_d(s)``. With an entropy,
        the dict has ``'Eta'`` and no ``'S'`` (the model computes ``S = h ϑ(Eta/h, Q_v/h)`` with its entropy,
        ``moist_thermodynamics.complete_thermo_expressions``), and the vapour is the one at relative humidity
        ``1 − ζ`` at that entropy.

        Args:
            xs: ``SpatialCoordinate`` of the mesh (for the tracers).
            t: time.
            h: depth (UFL expression).
            u: velocity (UFL 2-vector).
            s: buoyancy ``S/h`` (UFL expression or number), or None with ``eta``.
            B: bottom topography (UFL expression or number).
            f: Coriolis parameter (number or UFL expression); defaults to ``self.f0``, which is only
                allowed without ``beta`` (cases pass ``self.coriolis(xs, frame)``).
            eta: specific entropy ``Eta/h`` (UFL expression or number), or None with ``s``.

        Returns:
            dict with keys ``'h'``, ``'v'``, ``'m'``, ``'S'`` or ``'Eta'``, ``'coriolis'``,
            ``'bottom_topography'``, ``'Qv'``, ``'Qc'``, ``'Qr'``, plus any tracers.

        Raises:
            RuntimeError: ``beta`` is set and no ``f`` was given (a case that ignores the β-plane).
            ValueError: both or neither of ``s`` and ``eta``.
        """
        if f is None and self.has_beta():
            raise RuntimeError('%s does not support initial-conditions.beta' % type(self).__name__)
        if (s is None) == (eta is None):
            raise ValueError('%s.finish needs exactly one of the buoyancy s and the entropy eta' % type(self).__name__)
        if eta is None and self.thermo_input == 'entropy':
            eta, s = self.entropy().eta_dry(s), None
        initcond = {'h': h, 'v': u, 'm': h * u,
                    'coriolis': self.f0 if f is None else f, 'bottom_topography': B}
        if s is not None:
            initcond['S'] = h * s
            initcond.update(moist_fields(h, s, B, self.subsaturation, self.q0, self.H0, self.g))
        else:
            initcond['Eta'] = h * eta
            initcond.update(self.entropy_moist_fields(h, eta, B))
        self.set_tracers(xs, t, initcond)
        return initcond

    def is_moist(self):
        """True for the moist Hamiltonians (``mtswe``, ``mtswe-nn``): the entropy depends on the vapour."""
        return str((self.parameters.get('model') or {}).get('hamiltonian', '')).startswith('mtswe')

    def entropy(self):
        """The model's entropy (``model.entropy`` and the ``thermodynamics`` block) with this case's constants.

        Built from the cfg with the case's ``g``, ``H0`` and ``q0`` (which may be an ``ic-params`` R-space value),
        so it is the entropy the model completes ``S`` with, as UFL when ``q0`` is a parameter.
        """
        from .thermodynamics import build_entropy, parse_thermodynamics_config
        moist = self.is_moist()
        config = parse_thermodynamics_config(self.parameters, moist=moist)
        return build_entropy(config, self.g, self.q0, self.H0, moist=moist)

    def entropy_moist_fields(self, h, eta, B):
        """The moisture of an entropy-supplied state: ``Qv = h q_v`` at relative humidity ``1 − ζ`` and entropy ``η``.

        ``q_v = (1 − ζ) q_sat(ϑ(η, q_v), ϖ)`` (``vapour_at_humidity``, closed form for the DIMSWE entropy), with
        ``ϖ = h/2 + B``; no cloud or rain. A dry model has no vapour in its entropy: the vapour is the moist
        default at the dry buoyancy ``ϑ_d(η)`` (it is not used).
        """
        entropy = self.entropy()
        if not entropy.moist:
            return moist_fields(h, entropy.vartheta_dry(eta), B, self.subsaturation, self.q0, self.H0, self.g)
        qv = entropy.vapour_at_humidity(eta, h / 2. + B, 1. - self.subsaturation)
        return {'Qv': h * qv, 'Qc': 0.0, 'Qr': 0.0}


# ===================================================================== shared checks
def _check_choice(name, value, choices):
    """Raise ``ValueError`` unless ``value`` is one of ``choices``.

    Args:
        name: the cfg key, for the message.
        value: its value.
        choices: the valid values.
    """
    if value not in choices:
        raise ValueError('initial-conditions.%s must be one of %s, got %r'
                         % (name, ', '.join(repr(c) for c in choices), value))


def _check_positive(owner, *names):
    """Raise ``ValueError`` for any named attribute that is a number and not positive.

    Args:
        owner: the IC instance.
        names: attribute (cfg key) names.
    """
    for name in names:
        value = getattr(owner, name)
        if is_number(value) and not value > 0:
            raise ValueError('initial-conditions.%s must be positive, got %r' % (name, value))


def _check_buoyancy_amplitude(name, value):
    """Warn when a relative buoyancy anomaly exceeds 5% (qsat ∝ exp(20 (1 - s/g)), plan §2.4).

    Args:
        name: the cfg key.
        value: the relative amplitude.
    """
    if is_number(value) and abs(value) > 0.05:
        warn_rank0('initial-conditions.%s = %g: a buoyancy anomaly above 5%% of g changes the '
                   'saturation humidity by more than e^1 (qsat ∝ exp(20 (1 - s/g)))' % (name, value))


# ===================================================================== isolatedvortices
class IsolatedVortices(ThermalShallowWaterIC):
    """One or two well-separated vortices in gradient-wind balance (plan §3.1).

    After Gouzien et al. (2017) and Kurganov, Liu & Zeitlin (2021). Each vortex has the azimuthal
    speed ``V(r) = V0 (r/R) exp((1 - r²/R²)/2)`` with ``V0 = sign Ro f0 R``. Its anomaly is split
    between depth and buoyancy by ``lambda`` (1 = depth only, 0 = buoyancy only); the closed form of
    ``tswe_ic_helpers.gradient_wind_vortex`` makes it exactly balanced in the plane. On the
    periodic box the sine-mapped coordinates leave an imbalance of order ``Ro (2πr/L)²`` (about 3.5%
    of ``f|u|`` within ``2R`` at the defaults). A buoyancy anomaly opposite in sign to the vorticity
    (``lambda < 1`` for a cyclone) drives the thermal instability; ``mode_amplitude`` seeds it with an
    azimuthal mode ``mode_n`` on each vortex's depth anomaly (unbalanced): ``-mode_amplitude λ Φ (r/R)^n
    cos(nθ) / s∞``. It is written as ``Re((dx + i dy)^n) / R^n``, a polynomial in the signed periodic
    offsets, so it is smooth at the vortex centre and at the antipode (``atan2`` is undefined there).

    The far-field depth is set so the domain-mean depth is ``H0``.

    Keys (``initial-conditions``; positions and the radius as fractions of the domain):

    ==================  =========  ==========================================================
    ``n_vortices``      2          1 (at the centre + offset) or 2 (at the centre ∓ offset)
    ``ox``, ``oy``      0.25, 0.0  offsets, as for ``doublevortex``
    ``signs``           [1, -1]    +1 cyclone (counter-clockwise), -1 anticyclone, per vortex
    ``Ro``              0.3        Rossby number ``V0 / (f0 R)``
    ``radius``          0.1        ``R / Lx``
    ``lambda``          0.9        depth/buoyancy split
    ``mode_n``          3          azimuthal wavenumber of the perturbation
    ``mode_amplitude``  0.0        relative amplitude of the perturbation (``Φ (r/R)^n cos nθ``)
    ==================  =========  ==========================================================

    With essential walls (``model.boundary_conditions``) the wind's exponentially small normal component
    is tapered to zero on them (``taper_at_walls``).

    On a β-plane (``beta``, walls in ``y``) each vortex is balanced with the local ``f`` at its centre
    (``V0`` stays ``sign Ro f0 R``): the standard start of β-drift experiments, not an exact balance,
    since ``f`` varies across the vortex. A cyclone then drifts north-west.

    Nondimensional form: the flow length of ``Bu`` and ``Ro`` is ``radius`` and the velocity scale the peak speed
    ``V0``. The keys are the same, plus ``Bu`` (default 7.79) and ``Fr``.

    Args:
        params: the full cfg dict.
    """
    DEFAULTS = {'n_vortices': 2, 'ox': 0.25, 'oy': 0.0, 'signs': [1, -1], 'Ro': 0.3, 'radius': 0.1,
                'lambda': 0.9, 'mode_n': 3, 'mode_amplitude': 0.0}
    FLOW_DEFAULTS = {'Bu': 7.79, 'Ro': 0.3}

    def flow_length(self):
        """The vortex radius."""
        return self.radius

    def validate(self):
        """Check the vortex count, signs, sizes, and that each vortex has positive depth and buoyancy."""
        _check_choice('n_vortices', self.n_vortices, (1, 2))
        signs = list(self.signs)
        if len(signs) < self.n_vortices or any(sg not in (1, -1) for sg in signs[:self.n_vortices]):
            raise ValueError('initial-conditions.signs must give +1 or -1 for each of the %d vortices, '
                             'got %r' % (self.n_vortices, self.signs))
        _check_positive(self, 'radius')
        for name in ('Ro', 'lambda'):
            value = getattr(self, name)
            if is_number(value) and value < 0:
                raise ValueError('initial-conditions.%s must be non-negative, got %r' % (name, value))
        if not (isinstance(self.mode_n, int) and self.mode_n >= 0):
            raise ValueError('initial-conditions.mode_n must be a non-negative integer, got %r'
                             % (self.mode_n,))
        for k, (sg, (fx, fy)) in enumerate(zip(signs[:self.n_vortices], self.centre_fractions())):
            R = self.radius * self.Lx
            check_vortex_positive(R, sg * self.vortex_speed(R), self.local_coriolis(fy), getattr(self, 'lambda'),
                                  self.H0, self.g, name='isolatedvortices vortex %d' % (k + 1))

    def centre_fractions(self):
        """Return the vortex centres as fractions of the domain: centre + offset for one vortex,
        centre ∓ offset for two.

        Returns:
            list of (fx, fy).
        """
        if self.n_vortices == 1:
            return [(0.5 + self.ox, 0.5 + self.oy)]
        return [(0.5 - self.ox, 0.5 - self.oy), (0.5 + self.ox, 0.5 + self.oy)]

    def centres(self, frame):
        """Return the vortex centres as points (``centre_fractions`` placed on the domain).

        Args:
            frame: from ``frame``.

        Returns:
            list of (x, y).
        """
        return [self.point(frame, fx, fy) for fx, fy in self.centre_fractions()]

    def get_value(self, mesh, t):
        """Return the initial fields (see the class docstring).

        Args:
            mesh: Firedrake mesh.
            t: time (unused: the state is steady up to the periodic-mapping error).

        Returns:
            dict of UFL expressions, as ``ThermalShallowWaterIC.finish``.
        """
        xs = SpatialCoordinate(mesh)
        fr = self.frame(mesh)
        lengths = (self.Lx, self.Ly)
        fr_bounds = ((fr.x0, fr.x1), (fr.y0, fr.y1))
        lam = getattr(self, 'lambda')
        R = self.radius * self.Lx
        s_inf = self.g
        phis, mode_terms, velocities, phi_mean = [], [], [], 0.
        f = self.coriolis(xs, fr)
        for sg, (fx, fy) in zip(list(self.signs)[:self.n_vortices], self.centre_fractions()):
            c = self.point(fr, fx, fy)
            V0 = sg * self.vortex_speed(R)
            # gradient-wind balance with the f at the centre (f0 without beta)
            f_c = self.local_coriolis(fy)
            d = (periodic_offset(xs[0], c[0], self.Lx, fr.periodic[0]),
                 periodic_offset(xs[1], c[1], self.Ly, fr.periodic[1]))
            r2 = periodic_distance2(xs, c, lengths, fr.periodic)
            phi = vortex_phi(r2, R, V0, f_c)
            phis.append(phi)
            velocities.append(vortex_velocity(d, r2, R, V0))
            phi_mean = phi_mean + vortex_phi_mean(R, V0, f_c, c, fr_bounds, fr.periodic)
            if not (is_number(self.mode_amplitude) and self.mode_amplitude == 0):
                mode_terms.append(phi * azimuthal_mode(d, self.mode_n, R))
        H_inf = self.H0 + lam * phi_mean / s_inf
        h, s = lambda_split(balanced_sum(phis), lam, H_inf, s_inf)
        if mode_terms:
            h = h - self.mode_amplitude * lam * balanced_sum(mode_terms) / s_inf
        return self.finish(xs, t, h, self.taper_at_walls(balanced_sum(velocities), xs, fr), s, f=f)


def azimuthal_mode(offsets, n, R):
    """Return ``(r/R)^n cos(nθ) = Re((dx + i dy)^n) / R^n`` for the offsets ``(dx, dy)`` from a centre.

    The binomial expansion ``Σ_{k even} (-1)^{k/2} C(n, k) dx^{n-k} dy^k`` is a polynomial in the
    offsets, so it is smooth everywhere; ``cos(n atan2(dy, dx))`` jumps at the centre and, with
    periodic offsets, at the antipode.

    Args:
        offsets: ``(dx, dy)`` (UFL expressions).
        n: azimuthal wavenumber (non-negative integer).
        R: length scale (number or UFL value).

    Returns:
        UFL expression (the number 1.0 for ``n = 0``).
    """
    if n == 0:
        return 1.0
    dxr, dyr = offsets[0] / R, offsets[1] / R
    return balanced_sum([(-1) ** (k // 2) * math.comb(n, k) * dxr ** (n - k) * dyr ** k
                         for k in range(0, n + 1, 2)])


# ===================================================================== galewsky
#: Earth radius and rotation used for the planar Galewsky defaults.
_A_EARTH = 6.37122e6
_OMEGA = 7.292e-5


class Galewsky(ThermalShallowWaterIC):
    """A planar analogue of the Galewsky et al. (2004) barotropic-instability test (plan §3.2).

    Balanced Bickley jets ``u = σ u0 / cosh²((y - y_j)/Lj)`` with the closed-form depth
    ``h_bal = H0 - (f0 u0 Lj/g) (Σ σ_j tanh((y - y_j)/Lj) - M)``, where ``M`` makes the mean depth
    exactly ``H0``. On a doubly periodic box there are two opposite jets, at ``Ly/4`` (eastward) and
    ``3Ly/4``, so the depth is periodic; when ``y`` is bounded (``mesh.periodic_directions: [x]``)
    there is one eastward jet at mid-channel. The buoyancy is ``s = g (1 + c H0²/h_bal²)`` (the TC2
    construction), which keeps the jet in exact geostrophic balance; ``c = 0`` gives a uniform
    ``s = g``. A Gaussian bump on the (first) jet perturbs the depth by ``perturbation_height`` and
    the buoyancy by the relative ``perturbation_buoyancy`` (the thermal variant of Ricardo et al.
    2024); the velocity is not adjusted to it, as in Galewsky.

    On a β-plane (``beta``; only in a channel) the jet stays in exact geostrophic balance with the
    variable ``f = f0 + β z``, ``z = y - y_mid`` (the jet is at ``y_mid``): ``g ∂h/∂y = -f u`` integrates
    to ``h_bal = H0 - (u0/g) (f0 Lj (tanh ξ - M) + β Lj² (ξ tanh ξ - ln cosh ξ - M_β))``, ``ξ = z/Lj``,
    with ``M_β = ln cosh a - 2 I(a)/a`` its mean over the channel (``a = Ly/(2 Lj)``,
    ``I = log_cosh_integral``), so the mean depth stays ``H0``.

    The defaults follow Galewsky's sphere values at 45°: ``Lx`` is the 45° latitude circle, ``Ly =
    Lx/2``, ``f0`` is ``f`` at 45°, and the jet width and bump widths match Galewsky's jet and
    α = 1/3, β = 1/15. The gravity-wave speed is about 313 m/s, so the time step must be about four
    times shorter than the double vortex's at the same cell size.

    Nondimensional form: the flow length of ``Bu`` and ``Ro`` is ``jet_width`` and the velocity scale is ``u0``, so a
    jet's depth drop is ``2 Ro/Bu``. ``Bu``, ``Ro`` and ``Fr`` replace ``H0``, ``f0`` and ``u0``; ``Ly``, ``jet_width`` and the
    bump widths are fractions of ``Lx``, and ``perturbation_height`` is a fraction of ``H0``. The defaults are
    Galewsky's values.

    Keys (``initial-conditions``; lengths in metres):

    =========================  ===============  ===========================================
    ``Lx``, ``Ly``             28 306 km, Lx/2  domain (``Ly: null`` = ``Lx/2``)
    ``H0``, ``f0``             1e4, 1.0312e-4   mean depth and Coriolis parameter
    ``u0``                     80               jet maximum (m/s)
    ``jet_width``              657e3            Bickley width ``Lj``
    ``c``                      0.05             buoyancy amplitude of the TC2 construction
    ``perturbation_height``    120              depth bump (m)
    ``perturbation_buoyancy``  0.0              relative buoyancy bump
    ``perturbation_x``         0.5              bump centre, fraction of ``Lx``
    ``perturbation_width_x``   1502e3           bump half-widths ``exp(-(dx/wx)² - (dy/wy)²)``
    ``perturbation_width_y``   425e3
    =========================  ===============  ===========================================

    Args:
        params: the full cfg dict.
    """
    DEFAULTS = {'Lx': 2. * math.pi * _A_EARTH * math.cos(math.pi / 4.), 'Ly': None, 'H0': 1.0e4,
                'f0': 2. * _OMEGA * math.sin(math.pi / 4.), 'u0': 80., 'jet_width': 657.0e3, 'c': 0.05,
                'perturbation_height': 120., 'perturbation_buoyancy': 0.0, 'perturbation_x': 0.5,
                'perturbation_width_x': 1502.0e3, 'perturbation_width_y': 425.0e3}

    MODEL_UNIT_DEFAULTS = {'Ly': 0.5, 'jet_width': DEFAULTS['jet_width'] / DEFAULTS['Lx'], 'c': 0.05,
                           'perturbation_height': DEFAULTS['perturbation_height'] / DEFAULTS['H0'],
                           'perturbation_buoyancy': 0.0, 'perturbation_x': 0.5,
                           'perturbation_width_x': DEFAULTS['perturbation_width_x'] / DEFAULTS['Lx'],
                           'perturbation_width_y': DEFAULTS['perturbation_width_y'] / DEFAULTS['Lx']}
    #: Bu = g H0/(f0 Lj)² and Ro = u0/(f0 Lj) of the dimensional defaults
    FLOW_DEFAULTS = {'Bu': ThermalShallowWaterIC.g * DEFAULTS['H0'] / (DEFAULTS['f0'] * DEFAULTS['jet_width']) ** 2,
                     'Ro': DEFAULTS['u0'] / (DEFAULTS['f0'] * DEFAULTS['jet_width'])}

    def flow_length(self):
        """The Bickley width of the jet."""
        return self.jet_width

    def set_flow(self, params):
        """The jet maximum ``u0`` is ``Fr``; the balanced depth falls to about ``1 - Ro/Bu`` beside the jet."""
        ThermalShallowWaterIC.set_flow(self, params)
        self.u0 = self.flow.Fr
        check_positive_depth(self.flow, 1. - self.f0 * self.u0 * self.jet_width, self.case_name())

    def set_domain(self):
        """Default ``Ly`` to ``Lx/2``, then set the domain as the base class does."""
        if self.Ly is None and is_number(self.Lx):
            self.Ly = 0.5 * self.Lx
        ThermalShallowWaterIC.set_domain(self)

    def validate(self):
        """Check the widths and the depth, and warn about a weak two-jet periodicity or a large bump."""
        _check_positive(self, 'H0', 'jet_width', 'perturbation_width_x', 'perturbation_width_y')
        if is_number(self.jet_width) and self.Ly / self.jet_width < 10.:
            warn_rank0('galewsky: Ly/jet_width = %.1f; with two jets on a periodic box the depth is '
                       'periodic only to about exp(-Ly/(2 jet_width)) = %.1e of the jet depth drop'
                       % (self.Ly / self.jet_width, math.exp(-self.Ly / (2. * self.jet_width))))
        _check_buoyancy_amplitude('perturbation_buoyancy', self.perturbation_buoyancy)

    def jets(self, frame):
        """Return the jets as (y_j, σ_j) and the mean ``M`` of ``Σ σ_j tanh((y - y_j)/Lj)``.

        Args:
            frame: from ``frame``.

        Returns:
            (list of (y_j, sigma_j), M).
        """
        Lj, Ly = self.jet_width, self.Ly
        if frame.periodic[1]:
            jets = [(frame.y0 + 0.25 * Ly, 1.), (frame.y0 + 0.75 * Ly, -1.)]
            # mean of tanh((y - Ly/4)/Lj) - tanh((y - 3Ly/4)/Lj) over a period; 1 only asymptotically
            mean = 2. * Lj / Ly * (log_cosh(0.75 * Ly / Lj) - log_cosh(0.25 * Ly / Lj))
        else:
            jets = [(frame.y0 + 0.5 * Ly, 1.)]
            yj = 0.5 * Ly
            mean = Lj / Ly * (log_cosh((Ly - yj) / Lj) - log_cosh(yj / Lj))
        return jets, mean

    def get_value(self, mesh, t):
        """Return the initial fields (see the class docstring).

        Args:
            mesh: Firedrake mesh.
            t: time (unused).

        Returns:
            dict of UFL expressions, as ``ThermalShallowWaterIC.finish``.
        """
        xs = SpatialCoordinate(mesh)
        fr = self.frame(mesh)
        Lj = self.jet_width
        jets, mean = self.jets(fr)
        bracket = balanced_sum([sigma * ufl.tanh((xs[1] - yj) / Lj) for yj, sigma in jets])
        h_bal = self.H0 - self.f0 * self.u0 * Lj / self.g * (bracket - mean)
        f = self.coriolis(xs, fr)  # raises for beta on a periodic y
        if self.has_beta():
            h_bal = h_bal - self.beta * self.u0 * Lj * Lj / self.g * self.beta_jet_term(xs, jets)
        s_bal = self.g * (1. + self.c * self.H0 * self.H0 / (h_bal * h_bal))
        u = balanced_sum([sigma * self.u0 / ufl.cosh((xs[1] - yj) / Lj) ** 2 for yj, sigma in jets])
        y1 = jets[0][0]
        xp = fr.x0 + self.perturbation_x * self.Lx
        bump = ufl.exp(-periodic_offset2(xs[0], xp, self.Lx, fr.periodic[0]) / self.perturbation_width_x ** 2
                       - (xs[1] - y1) ** 2 / self.perturbation_width_y ** 2)
        h = h_bal + self.perturbation_height * bump
        s = s_bal * (1. + self.perturbation_buoyancy * bump)
        return self.finish(xs, t, h, ufl.as_vector([u, 0.]), s, f=f)

    def beta_jet_term(self, xs, jets):
        """Return ``ξ tanh ξ - ln cosh ξ - M_β`` for the single channel jet (see the class docstring).

        ``(f0 + β z) sech²(z/Lj)`` integrates to ``f0 Lj tanh ξ + β Lj² (ξ tanh ξ - ln cosh ξ)`` with
        ``z = y - y_j``; the jet is at the middle of the channel, where ``f = f0``. ``M_β`` is the mean of
        ``ξ tanh ξ - ln cosh ξ`` over ``ξ ∈ [-a, a]``, ``a = Ly/(2 Lj)``: by parts,
        ``∫ ξ tanh ξ = [ξ ln cosh ξ] - ∫ ln cosh ξ``, so ``M_β = ln cosh a - 2 I(a)/a``.

        Args:
            xs: ``SpatialCoordinate``.
            jets: from ``jets`` (one jet: ``beta`` needs bounded ``y``, which ``coriolis`` checks).

        Returns:
            UFL expression.
        """
        (yj, sigma), = jets
        Lj = self.jet_width
        xi = (xs[1] - yj) / Lj
        a = 0.5 * self.Ly / Lj
        mean = log_cosh(a) - 2. * log_cosh_integral(a) / a
        return sigma * (xi * ufl.tanh(xi) - ufl.ln(ufl.cosh(xi)) - mean)


# ===================================================================== gravitywave
class GravityWave(ThermalShallowWaterIC):
    """Gravity waves from rest, or an exact linear inertia-gravity plane wave (plan §3.3).

    ``mode: pulse`` (default): ``h = H0 (1 + A_h G)``, ``s = g (1 + A_b G)``, ``u = 0``, with
    ``G = exp(-½ ((dx/(aσ))² + (dy/σ)²))`` at the domain centre: geostrophic adjustment radiating
    inertia-gravity waves (pure gravity waves with ``f0: 0``).

    ``mode: plane-wave``: with uniform ``s = g``, ``θ = k·x - ωt``, ``c² = g H0`` and
    ``ω² = f0² + c²|k|²``, ``h = H0 + A cos θ`` and
    ``u = (ωA/(|k|H0)) cos θ k̂ + (f0 A/(|k|H0)) sin θ k̂⊥``, an exact solution of the equations
    linearized about rest, so ``get_value(mesh, t)`` depends on ``t``. ``k = 2π (n_x/Lx, n_y/Ly)``
    with the integer ``wave_numbers``; ``A = amplitude H0``. Against a nonlinear run the error has an
    ``O(A²)`` floor.

    Keys (``initial-conditions``):

    ======================  ========  ===============================================
    ``mode``                pulse     ``pulse`` or ``plane-wave``
    ``height_amplitude``    0.1       ``A_h``, relative to ``H0`` (pulse)
    ``buoyancy_amplitude``  0.0       ``A_b``, relative to ``g`` (pulse; ≤ 0.05 advised)
    ``width``, ``aspect``   0.05, 1   ``σ / Lx`` and the x/y aspect ratio ``a`` (pulse)
    ``wave_numbers``        [1, 0]    integer ``(n_x, n_y)`` (plane wave)
    ``amplitude``           1e-3      ``A / H0`` (plane wave)
    ``f0``                  6.147e-5  Coriolis parameter (0 allowed)
    ======================  ========  ===============================================

    With ``beta`` (walls in ``y``) the pulse adjusts on a β-plane; ``f0: 0`` with ``beta`` is the
    equatorial adjustment problem (a pulse on the equator of a channel). The plane wave is not a
    solution on a β-plane, so ``mode: plane-wave`` rejects ``beta``.

    Nondimensional form: ``Bu`` replaces ``f0`` (``.inf`` for no rotation), with the flow length ``width`` for the pulse
    (default 31.1) and ``1/|k|`` for the plane wave (default 3.07). The case starts from rest or from a small wave, so
    it takes no ``Ro`` or ``Fr``; its strength is the amplitude.

    Args:
        params: the full cfg dict.
    """
    DEFAULTS = {'mode': 'pulse', 'height_amplitude': 0.1, 'buoyancy_amplitude': 0.0, 'width': 0.05,
                'aspect': 1.0, 'wave_numbers': [1, 0], 'amplitude': 1.0e-3, 'f0': 6.147e-5}
    MODEL_UNIT_DEFAULTS = {key: value for key, value in DEFAULTS.items() if key != 'f0'}

    @property
    def FLOW_DEFAULTS(self):
        """The default ``Bu``: today's ``f0`` with the default pulse width or wave numbers."""
        return {'Bu': 3.07 if self.mode == 'plane-wave' else 31.1}

    def flow_length(self):
        """The pulse width, or ``1/|k|`` of the plane wave."""
        self.check_mode()
        if self.mode == 'pulse':
            return self.width
        return 1. / (2. * math.pi * math.hypot(self.wave_numbers[0], self.wave_numbers[1] * self.Lx / self.Ly))

    def check_mode(self):
        """Check the mode and the wave numbers."""
        _check_choice('mode', self.mode, ('pulse', 'plane-wave'))
        n = list(self.wave_numbers)
        if len(n) != 2 or not all(isinstance(k, int) for k in n) or n == [0, 0]:
            raise ValueError('initial-conditions.wave_numbers must be two integers, not both 0, got %r'
                             % (self.wave_numbers,))

    def validate(self):
        """Check the mode, the pulse sizes and the wave numbers."""
        self.check_mode()
        _check_positive(self, 'width', 'aspect')
        _check_buoyancy_amplitude('buoyancy_amplitude', self.buoyancy_amplitude)
        if self.mode == 'plane-wave' and self.has_beta():
            raise ValueError('gravitywave: mode plane-wave is an exact solution only on an f-plane; '
                             'it does not support initial-conditions.beta')

    def get_value(self, mesh, t):
        """Return the initial fields at time ``t`` (see the class docstring).

        Args:
            mesh: Firedrake mesh.
            t: time (used by the plane wave).

        Returns:
            dict of UFL expressions, as ``ThermalShallowWaterIC.finish``.
        """
        xs = SpatialCoordinate(mesh)
        fr = self.frame(mesh)
        if self.mode == 'pulse':
            c = self.point(fr, 0.5, 0.5)
            sigma = self.width * self.Lx
            G = ufl.exp(-0.5 * (periodic_offset2(xs[0], c[0], self.Lx, fr.periodic[0]) / (self.aspect * sigma) ** 2
                                + periodic_offset2(xs[1], c[1], self.Ly, fr.periodic[1]) / sigma ** 2))
            h = self.H0 * (1. + self.height_amplitude * G)
            s = self.g * (1. + self.buoyancy_amplitude * G)
            return self.finish(xs, t, h, ufl.as_vector([0., 0.]), s, f=self.coriolis(xs, fr))
        kx = 2. * math.pi * self.wave_numbers[0] / self.Lx
        ky = 2. * math.pi * self.wave_numbers[1] / self.Ly
        kk = math.hypot(kx, ky)
        omega2 = self.f0 * self.f0 + self.g * self.H0 * kk * kk
        omega = math.sqrt(omega2) if is_number(omega2) else ufl.sqrt(omega2)
        A = self.amplitude * self.H0
        theta = kx * (xs[0] - fr.x0) + ky * (xs[1] - fr.y0) - omega * t
        along = omega * A / (kk * self.H0) * ufl.cos(theta)
        across = self.f0 * A / (kk * self.H0) * ufl.sin(theta)
        khat = (kx / kk, ky / kk)
        u = ufl.as_vector([along * khat[0] - across * khat[1], along * khat[1] + across * khat[0]])
        return self.finish(xs, t, self.H0 + A * ufl.cos(theta), u, self.g)


# ===================================================================== geostrophicturbulence
class GeostrophicTurbulence(ThermalShallowWaterIC):
    """A seeded random field in thermo-geostrophic balance, to decay into turbulence (plan §3.4).

    The depth is ``h = H0 + η``, ``η = Σ_n a_n cos(2π(n_x x/Lx + n_y y/Ly) + φ_n)`` over integer
    wave vectors in the shell ``k_min ≤ |n| ≤ k_max`` (one of each ``±n``; at most ``max_modes``,
    drawn at random from the shell above that). The phases come from
    ``numpy.random.default_rng(seed)``, so the field is the same on every rank. Each mode's
    geostrophic speed is proportional to ``exp(-(|n| - k0)²/2)``, and the amplitudes are scaled so
    the RMS geostrophic speed of the depth field is ``U_rms``. The mean depth is exactly ``H0``.

    The buoyancy is ``uniform`` (``s = g``), ``balanced`` (``s = g (1 + c H0²/h²)``, the TC2
    construction, so the velocity is that of ``η`` alone), or ``random``: ``s = g (1 + ε η_b)`` with an
    independent field ``η_b`` (seed + 1) normalized so ``|η_b| ≤ 1``. In every case the velocity is
    ``thermogeostrophic_velocity(h, s)``, exactly balanced. Needs a doubly periodic mesh, so it does
    not support ``beta`` (a β-plane needs walls in ``y``, and a basis that satisfies them).

    Nondimensional form: the flow length of ``Bu`` and ``Ro`` is ``1/(2π k0)``, the inverse of the peak wavenumber, and
    the velocity scale is the RMS speed, so ``Ro`` or ``Fr`` replaces ``U_rms`` (defaults ``Bu`` 27.7, ``Ro`` 0.307).

    Keys (``initial-conditions``):

    ============================  =========  ======================================
    ``seed``                      0          RNG seed
    ``U_rms``                     5.0        RMS geostrophic speed of ``η`` (m/s)
    ``k_min``, ``k0``, ``k_max``  2, 3, 6    shell and peak, in domain wavenumbers
    ``max_modes``                 64         cap on the number of modes
    ``buoyancy``                  balanced   ``uniform``, ``balanced`` or ``random``
    ``c``                         0.05       for ``balanced``
    ``buoyancy_amplitude``        0.02       ``ε`` for ``random``
    ============================  =========  ======================================

    Args:
        params: the full cfg dict.
    """
    DEFAULTS = {'seed': 0, 'U_rms': 5.0, 'k_min': 2, 'k0': 3, 'k_max': 6, 'max_modes': 64,
                'buoyancy': 'balanced', 'c': 0.05, 'buoyancy_amplitude': 0.02}
    MODEL_UNIT_DEFAULTS = {key: value for key, value in DEFAULTS.items() if key != 'U_rms'}
    FLOW_DEFAULTS = {'Bu': 27.7, 'Ro': 0.307}

    def flow_length(self):
        """The inverse of the peak wavenumber, ``1/(2π k0)``."""
        if not (isinstance(self.k0, int) and self.k0 > 0):
            raise ValueError('initial-conditions.k0 must be a positive integer, got %r' % (self.k0,))
        return 1. / (2. * math.pi * self.k0)

    def set_flow(self, params):
        """The RMS geostrophic speed ``U_rms`` is ``Fr``."""
        ThermalShallowWaterIC.set_flow(self, params)
        require_rotation(self.flow, self.case_name())
        self.U_rms = self.flow.Fr

    def validate(self):
        """Check the integer settings, the buoyancy mode, and that the shell has modes."""
        for name in ('seed', 'k_min', 'k0', 'k_max', 'max_modes'):
            if not isinstance(getattr(self, name), int):
                raise ValueError('initial-conditions.%s must be an integer, got %r' % (name, getattr(self, name)))
        if not 1 <= self.k_min <= self.k_max or self.max_modes < 1:
            raise ValueError('geostrophicturbulence needs 1 <= k_min <= k_max and max_modes >= 1')
        _check_choice('buoyancy', self.buoyancy, ('uniform', 'balanced', 'random'))
        if self.buoyancy == 'random':
            _check_buoyancy_amplitude('buoyancy_amplitude', self.buoyancy_amplitude)
        if is_number(self.U_rms) and self.U_rms < 0:
            raise ValueError('initial-conditions.U_rms must be non-negative, got %r' % (self.U_rms,))
        if self.has_beta():
            raise ValueError('geostrophicturbulence needs a doubly periodic mesh, so it does not support '
                             'initial-conditions.beta (a beta-plane needs walls in y)')
        self.modes()

    def modes(self):
        """Return the integer wave vectors used, and the RNG after drawing them.

        Returns:
            (list of (n_x, n_y), numpy Generator).

        Raises:
            ValueError: the shell has no wave vectors.
        """
        shell = [(i, j) for i in range(-self.k_max, self.k_max + 1) for j in range(-self.k_max, self.k_max + 1)
                 if self.k_min ** 2 <= i * i + j * j <= self.k_max ** 2 and (i > 0 or (i == 0 and j > 0))]
        if not shell:
            raise ValueError('geostrophicturbulence: no integer wave vectors with %d <= |n| <= %d'
                             % (self.k_min, self.k_max))
        rng = np.random.default_rng(self.seed)
        if len(shell) > self.max_modes:
            keep = np.sort(rng.choice(len(shell), size=self.max_modes, replace=False))
            shell = [shell[k] for k in keep]
        return shell, rng

    def check_depth(self, amplitudes, modes, phases, n=64):
        """Raise if the depth ``1 + Σ a_n cos(...)`` is not positive on an n x n sample of the domain (model units).

        Args:
            amplitudes: ``a_n``.
            modes: integer wave vectors.
            phases: phases.
            n: sample points per direction.
        """
        X, Y = np.meshgrid(np.arange(n) / n, np.arange(n) / n)
        depth = 1. + sum(a * np.cos(2. * math.pi * (nx * X + ny * Y) + p)
                         for a, (nx, ny), p in zip(amplitudes, modes, phases))
        check_positive_depth(self.flow, float(depth.min()), self.case_name())

    def field(self, xs, frame, modes, weights, phases):
        """Return ``Σ w_n cos(2π(n_x (x - x0)/Lx + n_y (y - y0)/Ly) + φ_n)``, summed pairwise.

        Args:
            xs: ``SpatialCoordinate``.
            frame: from ``frame``.
            modes: integer wave vectors.
            weights: amplitudes (numbers or UFL values).
            phases: phases.

        Returns:
            UFL expression.
        """
        X, Y = (xs[0] - frame.x0) / self.Lx, (xs[1] - frame.y0) / self.Ly
        return balanced_sum([w * ufl.cos(2. * math.pi * (int(n[0]) * X + int(n[1]) * Y) + float(p))
                             for n, w, p in zip(modes, weights, phases)])

    def get_value(self, mesh, t):
        """Return the initial fields (see the class docstring).

        Args:
            mesh: Firedrake mesh (doubly periodic).
            t: time (unused).

        Returns:
            dict of UFL expressions, as ``ThermalShallowWaterIC.finish``.

        Raises:
            ValueError: the mesh is not periodic in both directions.
        """
        xs = SpatialCoordinate(mesh)
        fr = self.frame(mesh)
        if not all(fr.periodic):
            raise ValueError('geostrophicturbulence needs a mesh that is periodic in x and y')
        modes, rng = self.modes()
        phases = rng.uniform(0., 2. * math.pi, len(modes))
        knorm = np.array([2. * math.pi * math.hypot(n[0] / self.Lx, n[1] / self.Ly) for n in modes])
        nnorm = np.array([math.hypot(n[0], n[1]) for n in modes])
        # per-mode geostrophic speed (g/f0) a_n |k_n| ∝ exp(-(|n| - k0)²/2)
        shape = np.exp(-0.5 * (nnorm - self.k0) ** 2) / knorm
        rms_unit = (self.g / self.f0) * math.sqrt(0.5 * float(np.sum((shape * knorm) ** 2)))
        scale = self.U_rms / rms_unit
        if self.nondimensional and is_number(scale):
            self.check_depth(scale * shape, modes, phases)
        h = self.H0 + scale * self.field(xs, fr, modes, [float(a) for a in shape], phases)
        if self.buoyancy == 'uniform':
            s = self.g
        elif self.buoyancy == 'balanced':
            s = self.g * (1. + self.c * self.H0 * self.H0 / (h * h))
        else:
            rng_b = np.random.default_rng(self.seed + 1)
            weights = np.exp(-0.5 * (nnorm - self.k0) ** 2)
            eta_b = self.field(xs, fr, modes, [float(w) for w in weights / np.sum(weights)],
                               rng_b.uniform(0., 2. * math.pi, len(modes)))
            s = self.g * (1. + self.buoyancy_amplitude * eta_b)
        return self.finish(xs, t, h, thermogeostrophic_velocity(h, s, 0., self.f0), s)


# ===================================================================== vortexovertopography
class VortexOverTopography(ThermalShallowWaterIC):
    """A gradient-wind vortex next to a seamount or ridge, over a lake at rest (plan §3.5).

    The topography is a Gaussian ``seamount`` ``B = B0 exp(-r_B²/(2σ²))`` or a Gaussian ``ridge``
    ``B = B0 exp(-u²/w²)`` along the diagonal through the topography centre, with ``u`` the periodic
    ``y - x`` offset from it (needs ``Lx = Ly``); ``B0 = topography_height H0``. The background is a
    lake at rest, ``h = H∞ - B`` with uniform buoyancy, which is exactly steady. The vortex of
    ``isolatedvortices`` sits at offset ``(ox, oy)`` from the topography centre. With ``lambda = 1``
    (default) its balance is exact at any offset in the plane, because ``h + B`` and the uniform ``s``
    do not involve ``B``; with ``lambda < 1`` only where it does not overlap the topography.
    ``balance: geostrophic`` instead takes the velocity from ``thermogeostrophic_velocity`` (exact
    geostrophic balance for any overlap, without the curvature term). ``H∞`` keeps the mean depth
    ``H0``. On an f-plane the vortex then moves under the topographic β of the flank. On a β-plane
    (``beta``, walls in ``y``) the gradient-wind vortex is balanced with the local ``f`` at its centre,
    and ``balance: geostrophic`` uses the variable ``f`` (exact geostrophic balance). With essential
    walls the normal wind is tapered to zero on them (``taper_at_walls``).

    Nondimensional form: as ``isolatedvortices``, with the flow length ``radius`` (default ``Bu`` 31.1).

    Keys (``initial-conditions``; positions, offsets and sizes as fractions of the domain):

    ====================================  =============  =====================================
    ``topography``                        seamount       ``seamount`` or ``ridge``
    ``topography_height``                 0.1            ``B0 / H0``
    ``topography_width``                  0.05           ``σ / Lx`` (seamount) or ``w / Lx`` (ridge)
    ``topography_x``, ``topography_y``    0.5, 0.5       topography centre
    ``ox``, ``oy``                        0.1, 0.0       vortex offset from the topography centre
    ``Ro``, ``radius``                    0.3, 0.05      vortex Rossby number and ``R / Lx``
    ``lambda``, ``sign``                  1.0, 1         depth/buoyancy split; +1 cyclone, -1 anticyclone
    ``balance``                           gradient-wind  ``gradient-wind`` or ``geostrophic``
    ====================================  =============  =====================================

    Args:
        params: the full cfg dict.
    """
    DEFAULTS = {'topography': 'seamount', 'topography_height': 0.1, 'topography_width': 0.05,
                'topography_x': 0.5, 'topography_y': 0.5, 'ox': 0.1, 'oy': 0.0, 'Ro': 0.3, 'radius': 0.05,
                'lambda': 1.0, 'sign': 1, 'balance': 'gradient-wind'}
    FLOW_DEFAULTS = {'Bu': 31.1, 'Ro': 0.3}

    def flow_length(self):
        """The vortex radius."""
        return self.radius

    def validate(self):
        """Check the choices, sizes, the square domain of a ridge, and the vortex's positivity."""
        _check_choice('topography', self.topography, ('seamount', 'ridge'))
        _check_choice('balance', self.balance, ('gradient-wind', 'geostrophic'))
        _check_choice('sign', self.sign, (1, -1))
        _check_positive(self, 'topography_width', 'radius')
        if self.topography == 'ridge' and self.Lx != self.Ly:
            raise ValueError('vortexovertopography: the diagonal ridge is periodic only on a square '
                             'domain (Lx = Ly)')
        if is_number(self.topography_height) and not 0 <= self.topography_height < 1:
            raise ValueError('initial-conditions.topography_height must be in [0, 1) (B0/H0), got %r'
                             % (self.topography_height,))
        R = self.radius * self.Lx
        if self.nondimensional and self.balance == 'geostrophic':
            require_rotation(self.flow, self.case_name())
        check_vortex_positive(R, self.sign * self.vortex_speed(R),
                              self.local_coriolis(self.topography_y + self.oy), getattr(self, 'lambda'),
                              self.H0 * (1. - self.topography_height) if is_number(self.topography_height)
                              else self.H0, self.g, name='vortexovertopography')

    def topography_field(self, xs, frame):
        """Return ``B`` and its exact domain mean ``⟨B⟩`` (``gaussian_mean``; the ridge's along the
        periodic diagonal coordinate).

        Args:
            xs: ``SpatialCoordinate``.
            frame: from ``frame``.

        Returns:
            (B, mean of B).
        """
        B0 = self.topography_height * self.H0
        if is_number(B0) and B0 == 0:
            # flat bottom: a plain 0 (as every other case), not the UFL Zero that 0.0 * exp(...)
            # folds to, which has no mesh to be interpolated on
            return 0.0, 0.0
        width = self.topography_width * self.Lx
        tc = self.point(frame, self.topography_x, self.topography_y)
        if self.topography == 'seamount':
            r2 = periodic_distance2(xs, tc, (self.Lx, self.Ly), frame.periodic)
            bounds = ((frame.x0, frame.x1), (frame.y0, frame.y1))
            return (B0 * ufl.exp(-r2 / (2. * width * width)),
                    B0 * gaussian_mean(1. / (2. * width * width), tc, bounds, frame.periodic))
        # ridge along y - x = const through tc; u is the y - x offset from it (perpendicular distance
        # u/√2). Its square must be the π form: the square of the signed 2π offset has period L/2 and
        # would put a second ridge half-way across the domain.
        u2 = periodic_offset2((xs[1] - tc[1]) - (xs[0] - tc[0]), 0., self.Lx, all(frame.periodic))
        if all(frame.periodic) and is_number(width):
            # u is uniform over a period on the square torus: the mean of exp(-u2/w²) is
            # i0e(β/2), β = (L/π)²/w² (see gaussian_mean)
            from scipy.special import i0e
            mean = float(i0e(0.5 * (self.Lx / math.pi) ** 2 / (width * width)))
        else:
            mean = math.sqrt(math.pi) * width / self.Lx
        return B0 * ufl.exp(-u2 / (width * width)), B0 * mean

    def get_value(self, mesh, t):
        """Return the initial fields (see the class docstring).

        Args:
            mesh: Firedrake mesh.
            t: time (unused).

        Returns:
            dict of UFL expressions, as ``ThermalShallowWaterIC.finish``.
        """
        xs = SpatialCoordinate(mesh)
        fr = self.frame(mesh)
        lam = getattr(self, 'lambda')
        B, B_mean = self.topography_field(xs, fr)
        R = self.radius * self.Lx
        V0 = self.sign * self.vortex_speed(R)
        f = self.coriolis(xs, fr)
        f_c = self.local_coriolis(self.topography_y + self.oy)  # f at the vortex centre
        vc = self.point(fr, self.topography_x + self.ox, self.topography_y + self.oy)
        d = (periodic_offset(xs[0], vc[0], self.Lx, fr.periodic[0]),
             periodic_offset(xs[1], vc[1], self.Ly, fr.periodic[1]))
        r2 = periodic_distance2(xs, vc, (self.Lx, self.Ly), fr.periodic)
        s_inf = self.g
        phi_mean = vortex_phi_mean(R, V0, f_c, vc, ((fr.x0, fr.x1), (fr.y0, fr.y1)), fr.periodic)
        H_inf = self.H0 + B_mean + lam * phi_mean / s_inf
        surface, s = lambda_split(vortex_phi(r2, R, V0, f_c), lam, H_inf, s_inf)
        h = surface - B
        if self.balance == 'gradient-wind':
            u = vortex_velocity(d, r2, R, V0)
        else:
            u = thermogeostrophic_velocity(h, s, B, f)
        return self.finish(xs, t, h, self.taper_at_walls(u, xs, fr), s, B=B, f=f)
