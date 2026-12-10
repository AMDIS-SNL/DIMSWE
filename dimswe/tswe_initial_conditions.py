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
"""
from collections import namedtuple

from .initial_conditions import IC2D
from .tswe_ic_helpers import (MOISTURE_PARAMETER_BOUNDS, is_number, moist_fields, read_ic_parameters,
                              read_moisture_parameters)

#: Bounds of the domain and which directions are periodic, as seen by ``get_value``.
Frame = namedtuple('Frame', ['x0', 'x1', 'y0', 'y1', 'periodic'])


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

    Shared cfg keys, read for every case:

    - ``subsaturation`` (ζ, default 0 = saturated): initial vapour ``Qv = (1 - ζ) h qsat``, so the
      initial relative humidity is ``1 - ζ`` everywhere. ζ must be in [0, 1); above 0.1 a warning
      says it is no longer slightly subsaturated.
    - ``q0`` (default ``Q0_DEFAULT``).

    Args:
        params: the full cfg dict.
    """
    DEFAULTS = {}
    Q0_DEFAULT = 0.002
    PARAMETER_BOUNDS = dict(MOISTURE_PARAMETER_BOUNDS)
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
        for key, value in read_ic_parameters(params, self.DEFAULTS).items():
            setattr(self, key, value)
        self.subsaturation, self.q0 = read_moisture_parameters(params, self.Q0_DEFAULT)
        self.set_domain()
        self.validate()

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
        if 'Lx' not in self.DEFAULTS:
            self.Lx = self.LX
        if 'Ly' not in self.DEFAULTS:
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

    # ----------------------------------------------------------------- assembling the fields
    def finish(self, xs, t, h, u, s, B=0.0, f=None):
        """Assemble the full initial-condition dict from the case's primitive fields.

        Args:
            xs: ``SpatialCoordinate`` of the mesh (for the tracers).
            t: time.
            h: depth (UFL expression).
            u: velocity (UFL 2-vector).
            s: buoyancy ``S/h`` (UFL expression or number).
            B: bottom topography (UFL expression or number).
            f: Coriolis parameter (number or UFL expression); defaults to ``self.f0``.

        Returns:
            dict with keys ``'h'``, ``'v'``, ``'m'``, ``'S'``, ``'coriolis'``, ``'bottom_topography'``,
            ``'Qv'``, ``'Qc'``, ``'Qr'``, plus any tracers.
        """
        initcond = {'h': h, 'v': u, 'm': h * u, 'S': h * s,
                    'coriolis': self.f0 if f is None else f, 'bottom_topography': B}
        initcond.update(moist_fields(h, s, B, self.subsaturation, self.q0, self.H0, self.g))
        self.set_tracers(xs, t, initcond)
        return initcond
