"""Initial condition classes and factory functions for DIMSWE models.

This module defines initial conditions (ICs) for 1D and 2D advected-density models,
as well as for the Maxwell (plane-wave) model.  Each IC class inherits from ``IC``
(the common base) and specifies the domain size (``Lx``, ``Ly``, ``xc``, ``yc``) used
to build box meshes, the ``const_state`` dict of background values, and ``t0``
(the initial time).  The two factory functions ``get_advdens_initcond`` and
``get_maxwell_initcond`` dispatch on ``parameters['initial-conditions']['name']`` and
return the corresponding IC object.

**1D classes** (all inherit from ``IC1D``):

- ``Gaussian``: smooth bell-shaped fluid-height perturbation.
- ``RiemannProblem`` (and subclasses): piecewise-constant left/right states for
  compressible-Euler Riemann problems (Sod, Toro, LeBlanc, etc.).

**2D classes** (all inherit from ``IC2D``):

- ``DensityWave``: geostrophic density wave on a doubly periodic box.
- ``DoubleVortex``: two Gaussian vortices with Coriolis forcing and optional moist fields.
- ``TC2``/``TC5``: Williamson/Galewsky-style test cases on a flat-Earth beta-plane.
- ``IsolatedVortices``, ``GeostrophicTurbulence``, ``GravityWave``, ``Galewsky``,
  ``VortexOverTopography``: 2D thermal shallow-water test cases, defined in
  ``tswe_initial_conditions`` (on ``ThermalShallowWaterIC``) and re-exported here.

**Moisture.** Every thermal shallow-water IC (``gaussian``, ``densitywave``, ``doublevortex``,
``TC2``, ``TC5``) sets ``Qv = (1 - subsaturation) h qsat``, ``Qc = Qr = 0`` for the moist models.
``initial-conditions.subsaturation`` (default 0 = saturated, must be in [0, 1)) and
``initial-conditions.q0`` (default: the case's own value) are read by
``tswe_ic_helpers.read_moisture_parameters``; ``PARAMETER_BOUNDS`` gives their default bounds for
the ``ic-params`` optimization target. ``tswe_initial_conditions.ThermalShallowWaterIC`` is the base
class of the newer 2D TSWE cases, which also read these keys.
"""
from firedrake import as_vector, Constant, SpatialCoordinate, exp, pi, sin, cos, sqrt
import ufl
from .differential_forms import constant_form_proxy
from .nondimensional import check_positive_depth, is_nondimensional, read_flow_numbers, require_rotation
from .tswe_ic_helpers import MOISTURE_PARAMETER_BOUNDS, moist_fields, read_moisture_parameters
import math
import scipy as sp

#WE SHOULD REALLY SPLIT THIS INTO INITIAL CONDITION ROUTINES FOR VARIOUS "MODELS"
#AND ACTUALLY CREATE VARIOUS MODELS CLASSES IE MAXWELL, ADV DENS, EULER MAXWELL, ETC.
#THIS WOULD SIMPLIFY HOW DYNAMICS WORKS...
def _make_initcond(parameters, classes):
    """Construct the IC class that ``initial-conditions.name`` selects from a name -> class table.

    Every IC constructor takes the full cfg dict, so the table holds the classes themselves.

    Args:
        parameters: the full cfg dict; reads ``parameters['initial-conditions']['name']``.
        classes: dict mapping cfg names to IC classes.

    Returns:
        An instance of the selected IC class.

    Raises:
        ValueError: the name is not in the table (the message lists the valid names).
    """
    name = parameters['initial-conditions']['name']
    if name not in classes:
        raise ValueError("unknown initial condition " + repr(name) + "; known initial conditions: "
                         + ", ".join(sorted(classes)))
    return classes[name](parameters)


def get_advdens_initcond(parameters):
    """Return the advected-density IC object for the given configuration.

    Dispatches on ``parameters['initial-conditions']['name']`` via ``ADVDENS_INITCONDS``:

    - ``'gaussian'`` (1D), ``'doublevortex'``, ``'TC2'``, ``'TC5'``, ``'densitywave'`` (2D):
      thermal shallow-water fields.
    - ``'isolatedvortices'``, ``'galewsky'``, ``'gravitywave'``, ``'geostrophicturbulence'``,
      ``'vortexovertopography'`` (2D): thermal shallow-water test cases of
      ``tswe_initial_conditions``; see their class docstrings for their keys.
    - ``'RP1'``, ``'RP2'``, ``'RP3'``, ``'ModifiedSod'``, ``'ToroTest3'``, ``'ToroTest4'``,
      ``'StationaryContact'``, ``'SlowShock'``, ``'PeakProblem'``, ``'LeBlanc'``,
      ``'StreamCollision'``, ``'RCVCR'``, ``'VaccumExpansionLeft'``, ``'VaccumExpansionRight'``:
      1D compressible-Euler Riemann problems (``rho``, ``v``, ``m``, ``S``); they need the
      compressible-Euler (``ce``) Hamiltonian, which no model implements yet.

    Args:
        parameters: the full cfg dict; reads ``parameters['initial-conditions']['name']``.

    Returns:
        An IC instance whose ``get_value`` method returns the initial condition fields.

    Raises:
        ValueError: if the name is not recognised (the message lists the known names).
        NotImplementedError: ``nondimensional: true`` for a case without a nondimensional form.
    """
    initcond = _make_initcond(parameters, ADVDENS_INITCONDS)
    if is_nondimensional(parameters) and not getattr(initcond, 'NONDIMENSIONAL', False):
        # never run a dimensional state under dimensionless settings (time step, rates, widths)
        raise NotImplementedError("initial condition " + repr(parameters['initial-conditions']['name'])
                                  + " has no nondimensional form (only the thermal shallow-water cases do)")
    return initcond

def get_maxwell_initcond(parameters):
    """Return the Maxwell IC object for the given configuration.

    Dispatches on ``parameters['initial-conditions']['name']`` via ``MAXWELL_INITCONDS``.
    Currently only ``'planewave'`` is supported.

    Args:
        parameters: the full cfg dict; reads ``parameters['initial-conditions']['name']``.

    Returns:
        A ``PlaneWave`` instance.

    Raises:
        ValueError: if the name is not ``'planewave'`` (the message lists the known names).
    """
    return _make_initcond(parameters, MAXWELL_INITCONDS)



class IC():
    """Abstract base class for all initial conditions.

    Subclasses should set ``self.t0`` (initial time), ``self.Lx`` / ``self.Ly`` /
    ``self.xc`` / ``self.yc`` (domain size and centre), and implement ``get_value``.
    """
    def set_thermo(self, thermo):
        """Attach a thermodynamics object used by some IC subclasses.

        Args:
            thermo: a thermodynamics object (e.g. providing ``get_eta``).
        """
        self.thermo = thermo

    def get_t0(self):
        """Return the initial time.

        Returns:
            The initial time ``t0`` as set by the subclass constructor.
        """
        return self.t0

class PlaneWave(IC):
    """Electromagnetic plane wave propagating in the z direction, for Maxwell models.

    The wave propagates in the ``+z`` direction with wave number ``k = 2*pi`` and
    angular frequency ``w = k*c``.  The electric-field amplitudes ``E0x`` and ``E0y``
    are hard-coded to 1000 V/m.  The domain is the unit cube.

    Args:
        parameters: the full cfg dict (stored but not read by this constructor).
    """
    def __init__(self, parameters):
        """Set up plane-wave parameters and domain size.

        Args:
            parameters: the full cfg dict.
        """
        self.parameters = parameters
        self.Lx = 1.0
        self.Ly = 1.0
        self.Lz = 1.0
        self.xc = 0.5
        self.xc = 0.5
        self.xc = 0.5

        self.c = sp.constants.c
        self.epsilon0 = sp.constants.epsilon_0
        self.k = 2. * pi
        self.w = self.k * self.c
        self.alpha_x = 0.0
        self.alpha_y = 0.0
        self.E0x = 1000.0
        self.E0y = 1000.0

        self.const_state = {}
        self.t0 = 0.

    def get_value(self, mesh, t):
        """Return the initial electric displacement ``D`` and magnetic field ``B``.

        The fields are ``D = epsilon0 * E`` and ``B = [-Ey, Ex, 0] / c`` where
        ``Ex = E0x * cos(k*z - w*t + alpha_x)`` and similarly for ``Ey``.

        Args:
            mesh: Firedrake mesh.
            t: current time (a Firedrake ``Constant`` or float).

        Returns:
            Dict with keys ``'D'`` and ``'B'``, each a UFL vector expression.
        """
        xs = SpatialCoordinate(mesh)
        initcond = {}
        Ex = self.E0x * cos(self.k*xs[2] - self.w*t + self.alpha_x)
        Ey = self.E0y * cos(self.k*xs[2] - self.w*t + self.alpha_y)
        Ez = 0.
        initcond['D'] = as_vector([Ex,Ey,Ez]) * self.epsilon0
        initcond['B'] = as_vector([-Ey,Ex,Ez]) / self.c
        return initcond

# 2D complex of the tracers when model.tracer_complexes does not set one (as in dimswe.variables).
DEFAULT_TRACER_COMPLEX = 'curl-div'


def tracer_form_value(make_profile, h, k, dim, complex, index_set=None):
    """Initial value of a tracer that is a k-form, from a profile function (TODO-diff-forms §4.9).

    Args:
        make_profile: callable h -> tracer field proportional to h (gaussian_tracer or square_tracer
            with the coordinates and time bound).
        h: UFL expression of the fluid depth.
        k: form degree of the tracer; dim (the default of the cfg) is a density.
        dim: spatial dimension.
        complex: 2D complex of a 1-form tracer ('curl-div' | 'grad-curl'); ignored otherwise.
        index_set: directions of the constant form dx^I that shapes a 0 < k < dim tracer
            (initial-conditions.tracer_index_sets); defaults to the first k directions.

    Returns:
        h * profile for densities (k = dim, unchanged from before), the profile itself for 0-forms
        (a scalar, not a density), and profile * dx^I (constant_form_proxy) otherwise.
    """
    if k == dim:
        return make_profile(h)
    profile = make_profile(1.0)
    if k == 0:
        return profile
    if index_set is None:
        index_set = tuple(range(k))
    return profile * constant_form_proxy(tuple(index_set), k, dim, complex)


def set_form_tracers(ic, x, t, initcond, dim):
    """Add the model.tracer_names and model.dg_tracer_names fields to initcond (shared by IC1D/IC2D).

    Tracers are densities (h times the block or gaussian profile) unless model.tracer_degrees gives
    them another form degree; see tracer_form_value. DG tracers (H1 model) are always densities.

    Raises:
        ValueError: if a tracer init-cond name is not 'block' or 'gaussian'.
    """
    model = ic.parameters['model']
    ics = ic.parameters['initial-conditions']
    degrees = model.get('tracer_degrees') or {}
    complexes = model.get('tracer_complexes') or {}
    index_sets = ics.get('tracer_index_sets') or {}
    profiles = {'block': ic.square_tracer, 'gaussian': ic.gaussian_tracer}
    for i, name in enumerate(model['tracer_names']):
        kind = ics['tracer_init_conds'][i]
        if kind not in profiles:
            raise ValueError('unknown tracer initial condition ' + kind)
        initcond[name] = tracer_form_value(lambda h, f=profiles[kind]: f(h, x, t), initcond['h'],
                                           degrees.get(name, dim), dim,
                                           complexes.get(name, DEFAULT_TRACER_COMPLEX), index_sets.get(name))
    for i, name in enumerate(model['dg_tracer_names']):
        kind = ics['dg_tracer_init_conds'][i]
        if kind not in profiles:
            raise ValueError('unknown dg tracer initial condition ' + kind)
        initcond[name] = profiles[kind](initcond['h'], x, t)


class IC1D(IC):
    """Base class for 1D initial conditions with tracer support.

    Provides ``gaussian_tracer``, ``square_tracer``, and ``set_tracers`` helpers
    shared by all 1D IC subclasses.  Subclasses must set ``self.Lx``, ``self.xc``,
    and ``self.t0``.
    """

    def gaussian_tracer(self, h, x, t):
        """Return a Gaussian tracer field proportional to the fluid height ``h``.

        The tracer has background value ``0.1*h`` plus a small Gaussian bump centred
        at ``xc``.

        Args:
            h: UFL expression for the fluid height.
            x: tuple of spatial coordinates from ``SpatialCoordinate``.
            t: current time.

        Returns:
            UFL expression for the tracer field.
        """
        s = 0.1 * (1. + 0.05 * exp(-((x[0]-self.xc)*(x[0]-self.xc))/(1./9*0.5*0.5*self.Lx*self.Lx)))
        return s * h

    def square_tracer(self, h, x, t):
        """Return a square (top-hat) tracer field proportional to ``h``.

        The tracer equals ``0.1*h`` in the central third of the domain and zero outside.

        Args:
            h: UFL expression for the fluid height.
            x: tuple of spatial coordinates from ``SpatialCoordinate``.
            t: current time.

        Returns:
            UFL expression for the tracer field.
        """
        xscaled = (x[0] - self.xc + self.Lx/2.)/self.Lx
        return ufl.conditional(ufl.gt(xscaled,2./3.), 0.0, ufl.conditional(ufl.lt(xscaled,1./3.), 0.0, 0.1*h))

    def set_tracers(self, x, t, initcond):
        """Populate tracer and DG-tracer entries in ``initcond`` from the cfg.

        Reads ``parameters['model']['tracer_names']`` and ``parameters['model']['dg_tracer_names']``
        and their corresponding ``initial-conditions`` init-cond keys (``'block'`` or
        ``'gaussian'``), then adds each tracer field to ``initcond`` (via ``set_form_tracers``,
        which also applies ``model.tracer_degrees``).

        Args:
            x: tuple of spatial coordinates from ``SpatialCoordinate``.
            t: current time.
            initcond: dict of initial condition fields; must already contain ``'h'``; modified
                in place to add tracer fields.

        Raises:
            ValueError: if a tracer init-cond name is not ``'block'`` or ``'gaussian'``.
        """
        set_form_tracers(self, x, t, initcond, 1)


class RiemannProblem(IC1D):
    """Base class for 1D Riemann problem initial conditions.

    Defines piecewise-constant left/right states for the compressible Euler equations
    (density ``rho``, velocity ``v`` / momentum ``m``, and entropy density ``S``).
    Subclasses set the left/right primitive states (``rhol``, ``rhor``, ``ul``, ``ur``,
    ``pl``, ``pr``) and the discontinuity position ``xc_discont``.

    Args:
        parameters: the full cfg dict.
    """
    def __init__(self, parameters):
        """Set domain geometry and default thermodynamic parameters.

        Args:
            parameters: the full cfg dict.
        """
        self.Lx = 1.0
        self.xc = 0.0
        self.parameters = parameters
        self.gamma = 1.4
        self.Cv = 1.0
        self.t0 = 0.

    def get_value(self, mesh, t):
        """Return the initial Riemann-problem fields on the mesh.

        Builds piecewise-constant UFL expressions for ``rho``, ``v``, ``m``, and
        ``S = rho * eta`` using the thermodynamics object ``self.thermo``.

        Args:
            mesh: Firedrake mesh.
            t: current time.

        Returns:
            Dict with keys ``'rho'``, ``'v'``, ``'m'``, ``'S'``.
        """
        xs = SpatialCoordinate(mesh)
        initcond = {}
        initcond['rho'] = ufl.conditional(ufl.le(xs[0], self.xc_discont), self.rhol, self.rhor)
        initcond['v'] = ufl.conditional(ufl.le(xs[0], self.xc_discont), self.ul, self.ur)
        p = ufl.conditional(ufl.lt(xs[0], self.xc_discont), self.pl, self.pr)
        eta = self.thermo.get_eta(initcond['rho'], p)
        initcond['m'] = ufl.conditional(ufl.le(xs[0], self.xc_discont), self.rhol * self.ul, self.rhor * self.ur)
        initcond['S'] = initcond['rho'] * eta
        return initcond

class Gaussian(IC1D):
    """1D Gaussian fluid-height perturbation on a periodic domain.

    Sets up a smooth bell-shaped perturbation ``dh * exp(...)`` on a background
    height ``H0 = 750 m``, zero velocity, and a Gaussian potential-temperature
    perturbation ``S = s * h``. For moist models it also sets the moisture fields at the configured
    saturation (``initial-conditions.subsaturation``, ``initial-conditions.q0``; see
    ``tswe_ic_helpers.read_moisture_parameters``).

    In a nondimensional run (``dimswe.nondimensional``) the same pulse has ``H0 = g = 1`` and height 0.1. It
    starts from rest without rotation, so it takes none of ``Bu``, ``Ro`` and ``Fr``.

    Args:
        parameters: the full cfg dict.
    """
    NONDIMENSIONAL = True
    #: Default bounds of the IC parameters for the ``ic-params`` optimization target.
    PARAMETER_BOUNDS = dict(MOISTURE_PARAMETER_BOUNDS)

    def __init__(self, parameters):
        """Initialise the Gaussian IC parameters and domain size.

        Args:
            parameters: the full cfg dict; reads the optional ``initial-conditions.subsaturation``
                and ``initial-conditions.q0``.
        """
        self.xc = 0.5
        self.Lx = 1.0
        self.parameters = parameters
        self.g = 9.80616
        self.H0 = 750.0
        self.dh = 75.0
        self.sigmax = 3./40. * self.Lx
        self.xc1 = 0.5 * self.Lx
        self.c = 0.05
        self.a = 1./3.
        self.D = 0.5 * self.Lx
        self.t0 = 0.
        self.subsaturation, self.q0 = read_moisture_parameters(parameters, 0.002)
        if is_nondimensional(parameters):
            self.flow = read_flow_numbers(parameters['initial-conditions'], 1.0, {}, 'gaussian')
            self.dh = self.dh / self.H0
            self.g, self.H0 = 1.0, 1.0

    def get_value(self, mesh, t):
        """Return the initial Gaussian IC fields on the mesh.

        Returns ``h`` (Gaussian height), zero velocity ``v`` and momentum ``m``,
        entropy density ``S``, the moisture fields ``Qv = (1 - subsaturation) h qsat``,
        ``Qc = Qr = 0``, and any tracers specified in the cfg.

        Args:
            mesh: Firedrake mesh.
            t: current time.

        Returns:
            Dict with keys ``'h'``, ``'v'``, ``'m'``, ``'S'``, ``'Qv'``, ``'Qc'``, ``'Qr'``, plus any
            tracer names.
        """
        xs = SpatialCoordinate(mesh)
        initcond = {}
        xprime1 = self.Lx / (pi * self.sigmax) * sin(pi / self.Lx * (xs[0] - self.xc1))
        initcond['h'] = self.H0 + self.dh * exp(-0.5 * (xprime1 * xprime1))
        initcond['v'] = Constant(0.0)
        initcond['m'] = Constant(0.0)
        s = self.g * (1. + self.c * exp(-((xs[0]-self.xc)*(xs[0]-self.xc))/(self.a*self.a*self.D*self.D)))
        initcond['S'] = s * initcond['h']
        initcond.update(moist_fields(initcond['h'], s, 0.0, self.subsaturation, self.q0, self.H0, self.g))
        self.set_tracers(xs, t, initcond)
        return initcond


#Sod Shock Tube
class RiemannProblem1(RiemannProblem):
    """Sod shock tube (Toro Test 1): classic low-to-high density left-right states.

    Args:
        params: the full cfg dict, forwarded to ``RiemannProblem.__init__``.
    """
    def __init__(self, params):
        """Set Sod shock-tube left/right states.

        Args:
            params: the full cfg dict.
        """
        RiemannProblem.__init__(self, params)

        self.xc_discont = 0.0
        self.rhol = 1.0
        self.ul = 0.0
        self.pl = 1.0
        self.rhor = 0.125
        self.ur =  0.0
        self.pr = 0.1

#UPDATE ALL THESE NAMES, AND ALSO THE MODIFIED SOD DISCONT POSITION

#Toro Test 5
#DOES THIS HAVE ANOTHER NAME?
class RiemannProblem2(RiemannProblem):
    """Toro Test 5: two high-speed colliding streams.

    Args:
        params: the full cfg dict, forwarded to ``RiemannProblem.__init__``.
    """
    def __init__(self, params):
        """Set Toro Test 5 left/right states.

        Args:
            params: the full cfg dict.
        """
        RiemannProblem.__init__(self, params)

        self.xc_discont = 0 #-0.2
        self.rhol = 5.99924
        self.ul = 19.5975
        self.pl = 460.894
        self.rhor = 5.99242
        self.ur =  -6.19633
        self.pr = 46.095

#Enfield123 ie VaccumExpansion
class RiemannProblem3(RiemannProblem):
    """Vacuum-expansion (two rarefactions) Riemann problem.

    Args:
        params: the full cfg dict, forwarded to ``RiemannProblem.__init__``.
    """
    def __init__(self, params):
        """Set vacuum-expansion left/right states.

        Args:
            params: the full cfg dict.
        """
        RiemannProblem.__init__(self, params)

        self.xc_discont = 0.0
        self.rhol = 1.0
        self.ul = -2.0
        self.pl = 0.4
        self.rhor = 1.0
        self.ur =  2.0
        self.pr = 0.4

class ModifiedSod(RiemannProblem):
    """Modified Sod shock tube with a non-zero left-state velocity.

    Args:
        params: the full cfg dict, forwarded to ``RiemannProblem.__init__``.
    """
    def __init__(self, params):
        """Set modified Sod left/right states (left velocity = 0.75).

        Args:
            params: the full cfg dict.
        """
        RiemannProblem.__init__(self, params)

        self.xc_discont = 0.0
        self.rhol = 1.0
        self.ul = 0.75
        self.pl = 1.0
        self.rhor = 0.125
        self.ur =  0.0
        self.pr = 0.1


#T = 0.012
class ToroTest3(RiemannProblem):
    """Toro Test 3: blast-wave problem with a large pressure ratio (T = 0.012).

    Args:
        params: the full cfg dict, forwarded to ``RiemannProblem.__init__``.
    """
    def __init__(self, params):
        """Set Toro Test 3 blast-wave states.

        Args:
            params: the full cfg dict.
        """
        RiemannProblem.__init__(self, params)

        self.xc_discont = 0.0
        self.rhol = 1.0
        self.ul = 0.0
        self.pl = 1000.0
        self.rhor = 1.0
        self.ur =  0.0
        self.pr = 0.1


#T = 0.035
class ToroTest4(RiemannProblem):
    """Toro Test 4: reverse blast-wave (high pressure on the right, T = 0.035).

    Args:
        params: the full cfg dict, forwarded to ``RiemannProblem.__init__``.
    """
    def __init__(self, params):
        """Set Toro Test 4 reverse blast-wave states.

        Args:
            params: the full cfg dict.
        """
        RiemannProblem.__init__(self, params)

        self.xc_discont = 0.0
        self.rhol = 1.0
        self.ul = 0.0
        self.pl = 0.01
        self.rhor = 1.0
        self.ur =  0.0
        self.pr = 100.0


#T = 0.75
class VaccumExpansionLeft(RiemannProblem):
    """Vacuum on the left, uniform gas on the right (T = 0.75).

    Args:
        params: the full cfg dict, forwarded to ``RiemannProblem.__init__``.
    """
    def __init__(self, params):
        """Set vacuum-left states (left density and pressure are zero).

        Args:
            params: the full cfg dict.
        """
        RiemannProblem.__init__(self, params)

        self.xc_discont = 0.0
        self.rhol = 0.0
        self.ul = 0.0
        self.pl = 0.0
        self.rhor = 1.0
        self.ur =  0.0
        self.pr = 1.0


#T = 0.75
class VaccumExpansionRight(RiemannProblem):
    """Uniform gas on the left, vacuum on the right (T = 0.75).

    Args:
        params: the full cfg dict, forwarded to ``RiemannProblem.__init__``.
    """
    def __init__(self, params):
        """Set vacuum-right states (right density and pressure are zero).

        Args:
            params: the full cfg dict.
        """
        RiemannProblem.__init__(self, params)

        self.xc_discont = 0.0
        self.rhol = 1.0
        self.ul = 0.0
        self.pl = 1.0
        self.rhor = 0.0
        self.ur =  0.0
        self.pr = 0.0


#T = 0.75
class RCVCR(RiemannProblem):
    """Rarefaction-Contact-Vacuum-Contact-Rarefaction problem (T = 0.75).

    Args:
        params: the full cfg dict, forwarded to ``RiemannProblem.__init__``.
    """
    def __init__(self, params):
        """Set RCVCR left/right states.

        Args:
            params: the full cfg dict.
        """
        RiemannProblem.__init__(self, params)

        self.xc_discont = 0.0
        self.rhol = 1.0
        self.ul = -4.0
        self.pl = 0.4
        self.rhor = 1.0
        self.ur =  4.0
        self.pr = 0.4



#T = 0.8
class StreamCollision(RiemannProblem):
    """Two counter-propagating streams colliding at the centre (T = 0.8).

    Args:
        params: the full cfg dict, forwarded to ``RiemannProblem.__init__``.
    """
    def __init__(self, params):
        """Set stream-collision left/right states.

        Args:
            params: the full cfg dict.
        """
        RiemannProblem.__init__(self, params)

        self.xc_discont = 0.0
        self.rhol = 1.0
        self.ul = 2.0
        self.pl = 0.1
        self.rhor = 1.0
        self.ur =  -2.0
        self.pr = 0.1


#T = 0.5
class LeBlanc(RiemannProblem):
    """LeBlanc shock tube: extreme density and pressure contrast (T = 0.5).

    Args:
        params: the full cfg dict, forwarded to ``RiemannProblem.__init__``.
    """
    def __init__(self, params):
        """Set LeBlanc left/right states with large pressure ratio.

        Args:
            params: the full cfg dict.
        """
        RiemannProblem.__init__(self, params)

        self.xc_discont = 0.0
        self.rhol = 1.0
        self.ul = 0.0
        self.pl = (2. / 3.)*1.e-1
        self.rhor = 1.e-3
        self.ur =  0.0
        self.pr = (2. / 3.)*1.e-10


#T = 3.9e-3
class PeakProblem(RiemannProblem):
    """Peak problem: interacting shock and rarefaction (T = 3.9e-3).

    Args:
        params: the full cfg dict, forwarded to ``RiemannProblem.__init__``.
    """
    def __init__(self, params):
        """Set peak-problem left/right states.

        Args:
            params: the full cfg dict.
        """
        RiemannProblem.__init__(self, params)

        self.xc_discont = 0.0
        self.rhol = 0.1261192
        self.ul = 8.9047029
        self.pl = 782.92899
        self.rhor = 6.591493
        self.ur =  2.2654207
        self.pr = 3.1544874


#T = 2.
class SlowShock(RiemannProblem):
    """Slow-shock Riemann problem (T = 2.0).

    Args:
        params: the full cfg dict, forwarded to ``RiemannProblem.__init__``.
    """
    def __init__(self, params):
        """Set slow-shock left/right states.

        Args:
            params: the full cfg dict.
        """
        RiemannProblem.__init__(self, params)

        self.xc_discont = 0.0
        self.rhol = 3.857143
        self.ul = -0.810631
        self.pl = 10.33333
        self.rhor = 1.0
        self.ur =  -3.44
        self.pr = 1.0

#T = 0.012
class StationaryContact(RiemannProblem):
    """Stationary-contact Riemann problem with equal densities (T = 0.012).

    Args:
        params: the full cfg dict, forwarded to ``RiemannProblem.__init__``.
    """
    def __init__(self, params):
        """Set stationary-contact left/right states.

        Args:
            params: the full cfg dict.
        """
        RiemannProblem.__init__(self, params)

        self.xc_discont = 0.0
        self.rhol = 1.0
        self.ul = -19.59745
        self.pl = 1.e3
        self.rhor = 1.0
        self.ur = 19.59745
        self.pr = 1.e-2


#DENSITY WAVE
#LOTS OF OTHER 1D ONES!!!




class IC2D(IC):
    """Base class for 2D initial conditions with tracer support.

    Provides ``gaussian_tracer``, ``square_tracer``, and ``set_tracers`` helpers
    shared by all 2D IC subclasses.  Subclasses must set ``self.Lx``, ``self.Ly``,
    ``self.xc``, ``self.yc``, and ``self.t0``.

    Args:
        parameters: the full cfg dict.
    """
    def __init__(self, parameters):
        """Store the cfg dict.

        Args:
            parameters: the full cfg dict.
        """
        self.parameters = parameters

    def gaussian_tracer(self, h, xs, t):
        """Return a 2D Gaussian tracer field proportional to ``h``.

        The tracer has background value ``0.1*h`` plus a small Gaussian bump centred
        at ``(xc, yc)``.

        Args:
            h: UFL expression for the fluid height.
            xs: tuple of spatial coordinates from ``SpatialCoordinate``.
            t: current time.

        Returns:
            UFL expression for the 2D Gaussian tracer.
        """
        s = 0.1 * (1. + 0.05 * exp(-((xs[0]-self.xc)*(xs[0]-self.xc) + (xs[1]-self.yc)*(xs[1]-self.yc))/(1./9.*0.5*0.5*self.Lx*self.Ly)))
        return s * h

    def square_tracer(self, h, xs, t):
        """Return a 2D square (top-hat) tracer field proportional to ``h``.

        The tracer equals ``0.1*h`` in the central ninth of the domain (middle third in
        each direction) and zero outside.

        Args:
            h: UFL expression for the fluid height.
            xs: tuple of spatial coordinates from ``SpatialCoordinate``.
            t: current time.

        Returns:
            UFL expression for the 2D square tracer.
        """
        xscaled = (xs[0] - self.xc + self.Lx/2.)/self.Lx
        yscaled = (xs[1] - self.yc + self.Ly/2.)/self.Ly
        return ufl.conditional(ufl.gt(xscaled,2./3.), 0.0, ufl.conditional(ufl.lt(xscaled,1./3.), 0.0, ufl.conditional(ufl.gt(yscaled,2./3.), 0.0, ufl.conditional(ufl.lt(yscaled,1./3.), 0.0, 0.1*h))))

    def set_tracers(self, x, t, initcond):
        """Populate tracer and DG-tracer entries in ``initcond`` from the cfg.

        Reads ``parameters['model']['tracer_names']`` and ``parameters['model']['dg_tracer_names']``
        and adds each tracer field to ``initcond`` using the type specified in
        ``initial-conditions.tracer_init_conds`` / ``dg_tracer_init_conds`` (via
        ``set_form_tracers``, which also applies ``model.tracer_degrees``).

        Args:
            x: tuple of spatial coordinates from ``SpatialCoordinate``.
            t: current time.
            initcond: dict of initial condition fields; must already contain ``'h'``; modified
                in place to add tracer fields.

        Raises:
            ValueError: if a tracer init-cond name is not ``'block'`` or ``'gaussian'``.
        """
        set_form_tracers(self, x, t, initcond, 2)


class DensityWave(IC2D):
    """2D geostrophically balanced density wave on a doubly periodic unit box.

    Sets a sinusoidal height field ``h = 1 + (f / (4*pi*g)) * sin(4*pi*y)`` and
    a purely meridional velocity ``v = sin(2*pi*x)`` with the corresponding momentum
    ``m = h*v`` and entropy density ``S = h*g``. For moist models it also sets the moisture fields
    at the configured saturation (``initial-conditions.subsaturation``, ``initial-conditions.q0``;
    reference depth ``H0 = 1``).

    In a nondimensional run (``dimswe.nondimensional``) the velocity amplitude is ``Fr`` and the flow length of
    ``Bu`` and ``Ro`` is the box (defaults ``Bu = Ro = 0.2``, the same state).

    Args:
        params: the full cfg dict.
    """
    NONDIMENSIONAL = True
    #: default flow numbers: c² = g H0 = 5, f = 5, unit box and velocity
    FLOW_DEFAULTS = {'Bu': 0.2, 'Ro': 0.2}
    #: Default bounds of the IC parameters for the ``ic-params`` optimization target.
    PARAMETER_BOUNDS = dict(MOISTURE_PARAMETER_BOUNDS)

    def __init__(self, params):
        """Set density-wave parameters and domain size.

        Args:
            params: the full cfg dict; reads the optional ``initial-conditions.subsaturation``
                and ``initial-conditions.q0``.
        """
        IC2D.__init__(self, params)

        self.coriolis = 5.0
        self.g = 5.0
        self.H0 = 1.0
        self.v0 = 1.0
        self.bottom_topography = 0.0
        self.subsaturation, self.q0 = read_moisture_parameters(params, 0.002)
        if is_nondimensional(params):
            self.flow = read_flow_numbers(params['initial-conditions'], 1.0, self.FLOW_DEFAULTS, 'densitywave')
            self.g, self.coriolis, self.v0 = 1.0, self.flow.coriolis, self.flow.Fr
            check_positive_depth(self.flow, 1. - self.coriolis * self.v0 / (4. * math.pi), 'densitywave')

        self.Lx = 1.0
        self.Ly = 1.0
        self.xc = 0.5 * self.Lx
        self.yc = 0.5 * self.Ly

        self.const_state = {}
        self.const_state['h'] = 1.0
        self.const_state['S'] = self.g
        self.const_state['u'] = 0.

        self.t0 = 0.

    def get_value(self, mesh, t):
        """Return the density-wave fields on the mesh.

        Args:
            mesh: Firedrake mesh.
            t: current time.

        Returns:
            Dict with keys ``'h'``, ``'v'``, ``'m'``, ``'S'``,
            ``'coriolis'``, ``'bottom_topography'``, ``'Qv'``, ``'Qc'``, ``'Qr'``.
        """
        xs = SpatialCoordinate(mesh)

        initcond = {}
        # (H0 = 1 and a unit box in either form)
        initcond['h'] = 1. + 1/(4.*pi) * self.coriolis * self.v0 / self.g * sin(4. * pi * xs[1])
        u = 0.0
        v = self.v0 * sin(2. * pi* xs[0])
        initcond['v'] = as_vector([u,v])
        initcond['m'] = initcond['h'] * initcond['v']
        initcond['S'] = initcond['h'] * self.g
        initcond['coriolis'] = self.coriolis
        initcond['bottom_topography'] = self.bottom_topography
        initcond.update(moist_fields(initcond['h'], self.g, self.bottom_topography, self.subsaturation,
                                     self.q0, self.H0, self.g))
        return initcond

class DoubleVortex(IC2D):
    """Two Gaussian height-depression vortices with Coriolis forcing and optional moist fields.

    The two vortices are symmetric about the domain centre and separated by offsets
    ``ox * Lx`` and ``oy * Ly`` (read from the cfg).  The velocity is computed from
    geostrophic balance.  The domain is a 5000 km × 5000 km box. For moist models the initial
    vapour is ``Qv = (1 - subsaturation) h qsat`` (``initial-conditions.subsaturation``, default 0 =
    saturated; ``initial-conditions.q0``, default 0.002).

    In a nondimensional run (``dimswe.nondimensional``) the box is the unit square. The flow length of ``Bu`` and
    ``Ro`` is the Gaussian width ``σ = 3/40`` and the velocity scale is the peak speed of one vortex, so the depth
    of a vortex is ``e^{1/2} Ro/Bu``. The defaults are the dimensional case's, rounded.

    Args:
        params: the full cfg dict; reads ``initial-conditions.ox`` and ``initial-conditions.oy``.
    """
    NONDIMENSIONAL = True
    FLOW_DEFAULTS = {'Bu': 13.8, 'Ro': 0.84}
    #: Default bounds of the IC parameters for the ``ic-params`` optimization target.
    PARAMETER_BOUNDS = dict(MOISTURE_PARAMETER_BOUNDS)

    def set_params(self, params):
        """Update the vortex centre offsets and the saturation settings from the cfg.

        Args:
            params: the full cfg dict; reads ``initial-conditions.ox`` and ``initial-conditions.oy``,
                and the optional ``initial-conditions.subsaturation`` and ``initial-conditions.q0``.
        """
        self.ox = params['initial-conditions']['ox'] #0.1 #0.1
        self.oy = params['initial-conditions']['oy'] #0.1 #0.1
        self.xc1 = (0.5-self.ox) * self.Lx
        self.yc1 = (0.5-self.oy) * self.Ly
        self.xc2 = (0.5+self.ox) * self.Lx
        self.yc2 = (0.5+self.oy) * self.Ly
        self.subsaturation, self.q0 = read_moisture_parameters(params, 0.002)
        if is_nondimensional(params):
            self.set_flow(params)

    def set_flow(self, params):
        """Set the Coriolis parameter and the vortex depth of a nondimensional run from ``Bu``, ``Ro``, ``Fr``.

        One vortex has the geostrophic speed ``(g dh/(f σ)) (r/σ) e^{-r²/(2σ²)}``, whose peak ``g dh/(f σ) e^{-1/2}``
        is ``Fr``.

        Args:
            params: the full cfg dict.

        Raises:
            ValueError: no rotation, or vortices deep enough to empty the layer.
        """
        sigma = self.sigmax / self.Lx
        self.flow = read_flow_numbers(params['initial-conditions'], sigma, self.FLOW_DEFAULTS, 'doublevortex')
        require_rotation(self.flow, 'doublevortex')
        self.f0 = self.flow.coriolis
        self.dh = math.exp(0.5) * self.flow.Fr * self.f0 * sigma
        if isinstance(self.ox, (int, float)) and isinstance(self.oy, (int, float)):
            # the depth at a vortex centre, with the other vortex's contribution
            other = math.exp(-0.5 * (math.sin(2. * math.pi * self.ox) ** 2 + math.sin(2. * math.pi * self.oy) ** 2)
                             / (math.pi * sigma) ** 2)
            check_positive_depth(self.flow, 1. - self.dh * (1. + other - 4. * math.pi * sigma ** 2), 'doublevortex')

    def __init__(self, params):
        """Set double-vortex parameters, domain size, and constant background state.

        Args:
            params: the full cfg dict; reads ``initial-conditions.ox`` and
                ``initial-conditions.oy`` for the vortex offsets, and the optional
                ``initial-conditions.subsaturation`` and ``initial-conditions.q0``.
        """
        IC2D.__init__(self, params)

        self.Lx = 5000. * 1000.
        self.Ly = 5000. * 1000.
        self.xc = 0.5 * self.Lx
        self.yc = 0.5 * self.Ly
        self.g = 9.80616
        self.H0 =  750.0
        self.f0 = 0.00006147
        if is_nondimensional(params):
            self.Lx, self.Ly, self.xc, self.yc, self.g, self.H0 = 1.0, 1.0, 0.5, 0.5, 1.0, 1.0
        self.ox = params['initial-conditions']['ox'] #0.1 #0.1
        self.oy = params['initial-conditions']['oy'] #0.1 #0.1
        self.sigmax = 3./40.*self.Lx #3.
        self.sigmay = 3./40.*self.Lx #3.
        self.dh = 75.0
        self.xc1 = (0.5-self.ox) * self.Lx
        self.yc1 = (0.5-self.oy) * self.Ly
        self.xc2 = (0.5+self.ox) * self.Lx
        self.yc2 = (0.5+self.oy) * self.Ly
        self.U0 = 0. #10. #10.
        self.c = 0.05
        self.a = 1./3.
        self.D = 0.5 * self.Lx

        # initial saturation: subsaturation 0 is saturated; 1e-3 to 2e-2 is slightly subsaturated
        self.subsaturation, self.q0 = read_moisture_parameters(params, 0.002)
        if is_nondimensional(params):
            self.set_flow(params)

        self.const_state = {}
        self.const_state['h'] = self.H0
        self.const_state['S'] = self.g * self.H0
        self.const_state['u'] = 0.
        self.const_state['m'] = 0.

        self.t0 = 0.

    def get_value(self, mesh, t):
        """Return the double-vortex fields on the mesh.

        Computes the two Gaussian height depressions, the geostrophically balanced
        velocity via scaled-sine transforms, the entropy density ``S = h * s``,
        and (for moist models) initial water vapour ``Qv``, ``Qr = 0``, ``Qc = 0``.

        Args:
            mesh: Firedrake mesh.
            t: current time.

        Returns:
            Dict with keys ``'h'``, ``'v'``, ``'m'``, ``'S'``, ``'coriolis'``,
            ``'bottom_topography'``, ``'Qv'``, ``'Qr'``, ``'Qc'``, plus any tracers.
        """
        xs = SpatialCoordinate(mesh)
        xprime1 = self.Lx / (pi * self.sigmax) * sin(pi / self.Lx * (xs[0] - self.xc1))
        yprime1 = self.Ly / (pi * self.sigmay) * sin(pi / self.Ly * (xs[1] - self.yc1))
        xprime2 = self.Lx / (pi * self.sigmax) * sin(pi / self.Lx * (xs[0] - self.xc2))
        yprime2 = self.Ly / (pi * self.sigmay) * sin(pi / self.Ly * (xs[1] - self.yc2))
        xprimeprime1 = self.Lx / (2.0 * pi * self.sigmax) * sin(2 * pi / self.Lx * (xs[0] - self.xc1))
        yprimeprime1 = self.Ly / (2.0 * pi * self.sigmay) * sin(2 * pi / self.Ly * (xs[1] - self.yc1))
        xprimeprime2 = self.Lx / (2.0 * pi * self.sigmax) * sin(2 * pi / self.Lx * (xs[0] - self.xc2))
        yprimeprime2 = self.Ly / (2.0 * pi * self.sigmay) * sin(2 * pi / self.Ly * (xs[1] - self.yc2))
        coriolis = self.f0
        initcond = {}
        initcond['h'] = self.H0 - self.dh * (exp(-0.5 * (xprime1 * xprime1 + yprime1 * yprime1)) + exp(-0.5 * (xprime2 * xprime2 + yprime2 * yprime2)) - 4. * pi * self.sigmax * self.sigmay / self.Lx / self.Ly)
        u = - self.g * self.dh / coriolis / self.sigmay * (yprimeprime1 * exp(-0.5*(xprime1 * xprime1 + yprime1 * yprime1)) + yprimeprime2 * exp(-0.5*(xprime2 * xprime2 + yprime2 * yprime2)))
        v = self.g * self.dh / coriolis / self.sigmax * (xprimeprime1 * exp(-0.5*(xprime1 * xprime1 + yprime1 * yprime1)) + xprimeprime2 * exp(-0.5*(xprime2 * xprime2 + yprime2 * yprime2)))
        initcond['v'] = as_vector([u,v])
        s = self.g * (1. + self.c * exp(-((xs[0]-self.xc)*(xs[0]-self.xc) + (xs[1]-self.yc)*(xs[1]-self.yc))/(self.a*self.a*self.D*self.D)))
        initcond['m'] = initcond['h'] * initcond['v']
        initcond['S'] = initcond['h'] * s
        initcond['coriolis'] = coriolis
        initcond['bottom_topography'] = 0.0
        initcond.update(moist_fields(initcond['h'], s, initcond['bottom_topography'], self.subsaturation,
                                     self.q0, self.H0, self.g))
        self.set_tracers(xs, t, initcond)
        return initcond


class TC2(IC2D):
    """Williamson TC2-style zonal flow test case on a 2D flat-Earth beta-plane.

    Sets up a zonal jet ``u = u0 * cos(y/a)`` in geostrophic balance with a
    height field that varies sinusoidally in ``y``.  The domain is ``2*pi*a × 2*pi*a``
    where ``a = 6371120 m`` (Earth radius). For moist models the initial vapour is
    ``Qv = (1 - subsaturation) h qsat`` (``initial-conditions.subsaturation``, default 0 =
    saturated; ``initial-conditions.q0``, default 0.007).

    In a nondimensional run (``dimswe.nondimensional``) the box is the unit square, ``a = 1/(2 pi)`` is the flow
    length of ``Bu`` and ``Ro`` and the velocity scale is ``u0``, so the depth varies by ``Ro/Bu``. The default flow
    numbers are the ones of the constants above.

    Args:
        params: the full cfg dict.
    """
    NONDIMENSIONAL = True
    #: Bu = g H0/(f a)² and Ro = u0/(f a) of the dimensional constants
    FLOW_DEFAULTS = {'Bu': 9.80616 * 5960. / (0.00006147 * 6371120.0) ** 2, 'Ro': 20. / (0.00006147 * 6371120.0)}
    #: Default bounds of the IC parameters for the ``ic-params`` optimization target.
    PARAMETER_BOUNDS = dict(MOISTURE_PARAMETER_BOUNDS)

    def __init__(self, params):
        """Set TC2 physical parameters and domain size.

        Args:
            params: the full cfg dict; reads the optional ``initial-conditions.subsaturation``
                and ``initial-conditions.q0``.
        """
        IC2D.__init__(self, params)

        self.a = 6371120.0
        self.Lx = 2.* pi * self.a
        self.Ly = 2.* pi * self.a
        self.xc = 0.5 * self.Lx
        self.yc = 0.5 * self.Ly
        self.g = 9.80616
        self.u0 = 20.
        self.c = 0.05
        self.H0 = 5960.
        self.f = 0.00006147
        # initial saturation: subsaturation 0 is saturated; 1e-3 to 2e-2 is slightly subsaturated
        self.subsaturation, self.q0 = read_moisture_parameters(params, 0.007)
        if is_nondimensional(params):
            name = str(params['initial-conditions'].get('name', 'TC2'))
            self.a = 1. / (2. * math.pi)
            self.Lx, self.Ly, self.xc, self.yc, self.g, self.H0 = 1.0, 1.0, 0.5, 0.5, 1.0, 1.0
            self.flow = read_flow_numbers(params['initial-conditions'], self.a, self.FLOW_DEFAULTS, name)
            self.f, self.u0 = self.flow.coriolis, self.flow.Fr
            check_positive_depth(self.flow, 1. - self.a * self.f * self.u0, name)

        self.t0 = 0.

    def get_value(self, mesh, t, initcond=None):
        """Return the TC2 zonal-flow fields on the mesh.

        If ``initcond`` is provided (e.g. with ``'bottom_topography'`` already set, as
        done by ``TC5``), those values are reused; otherwise ``'bottom_topography'`` is
        set to zero.

        Args:
            mesh: Firedrake mesh.
            t: current time.
            initcond: optional dict with pre-set fields (used by ``TC5``).

        Returns:
            Dict with keys ``'h'``, ``'v'``, ``'m'``, ``'S'``, ``'coriolis'``,
            ``'bottom_topography'``, ``'Qv'``, ``'Qr'``, ``'Qc'``, plus any tracers.
        """
        xs = SpatialCoordinate(mesh)
        if initcond is None:
            initcond = {}
            initcond['bottom_topography'] = 0.0
        initcond['h'] = self.H0 - self.a * self.f * self.u0 / self.g * sin(xs[1]/self.a) - initcond['bottom_topography']
        u = self.u0 * cos(xs[1] / self.a)
        v = 0.0
        initcond['v'] = as_vector([u,v])
        initcond['m'] = initcond['h'] * initcond['v']
        s = self.g * (1. + self.c * self.H0 * self.H0 / (initcond['h'] * initcond['h']))
        initcond['S'] = initcond['h'] * s
        initcond['coriolis'] = self.f
        initcond.update(moist_fields(initcond['h'], s, initcond['bottom_topography'], self.subsaturation,
                                     self.q0, self.H0, self.g))
        self.set_tracers(xs, t, initcond)
        return initcond

class TC5(TC2):
    """TC5 zonal flow over an isolated mountain (extends TC2).

    Adds a conical mountain with height ``h0 = 2000 m`` centred at ``(xm, ym)``
    to the TC2 background state.  The mountain shape is a cone with radius ``R``.

    Args:
        params: the full cfg dict, forwarded to ``TC2.__init__``.
    """

    def __init__(self, params):
        """Set TC5 mountain parameters on top of the TC2 base state.

        Args:
            params: the full cfg dict.
        """
        TC2.__init__(self, params)
        self.h0 = 2000. / 5960. if is_nondimensional(params) else 2000.
        self.R = pi/9. * self.a
        self.xm = self.Lx / 3. #3.*pi/2. * self.a
        self.ym = self.Ly * 2. /3. #pi/6. * self.a

    def get_value(self, mesh, t):
        """Return the TC5 fields on the mesh (TC2 state plus mountain topography).

        Computes the conical mountain ``bottom_topography``, then delegates to
        ``TC2.get_value`` with that topography pre-set so that the height field
        accounts for the mountain.

        Args:
            mesh: Firedrake mesh.
            t: current time.

        Returns:
            Dict with the same keys as ``TC2.get_value``, with non-zero
            ``'bottom_topography'``.
        """
        xs = SpatialCoordinate(mesh)
        initcond = {}
        dist = sqrt((xs[0] - self.xm) * (xs[0] - self.xm) + (xs[1] - self.ym) * (xs[1] - self.ym))
        initcond['bottom_topography'] = self.h0 * (1. - 1./self.R * ufl.min_value(self.R, dist))
        initcond = TC2.get_value(self, mesh, t, initcond=initcond)
        return initcond


# The 2D thermal shallow-water cases built on ThermalShallowWaterIC live in tswe_initial_conditions,
# which imports IC2D from this module. Importing them here, after every class above is defined, is
# safe: the package imports this module first (dimswe/__init__.py), so IC2D already exists when
# tswe_initial_conditions asks for it.
from .tswe_initial_conditions import (  # noqa: E402
    Galewsky, GeostrophicTurbulence, GravityWave, IsolatedVortices, VortexOverTopography)


# Name -> class tables of the factories above (defined here, after every class). Every class takes
# the full cfg dict. Keep the docstring of get_advdens_initcond and the initial-condition list of
# docs/sphinx/user_guide/configuration.md in sync with ADVDENS_INITCONDS.
ADVDENS_INITCONDS = {
    # thermal shallow water (1D and 2D)
    'gaussian': Gaussian,
    'doublevortex': DoubleVortex,
    'TC2': TC2,
    'TC5': TC5,
    'densitywave': DensityWave,
    # 2D thermal shallow-water cases of tswe_initial_conditions (ThermalShallowWaterIC)
    'galewsky': Galewsky,
    'isolatedvortices': IsolatedVortices,
    'geostrophicturbulence': GeostrophicTurbulence,
    'gravitywave': GravityWave,
    'vortexovertopography': VortexOverTopography,
    # 1D compressible-Euler Riemann problems (need the ce Hamiltonian)
    'RP1': RiemannProblem1,
    'RP2': RiemannProblem2,
    'RP3': RiemannProblem3,
    'ModifiedSod': ModifiedSod,
    'ToroTest3': ToroTest3,
    'ToroTest4': ToroTest4,
    'StationaryContact': StationaryContact,
    'SlowShock': SlowShock,
    'PeakProblem': PeakProblem,
    'LeBlanc': LeBlanc,
    'StreamCollision': StreamCollision,
    'RCVCR': RCVCR,
    'VaccumExpansionLeft': VaccumExpansionLeft,
    'VaccumExpansionRight': VaccumExpansionRight,
}

MAXWELL_INITCONDS = {
    'planewave': PlaneWave,
}
