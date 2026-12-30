"""Thermal shallow-water initial conditions on the sphere, for the CF, LP and H1 models (plans/embedded-manifolds-plan.md section 2).

The cases are those of Wimmer, Cotter and Bauer (J. Comput. Phys. 401 (2020) 109016, section 3), with their parameters as the defaults:

- ``SphereTC2`` (``sphere-tc2``): Williamson et al. (1992) test 2, a steady solid-body flow;
- ``SphereTC5`` (``sphere-tc5``): test 5, the same kind of flow over a mountain;
- ``SphereGalewsky`` (``sphere-galewsky``): the barotropically unstable jet of Galewsky, Scott and Polvani (2004).

The paper solves the shallow-water equations without a buoyancy. The defaults have the uniform buoyancy ``s = 1``, which gives the same
flow. With ``c`` the balanced state gets the buoyancy ``s = 1 + c/h^2`` instead: ``s grad h + (h/2) grad s = grad h`` for every ``c``, so the
balance is the same (as for the planar ``TC2``; not over the mountain).

**Units** (dimswe.nondimensional): ``g = H0 = q0 = 1``, and the length is the radius of the sphere, so ``mesh.radius`` must be 1. The flow length
of the flow numbers is the radius and the rotation in them is ``2 Omega``: ``Bu = (c/(2 Omega a))^2`` and ``Ro = U/(2 Omega a)``. The Coriolis
parameter is ``f = 2 Omega sin(latitude)``.

**Axis.** ``tilt`` (radians) turns the axis of the flow, of the rotation and of the mountain from ``z`` towards ``-x``, so that the flow is not aligned
with the mesh. The solution turns with it.

Positions are projected onto the sphere, because the cells of the mesh lie slightly inside it. The velocity of the solid-body flows is ``Omega x x`` with the
position on the mesh itself: its projection is a combination of the discrete rotations, for which viscosity has no friction (dimswe.surface_viscosity).
"""
import math

import numpy as np
import ufl
from firedrake import Function, FunctionSpace, SpatialCoordinate

from .meshes import is_surface_mesh
from .nondimensional import check_positive_depth
from .tswe_ic_helpers import is_number
from .tswe_initial_conditions import ThermalShallowWaterIC, _check_buoyancy_amplitude

#: the Earth in SI units, as in the paper: radius, rotation rate and gravity. (The paper prints g = 9.810616, one digit more than
#: Williamson et al., whose 9.80616 is used here; Fr changes by 0.02 %.)
EARTH = {'a': 6.37122e6, 'Omega': 7.292e-5, 'g': 9.80616}


def earth_flow_numbers(depth, speed):
    """``{'Bu', 'Ro'}`` of a flow on the Earth with the radius as flow length.

    Args:
        depth: the depth scale H0 in m; speed: the velocity scale in m/s.
    """
    rotation = 2. * EARTH['Omega'] * EARTH['a']
    return {'Bu': EARTH['g'] * depth / rotation ** 2, 'Ro': speed / rotation}


class SphereIC(ThermalShallowWaterIC):
    """Base class of the cases on the sphere: coordinates about a tilted axis, Coriolis parameter and tracers.

    Every case takes ``Bu``, ``Ro`` or ``Fr``, ``tilt``, ``c``, and the shared keys of ThermalShallowWaterIC except ``beta``.

    Args:
        params: the full cfg dict.
    """
    supports_surfaces = True
    SPHERE_DEFAULTS = {'tilt': 0.0, 'c': 0.0}

    def flow_length(self):
        """The radius of the sphere."""
        return 1.0

    def validate(self):
        """Check the mesh of the cfg (a sphere of radius 1) and that no beta-plane is asked for."""
        name = self.case_name()
        if self.has_beta():
            raise ValueError(name + ': initial-conditions.beta is for planar cases; on the sphere f varies by itself')
        mesh = self.parameters.get('mesh') or {}
        if not str(mesh.get('type', 'sphere')).endswith('sphere'):
            raise ValueError(name + ' needs a sphere (mesh.type: icosahedral-sphere, octahedral-sphere or cubed-sphere), got '
                             + repr(mesh.get('type')))
        if float(mesh.get('radius') or 1.0) != 1.0:
            raise ValueError(name + ': lengths are in units of the radius of the sphere, so mesh.radius must be 1')
        check_positive_depth(self.flow, self.minimum_depth(), name)

    def minimum_depth(self):
        """A lower bound of the depth of the initial state (checked to be positive)."""
        raise NotImplementedError

    # ----------------------------------------------------------------- geometry
    def _turned(self, vector, back=False):
        """A vector in the coordinates of the tilted axis, or back from them."""
        if is_number(self.tilt) and self.tilt == 0:
            return vector
        cos, sin = ufl.cos(ufl.as_ufl(self.tilt)), ufl.sin(ufl.as_ufl(self.tilt))
        if back:
            sin = -sin
        return ufl.as_vector([cos * vector[0] + sin * vector[2], vector[1], cos * vector[2] - sin * vector[0]])

    def position(self, mesh):
        """The position on the unit sphere in the coordinates whose third axis is that of the flow.

        Raises:
            ValueError: the mesh is not a surface.
        """
        if not is_surface_mesh(mesh):
            raise ValueError(self.case_name() + ' is defined on a sphere only')
        xs = SpatialCoordinate(mesh)
        return self._turned(xs / ufl.sqrt(ufl.dot(xs, xs)))

    @staticmethod
    def longitude_latitude(x):
        """Longitude in (-pi, pi] and latitude of a position on the unit sphere."""
        return ufl.atan2(x[1], x[0]), ufl.asin(ufl.max_value(ufl.min_value(x[2], 1.), -1.))

    # ----------------------------------------------------------------- fields
    def assemble(self, x, t, h, u, B=0.0, s=None):
        """The full dict of fields from those in the turned coordinates.

        Args:
            x: from ``position``.
            t: time.
            h: depth; u: velocity in the turned coordinates (tangential 3-vector); B: topography.
            s: buoyancy; None: ``1 + c/h^2``, or the number 1 without ``c``.
        """
        if s is None:
            s = self.balanced_buoyancy(h)
        return self.finish(x, t, h, self._turned(u, back=True), s, B, f=self.f0 * x[2])

    def balanced_buoyancy(self, h):
        """``s = 1 + c/h^2`` (the number 1 for ``c = 0``)."""
        return self.g if is_number(self.c) and self.c == 0 else self.g * (1. + self.c * self.H0 ** 2 / (h * h))

    def solid_body(self, mesh, x):
        """Solid-body flow: the velocity ``u0 cos(latitude)`` eastward and its balanced free surface ``1 - (Omega u0 + u0^2/2) sin^2(latitude)``.

        Args:
            mesh: a sphere of radius 1.
            x: from ``position``. The velocity uses the position on the mesh (module docstring).
        """
        u0, on_mesh = self.flow.Fr, self._turned(SpatialCoordinate(mesh))
        return ufl.as_vector([-u0 * on_mesh[1], u0 * on_mesh[0], 0. * on_mesh[2]]), self.H0 - self.surface_drop() * x[2] ** 2

    def surface_drop(self):
        """The drop of the free surface of the solid-body flow from the equator to the poles, ``Omega u0 + u0^2/2``."""
        u0 = self.flow.Fr
        return 0.5 * self.f0 * u0 + 0.5 * u0 ** 2

    def gaussian_tracer(self, h, xs, t):
        """``0.1 h`` with a bump of 5 % about the point of longitude and latitude 0 (width 1/3 of the radius)."""
        return 0.1 * h * (1. + 0.05 * ufl.exp(-9. * ((xs[0] - 1.) ** 2 + xs[1] ** 2 + xs[2] ** 2)))

    def square_tracer(self, h, xs, t):
        """``0.1 h`` within a distance of half a radius of the point of longitude and latitude 0, and 0 elsewhere."""
        return ufl.conditional(ufl.lt((xs[0] - 1.) ** 2 + xs[1] ** 2 + xs[2] ** 2, 0.25), 0.1 * h, 0.0)


class SphereTC2(SphereIC):
    """Williamson test 2: steady solid-body flow, an exact solution for every ``c`` and ``tilt``.

    The defaults are the paper's: a depth of 5960 m at the equator and once around the Earth in 12 days (``u0`` = 38.6 m/s), that is
    ``Bu`` = 0.0677, ``Ro`` = 0.0415, ``Fr`` = 0.160. (Williamson et al. have a smaller depth, ``g h0`` = 2.94e4 m^2/s^2.)
    """
    DEFAULTS = dict(SphereIC.SPHERE_DEFAULTS)
    FLOW_DEFAULTS = earth_flow_numbers(5960., 2. * math.pi * EARTH['a'] / (12. * 86400.))

    def minimum_depth(self):
        """The depth at the poles."""
        return 1. - self.surface_drop()

    def get_value(self, mesh, t):
        """The fields, constant in time.

        Args:
            mesh: a sphere of radius 1.
            t: time (unused).
        """
        x = self.position(mesh)
        u, h = self.solid_body(mesh, x)
        return self.assemble(x, t, h, u)


class SphereTC5(SphereIC):
    """Williamson test 5: solid-body flow of 20 m/s over a conical mountain of 2000 m in a layer of 5960 m.

    The mountain is ``mountain_height (1 - r/R)`` with ``r^2 = min(R^2, dlon^2 + dlat^2)`` about longitude ``-pi/2`` and latitude ``pi/6``, and
    ``R = pi/9``. ``Bu`` = 0.0677, ``Ro`` = 0.0215, ``Fr`` = 0.0827. There is no exact solution.

    Keys besides those of SphereIC: ``mountain_height`` (2000/5960, in units of H0).
    """
    DEFAULTS = dict(SphereIC.SPHERE_DEFAULTS, mountain_height=2000. / 5960.)
    FLOW_DEFAULTS = earth_flow_numbers(5960., 20.)
    #: longitude and latitude of the summit, and the radius in radians
    CENTRE, RADIUS = (-0.5 * math.pi, math.pi / 6.), math.pi / 9.

    def minimum_depth(self):
        """A lower bound: the depth at the poles less the height of the mountain."""
        return 1. - self.surface_drop() - self.mountain_height

    def get_value(self, mesh, t):
        """The initial fields.

        Args:
            mesh: a sphere of radius 1.
            t: time (unused).
        """
        x = self.position(mesh)
        lon, lat = self.longitude_latitude(x)
        distance = ufl.sqrt((lon - self.CENTRE[0]) ** 2 + (lat - self.CENTRE[1]) ** 2)
        B = self.mountain_height * (1. - ufl.min_value(distance, self.RADIUS) / self.RADIUS)
        u, surface = self.solid_body(mesh, x)
        return self.assemble(x, t, surface - B, u, B)


class SphereGalewsky(SphereIC):
    """The barotropically unstable jet of Galewsky et al.: 80 m/s at 45 degrees north, in a layer of 10 km on average, with a bump of 120 m.

    The zonal velocity is ``u0 U(lat)`` with ``U = exp(1/((lat - lat0)(lat - lat1)) + 4/(lat1 - lat0)^2)`` between ``lat0 = pi/7`` and
    ``lat1 = pi/2 - lat0`` and 0 elsewhere. The balanced depth is

        h = 1 - 2 Omega u0 (A - mean A) - u0^2 (B - mean B),   A = int U sin(lat) dlat,  B = int U^2 tan(lat) dlat.

    ``A`` and ``B`` have no closed form. They are computed to round-off (jet_integrals) and interpolated into a discontinuous space
    of degree 5 on the mesh. They do not depend on the parameters of the case, so the fields can be differentiated in these.

    The bump is ``perturbation_height cos(lat) exp(-(lon/alpha)^2 - ((pi/4 - lat)/beta)^2)`` with ``alpha = 1/3`` and ``beta = 1/15``. The velocity is not
    adjusted to it. ``Bu`` = 0.114, ``Ro`` = 0.0861, ``Fr`` = 0.255.

    Keys besides those of SphereIC: ``perturbation_height`` (0.012, in units of H0) and ``perturbation_buoyancy`` (0: a relative buoyancy anomaly
    of the same shape).
    """
    DEFAULTS = dict(SphereIC.SPHERE_DEFAULTS, perturbation_height=0.012, perturbation_buoyancy=0.0)
    FLOW_DEFAULTS = earth_flow_numbers(1.0e4, 80.)
    #: southern and northern edge of the jet, and the shape of the bump
    LAT0, LAT1 = math.pi / 7., 0.5 * math.pi - math.pi / 7.
    ALPHA, BETA = 1. / 3., 1. / 15.
    #: degree of the interpolated integrals
    DEGREE = 5

    def validate(self):
        """The checks of the base class, and a warning for a large buoyancy anomaly."""
        SphereIC.validate(self)
        _check_buoyancy_amplitude('perturbation_buoyancy', self.perturbation_buoyancy)

    def minimum_depth(self):
        """The depth north of the jet."""
        (A, B), (mean_A, mean_B) = self.jet_integrals(np.array([0.5 * math.pi]))
        return 1. - self.f0 * self.flow.Fr * float(A[0] - mean_A) - self.flow.Fr ** 2 * float(B[0] - mean_B)

    @classmethod
    def jet_integrals(cls, latitudes):
        """``A`` and ``B`` of the class docstring at an array of latitudes, and their means over the sphere: ``((A, B), (mean A, mean B))``.

        The integrands are smooth and vanish with all derivatives at the edges. Chebyshev series integrate them to round-off.
        """
        from numpy.polynomial import Chebyshev
        lat0, lat1 = cls.LAT0, cls.LAT1

        def profile(lat):
            """The jet U inside its edges (the product is kept below 0, where the exponential is 0 already)."""
            return np.exp(1. / np.minimum((lat - lat0) * (lat - lat1), -1e-4) + 4. / (lat1 - lat0) ** 2)
        values, means = [], []
        inside = np.clip(latitudes, lat0, lat1)
        for integrand in (lambda lat: profile(lat) * np.sin(lat), lambda lat: profile(lat) ** 2 * np.tan(lat)):
            integral = Chebyshev.interpolate(integrand, 400, domain=[lat0, lat1]).integ(lbnd=lat0)
            values.append(integral(inside))
            # mean over the sphere, (1/2) int integral cos(lat) dlat: 0 south of the jet, and by parts inside and north of it
            total = Chebyshev.interpolate(lambda lat, f=integrand: f(lat) * np.sin(lat), 400, domain=[lat0, lat1]).integ(lbnd=lat0)
            means.append(0.5 * float(integral(lat1) - total(lat1)))
        return values, means

    def interpolated_integrals(self, mesh):
        """``A - mean A`` and ``B - mean B`` as Functions on the mesh (kept on it, with the tilt they belong to)."""
        cache = getattr(mesh, '_galewsky_integrals', None)
        if cache is not None and cache[0] == self.tilt:
            return cache[1]
        space = FunctionSpace(mesh, 'DG', self.DEGREE)
        latitude = Function(space).interpolate(self.longitude_latitude(self.position(mesh))[1])
        values, means = self.jet_integrals(np.array(latitude.dat.data_ro))
        functions = []
        for value, mean in zip(values, means):
            function = Function(space)
            function.dat.data[...] = value - mean
            functions.append(function)
        mesh._galewsky_integrals = (self.tilt, functions)
        return functions

    def get_value(self, mesh, t):
        """The initial fields.

        Args:
            mesh: a sphere of radius 1.
            t: time (unused).
        """
        if not is_number(self.tilt):
            raise ValueError(self.case_name() + ': initial-conditions.tilt must be a number (it cannot be optimized)')
        x, u0 = self.position(mesh), self.flow.Fr
        lon, lat = self.longitude_latitude(x)
        # as profile() of jet_integrals: exp(-1000) = 0 at and outside the edges, without a conditional
        shape = ufl.exp(1. / ufl.min_value((lat - self.LAT0) * (lat - self.LAT1), -1e-3) + 4. / (self.LAT1 - self.LAT0) ** 2)
        cos_lat = ufl.sqrt(ufl.max_value(x[0] ** 2 + x[1] ** 2, 1e-20))
        u = ufl.as_vector([-u0 * shape * x[1] / cos_lat, u0 * shape * x[0] / cos_lat, 0. * x[2]])
        A, B = self.interpolated_integrals(mesh)
        h_bal = self.H0 - self.f0 * u0 * A - u0 ** 2 * B
        bump = cos_lat * ufl.exp(-(lon / self.ALPHA) ** 2 - ((0.25 * math.pi - lat) / self.BETA) ** 2)
        s = self.balanced_buoyancy(h_bal)
        if not (is_number(self.perturbation_buoyancy) and self.perturbation_buoyancy == 0):
            s = s * (1. + self.perturbation_buoyancy * bump)
        return self.assemble(x, t, h_bal + self.perturbation_height * bump, u, s=s)
