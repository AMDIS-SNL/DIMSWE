"""Small setups of the thermoviscous bracket on LP, CF and H1 spaces, for its tests and the Phase 0 spike.

They use dimswe.dissipative_forms directly, without a model: the state and the energy derivatives are random (or given)
members of the model's spaces, which is all the discrete structure depends on.
"""
import numpy as np
from firedrake import (FacetNormal, Function, FunctionSpace, MixedFunctionSpace, PeriodicRectangleMesh, SpatialCoordinate,
                       VectorFunctionSpace, as_vector, exp, pi, sin, split)

from dimswe.dissipative_forms import FunctionalDerivatives, ThermoviscousForces, bracket_measures
from dimswe.onsager import BULK_REACTIONS, CHANNELS, SLOPE_NAMES

#: latent energy of the setups (model units; larger than the models' 0.01, so its terms are visible)
LATENT = 0.07
#: order of the variables in the mixed space
VARIABLES = ('velocity', 'thermal', 'v', 'c', 'r')


def distorted_mesh(n, distortion=0.03):
    """A doubly periodic n × n mesh of the unit square with non-affine quadrilaterals (periodic displacement)."""
    mesh = PeriodicRectangleMesh(n, n, 1.0, 1.0, quadrilateral=True)
    if distortion:
        x, y = SpatialCoordinate(mesh)
        shift = distortion * as_vector([sin(2 * pi * (x + y)), sin(2 * pi * (x - 2 * y) + 1.0)])
        mesh.coordinates.assign(Function(mesh.coordinates.function_space()).interpolate(as_vector([x, y]) + shift))
    return mesh


def model_spaces(mesh, kind, order):
    """The mixed space (velocity, S, Q_v, Q_c, Q_r) and the depth space of a formulation (family Q)."""
    discontinuous = FunctionSpace(mesh, 'DG', order - 1)
    if kind == 'lp':
        return MixedFunctionSpace([VectorFunctionSpace(mesh, 'DG', order - 1)] + [discontinuous] * 4), discontinuous
    if kind == 'cf':
        return MixedFunctionSpace([FunctionSpace(mesh, 'RTCF', order)] + [discontinuous] * 4), discontinuous
    continuous, water = FunctionSpace(mesh, 'CG', order), FunctionSpace(mesh, 'DG', 1)
    return MixedFunctionSpace([VectorFunctionSpace(mesh, 'CG', order), continuous] + [water] * 3), continuous


def randomize(function, rng, center=0.0, width=1.0):
    """Fill a (sub)function with center + width * uniform(−1, 1) nodal values."""
    data = function.dat.data
    data[...] = center + width * rng.uniform(-1, 1, size=data.shape)


class BracketSetup:
    """One random instance of the bracket with every channel and cross effect on.

    Attributes:
        energy_function: the discrete energy derivative (F or u, B_S or T, L or μ) in the mixed space; the bracket
            applied to it must vanish.
        channels: the Channel list.

    Args:
        kind: 'lp', 'cf' or 'h1'.
        order: spatial order.
        n: cells per direction.
        entropy_form: the energy derivative of vapour is a random field μ_v instead of the constant −L.
        seed: seed of the random fields.
        couplings: False leaves all slopes and bulk couplings out.
        pointwise_velocity: (control, H1) use a smooth velocity v, and F = the interpolant of h v, so F/h is not v.
        size: size of the slopes.
        mesh: use this mesh instead of a distorted n × n one.
    """

    def __init__(self, kind, order, n=3, entropy_form=False, seed=0, couplings=True, pointwise_velocity=False, size=2.0,
                 mesh=None):
        """Build the mesh, the fields and the channels."""
        rng = np.random.default_rng(seed)
        self.kind, self.mesh = kind, mesh or distorted_mesh(n)
        self.space, depth_space = model_spaces(self.mesh, kind, order)
        self.h = Function(depth_space)
        randomize(self.h, rng, 1.0, 0.3)
        self.energy_function = Function(self.space)
        parts = self.energy_function.subfunctions
        randomize(parts[0], rng)
        randomize(parts[1], rng, 0.5, 0.2)
        if entropy_form:
            randomize(parts[2], rng)
        else:
            parts[2].assign(-LATENT)
        self.measures = bracket_measures(self.mesh, order)
        self.normal = FacetNormal(self.mesh)
        self.continuous = frozenset(('velocity', 'thermal')) if kind == 'h1' else frozenset()
        energy = self.derivatives(self.energy_function)
        if pointwise_velocity:
            x, y = SpatialCoordinate(self.mesh)
            velocity = as_vector([sin(2 * pi * y), sin(2 * pi * x)])
            parts[0].interpolate(self.h * velocity)  # the member of the test space closest to it
            energy = FunctionalDerivatives(velocity, energy.thermal, energy.species, self.continuous)
        self.forces = ThermoviscousForces(energy, self.normal, uniform=('c', 'r') if entropy_form else ('v', 'c', 'r'))
        self.channels = self._channels(rng, couplings, size)

    def derivatives(self, function):
        """The slot of the bracket held by a member (or test or trial function) of the mixed space."""
        parts = split(function)
        velocity = parts[0] if self.kind == 'lp' else parts[0] / self.h
        return FunctionalDerivatives(velocity, parts[1], dict(zip(CHANNELS[1:], parts[2:])), self.continuous)

    def wave(self, rng):
        """A random plane wave."""
        x, y = SpatialCoordinate(self.mesh)
        k = rng.integers(-3, 4, size=2)
        return sin(2 * pi * (int(k[0]) * x + int(k[1]) * y) + float(rng.uniform(0, 6)))

    def _channels(self, rng, couplings, size):
        """All channels, with weights varying by e³ and couplings of the given size."""
        def positive():
            """A weight between e^{-1.5} and e^{1.5}."""
            return exp(1.5 * self.wave(rng))

        slopes, odd_slopes, bulk = {}, {}, {}
        if couplings:
            slopes = {name: size * self.wave(rng) for name in SLOPE_NAMES}
            odd_slopes = {name: size * self.wave(rng) for name in SLOPE_NAMES}
            bulk = {name: size * self.wave(rng) for name in BULK_REACTIONS}
        return (self.forces.viscous_channels(2 * positive(), positive(), bulk)
                + self.forces.transport_channels({channel: positive() for channel in CHANNELS}, slopes, odd_slopes))

    def indicator(self, *names, component=None):
        """The mixed function that is 1 in the named variables (one velocity component) and 0 elsewhere."""
        function = Function(self.space)
        for name in names:
            part = function.subfunctions[VARIABLES.index(name)]
            if name == 'velocity':
                part.dat.data[:, component] = 1.0
            else:
                part.assign(1.0)
        return function


def flat(function):
    """The degrees of freedom of a mixed function as one array, in matrix order."""
    return np.concatenate([np.asarray(part.dat.data_ro).reshape(-1) for part in function.subfunctions])
