"""Small setups of the thermoviscous bracket on LP, CF and H1 spaces, for its tests and the Phase 0 spike.

They use dimswe.dissipative_forms directly, without a model: the state and the energy derivatives are random (or given)
members of the model's spaces, which is all the discrete structure depends on.
"""
import numpy as np
from firedrake import (FacetNormal, Function, FunctionSpace, MixedFunctionSpace, PeriodicRectangleMesh, SpatialCoordinate,
                       TestFunction, TrialFunction, UnitSquareMesh, VectorFunctionSpace, as_vector, assemble, dx, exp, inner, pi, sin, split)

from dimswe.dissipative_forms import FunctionalDerivatives, ThermoviscousForces, bracket_measures, dissipative_form
from dimswe.onsager import BULK_REACTIONS, CHANNELS, SLOPE_NAMES
from dimswe.ufl_helpers import ufl_attribute

#: latent energy of the setups (model units; larger than the models' 0.01, so its terms are visible)
LATENT = 0.07
#: order of the variables in the mixed space
VARIABLES = ('velocity', 'thermal', 'v', 'c', 'r')


def distorted_mesh(n, distortion=0.03, triangles=False):
    """A doubly periodic n × n mesh of the unit square with a periodic displacement: non-affine quadrilaterals, or triangles."""
    mesh = PeriodicRectangleMesh(n, n, 1.0, 1.0, quadrilateral=not triangles)
    if distortion:
        x, y = SpatialCoordinate(mesh)
        shift = distortion * as_vector([sin(2 * pi * (x + y)), sin(2 * pi * (x - 2 * y) + 1.0)])
        mesh.coordinates.assign(Function(mesh.coordinates.function_space()).interpolate(as_vector([x, y]) + shift))
    return mesh


def walled_mesh(n, distortion=0.03, triangles=False):
    """An n × n mesh of the unit square with a boundary, distorted inside."""
    mesh = UnitSquareMesh(n, n, quadrilateral=not triangles)
    if distortion:
        x, y = SpatialCoordinate(mesh)
        shift = distortion * as_vector([sin(pi * x) * sin(2 * pi * y), sin(2 * pi * x) * sin(pi * y)])
        mesh.coordinates.assign(Function(mesh.coordinates.function_space()).interpolate(as_vector([x, y]) + shift))
    return mesh


def all_faces():
    """The four BoundaryFaces of a walled mesh."""
    from dimswe.boundary_conditions import build_face_registry
    return list(build_face_registry(2, []).values())


def model_spaces(mesh, kind, order):
    """The mixed space (velocity, S, Q_v, Q_c, Q_r) and the depth space of a formulation.

    Family Q on quadrilaterals and P- on triangles; kind 'cf-bdm' is CF with the velocity of family P+.
    """
    quadrilaterals = ufl_attribute(mesh.ufl_cell(), 'cellname') == 'quadrilateral'
    discontinuous = FunctionSpace(mesh, 'DG', order - 1)
    if kind == 'lp':
        return MixedFunctionSpace([VectorFunctionSpace(mesh, 'DG', order - 1)] + [discontinuous] * 4), discontinuous
    if kind in ('cf', 'cf-bdm'):
        element = 'BDM' if kind == 'cf-bdm' else 'RTCF' if quadrilaterals else 'RT'
        return MixedFunctionSpace([FunctionSpace(mesh, element, order)] + [discontinuous] * 4), discontinuous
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
        kind: 'lp', 'cf', 'cf-bdm' or 'h1'.
        order: spatial order.
        n: cells per direction.
        entropy_form: the energy derivative of vapour is a random field μ_v instead of the constant −L.
        seed: seed of the random fields.
        couplings: False leaves all slopes and bulk couplings out.
        pointwise_velocity: (control, H1) use a smooth velocity v, and F = the interpolant of h v, so F/h is not v.
        size: size of the slopes.
        mesh: use this mesh instead of a distorted n × n one.
        walls: the part of the velocity set to 0 on the boundary of the mesh (walled_mesh; ThermoviscousForces.strain_wall), or None.
    """

    def __init__(self, kind, order, n=3, entropy_form=False, seed=0, couplings=True, pointwise_velocity=False, size=2.0,
                 mesh=None, walls=None):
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
        self.walls = walls
        self.measures = bracket_measures(self.mesh, order, all_faces() if walls else ())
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
        return (self.forces.viscous_channels(2 * positive(), positive(), bulk, self.walls)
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


def matrix(form):
    """Dense matrix of a bilinear form."""
    return np.array(assemble(form, mat_type='aij').petscmat.convert('dense').getDenseArray())


def sparse_matrix(form):
    """The scipy CSR matrix of a bilinear form (serial)."""
    return _scipy_matrix(assemble(form, mat_type='aij').petscmat)


def _scipy_matrix(petscmat):
    """A PETSc AIJ matrix as a scipy CSR matrix (serial)."""
    from scipy.sparse import csr_matrix
    pointers, columns, values = petscmat.getValuesCSR()
    return csr_matrix((values, columns, pointers), shape=petscmat.getSize())


def stiffness_constants(kind, order, mesh, cell_size, lumped=False, surface=None, tangential=False, iterative=False):
    """The largest eigenvalues, times ``cell_size²``, of the shear, bulk, heat and water channels with unit coefficients.

    These are the constants of dimswe.thermoviscous.STIFFNESS_CONSTANTS when the mesh is uniform with that cell size.

    Args:
        kind, order: as for BracketSetup.
        mesh: a small doubly periodic mesh.
        cell_size: the spacing that goes with it.
        lumped: use the bracket's own rule for the mass matrix (``lump_mass`` on H1).
        surface: function of the velocity space that gives the SurfaceStrain (surface meshes).
        tangential: keep the velocity tangential at the nodes (H1 and LP on spheres).
        iterative: sparse matrices and Lanczos iterations (to a relative accuracy of 1e-4), for meshes that are not small.
    """
    matrix = sparse_matrix if iterative else globals()['matrix']
    from scipy.linalg import eigh
    space, _ = model_spaces(mesh, kind, order)
    space = MixedFunctionSpace([space.sub(i).collapse() for i in range(3)])  # the velocity, S and one species
    continuous = frozenset(('velocity', 'thermal')) if kind == 'h1' else frozenset()
    one = 1.0 + 0.0 * SpatialCoordinate(mesh)[0]
    # at rest R = 0 for these variations, so the energy derivatives do not enter
    forces = ThermoviscousForces(FunctionalDerivatives(thermal=one), FacetNormal(mesh), surface=surface(space.sub(0).collapse()) if surface else None)
    measures = bracket_measures(mesh, order)

    def slot(function):
        """Velocity, the thermal derivative (without its heating of the strain: the energy has no velocity) and a species."""
        parts = split(function)
        return FunctionalDerivatives(parts[0], parts[1], {'v': parts[2]}, continuous)

    test, trial = TestFunction(space), TrialFunction(space)
    mass = matrix(inner(test, trial) * (measures.dx if lumped else dx))
    processes = (forces.viscous_channels(shear=2.0 * one), forces.viscous_channels(bulk=one), forces.transport_channels({'theta': one}),
                 forces.transport_channels({'v': one}))
    operators = [matrix(dissipative_form(process, slot(test), slot(trial), measures)) for process in processes]
    if tangential:
        from dimswe.tangency import TangencyConstraint
        basis = TangencyConstraint(space).basis()
        basis = _scipy_matrix(basis) if iterative else np.array(basis.convert('dense').getDenseArray())
        mass, operators = basis.T @ mass @ basis, [basis.T @ operator @ basis for operator in operators]
    if iterative:
        from scipy.sparse.linalg import eigsh
        return [float(eigsh((operator + operator.T) / 2, 1, ((mass + mass.T) / 2).tocsc(), which='LA', tol=1e-4, return_eigenvectors=False)[0] * cell_size ** 2)
                for operator in operators]
    return [float(eigh((operator + operator.T) / 2, (mass + mass.T) / 2, eigvals_only=True)[-1] * cell_size ** 2) for operator in operators]


def wall_constants(kind, order, mesh, cell_size, part, lumped=False):
    """The largest eigenvalues, times ``cell_size²``, of the shear and bulk channels with unit viscosities between walls.

    The normal velocity is 0 on the boundary where the space can hold it (CF, H1), as in the models.

    Args:
        kind, order: as for BracketSetup.
        mesh: a small mesh with a boundary on every side.
        cell_size: the spacing that goes with it.
        part: the part of the velocity set to 0 weakly (ThermoviscousForces.strain_wall; None: no wall term).
        lumped: use the bracket's own rule for the mass matrix (``lump_mass`` on H1).
    """
    from firedrake import DirichletBC
    from scipy.linalg import eigh
    from ufl import zero
    space = model_spaces(mesh, kind, order)[0].sub(0).collapse()
    one = 1.0 + 0.0 * SpatialCoordinate(mesh)[0]
    forces = ThermoviscousForces(FunctionalDerivatives(thermal=one), FacetNormal(mesh))
    measures = bracket_measures(mesh, order, () if part is None else all_faces())
    test, trial = TestFunction(space), TrialFunction(space)
    free = Function(space)
    free.dat.data[...] = 1.0
    if kind.startswith('cf'):
        DirichletBC(space, zero(), 'on_boundary').zero(free)
    elif kind == 'h1':
        for face in all_faces():
            DirichletBC(space.sub('xy'.index(face.direction)), zero(), face.dirichlet_subdomain).zero(free)
    free = np.flatnonzero(free.dat.data_ro.reshape(-1))
    continuous = frozenset(('velocity',)) if kind == 'h1' else frozenset()
    mass = matrix(inner(test, trial) * (measures.dx if lumped else dx))[np.ix_(free, free)]
    constants = []
    for channels in (forces.viscous_channels(shear=2.0 * one, walls=part), forces.viscous_channels(bulk=one, walls=part)):
        operator = matrix(dissipative_form(channels, FunctionalDerivatives(test, continuous=continuous), FunctionalDerivatives(trial, continuous=continuous),
                                           measures))[np.ix_(free, free)]
        constants.append(float(eigh((operator + operator.T) / 2, mass, eigvals_only=True)[-1] * cell_size ** 2))
    return constants


def flat(function):
    """The degrees of freedom of a mixed function as one array, in matrix order."""
    return np.concatenate([np.asarray(part.dat.data_ro).reshape(-1) for part in function.subfunctions])
