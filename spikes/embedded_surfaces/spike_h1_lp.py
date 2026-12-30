"""Phase 0 spike (Firedrake): the H1 and LP models on spheres, with three-component velocities that are tangential at the nodes.

Plan: `plans/embedded-manifolds-h1-lp-plan.md` (project doc). The velocity `v` (H1) or momentum `m` (LP) keeps its Cartesian components, but lies in
`V_T = {v : v_i . x_i = 0 at every node}`. `TangentSolver` solves the mass system in that space, and the forms read `P(x) v`, `P = I - x x^T / |x|^2`.

1. **solver**: `T (T^T M T)^-1 T^T` with PETSc `PtAP`: division, inverse cell blocks and factorization agree, also in a mixed space; symmetry; tangency.
2. **structure**: energy, mass and tangency of the tendencies of random states; time steps with and without the constraint.
3. **convergence**: tendencies of a sheared, divergent flow against the exact ones, which are written in vector-invariant form with scalars only.
   This is the gate for the connection terms of LP. Control: LP without `P(x)`.
4. **viscosity**: friction of solid-body rotation, energy, positivity and zero eigenvalues of the bracket; hyperviscosity that leaves rotation alone;
   the initial momentum of LP and the velocity solve of H1 in the bracket.
5. **cost** of the LP and H1 forms with and without `P(x)` (first assembly, mostly compiling, and later ones), and of the solves.

Run from the repository root:  python spikes/embedded_surfaces/spike_h1_lp.py --part solver structure convergence viscosity
Results: printed, and written to `results_h1_lp.json` in the working directory. The exit code is 1 if a check fails.
"""
import argparse
import importlib.util
import json
import os
import sys
import tempfile
import time

if 'cost' in sys.argv:
    # a new kernel cache, so that the first assembly really compiles (serial only)
    _CACHE = tempfile.mkdtemp(prefix='surface-kernels-')
    for _name in ('PYOP3_CACHE_DIR' if importlib.util.find_spec('pyop3') else 'PYOP2_CACHE_DIR', 'FIREDRAKE_TSFC_KERNEL_CACHE_DIR'):
        os.environ[_name] = _CACHE
os.environ.setdefault('OMP_NUM_THREADS', '1')
sys.path.insert(0, os.getcwd())

import numpy as np  # noqa: E402
import ufl  # noqa: E402
from firedrake import (CellNormal, Constant, CubedSphereMesh, FacetNormal, Function, FunctionSpace, IcosahedralSphereMesh,  # noqa: E402
                       MixedFunctionSpace, SpatialCoordinate, TestFunction, TestFunctions, TrialFunction, TrialFunctions, VectorFunctionSpace,
                       as_vector, assemble, avg, cross, derivative, dot, dS, dx, grad, inner, sign, split, sqrt)
from firedrake.petsc import PETSc  # noqa: E402

from dimswe import dissipative_forms as forms  # noqa: E402
from dimswe.assembly import MassSolver  # noqa: E402
from dimswe.dissipative_forms import FunctionalDerivatives, bracket_measures, dissipative_form  # noqa: E402
from dimswe.firedrake_compat import field_index_sets  # noqa: E402
from dimswe.meshes import gauss_lobatto_legendre_cube_rule  # noqa: E402

OMEGA = (0.3, -0.5, 0.8)
LU = {'ksp_type': 'preonly', 'pc_type': 'lu', 'pc_factor_mat_solver_type': 'mumps'}
OTHER = {'+': '-', '-': '+'}


# ------------------------------------------------------------------------------------------------ the constrained solve
def tangent_matrix(space, velocity_space):
    """The matrix `T` whose columns are two orthonormal tangent vectors per velocity node, and the identity on the other fields.

    Args:
        space: the space of the operator; the velocity space itself, or a mixed space whose first field it is.
        velocity_space: a VectorFunctionSpace with three components on a sphere around the origin.

    Returns:
        a PETSc AIJ matrix with the row layout of the operator.
    """
    mesh = velocity_space.mesh()
    x = Function(velocity_space).interpolate(SpatialCoordinate(mesh)).dat.data_ro.reshape(-1, 3)
    normal = x / np.linalg.norm(x, axis=1)[:, None]
    # any tangent basis will do: start from the axis that is farthest from the normal
    first = np.cross(normal, np.eye(3)[np.argmin(np.abs(normal), axis=1)])
    first /= np.linalg.norm(first, axis=1)[:, None]
    second = np.cross(normal, first)
    with Function(space).dat.vec_ro as vector:
        nrows, (start, _) = vector.getLocalSize(), vector.getOwnershipRange()
    if len(space) > 1:
        rows = field_index_sets(space)[0].getIndices()
        if not np.array_equal(rows, start + np.arange(x.size)):
            raise RuntimeError('the velocity is not the first local block of the mixed space')
    nodes = x.shape[0]
    ncols = nrows - nodes
    offset = mesh.comm.exscan(ncols) or 0
    velocity_columns = offset + np.stack([2 * np.arange(nodes), 2 * np.arange(nodes) + 1], axis=1)
    columns = np.concatenate([np.repeat(velocity_columns[:, None, :], 3, axis=1).ravel(), offset + np.arange(2 * nodes, ncols)])
    values = np.concatenate([np.stack([first, second], axis=2).ravel(), np.ones(ncols - 2 * nodes)])
    counts = np.concatenate([np.full(3 * nodes, 2), np.ones(ncols - 2 * nodes, dtype=int)])
    pointers = np.concatenate([[0], np.cumsum(counts)])
    integer = PETSc.IntType
    return PETSc.Mat().createAIJ(((nrows, None), (ncols, None)), csr=(pointers.astype(integer), columns.astype(integer), values), comm=mesh.comm)


class TangentSolver:
    """`x = T (T^T M T)^-1 T^T b`: the mass solve among the velocities that are tangential at the nodes.

    Args:
        form: the operator form (symmetric).
        velocity_space: see tangent_matrix.
        strategy: 'auto' (the cheapest that applies), 'diagonal', 'cellwise' or 'factor'.
    """

    def __init__(self, form, velocity_space, strategy='auto'):
        """Assemble and set up the inverse."""
        space = form.arguments()[0].function_space()
        self.matrix = assemble(form, mat_type='aij').petscmat
        self.T = tangent_matrix(space, velocity_space)
        self.reduced = self.matrix.ptap(self.T)
        self.notes, self.kind = [], None
        for kind, setup in (('diagonal', self._diagonal), ('cellwise', self._cellwise), ('factor', self._factor)):
            if strategy in ('auto', kind) and setup():
                self.kind = kind
                break
        if self.kind is None:
            raise RuntimeError(f'{strategy} does not apply: {self.notes}')

    def _agree(self, flag):
        """Whether the flag is true on all ranks."""
        return self.matrix.getComm().tompi4py().allreduce(int(not flag)) == 0

    def _diagonal(self):
        """Division, if the reduced matrix is diagonal."""
        diagonal = self.reduced.getDiagonal()
        rest, zero = self.reduced.copy(), diagonal.duplicate()
        zero.set(0.0)
        rest.setDiagonal(zero)
        if rest.norm(PETSc.NormType.INFINITY) > 1e-13 * diagonal.norm(PETSc.NormType.INFINITY):
            self.notes.append('not diagonal')
            return False
        diagonal.reciprocal()
        self.inverse_diagonal, self.left, self.right = diagonal, self.reduced.createVecLeft(), self.reduced.createVecRight()
        return True

    def _cellwise(self):
        """The inverse cell blocks as one matrix `T (...)^-1 T^T`, if the reduced matrix consists of equal consecutive blocks."""
        pointers, columns, values = self.reduced.getValuesCSR()
        start, _ = self.reduced.getOwnershipRange()
        nrows, size = len(pointers) - 1, int(pointers[1] - pointers[0]) if len(pointers) > 1 else 0
        blocks = size > 0 and nrows % size == 0 and np.all(np.diff(pointers) == size)
        if blocks:
            expected = start + size * (np.arange(nrows) // size)[:, None] + np.arange(size)
            blocks = np.array_equal(columns.reshape(nrows, size), expected)
        if not self._agree(blocks):
            self.notes.append('no consecutive cell blocks')
            return False
        inverse = np.linalg.inv(values.reshape(-1, size, size))
        inverse = PETSc.Mat().createAIJ(self.reduced.getSizes(), csr=(pointers, columns, inverse.ravel()), comm=self.reduced.getComm())
        transpose = PETSc.Mat()
        self.T.transpose(transpose)
        self.inverse = self.T.matMult(inverse).matMult(transpose)
        return True

    def _factor(self):
        """An LU factorization of the reduced matrix."""
        self.ksp = PETSc.KSP().create(comm=self.reduced.getComm())
        self.ksp.setOperators(self.reduced)
        self.ksp.setType('preonly')
        self.ksp.getPC().setType('lu')
        self.ksp.getPC().setFactorSolverType('mumps')
        self.ksp.setUp()
        self.left, self.right = self.reduced.createVecLeft(), self.reduced.createVecRight()
        return True

    def solve(self, form):
        """The solution for an assembled or unassembled 1-form."""
        rhs = assemble(form) if isinstance(form, ufl.Form) else form
        x = Function(rhs.function_space().dual())
        with rhs.dat.vec_ro as b, x.dat.vec_wo as solution:
            self.apply(b, solution)
        return x

    def apply(self, b, solution):
        """`solution = T (T^T M T)^-1 T^T b` for PETSc vectors."""
        if self.kind == 'cellwise':
            self.inverse.mult(b, solution)
            return
        self.T.multTranspose(b, self.right)
        if self.kind == 'diagonal':
            self.left.pointwiseMult(self.right, self.inverse_diagonal)
        else:
            self.ksp.solve(self.right, self.left)
        self.T.mult(self.left, solution)


# ------------------------------------------------------------------------------------------------ the semi-discrete models
class Model:
    """H1 or LP thermal shallow water on the unit sphere.

    Args:
        kind: 'H1' or 'LP'; sphere: 'cubed' or 'icosahedral'; refinement: of the mesh.
        degree: polynomial degree of the velocity or momentum.
        mesh_degree: coordinate degree (default: the velocity's).
        lumped: Gauss-Lobatto quadrature (H1 on the cubed sphere).
        project: read `P(x) v` in the forms; constrained: solve in `V_T`.
        variant: of the element, 'equispaced' or None for Firedrake's default nodes (interior ones for DG).
    """

    def __init__(self, kind, sphere, refinement, degree, mesh_degree=None, lumped=False, project=True, constrained=True, variant=None):
        """Build mesh, spaces, measures and mass solvers."""
        build = CubedSphereMesh if sphere == 'cubed' else IcosahedralSphereMesh
        mesh = build(1.0, refinement_level=refinement, degree=mesh_degree or degree)
        mesh.init_cell_orientations(SpatialCoordinate(mesh))
        self.kind, self.mesh, self.degree, self.project, self.quadrilateral = kind, mesh, degree, project, sphere == 'cubed'
        family = {('H1', True): 'Q', ('H1', False): 'CG', ('LP', True): 'DQ', ('LP', False): 'DG'}[kind, self.quadrilateral]
        options = {} if variant is None else {'variant': variant}
        self.V, self.Q = VectorFunctionSpace(mesh, family, degree, **options), FunctionSpace(mesh, family, degree, **options)
        self.x, self.k, self.n = SpatialCoordinate(mesh), CellNormal(mesh), FacetNormal(mesh)
        # as DeRhamComplex: the rule of lump_mass, or one fixed degree, 3 * order
        order = degree if kind == 'H1' else degree + 1
        self.dx = dx(scheme=gauss_lobatto_legendre_cube_rule(2, degree)) if lumped else dx(degree=3 * order)
        self.dS = dS(degree=3 * order)
        self.velocity_mass = inner(TestFunction(self.V), TrialFunction(self.V)) * self.dx
        self.scalar_solver = MassSolver(TestFunction(self.Q) * TrialFunction(self.Q) * self.dx, dict(LU))
        self.velocity_solver = TangentSolver(self.velocity_mass, self.V) if constrained else None
        self.free_solver = None if constrained else MassSolver(self.velocity_mass, dict(LU))

    def P(self, v):
        """`v - x (x . v) / |x|^2` (or v without the projection)."""
        return v - self.x * dot(self.x, v) / dot(self.x, self.x) if self.project else v

    def surface_grad(self, v):
        """`grad v` times the cell's tangential projection (UFL differentiates x in all three directions)."""
        return dot(grad(v), ufl.Identity(3) - ufl.outer(self.k, self.k))

    def scalar(self, form):
        """The mass solve of a scalar."""
        x = Function(self.Q)
        self.scalar_solver.solve(x, assemble(form))
        return x

    def vector(self, form):
        """The mass solve of a velocity."""
        if self.velocity_solver is not None:
            return self.velocity_solver.solve(form)
        x = Function(self.V)
        self.free_solver.solve(x, assemble(form))
        return x

    def derivatives(self, v, h, S):
        """`(F or u, B_h, B_S)`: the functional derivatives of the energy."""
        z, q = TestFunction(self.V), TestFunction(self.Q)
        if self.kind == 'H1':
            D, kinetic = self.vector(inner(z, h * v) * self.dx), 0.5 * dot(v, v)
        else:
            D, kinetic = self.vector(inner(z, v / h) * self.dx), -0.5 * dot(v, v) / h ** 2
        return D, self.scalar(q * (kinetic + 0.5 * S) * self.dx), Function(self.Q).assign(0.5 * h)

    def velocity_form(self, z, v, h, S, D, B_h, B_S, alpha=0.0):
        """The right-hand side of the velocity (H1) or momentum (LP) equation, tested with z."""
        z, D, f = self.P(z), self.P(D), 2 * self.x[2] / sqrt(dot(self.x, self.x))
        if self.kind == 'H1':
            G = self.surface_grad(self.P(v))
            zeta = dot(self.k, as_vector([G[2, 1] - G[1, 2], G[0, 2] - G[2, 0], G[1, 0] - G[0, 1]]))
            return -inner(z, (zeta + f) / h * cross(self.k, D) + grad(B_h) + S / h * grad(B_S)) * self.dx
        # LP: the commutator of the velocity and the test function against m, the diamond terms, Coriolis
        cell = inner(v, dot(self.surface_grad(z), D)) - inner(v, dot(self.surface_grad(D), z))
        cell = cell - inner(z, h * grad(B_h) + S * grad(B_S) + h * f * cross(self.k, D))
        un, up, d = self.upwinding(D, alpha)
        facet = -un * dot(up(v), z('+') - z('-'))
        jumps = dot(D('+') - D('-'), up(v)) + up(h) * (B_h('+') - B_h('-')) + up(S) * (B_S('+') - B_S('-'))
        return cell * self.dx + (facet + jumps * dot(avg(z), d)) * self.dS

    def upwinding(self, u, alpha):
        """(normal velocity, upwind trace, facet vector `d = (n+ - n-)/2`) of a projected velocity."""
        d = 0.5 * (self.n('+') - self.n('-'))
        un = dot(avg(u), d)
        s = alpha * sign(un)

        def up(a):
            """The upwinded facet value."""
            return 0.5 * ((1 + s) * a('+') + (1 - s) * a('-'))
        return un, up, d

    def density_form(self, q, a, h, D, alpha=0.0):
        """The right-hand side of the transport equation of the density a (h or S), tested with q."""
        D = self.P(D)
        if self.kind == 'H1':
            return a / h * dot(D, grad(q)) * self.dx
        un, up, _ = self.upwinding(D, alpha)
        return a * dot(D, grad(q)) * self.dx - up(a) * un * (q('+') - q('-')) * self.dS

    def tendency(self, v, h, S, alpha=0.0):
        """The tendencies of (v or m, h, S), and the functional derivatives."""
        D, B_h, B_S = self.derivatives(v, h, S)
        z, q = TestFunction(self.V), TestFunction(self.Q)
        return (self.vector(self.velocity_form(z, v, h, S, D, B_h, B_S, alpha)), self.scalar(self.density_form(q, h, h, D, alpha)),
                self.scalar(self.density_form(q, S, h, D, alpha))), (D, B_h, B_S)

    def normal_part(self, v):
        """`max |v_i . x_i| / max |v_i|` over the nodes."""
        x = Function(self.V).interpolate(self.x).dat.data_ro
        comm = self.mesh.comm
        values = v.dat.data_ro
        largest = [max(comm.allgather(float(np.abs(a).max()) if a.size else 0.0)) for a in (np.sum(values * x, axis=1), values)]
        return largest[0] / largest[1]

    def random_state(self, seed=0):
        """A rough tangential velocity (or momentum) of size 1 with h and S around 1."""
        rng = np.random.default_rng(seed + 100 * self.mesh.comm.rank)
        v, h, S = Function(self.V), Function(self.Q), Function(self.Q)
        x = Function(self.V).interpolate(self.x).dat.data_ro
        noise = rng.normal(size=x.shape)
        v.dat.data[...] = noise - x * (np.sum(noise * x, axis=1) / np.sum(x * x, axis=1))[:, None]
        for a in (h, S):
            a.dat.data[...] = 1 + 0.3 * rng.uniform(-1, 1, size=a.dat.data_ro.shape)
        return v, h, S


def rates(errors):
    """Convergence rates between successive refinements."""
    return [round(float(np.log2(a / b)), 2) for a, b in zip(errors, errors[1:])]


# ------------------------------------------------------------------------------------------------ 1. the solver
def solver_part(report):
    """The strategies of the constrained solve against each other, and against the mixed-space solve."""
    for kind, sphere, degree, lumped, expected in (('H1', 'cubed', 3, True, 'diagonal'), ('H1', 'cubed', 2, False, 'factor'),
                                                   ('H1', 'icosahedral', 2, False, 'factor'), ('LP', 'cubed', 1, False, 'cellwise'),
                                                   ('LP', 'cubed', 2, False, 'cellwise'), ('LP', 'icosahedral', 2, False, 'cellwise')):
        model = Model(kind, sphere, 1, degree, lumped=lumped)
        cheap, factored = model.velocity_solver, TangentSolver(model.velocity_mass, model.V, 'factor')
        rng = np.random.default_rng(7 + model.mesh.comm.rank)
        vectors = [cheap.matrix.createVecLeft() for _ in range(6)]
        a, b, x, y, z, w = vectors
        for vector in (a, b):
            vector.setArray(rng.normal(size=vector.getLocalSize()))
        cheap.apply(a, x), factored.apply(a, y), cheap.apply(b, z)
        symmetry = abs(x.dot(b) - z.dot(a)) / (x.norm() * b.norm())
        # the residual, seen by tangential test functions, vanishes
        cheap.matrix.mult(x, w)
        w.axpy(-1.0, a)
        residual = cheap.T.createVecRight()
        cheap.T.multTranspose(w, residual)
        size = x.norm()
        y.axpy(-1.0, x)
        solution = Function(model.V)
        with solution.dat.vec_wo as vector:
            x.copy(vector)
        result = {'strategy': cheap.kind, 'against the factorization': y.norm() / size, 'asymmetry': symmetry,
                  'residual': residual.norm() / a.norm(), 'normal part': model.normal_part(solution)}
        # a mixed space with two densities, as in the models
        mixed = MixedFunctionSpace([model.V, model.Q, model.Q])
        form = sum((inner(s, t) * model.dx for s, t in zip(TestFunctions(mixed)[1:], TrialFunctions(mixed)[1:])),
                   inner(TestFunctions(mixed)[0], TrialFunctions(mixed)[0]) * model.dx)
        monolithic = TangentSolver(form, model.V, 'factor')
        rhs = Function(mixed)
        parts = [Function(model.V).interpolate(as_vector([1 + model.x[1], model.x[0] * model.x[2], 0.3])), Function(model.Q).interpolate(model.x[2])]
        tests = TestFunctions(mixed)
        together = monolithic.solve(inner(tests[0], parts[0]) * model.dx + tests[1] * parts[1] * model.dx + tests[2] * parts[1] * model.dx)
        alone = model.vector(inner(TestFunction(model.V), parts[0]) * model.dx)
        rhs.subfunctions[0].assign(alone)
        rhs.subfunctions[1].assign(parts[1])
        rhs.subfunctions[2].assign(parts[1])
        rhs.assign(rhs - together)
        with rhs.dat.vec_ro as difference, together.dat.vec_ro as total:
            result['mixed space against the fields alone'] = difference.norm() / total.norm()
        report(f'solver, {kind}, {sphere}, degree {degree}' + (', lumped' if lumped else ''), result,
               result['strategy'] == expected and max(v for k, v in result.items() if k != 'strategy') < 1e-11)


# ------------------------------------------------------------------------------------------------ 2. structure
def structure_part(report):
    """Energy, mass and tangency for random states, and over some time steps."""
    for kind, sphere, degree, lumped in (('H1', 'cubed', 3, True), ('H1', 'cubed', 2, False), ('H1', 'icosahedral', 2, False),
                                         ('LP', 'cubed', 1, False), ('LP', 'cubed', 2, False), ('LP', 'icosahedral', 1, False),
                                         ('LP', 'icosahedral', 2, False)):
        model = Model(kind, sphere, 1, degree, lumped=lumped)
        (dv, dh, dS_), (D, B_h, B_S) = model.tendency(*model.random_state(), alpha=1.0)
        parts = [assemble(form * model.dx) for form in (inner(D, dv), B_h * dh, B_S * dS_)]
        masses = [abs(assemble(a * model.dx)) / assemble(abs(a) * model.dx) for a in (dh, dS_)]
        result = {'energy': abs(sum(parts)) / sum(map(abs, parts)), 'mass': max(masses), 'normal part': model.normal_part(dv)}
        report(f'structure, {kind}, {sphere}, degree {degree}' + (', lumped' if lumped else ''), result, max(result.values()) < 1e-11)
    for kind, sphere, degree, lumped in (('H1', 'cubed', 3, True), ('LP', 'icosahedral', 1, False)):
        for constrained in (True, False):
            # with lumping the quadrature points are the nodes, so P(x) in the forms of the H1 dynamics already is the nodal projection: the
            # control of H1 leaves out both
            model = Model(kind, sphere, 1, degree, lumped=lumped, constrained=constrained, project=constrained or kind == 'LP')
            y = initial_state(model)
            energy = [total_energy(model, *y)]
            dt = 0.01
            for _ in range(50):
                k1 = model.tendency(*y)[0]
                k2 = model.tendency(*shifted(y, k1, dt / 2))[0]
                k3 = model.tendency(*shifted(y, k2, dt / 2))[0]
                k4 = model.tendency(*shifted(y, k3, dt))[0]
                for a, b, c, d, e in zip(y, k1, k2, k3, k4):
                    a.assign(a + dt / 6 * (b + 2 * c + 2 * d + e))
            energy.append(total_energy(model, *y))
            result = {'energy change': energy[1] / energy[0] - 1, 'normal part': model.normal_part(y[0])}
            report(f'50 steps, {kind}, {sphere}, degree {degree}, ' + ('constrained' if constrained else 'not constrained (control)'), result,
                   result['normal part'] < 1e-12 and abs(result['energy change']) < 1e-7 if constrained else result['normal part'] > 1e-7)


def shifted(state, tendency, step):
    """`state + step * tendency` as new Functions."""
    return tuple(Function(a.function_space()).assign(a + step * b) for a, b in zip(state, tendency))


def total_energy(model, v, h, S):
    """The energy of a state."""
    kinetic = 0.5 * h * dot(v, v) if model.kind == 'H1' else 0.5 * dot(v, v) / h
    return assemble((kinetic + 0.5 * h * S) * model.dx)


# ------------------------------------------------------------------------------------------------ 3. convergence
def smooth_fields(mesh):
    """A sheared, divergent flow with variable depth and buoyancy, and its exact tendencies `(dv, dm, dh, dS)`.

    Only scalars are differentiated: vorticity and divergence are known in closed form, and `L_u(h u) = u div(h u) + h (zeta k x u + grad |u|^2)`.
    """
    X = SpatialCoordinate(mesh)
    r = sqrt(dot(X, X))
    s = X / r
    x, y, z = s[0], s[1], s[2]

    def tangential(g):
        """The tangential part on the exact sphere."""
        return g - dot(g, s) * s

    def surface_gradient(a):
        """The surface gradient on the unit sphere of a function of X / |X|."""
        return r * grad(a)
    u = 0.2 * (cross(s, tangential(as_vector([y * z, x * z, x * y]))) + 0.5 * tangential(as_vector([2 * x, -2 * y, 0 * z])))
    h = 1 + 0.2 * x * z + 0.1 * y
    S = h * (1 + 0.1 * y * z - 0.1 * x)
    zeta, divergence, f = -2.4 * x * y * z, -0.6 * (x ** 2 - y ** 2), 2 * z
    dh, dS_ = -(h * divergence + dot(u, surface_gradient(h))), -(S * divergence + dot(u, surface_gradient(S)))
    dv = (-(zeta + f) * cross(s, u) - 0.5 * surface_gradient(dot(u, u)) - 0.5 * surface_gradient(S) - 0.5 * S / h * surface_gradient(h))
    return (u, h, S), (dv, h * dv + u * dh, dh, dS_)


def initial_state(model):
    """The projected smooth fields: (v or m, h, S)."""
    (u, h, S), _ = smooth_fields(model.mesh)
    z, q = TestFunction(model.V), TestFunction(model.Q)
    velocity = u if model.kind == 'H1' else h * u
    return model.vector(inner(z, velocity) * model.dx), model.scalar(q * h * model.dx), model.scalar(q * S * model.dx)


def convergence_part(report):
    """Tendency errors for three refinements. LP is the gate: its order must be that of the velocity degree."""
    cases = [('H1', 'cubed', 2, {}), ('H1', 'cubed', 3, {'lumped': True}), ('H1', 'icosahedral', 2, {}), ('H1', 'icosahedral', 3, {}),
             ('LP', 'cubed', 1, {}), ('LP', 'cubed', 2, {}), ('LP', 'icosahedral', 1, {}), ('LP', 'icosahedral', 2, {}),
             ('LP', 'icosahedral', 3, {}), ('LP', 'icosahedral', 2, {'project': False}), ('LP', 'icosahedral', 3, {'project': False}),
             ('LP', 'icosahedral', 2, {'variant': 'equispaced'}), ('LP', 'icosahedral', 3, {'variant': 'equispaced'}),
             ('LP', 'icosahedral', 2, {'variant': 'equispaced', 'project': False}), ('LP', 'icosahedral', 3, {'variant': 'equispaced', 'project': False})]
    for kind, sphere, degree, options in cases:
        errors = []
        for refinement in ((2, 3, 4) if sphere == 'cubed' else (1, 2, 3)):
            model = Model(kind, sphere, refinement, degree, **options)
            tendencies, _ = model.tendency(*initial_state(model))
            _, (dv, dm, dh, dS_) = smooth_fields(model.mesh)
            exact = (dv if kind == 'H1' else dm, dh, dS_)
            errors.append([sqrt_(assemble(inner(a - b, a - b) * dx(degree=3 * degree + 4))) for a, b in zip(tendencies, exact)])
        columns = [[row[i] for row in errors] for i in range(3)]
        result = {name: {'errors': column, 'rates': rates(column)} for name, column in zip(('v' if kind == 'H1' else 'm', 'h', 'S'), columns)}
        # without P(x) the order is lost for equispaced nodes; Firedrake's DG nodes integrate the normal part of the test functions almost to zero
        unprojected, control = options.get('project') is False, options.get('project') is False and 'variant' in options
        last = [value['rates'][-1] for value in result.values()]
        passed = last[0] < degree - 0.5 if control else unprojected or min(last) > degree - 0.5
        label = ', '.join(['lumped'] * options.get('lumped', False) + ['equispaced nodes'] * ('variant' in options)
                          + ['without P(x)' + ' (control)' * control] * unprojected)
        report(f'convergence, {kind}, {sphere}, degree {degree}' + (', ' + label if label else ''), result, passed)


def sqrt_(value):
    """The square root as a float."""
    return float(np.sqrt(value))


# ------------------------------------------------------------------------------------------------ 4. viscosity
class TangentialForces(forms.ThermoviscousForces):
    """The strain of `P(x) v` in the cell's tangent plane, and plain differences of `P(x) v` between cells: both vanish for a rotation.

    Args:
        energy: FunctionalDerivatives of the energy (velocity, thermal).
        model: the Model.
    """

    def __init__(self, energy, model):
        """Store the geometry."""
        super().__init__(energy, model.n)
        self.model, self.projection = model, ufl.Identity(3) - ufl.outer(model.k, model.k)

    def _strain(self, v):
        """`P_h sym(grad P(x) v) P_h`."""
        return self.projection * ufl.sym(grad(self.model.P(v))) * self.projection

    def _jump(self, v, side):
        """The difference to the neighbour's value, in the tangent plane of this side's cell."""
        w = self.model.P(v)
        return dot(self.projection(side), w(side) - w(OTHER[side]))

    def strain(self, F):
        """`D[F]`, energy projected."""
        own, ratio = None if F.velocity is None else self._strain(F.velocity), self.ratio(F)
        return own if ratio is None else forms._add(own, -ratio * self._strain(self.energy.velocity))

    def strain_jump(self, F, side='+'):
        """The jump of the strain channel seen from a side (None where the velocity is continuous)."""
        if self.model.kind == 'H1' and self.ratio(F) is None:
            return None
        jump, ratio = None if F.velocity is None else self._jump(F.velocity, side), self.ratio(F)
        if ratio is not None:
            jump = forms._add(jump, -avg(ratio) * self._jump(self.energy.velocity, side))
        return None if jump is None else ufl.sym(ufl.outer(jump, self.normal(side)))

    def shear(self, weight):
        """The shear channel."""
        return [forms.Channel('shear', weight, self.strain, self.strain_jump)]


def rotation(model):
    """`Omega x x_h`: the coordinate field is in the velocity space if mesh.degree is not above its degree."""
    return Function(model.V).interpolate(cross(as_vector(OMEGA), model.x))


def largest(form):
    """The largest entry of an assembled 1-form."""
    return float(np.abs(np.concatenate([np.ravel(part.dat.data_ro) for part in assemble(form).subfunctions])).max())


def dense(form):
    """The assembled 2-form as an array."""
    return np.array(assemble(form, mat_type='aij').petscmat.convert('dense').getDenseArray())


def viscosity_part(report):
    """The viscous bracket and the hyperviscosity, and rotation in both."""
    for kind, sphere, degree, mesh_degree in (('LP', 'cubed', 1, 1), ('LP', 'cubed', 2, 2), ('LP', 'icosahedral', 1, 1), ('LP', 'icosahedral', 2, 2),
                                              ('H1', 'cubed', 2, 2), ('H1', 'cubed', 3, 3), ('H1', 'icosahedral', 2, 2), ('LP', 'cubed', 1, 2)):
        model = Model(kind, sphere, 1 if sphere == 'cubed' else 0, degree, mesh_degree)
        measures = bracket_measures(model.mesh, degree if kind == 'H1' else degree + 1)
        rng = np.random.default_rng(3)
        weight, B_S, dSdS = (Function(model.Q) for _ in range(3))
        for field, center, width in ((weight, 1.0, 0.5), (B_S, 0.5, 0.1), (dSdS, 1.0, 0.3)):
            field.dat.data[...] = center + width * rng.uniform(-1, 1, size=field.dat.data_ro.shape)
        z, phi = TestFunction(model.V), TestFunction(model.Q)
        # the viscosity times depth and temperature must be positive at every quadrature point. A random polynomial of degree 2 that is
        # positive at the nodes is not: it is negative at some cell corners
        weight = 0.5 + 0.5 * weight ** 2

        def bracket(F, G, velocity, penalty=1.0):
            """`(F, G)_h` of the shear channel for energy derivatives (velocity, B_S)."""
            forces = TangentialForces(FunctionalDerivatives(velocity, B_S), model)
            return dissipative_form(forces.shear(2 * weight), F, G, measures, penalty)
        rough, rotating, entropy = model.random_state()[0], rotation(model), FunctionalDerivatives(None, dSdS)
        size = largest(bracket(FunctionalDerivatives(z), entropy, rough)), largest(bracket(FunctionalDerivatives(None, phi), entropy, rough))
        result = {'force of rotation': largest(bracket(FunctionalDerivatives(z), entropy, rotating)) / size[0],
                  'heating of rotation': largest(bracket(FunctionalDerivatives(None, phi), entropy, rotating)) / size[1]}
        space = MixedFunctionSpace([model.V, model.Q])
        first, second = (FunctionalDerivatives(*split(f)) for f in (TestFunction(space), TrialFunction(space)))
        A = dense(bracket(first, second, rough))
        energy = np.concatenate([np.ravel(rough.dat.data_ro), B_S.dat.data_ro])
        eigenvalues = np.linalg.eigvalsh((A + A.T) / 2)
        T = np.array(tangent_matrix(model.V, model.V).convert('dense').getDenseArray())
        velocity = FunctionalDerivatives(z), FunctionalDerivatives(TrialFunction(model.V))
        shear = T.T @ dense(bracket(*velocity, rough)) @ T
        control = T.T @ dense(bracket(*velocity, rough, penalty=0.05)) @ T if kind == 'LP' else -np.eye(2)
        values = np.linalg.eigvalsh((shear + shear.T) / 2)
        low = np.linalg.eigvalsh((control + control.T) / 2)
        result.update({'asymmetry': float(np.abs(A - A.T).max() / np.abs(A).max()),
                       'energy': float(np.abs(A @ energy).max() / np.abs(A).max() / np.abs(energy).max()),
                       'smallest / largest eigenvalue': float(eigenvalues[0] / eigenvalues[-1]),
                       'zero eigenvalues, velocity block': int((np.abs(values) < 1e-10 * values[-1]).sum())})
        if kind == 'LP':
            result['smallest / largest, penalty 0.05'] = float(low[0] / low[-1])
        structure = max(result['asymmetry'], result['energy'], -result['smallest / largest eigenvalue']) < 1e-11
        if mesh_degree > degree:
            # the control of section 4 of the plan: x_h is then not in the velocity space
            passed = structure and result['force of rotation'] > 1e-6
        else:
            passed = (structure and max(result['force of rotation'], result['heating of rotation']) < 1e-11
                      and result['zero eigenvalues, velocity block'] == 3 and (kind == 'H1' or low[0] < -1e-6 * low[-1]))
        report(f'viscous bracket, {kind}, {sphere}, degree {degree}, mesh degree {mesh_degree}' + (' (control)' if mesh_degree > degree else ''), result, passed)
    hyperviscosity(report)
    velocity_solves(report)


def hyperviscosity_form(model, v, z):
    """`a_0(v, z)`: twice the product of the trace-free strains of `P(x) v` and `P(x) z`."""
    K = ufl.Identity(3) - ufl.outer(model.k, model.k)

    def strain(w):
        """The trace-free strain in the cell's tangent plane."""
        D = K * ufl.sym(grad(model.P(w))) * K
        return D - 0.5 * ufl.tr(D) * K
    return 2 * inner(strain(v), strain(z)) * model.dx


def hyperviscosity(report):
    """The biharmonic tendency of a rotation for `a_0` and for today's componentwise form, and the decay of a smooth eigenfunction."""
    for sphere, degree, lumped in (('cubed', 3, True), ('cubed', 2, False), ('icosahedral', 2, False)):
        errors = []
        for refinement in ((1, 2, 3) if sphere == 'cubed' else (0, 1, 2)):
            model = Model('H1', sphere, refinement, degree, lumped=lumped)
            z = TestFunction(model.V)
            today = lambda v: inner(grad(v), grad(z)) * model.dx  # noqa: E731

            def tendency(v, form):
                """`-M^-1 a M^-1 a v`."""
                Q = model.vector(-form(v))
                return model.vector(form(Q))
            new = lambda v: hyperviscosity_form(model, v, z)  # noqa: E731
            if refinement == (1 if sphere == 'cubed' else 0):
                norm = lambda v: sqrt_(assemble(inner(v, v) * model.dx))  # noqa: E731
                R, rough = rotation(model), model.random_state()[0]
                damping = lambda form: -assemble(inner(R, tendency(R, form)) * model.dx) / norm(R) ** 2  # noqa: E731
                result = {'damping rate of rotation': damping(new), 'today': damping(today),
                          'tendency of rotation / of a rough flow': norm(tendency(R, new)) / norm(tendency(rough, new)),
                          'change of the angular momentum of a rough flow': abs(assemble(inner(R, tendency(rough, new)) * model.dx))
                          / norm(R) / norm(tendency(rough, new))}
            # u of smooth_fields: both parts have the eigenvalue l (l + 1) - 2 = 10 for psi = xyz (l = 3) and 4 for chi (l = 2)
            (u, _, _), _ = smooth_fields(model.mesh)
            v = model.vector(inner(z, u) * model.dx)
            exact = 0.04 * (10 * 12 * 4 * np.pi / 105 + 4 * 6 * 0.25 * 16 * np.pi / 15)
            errors.append(abs(assemble(hyperviscosity_form(model, v, v)) / exact - 1))
        result['error of the smooth dissipation'], result['rates'] = errors, rates(errors)
        report(f'hyperviscosity, {sphere}, degree {degree}' + (', lumped' if lumped else ''), result,
               abs(result['tendency of rotation / of a rough flow']) < 1e-10 and result['today'] > 1
               and result['change of the angular momentum of a rough flow'] < 1e-10 and result['rates'][-1] > 1.5)


def velocity_solves(report):
    """LP: the initial momentum for which u is exactly the given velocity. H1: the bracket tested with z through `(h z, P) = B(z)`."""
    for sphere in ('cubed', 'icosahedral'):
        model = Model('LP', sphere, 1, 1)
        h, z, R = model.random_state()[1], TestFunction(model.V), rotation(model)
        weighted = TangentSolver(inner(z, TrialFunction(model.V)) / h * model.dx, model.V)
        errors = []
        for m in (model.vector(inner(z, h * R) * model.dx), weighted.solve(inner(z, R) * model.dx)):
            u = model.vector(inner(z, m / h) * model.dx)
            errors.append(float(np.abs(u.dat.data_ro - R.dat.data_ro).max()))
        report(f'initial momentum of LP, {sphere}', {'strategy': weighted.kind, 'error of u for m = P(h v)': errors[0], 'for (z, m/h) = (z, v)': errors[1]},
               errors[1] < 1e-12 < errors[0])
    for sphere, degree, lumped in (('cubed', 3, True), ('icosahedral', 2, False)):
        model = Model('H1', sphere, 1, degree, lumped=lumped)
        v, h, _ = model.random_state()
        z = TestFunction(model.V)
        weighted = TangentSolver(h * inner(z, TrialFunction(model.V)) * model.dx, model.V)
        K = ufl.Identity(3) - ufl.outer(model.k, model.k)
        strain = lambda w: K * ufl.sym(grad(model.P(w))) * K  # noqa: E731
        friction = lambda w, t: -2 * h * inner(strain(w), strain(t)) * model.dx  # noqa: E731
        F, P, R = model.vector(inner(z, h * v) * model.dx), weighted.solve(friction(v, z)), rotation(model)
        work = assemble(inner(F, P) * model.dx), assemble(friction(v, v))
        result = {'strategy': weighted.kind, 'work (F, P) against B(v)': abs(work[0] / work[1] - 1),
                  'tendency of rotation / of a rough flow': float(np.abs(weighted.solve(friction(R, z)).dat.data_ro).max() / np.abs(P.dat.data_ro).max())}
        report(f'viscous velocity solve of H1, {sphere}', result, max(v for k, v in result.items() if k != 'strategy') < 1e-10)


# ------------------------------------------------------------------------------------------------ 5. cost
def cost_part(report):
    """Assembly times of the velocity form and its adjoint and second-order form, and the time of one solve."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from spike_viscous import timed
    for kind, sphere, degree, lumped in (('LP', 'cubed', 1, False), ('LP', 'icosahedral', 1, False), ('H1', 'cubed', 3, True)):
        for project in (False, True):
            model = Model(kind, sphere, 4 if sphere == 'cubed' else 3, degree, lumped=lumped, project=project)
            space = MixedFunctionSpace([model.V, model.Q, model.Q, model.V, model.Q, model.Q])
            state, adjoint_state, direction, test = Function(space), Function(space), Function(space), TestFunction(space)
            v, h, S = initial_state(model)
            for part, field in zip(state.subfunctions, (v, h, S) + model.derivatives(v, h, S)):
                part.assign(field)
            rng = np.random.default_rng(6)
            for function in (adjoint_state, direction):
                for part in function.subfunctions:
                    part.dat.data[...] = rng.normal(size=part.dat.data_ro.shape)
            form = lambda f: model.velocity_form(split(f)[0], *split(state), alpha=Constant(1.0))  # noqa: E731
            adjoint = derivative(form(adjoint_state), state, test)
            result = {'cells': model.mesh.num_cells(), 'forward': timed(form(test)), 'adjoint': timed(adjoint),
                      'second order': timed(derivative(adjoint, state, direction))}
            if project:
                result['solve [ms]'] = solve_times(model)
            report(f'cost, {kind}, {sphere}, degree {degree}, ' + ('with' if project else 'without') + ' P(x)', result, True)


def solve_times(model, repeats=50):
    """Milliseconds of one constrained and one unconstrained solve."""
    rhs = assemble(inner(TestFunction(model.V), as_vector([model.x[1], 1.0, model.x[2]])) * model.dx)
    free, x = MassSolver(model.velocity_mass, {'ksp_type': 'preonly', 'pc_type': 'lu'}), Function(model.V)
    times = {}
    for name, solve in (('constrained', lambda: model.velocity_solver.solve(rhs)), ('unconstrained', lambda: free.solve(x, rhs))):
        solve()
        start = time.perf_counter()
        for _ in range(repeats):
            solve()
        times[name] = round(1e3 * (time.perf_counter() - start) / repeats, 3)
    times['strategies'] = [model.velocity_solver.kind, free.method]
    return times


PARTS = {'solver': solver_part, 'structure': structure_part, 'convergence': convergence_part, 'viscosity': viscosity_part, 'cost': cost_part}


def main():
    """Run the chosen parts, print and store the results; exit with 1 if a check failed."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--part', nargs='+', default=['solver', 'structure', 'convergence', 'viscosity'], choices=list(PARTS))
    parser.add_argument('--output', default='results_h1_lp.json')
    args = parser.parse_args()
    results, failed, rank = {}, [], PETSc.COMM_WORLD.getRank()

    def report(key, value, passed):
        """Store and print one result."""
        results[key] = dict(value, passed=bool(passed))
        if not passed:
            failed.append(key)
        if rank == 0:
            print('ok  ' if passed else 'FAIL', key, json.dumps(value), flush=True)
            with open(args.output, 'w') as handle:
                json.dump(results, handle, indent=1)
    for part in args.part:
        PARTS[part](report)
    if rank == 0:
        print(f'{len(results) - len(failed)} of {len(results)} passed', failed, flush=True)
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
