"""Velocities with three Cartesian components that stay tangential to a sphere (the H1 and LP models on immersed surfaces).

The velocity of the H1 model (CG) and the momentum of the LP model (DG) are vector fields with one value per Cartesian direction at every node. On
a sphere immersed in 3D they must be tangential. Tangential forces alone do not keep them so: every cell of a polynomial mesh has its own tangent plane, and a
mass solve mixes the cells. So they are constrained to

    V_T = {v : v_i . x_i = 0 at every node x_i},

with the normal ``x/|x|`` of the sphere itself, which all cells at a node share. Every mass solve M v = b for such a field becomes

    v = T (T^T M T)^{-1} T^T b,

where the columns of T are two orthonormal tangent vectors per node. The solution is the Galerkin one in V_T, does not depend on the choice of the tangent
vectors, and the solution operator is symmetric, so the adjoint, tangent-linear and second-order adjoint solves use the same one.

- TangencyConstraint describes the constrained fields of a (mixed) space: the matrix T, and the nodal projection ``I - x x^T/|x|^2`` on
  values and right-hand sides. dimswe.assembly.MassSolver and AffineSolver take it like the homogeneous boundary conditions of walls.
- surface_gradient, surface_divergence, surface_curl and surface_strain differentiate such fields. UFL's own div is wrong for them, since it differentiates the
  position x in tangential(v) in all three directions.
- tangential(v) is the same projection as a UFL expression, at every point. A field of V_T is tangential at the nodes only; between them it has a
  small normal part, which costs accuracy where the integrand has a normal part of its own (plans/embedded-manifolds-h1-lp-plan.md, section 2.1).
"""
import numpy as np

from .differential_forms import immersed_domain
from .firedrake_compat import field_index_sets
from .numpy_helpers import component_dats, write_owned_values
from .ufl_helpers import curl2D

#: the relative variation of ``|x|`` over the coordinate nodes up to which a mesh counts as a sphere around the origin
SPHERE_RTOL = 1e-8


def tangential(v):
    """The part of a vector field tangential to the sphere through each point, as a UFL expression (v itself on a flat mesh).

    This is ``v - x (x . v)/|x|^2`` with the position x.

    Args:
        v: a UFL vector expression that lives on a mesh (a Function, a test function, ...).
    """
    from firedrake import SpatialCoordinate, dot
    domain = immersed_domain(v)
    if domain is None:
        return v
    x = SpatialCoordinate(domain)
    return v - x * (dot(x, v) / dot(x, x))


def surface_gradient(w):
    """The gradient of a vector field times the projection onto the plane of the cell (grad w on a flat mesh).

    ``dot(surface_gradient(w), u)`` is the derivative of w along the tangential part of u. For tangential(v) this is not ``dot(grad(w), u)``, because UFL
    differentiates the position x in all three directions.

    Args:
        w: a UFL vector expression, which may contain tangential(v).
    """
    from firedrake import CellNormal, Identity, dot, grad, outer
    domain = immersed_domain(w)
    if domain is None:
        return grad(w)
    k = CellNormal(domain)
    return dot(grad(w), Identity(3) - outer(k, k))


def surface_divergence(w):
    """The divergence in each cell of the part of a vector field tangential to the cell (div w on a flat mesh).

    With the cell normal k this is ``tr((I - k k^T) grad w) - (w . k) div k``. The first term alone obeys the divergence theorem in a curved cell only up to
    the normal part of w, which is not zero for tangential(v), because k is not exactly ``x/|x|``.

    Args:
        w: a UFL vector expression, which may contain tangential(v).
    """
    from firedrake import CellNormal, Identity, div, dot, grad, inner, outer
    domain = immersed_domain(w)
    if domain is None:
        return div(w)
    k = CellNormal(domain)
    projection = Identity(3) - outer(k, k)
    return inner(grad(w), projection) - dot(w, k) * inner(grad(k), projection)


def surface_curl(w):
    """The scalar curl of a vector field about the cell normal (``curl2D`` on a flat mesh).

    This is ``k . curl w``. Only derivatives along the cell enter, so it needs no projection. Unlike ``differential_forms._curl2d`` it may be applied to tangential(v).

    Args:
        w: a UFL vector expression.
    """
    from firedrake import CellNormal, as_vector, dot, grad
    domain = immersed_domain(w)
    if domain is None:
        return curl2D(w)
    G = grad(w)
    return dot(CellNormal(domain), as_vector([G[2, 1] - G[1, 2], G[0, 2] - G[2, 0], G[1, 0] - G[0, 1]]))


def surface_strain(v):
    """The strain rate of tangential(v) in the plane of the cell, ``K sym(grad v) K`` with ``K = I - k k^T`` (on a surface only).

    It is zero at every point for a solid-body rotation, whose gradient is antisymmetric, if the rotation lies in the space of v: if the
    coordinate degree of the mesh is not above the degree of v.

    Args:
        v: a UFL vector expression on an immersed surface.
    """
    from firedrake import CellNormal, Identity, dot, grad, outer, sym
    k = CellNormal(immersed_domain(v))
    projection = Identity(3) - outer(k, k)
    return dot(projection, dot(sym(grad(tangential(v))), projection))


def is_origin_sphere(mesh):
    """Whether all coordinate nodes of a mesh have the same distance from the origin (collective)."""
    coordinates = mesh.coordinates.dat.data_ro.reshape(mesh.coordinates.dat.data_ro.shape[0], -1)
    radii = np.linalg.norm(coordinates, axis=1)
    smallest = min(mesh.comm.allgather(float(radii.min()) if radii.size else np.inf))
    largest = max(mesh.comm.allgather(float(radii.max()) if radii.size else 0.0))
    return smallest > 0.0 and largest - smallest <= SPHERE_RTOL * largest


def tangent_vectors(normals):
    """Two orthonormal vectors orthogonal to each normal.

    Args:
        normals: (n, 3) array of unit vectors.

    Returns:
        (n, 3, 2) array; the columns of each block are the tangent vectors.
    """
    # start from the coordinate axis farthest from the normal
    first = np.cross(normals, np.eye(3)[np.argmin(np.abs(normals), axis=1)])
    first /= np.linalg.norm(first, axis=1)[:, None]
    return np.stack([first, np.cross(normals, first)], axis=2)


class TangencyConstraint:
    """The fields of a (mixed) function space whose nodal values are tangential to a sphere around the origin.

    Args:
        space: a FunctionSpace, VectorFunctionSpace or MixedFunctionSpace on the sphere.
        fields: the indices of the constrained fields, each a vector field with 3 values per node.

    Raises:
        ValueError: the mesh is not a sphere around the origin, or a field does not have 3 values per node.
    """

    def __init__(self, space, fields=(0,)):
        """Find the unit normals at the nodes of the constrained fields."""
        from firedrake import Function, SpatialCoordinate
        fields, probe = tuple(fields), Function(space)
        # the mesh of a field: on Firedrake main that of a mixed space is a sequence of meshes
        mesh = probe.subfunctions[fields[0]].function_space().mesh()
        if not is_origin_sphere(mesh):
            raise ValueError("a velocity can only be kept tangential on spheres around the origin (all coordinate nodes at one distance)")
        # identifies the constraint in the key of a shared mass solver; the space is kept alive with it, so the id stays unique
        self.space, self.key = space, (id(space), fields)
        self.comm = mesh.comm
        # per field: the unit normals at its owned nodes, or the number of its owned values if it is not constrained
        self.normals, self.sizes = [], []
        for index, part in enumerate(probe.subfunctions):
            self.sizes.append(part.dat.data_ro.size)
            if index not in fields:
                self.normals.append(None)
                continue
            if part.dat.data_ro.ndim != 2 or part.dat.data_ro.shape[1] != 3:
                raise ValueError("a tangential field needs 3 values per node, got the shape " + str(part.dat.data_ro.shape[1:]))
            part.interpolate(SpatialCoordinate(mesh))
            positions = np.array(part.dat.data_ro)
            self.normals.append(positions / np.linalg.norm(positions, axis=1)[:, None])
        # the rows of the fields in a matrix on the space, relative to this rank's first row
        with probe.dat.vec_ro as vector:
            start = vector.getOwnershipRange()[0]
        self.rows = [index_set.getIndices() - start for index_set in field_index_sets(space)] if len(self.sizes) > 1 else [np.arange(self.sizes[0])]
        self._basis = None

    def field(self, index):
        """The constraint of one field alone, for its diagonal block of a matrix, or None if it is not constrained."""
        if self.normals[index] is None:
            return None
        part = object.__new__(TangencyConstraint)
        part.space, part.comm, part.key, part._basis = None, self.comm, self.key + (index,), None
        part.normals, part.sizes, part.rows = [self.normals[index]], [self.sizes[index]], [np.arange(self.sizes[index])]
        return part

    def basis(self):
        """The matrix T (PETSc AIJ): two orthonormal tangent vectors per constrained node, the identity on the other fields."""
        if self._basis is not None:
            return self._basis
        from firedrake.petsc import PETSc
        rows, columns, values, ncolumns = [], [], [], 0
        for normals, size, field_rows in zip(self.normals, self.sizes, self.rows):
            if normals is None:
                rows.append(field_rows)
                columns.append(ncolumns + np.arange(size))
                values.append(np.ones(size))
                ncolumns += size
            else:
                nodes = normals.shape[0]
                rows.append(np.repeat(field_rows, 2))
                pairs = ncolumns + 2 * np.arange(nodes)[:, None] + np.arange(2)
                columns.append(np.repeat(pairs[:, None, :], 3, axis=1).ravel())
                values.append(tangent_vectors(normals).ravel())
                ncolumns += 2 * nodes
        rows, columns, values = (np.concatenate(parts) for parts in (rows, columns, values))
        order = np.argsort(rows, kind='stable')
        nrows = sum(self.sizes)
        pointers = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=nrows))])
        offset = self.comm.exscan(ncolumns) or 0
        self._basis = PETSc.Mat().createAIJ(((nrows, None), (ncolumns, None)), comm=self.comm, csr=(
            pointers.astype(PETSc.IntType), (offset + columns[order]).astype(PETSc.IntType), values[order]))
        return self._basis

    def reduce(self, matrix):
        """T^T A T for a PETSc matrix A on the space."""
        return matrix.ptap(self.basis())

    def project(self, func):
        """Remove the normal part of the nodal values of the constrained fields, in place.

        Args:
            func: a Function or Cofunction on the space. The nodal projection is symmetric, so it acts alike on both.
        """
        for dat, normals in zip(component_dats(func), self.normals):
            if normals is not None:
                values = np.array(dat.data_ro)
                write_owned_values(dat, values - normals * np.sum(values * normals, axis=1)[:, None])

    def project_flat(self, flat):
        """project for a rank-local flattened array (numpy_helpers.create_flattened_numpy_arr_from_mixed_function); returns a new array."""
        result, offset = np.array(flat, dtype=float), 0
        for size, normals in zip(self.sizes, self.normals):
            if normals is not None:
                values = result[offset:offset + size].reshape(-1, 3)
                values -= normals * np.sum(values * normals, axis=1)[:, None]
            offset += size
        return result

    def normal_part(self, func):
        """The largest normal part of the nodal values of the constrained fields, relative to their largest value (collective; 0 for zero fields)."""
        normal = size = 0.0
        for dat, normals in zip(component_dats(func), self.normals):
            if normals is not None and normals.size:
                values = dat.data_ro
                normal = max(normal, float(np.abs(np.sum(values * normals, axis=1)).max()))
                size = max(size, float(np.abs(values).max()))
        normal, size = max(self.comm.allgather(normal)), max(self.comm.allgather(size))
        return normal / size if size > 0.0 else 0.0


class MomentumFromVelocity:
    """The momentum m of LP on a sphere for a given velocity: (z, m / h) = (z, v) for all tangential z, with the discrete depth h.

    The bracket transports with u = dH/dm, the projection of m / h. With this m it is the projection of v itself: a solid-body rotation if v is one and
    the mesh degree is not above that of the momentum. The projection of h v would give it only up to the discretization error.
    The operator depends on h, so it is set up again for every depth (its inverse is cellwise and cheap).

    Args:
        tangency: the TangencyConstraint of the momentum's own space.
        dx: the model's cell measure, that of the equation for u.
    """

    def __init__(self, tangency, dx):
        self.tangency, self.dx = tangency, dx

    def solve(self, target, expression, h, known=()):
        """Write the tangential m with (z, m / h) = (z, expression) + sum of (z, e) over known.

        Args:
            target: the Function m.
            expression: a UFL vector expression, the velocity or a derivative of it, or None for zero.
            h: the depth Function.
            known: more UFL vector expressions for the right-hand side, of discrete fields (the derivatives of m / h with respect to h).
        """
        from firedrake import TestFunction, TrialFunction, assemble, inner
        from .assembly import MassSolver
        space = target.function_space()
        z = TestFunction(space)
        terms = ([] if expression is None else [expression]) + list(known)
        if not terms:
            target.assign(0)
            return target
        operator = MassSolver(inner(z, TrialFunction(space) / h) * self.dx, {'ksp_type': 'preonly', 'pc_type': 'lu'}, options_prefix='initial-momentum',
                              tangency=self.tangency)
        rhs = inner(z, terms[0]) * self.dx
        for term in terms[1:]:
            rhs = rhs + inner(z, term) * self.dx
        operator.solve(target, assemble(rhs))
        return target
