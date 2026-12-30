"""The strain rate and its facet jumps on immersed surfaces, without friction for solid-body rotation on spheres
(plans/embedded-manifolds-plan.md, section 3).

**Tangential strain.** In a cell with the normal ``k`` the strain rate is ``D(v) = P sym(∇v) P``, ``P = I − k kᵀ``. Neighbouring cells have
different tangent planes, so the neighbour's velocity is turned about the common edge before it is subtracted. Seen from side s, with o the
other side,

    J_s(v) = v_s − v_o + (v_o·n_o)(n_s + n_o),

which is ``v_s − v_o`` for ``n_o = −n_s``.

**Solid-body rotation.** ``Ω × x`` has no strain on the sphere, but on a mesh neither ``D`` nor the jumps of its discrete version vanish. Both
are therefore measured relative to the local rotation of the flow. With the discrete rotations ``R_i`` (the projections of ``e_i × x`` into the velocity space)

    w[v] = (x × v)/|x|² + x (x·curl v)/(2|x|²),     W_ij = w_i[R_j],     c[v] = W⁻¹ w[v],

    strain:  D(v) − Σ_i c_i[v] D(R_i),               jump:  J_s(v) − Σ_i {c_i[v]} J_s(R_i).

``w`` is the angular velocity of the flow at a point, and ``c[R_j] = e_j`` exactly, so both vanish for every ``v = Σ ω_i R_i``. ``D(R_i)`` and ``J_s(R_i)`` are
discretization errors, so the correction does not lower the order of convergence. It is pointwise and linear in ``v``, which is all that energy conservation
and the sign of the entropy production need (dimswe.dissipative_forms). As the test function ``R_i`` has no strain either, viscosity conserves
the discrete angular momentum ``∫ h v·R_i dx``.

SurfaceStrain needs UFL only; ``is_sphere`` and ``discrete_rotations`` use Firedrake.
"""
import numpy as np
import ufl

_OTHER = {'+': '-', '-': '+'}


class SurfaceStrain:
    """The strain rate of a tangential velocity on an immersed surface, and its jumps.

    Args:
        mesh: the surface mesh (its cells need orientations: they define the cell normal).
        normal: the facet normal.
        rotations: the discrete rotations ``R_1, R_2, R_3`` (discrete_rotations), or None: the plain strain, without the correction.
    """

    def __init__(self, mesh, normal, rotations=None):
        """Store the geometry and the rotations."""
        self.x, self.normal, self.rotations = ufl.SpatialCoordinate(mesh), normal, rotations
        self.cell_normal = ufl.CellNormal(mesh)
        self.projection = ufl.Identity(3) - ufl.outer(self.cell_normal, self.cell_normal)

    def rotation_rate(self, v):
        """``w[v]``: the angular velocity of the flow at a point, from the velocity and the vorticity there."""
        grad, x = ufl.grad(v), self.x
        curl = ufl.as_vector([grad[2, 1] - grad[1, 2], grad[0, 2] - grad[2, 0], grad[1, 0] - grad[0, 1]])
        return (ufl.cross(x, v) + 0.5 * x * ufl.dot(x, curl)) / ufl.dot(x, x)

    def rotation_coefficients(self, v):
        """``c[v] = W⁻¹ w[v]``, exactly ``ω`` for ``v = Σ ω_i R_i``."""
        columns = [self.rotation_rate(R) for R in self.rotations]
        W = ufl.as_matrix([[column[i] for column in columns] for i in range(3)])
        return ufl.dot(ufl.inv(W), self.rotation_rate(v))

    def _relative(self, operator, v, coefficients):
        """``operator(v) − Σ c_i operator(R_i)`` for a linear operator."""
        value = operator(v)
        for i, R in enumerate(self.rotations):
            value = value - coefficients[i] * operator(R)
        return value

    def strain(self, v):
        """The strain rate in a cell, a symmetric tangential 3 × 3 tensor."""
        def plain(w):
            """``sym ∇w`` (projected below)."""
            return ufl.sym(ufl.grad(w))
        strain = plain(v) if self.rotations is None else self._relative(plain, v, self.rotation_coefficients(v))
        return self.projection * strain * self.projection

    def jump(self, v, side):
        """The jump of the velocity seen from a side, a vector in the plane of that side's cell."""
        n, other = self.normal, _OTHER[side]

        def plain(w):
            """``J_s(w)``."""
            return w(side) - w(other) + ufl.dot(w(other), n(other)) * (n(side) + n(other))
        return plain(v) if self.rotations is None else self._relative(plain, v, ufl.avg(self.rotation_coefficients(v)))


def is_sphere(mesh, tolerance=1e-8):
    """True when the nodes of the mesh's coordinates lie on one sphere about the origin (a collective operation).

    Args:
        mesh: a surface mesh in 3D.
        tolerance: allowed relative spread of the radius.
    """
    from mpi4py import MPI
    radius = np.linalg.norm(mesh.coordinates.dat.data_ro.reshape(-1, 3), axis=1)
    smallest = mesh.comm.allreduce(radius.min() if radius.size else np.inf, op=MPI.MIN)
    largest = mesh.comm.allreduce(radius.max() if radius.size else 0.0, op=MPI.MAX)
    return bool(largest - smallest <= tolerance * largest)


def discrete_rotations(space):
    """The projections of ``e_i × x``, i = 1, 2, 3, into a velocity space, with the direct solve that also sets the initial velocity
    (MetriplecticDynamics.initial_projection_parameters). So an initial solid-body flow is a combination of them to round-off.

    Args:
        space: the H(div) space of a sphere.
    """
    from firedrake import Function
    from .variables import DIRECT_PROJECTION
    x = ufl.SpatialCoordinate(space.mesh())
    axes = [ufl.as_vector([float(i == j) for j in range(3)]) for i in range(3)]
    return [Function(space, name='rotation_' + str(i)).project(ufl.cross(axis, x), solver_parameters=DIRECT_PROJECTION)
            for i, axis in enumerate(axes)]
