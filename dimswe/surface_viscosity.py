"""The strain rate and its facet jumps on immersed surfaces, without friction for solid-body rotation on spheres
(plans/embedded-manifolds-plan.md, section 3).

**Tangential strain.** In a cell with the normal ``k`` the strain rate is ``D(v) = P sym(∇v) P``, ``P = I − k kᵀ``. Neighbouring cells have
different tangent planes, so the neighbour's velocity is turned about the common edge before it is subtracted. Seen from side s, with o the
other side::

    J_s(v) = v_s − v_o + (v_o·n_o)(n_s + n_o),

This is ``v_s − v_o`` for ``n_o = −n_s``.

**Solid-body rotation.** ``Ω × x`` has no strain on the sphere, but on a mesh neither ``D`` nor the jumps of its discrete version vanish. Both
are therefore measured relative to the local rotation of the flow. With the discrete rotations ``R_i`` (the projections of ``e_i × x`` into the velocity space)::

    w[v] = (x × v)/|x|² + x (x·curl v)/(2|x|²),     W_ij = w_i[R_j],     c[v] = W⁻¹ w[v],

    strain:  D(v) − Σ_i c_i[v] D(R_i),               jump:  J_s(v) − Σ_i {c_i[v]} J_s(R_i).

``w`` is the angular velocity of the flow at a point, and ``c[R_j] = e_j`` exactly, so both vanish for every ``v = Σ ω_i R_i``. ``D(R_i)`` and ``J_s(R_i)`` are
discretization errors, so the correction does not lower the order of convergence. It is pointwise and linear in ``v``, which is all that energy conservation
and the sign of the entropy production need (dimswe.dissipative_forms). As the test function ``R_i`` has no strain either, viscosity conserves
the discrete angular momentum ``∫ h v·R_i dx``.

**What is stored.** ``R_i``, ``W⁻¹`` and ``E_k = Σ_i (W⁻¹)_ik D(R_i)`` depend on the mesh only, and the corrections are ``Σ_k w_k[v] E_k`` for the strain and, for the jump,
``J_s`` of ``v`` less the rotation with the rate ``{c[v]}`` on both sides. They are kept at the nodes of a discontinuous space that are the points of the bracket's cell and facet rules
(dimswe.ml.point_spaces.NodalPointSpace), so nothing is lost there. In the forms they would make up more than half of all operations.

**H1 and LP.** Their velocities have three Cartesian components and are tangential at the nodes (dimswe.tangency), so they contain ``Ω × x`` itself, if the
degree of the mesh is not above theirs. ``P sym(∇(Ω × x)) P`` is zero at every point, and both cells see the same ``Ω × x`` on a facet, so nothing needs a correction:
CartesianStrain uses the strain of the tangential part of ``v`` and plain differences of it, which lie in one plane, that of the sphere.

SurfaceStrain needs UFL only; ``is_sphere``, ``discrete_rotations`` and ``rotation_fields`` use Firedrake.
"""
import dataclasses

import numpy as np
import ufl

_OTHER = {'+': '-', '-': '+'}


@dataclasses.dataclass(frozen=True)
class RotationFields:
    """The mesh-dependent fields of the correction for solid-body rotation (module docstring).

    Attributes:
        rotations: ``[R_1, R_2, R_3]`` in the velocity space.
        values: the matrix with the columns ``R_i``, at the nodes.
        inverse: ``W⁻¹`` at the nodes.
        strains: ``[E_1, E_2, E_3]`` at the nodes.
    """

    rotations: list
    values: object
    inverse: object
    strains: list


class SurfaceStrain:
    """The strain rate of a tangential velocity on an immersed surface, and its jumps.

    Args:
        mesh: the surface mesh (its cells need orientations: they define the cell normal).
        normal: the facet normal.
        fields: RotationFields of a sphere, or None: the plain strain, without the correction.
    """

    def __init__(self, mesh, normal, fields=None):
        """Store the geometry and the fields of the correction."""
        self.x, self.normal, self.fields = ufl.SpatialCoordinate(mesh), normal, fields
        self.cell_normal = ufl.CellNormal(mesh)
        self.projection = ufl.Identity(3) - ufl.outer(self.cell_normal, self.cell_normal)

    def rotation_rate(self, v):
        """``w[v]``: the angular velocity of the flow at a point, from the velocity and the vorticity there."""
        grad, x = ufl.grad(v), self.x
        curl = ufl.as_vector([grad[2, 1] - grad[1, 2], grad[0, 2] - grad[2, 0], grad[1, 0] - grad[0, 1]])
        return (ufl.cross(x, v) + 0.5 * x * ufl.dot(x, curl)) / ufl.dot(x, x)

    def plain_strain(self, v):
        """``P sym(∇v) P``."""
        return self.projection * ufl.sym(ufl.grad(v)) * self.projection

    def strain(self, v):
        """The strain rate in a cell, a symmetric tangential 3 × 3 tensor."""
        strain = self.plain_strain(v)
        if self.fields is not None:
            rate = self.rotation_rate(v)
            for k, E in enumerate(self.fields.strains):
                strain = strain - rate[k] * E
        return strain

    def jump(self, v, side):
        """The jump of the velocity seen from a side, a vector in the plane of that side's cell."""
        n, other = self.normal, _OTHER[side]
        own, neighbour = v(side), v(other)
        if self.fields is not None:
            # both relative to the solid-body rotation with the mean of the two local rates
            rate = ufl.avg(ufl.dot(self.fields.inverse, self.rotation_rate(v)))
            own, neighbour = own - ufl.dot(self.fields.values(side), rate), neighbour - ufl.dot(self.fields.values(other), rate)
        return own - neighbour + ufl.dot(neighbour, n(other)) * (n(side) + n(other))


class CartesianStrain(SurfaceStrain):
    """The strain rate and the jumps of a velocity with Cartesian components on a sphere (H1 and LP; module docstring).

    Args:
        mesh, normal: as SurfaceStrain.
    """

    def __init__(self, mesh, normal):
        """Without the fields of a correction."""
        super().__init__(mesh, normal)

    def strain(self, v):
        """The strain rate of the tangential part of v in the plane of the cell."""
        from .tangency import surface_strain
        return surface_strain(v)

    def jump(self, v, side):
        """The difference of the tangential parts of v, seen from a side."""
        from .tangency import tangential
        w = tangential(v)
        return w(side) - w(_OTHER[side])


def velocity_strain(formulation, space, normal, degree, viscous, parameters):
    """The strain rate of a model's velocity on a surface, and whether solid-body rotation has none.

    Args:
        formulation: ``'cf'`` (H(div) velocities, measured against the discrete rotations on spheres), ``'lp'`` or ``'h1'``.
        space: the space of the velocity or momentum.
        normal: the facet normal.
        degree: the degree of the bracket's quadrature.
        viscous: whether there is a viscosity at all (without one the discrete rotations are not computed).
        parameters: the cfg dict (LP and H1: the velocity contains the rotations if the degree of the mesh is not above its own).

    Returns:
        (SurfaceStrain, bool).
    """
    mesh = space.mesh()
    if formulation == 'cf':
        fields = rotation_fields(space, degree) if viscous and is_sphere(mesh) else None
        return SurfaceStrain(mesh, normal, fields), fields is not None
    from .meshes import cartesian_velocity_degree, surface_mesh_degree
    return CartesianStrain(mesh, normal), viscous and surface_mesh_degree(parameters) <= cartesian_velocity_degree(parameters)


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


def rotation_fields(space, degree):
    """The RotationFields of a velocity space on a sphere.

    Args:
        space: the H(div) space.
        degree: the degree of the bracket's quadrature (bracket_measures), whose points are the nodes of the fields.
    """
    from firedrake import Function
    from .ml.point_spaces import nodal_point_space
    mesh = space.mesh()
    rotations, plain = discrete_rotations(space), SurfaceStrain(mesh, None)
    tensors = nodal_point_space(mesh, degree).space((3, 3))
    rates = [plain.rotation_rate(R) for R in rotations]
    inverse = Function(tensors, name='rotation_inverse').interpolate(ufl.inv(ufl.as_matrix([[rate[i] for rate in rates] for i in range(3)])))
    strains = [Function(tensors, name='rotation_strain_' + str(k)).interpolate(sum((inverse[i, k] * plain.plain_strain(rotations[i]) for i in (1, 2)),
                                                                                  inverse[0, k] * plain.plain_strain(rotations[0]))) for k in range(3)]
    values = Function(tensors, name='rotation_values').interpolate(ufl.as_matrix([[R[i] for R in rotations] for i in range(3)]))
    return RotationFields(rotations, values, inverse, strains)
