"""Quadrature point spaces for pointwise networks, matched to their integration measure.

A ``PointSpace`` pairs a quadrature rule (degree and FInAT scheme) with Firedrake ``Quadrature``
element spaces on that rule's points and the ``dx`` measure that integrates exactly on them. A
network evaluated into such a space holds its values at exactly the points where a form using
the measure evaluates its integrand, so "pointwise network" means "integrand evaluated by the
network", with no projection error (checked by the spike, plans/jax-nn-plan.md section 1, item 3).

``get_point_space`` derives the rule DIMSWE's physics uses (ThreeWayPhysics.get_physics_measure):

- default: the default rule of degree 2 * order + 2 (or a given degree), i.e. ``dx(degree=q)``;
- lumped mass (family Q): the GLL rule of the CG degree. FInAT's ``KMV`` scheme on intervals,
  quadrilaterals and their products is that tensor-product GLL rule, so the point space uses
  the measure ``dx(scheme='KMV', degree=...)``, which is the same rule as DIMSWE's
  ``gauss_lobatto_legendre_cube_rule`` measure (spike item 3). Its spaces are those of
  ``NodalPointSpace``, not ``Quadrature`` elements: this rule has points on facets, and the
  ``Quadrature`` element of the ``KMV`` scheme shares them between the cells. A field that is
  discontinuous there, such as the water variables of the H1 model, would get the value of one cell for all of them.

This module needs only Firedrake.
"""

import weakref

from finat.ufl import BrokenElement, FiniteElement, TensorElement, VectorElement
from firedrake import FunctionSpace, dx

from ..ufl_helpers import ufl_attribute

# Point spaces by mesh, then (degree, scheme); weak in the mesh so meshes can be freed.
_POINT_SPACES = weakref.WeakKeyDictionary()


class PointSpace:
    """Quadrature-element spaces and the matching measure for one rule on one mesh.

    Use ``point_space(mesh, degree, scheme)`` to get the shared instance.

    Attributes:
        mesh: the Firedrake mesh.
        degree: quadrature degree.
        scheme: FInAT quadrature scheme name ('default' or 'KMV').
    """

    def __init__(self, mesh, degree, scheme):
        """Store the rule; spaces are created on demand by space()."""
        self.mesh = mesh
        self.degree = int(degree)
        self.scheme = str(scheme)
        self._spaces = {}

    def space(self, shape=()):
        """Return the Quadrature-element function space of the given value shape (cached).

        Args:
            shape: () for scalars, (n,) for vectors, (n, m, ...) for tensors.
        """
        shape = tuple(int(n) for n in shape)
        if shape not in self._spaces:
            element = self._scalar_element()
            if len(shape) == 1:
                element = VectorElement(element, dim=shape[0])
            elif len(shape) > 1:
                element = TensorElement(element, shape=shape)
            self._spaces[shape] = FunctionSpace(self.mesh, element)
        return self._spaces[shape]

    def _scalar_element(self):
        """The scalar element whose nodes are the points of the rule."""
        return FiniteElement("Quadrature", self.mesh.ufl_cell(), degree=self.degree, quad_scheme=self.scheme)

    @property
    def measure(self):
        """The dx measure whose quadrature points are this space's nodes."""
        return dx(degree=self.degree, scheme=self.scheme)

    def __repr__(self):
        """Short description for logs and error messages."""
        return "PointSpace(degree=" + str(self.degree) + ", scheme=" + repr(self.scheme) + ")"


class NodalPointSpace(PointSpace):
    """The points of a rule as the nodes of a discontinuous polynomial space.

    On intervals and quadrilaterals they are the Gauss–Lobatto points, on triangles those of the mass-lumping element ``KMV``.

    A ``Quadrature`` element has values at its points only. The members of this space are polynomials (degree ``degree`` in
    each direction), so they also have values on facets, on each side: at the points of the facet rule with as many points
    per direction, which are nodes, these are the values at the nodes, without interpolation. Forms with facet
    terms (dimswe.dissipative_forms) evaluate networks here.
    """

    def __init__(self, mesh, degree):
        """The rule with ``degree + 1`` points per direction."""
        super().__init__(mesh, degree, 'KMV')

    def _scalar_element(self):
        """The broken continuous element with nodes at the points of the rule."""
        cell = self.mesh.ufl_cell()
        name = ufl_attribute(cell, 'cellname')
        if name == 'triangle':
            return BrokenElement(FiniteElement('KMV', cell, self.degree))
        family = 'CG' if name == 'interval' else 'Q'
        return BrokenElement(FiniteElement(family, cell, self.degree, variant='spectral'))


def nodal_point_space(mesh, degree):
    """Return the shared NodalPointSpace of a mesh and a polynomial degree."""
    per_mesh = _POINT_SPACES.setdefault(mesh, {})
    key = (int(degree), 'nodal')
    if key not in per_mesh:
        per_mesh[key] = NodalPointSpace(mesh, degree)
    return per_mesh[key]


def point_space(mesh, degree, scheme='default'):
    """Return the shared PointSpace of (mesh, degree, scheme).

    Sharing matters: operators built on the same rule then share function spaces (and Firedrake's
    compiled kernels for them).
    """
    per_mesh = _POINT_SPACES.setdefault(mesh, {})
    key = (int(degree), str(scheme))
    if key not in per_mesh:
        per_mesh[key] = PointSpace(mesh, *key)
    return per_mesh[key]


def get_point_space(spaces, lump_mass, degree=None):
    """Return the PointSpace matching DIMSWE's physics measure for these spaces.

    Args:
        spaces: the DIMSWE spaces (DeRhamComplex): mesh, order, family and CG are used.
        lump_mass: spatial-discretization.lump_mass.
        degree: quadrature degree; default 2 * order + 2 (as threewayphysics.quadrature_degree).
            Not allowed with lump_mass, whose rule is fixed by the CG degree.

    Returns:
        PointSpace whose measure is the same rule as the physics measure. Each cell has its own points, also with
        lump_mass, where neighbours have points at the same places on their common facet.
    """
    if lump_mass:
        if spaces.family != 'Q':
            raise ValueError("lump_mass point spaces need family Q (the GLL rule), not " + str(spaces.family))
        cg_degree = ufl_attribute(spaces.CG.ufl_element(), 'degree')
        if degree is not None and int(degree) != int(cg_degree):
            raise ValueError("with lump_mass the point space uses the GLL rule of the CG degree ("
                             + str(cg_degree) + "); a quadrature degree of " + str(degree) + " cannot be set")
        return nodal_point_space(spaces.mesh, cg_degree)
    if degree is None:
        degree = 2 * spaces.order + 2
    return point_space(spaces.mesh, degree, 'default')
