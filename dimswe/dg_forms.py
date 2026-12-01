"""Cellwise (broken) weak forms of the exterior derivative and codifferential, with upwinded traces.

These are the building blocks of the weak Lie derivatives in dimswe.transport_operators and of the
upwinded vorticity term of the curl-form bracket (TODO-diff-forms §1.3). They work on the form
proxies of dimswe.differential_forms, for every dimension and complex, through boundary_pairing.

For a j-form w that is discontinuous across facets, the cellwise identity
(d w, z)_K = (w, delta z)_K + int_{dK} B_j(w, z) ds, summed over cells, gives::

    sum_K (d w, z)_K = sum_K (w, delta z)_K + sum_F sum_{+-} int_F B_j(w^{+-}, z^{+-}) dS

with the outward normal n^{+-} of each side. Replacing the two-valued trace w^{+-} by a single
facet value w~ (for example the upwind trace) gives the weak exterior derivative of
cellwise_weak_d. The codifferential version (cellwise_weak_codifferential) follows from
(delta z, phi)_K = (z, d phi)_K - int_{dK} B_{j-1}(phi, z) ds.

Exterior facets of non-periodic meshes (natural boundary conditions, TODO-diff-forms §1.6) use the
same pairing on one side only, with the outward normal n, and with the trace taken between the
interior value and an exterior value from the boundary data (exterior_upwind_trace,
exterior_facet_pairing, BoundaryTrace). On extruded meshes the interior-facet measure must be
dS_h + dS_v; callers pass the measures they want.
"""
from dataclasses import dataclass
from typing import Any, Optional

from firedrake import dot, inner, sign
from ufl import as_ufl

from .differential_forms import boundary_pairing, codifferential, exterior_derivative


def normal_component(w, n):
    """w . n, for a vector w or (in 1D) a scalar w, with n the FacetNormal (shape (1,) in 1D)."""
    w = as_ufl(w)
    if len(w.ufl_shape) == 0:
        return w * n[0]
    return dot(w, n)


def upwind_weight(v, n, alpha_s):
    """alpha = alpha_s sign(v^+ . n^+): +alpha_s where v flows from + to -, -alpha_s the other way.

    v is the velocity that decides the upwind side; alpha_s = 1 is full upwinding and 0 is centred.
    sign(0) = 0, so the trace is centred where v . n vanishes.
    """
    return alpha_s * sign(normal_component(v('+'), n('+')))


def upwind_trace(a, v, n, alpha_s):
    """Upwind facet value a~ = ((1 + alpha) a^+ + (1 - alpha) a^-) / 2 with alpha = upwind_weight.

    For alpha_s = 1 this is the value on the side the velocity v comes from; for alpha_s = 0 it is
    the average. a may be a scalar, vector or tensor expression.
    """
    alpha = upwind_weight(v, n, alpha_s)
    return 0.5 * ((1. + alpha) * a('+') + (1. - alpha) * a('-'))


def facet_pairing(w_trace, z, j, dim, complex, n):
    """Interior-facet integrand sum_{+-} B_j(w~, z^{+-}) with the normals n^{+-} (multiply by dS).

    w_trace is a single-valued j-form proxy on the facet (already restricted or upwinded), z a
    two-valued (j+1)-form proxy. This is the facet part of the cellwise integration by parts of
    (d w, z) (see the module docstring).
    """
    return (boundary_pairing(w_trace, z('+'), j, dim, complex, n('+'))
            + boundary_pairing(w_trace, z('-'), j, dim, complex, n('-')))


def cellwise_weak_d(w, w_trace, z, j, dim, complex, n, dx, dS, skip_cell_term=False):
    """Weak exterior derivative sum_K (w, delta z)_K + sum_F sum_{+-} B_j(w~, z^{+-}) of a j-form w.

    This is (d w, z) with the cellwise derivative of w and its facet trace replaced by w_trace, for
    a (j+1)-form proxy z (typically a test function). With w_trace = w('+') for a w that is
    continuous across facets (and a periodic mesh), it equals int (d w, z) dx exactly.

    Args:
        w: the j-form proxy in cell interiors.
        w_trace: its single-valued facet value (for example upwind_trace(...)).
        z: the (j+1)-form proxy it is paired with.
        j, dim, complex: degree of w, dimension and 2D complex.
        n: FacetNormal.
        dx, dS: cell and interior-facet measures.
        skip_cell_term: leave out (w, delta z)_K, for z that is piecewise constant (delta z = 0).

    Returns:
        A UFL form.
    """
    form = facet_pairing(w_trace, z, j, dim, complex, n) * dS
    if not skip_cell_term:
        form = form + inner(w, codifferential(z, j + 1, dim, complex)) * dx
    return form


def cellwise_weak_codifferential(z, z_trace, phi, j, dim, complex, n, dx, dS, skip_cell_term=False):
    """Weak codifferential sum_K (z, d phi)_K - sum_F sum_{+-} B_{j-1}(phi^{+-}, z~) of a j-form z.

    This is (delta z, phi) with the cellwise derivative and the facet trace of z replaced by
    z_trace, for a (j-1)-form proxy phi. With z_trace = z('+') for a z that is continuous across
    facets (and a periodic mesh), it equals int (delta z, phi) dx exactly.

    The upwinded vorticity term of the curl-form bracket is of this form: in 2D (curl-div),
    int curl2D(v) phi = -(delta_1 v, phi), whose facet part is the hand-written
    phi^{+-} cross2d(n^{+-}, v~) term of the current bracket (TODO-diff-forms §1.3).

    Args:
        z: the j-form proxy in cell interiors (j >= 1).
        z_trace: its single-valued facet value.
        phi: the (j-1)-form proxy it is paired with.
        j, dim, complex: degree of z, dimension and 2D complex.
        n: FacetNormal.
        dx, dS: cell and interior-facet measures.
        skip_cell_term: leave out (z, d phi)_K, for phi that is piecewise constant (d phi = 0).

    Returns:
        A UFL form.
    """
    if j < 1:
        raise ValueError("the codifferential needs a form of degree >= 1, got " + str(j))
    facet = (boundary_pairing(phi('+'), z_trace, j - 1, dim, complex, n('+'))
             + boundary_pairing(phi('-'), z_trace, j - 1, dim, complex, n('-')))
    form = -facet * dS
    if not skip_cell_term:
        form = form + inner(z, exterior_derivative(phi, j - 1, dim, complex)) * dx
    return form


# ---------------------------------------------------------------------------------------------
# Exterior facets (natural boundary conditions, TODO-diff-forms §1.6)
# ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class BoundaryTrace:
    """Exterior-facet data of one transported quantity for the weak transport terms.

    Attributes:
        measure: facet measure of the natural boundary faces (a UFL measure or a sum of them,
            for example ds(1) + ds(2) or ds_v + ds_t + ds_b).
        velocity: transport velocity on the boundary; its normal component carries the flux and
            decides the upwind side (the exterior value is used on inflow facets).
        exterior: exterior value of the transported quantity (from the boundary data), or None to
            use the interior value (free outflow / extrapolation).
    """
    measure: Any
    velocity: Any
    exterior: Optional[Any] = None


def exterior_upwind_trace(a, a_exterior, v, n, alpha_s):
    """Boundary value of a: ((1 + alpha) a + (1 - alpha) a_ext) / 2, alpha = alpha_s sign(v . n).

    a is the interior value (exterior facets have one side), a_exterior the boundary data (None:
    the interior value itself) and n the outward normal. For alpha_s = 1 this is a on outflow facets
    (v . n > 0) and a_ext on inflow facets.
    """
    if a_exterior is None:
        return a
    alpha = alpha_s * sign(normal_component(v, n))
    return 0.5 * ((1. + alpha) * a + (1. - alpha) * a_exterior)


def exterior_facet_pairing(w_trace, z, j, dim, complex, n):
    """Exterior-facet integrand B_j(w~, z) with the outward normal n (multiply by the boundary measure).

    The one-sided counterpart of facet_pairing: the boundary part of the cellwise integration by
    parts of (d w, z), with the trace of the j-form w replaced by w_trace.
    """
    return boundary_pairing(w_trace, z, j, dim, complex, n)
