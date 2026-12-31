"""Weak Lie-derivative transport operators, and the DG1 limiter transport forcing term of the H1 model.

The transport of an advected differential form a by a velocity u is the Lie derivative L_u a
(TODO-diff-forms §1). ``lie_derivative`` returns its weak form tested with ahat, for a form type
(``dimswe.differential_forms.FormType``: degree, dimension, bundle and complex) and a
``TransportVelocity``. It is built from Cartan's formula with the cellwise weak exterior derivative
of ``dimswe.dg_forms`` and the interior product of ``dimswe.differential_forms``, so one code path
serves every dimension and complex. Implemented (TODO-diff-forms steps 2 and 5):

- scalar-valued k-forms of every degree k = 0, ..., dim in their conforming spaces (bundle 'S'):
  d(i_u a) in cellwise weak form with upwinded traces plus the strong i_u(d a). For densities
  (degree = dim) this is the upwind DG divergence form
  sum_{+-} ahat^{+-} (u~ . n^{+-}) a~ dS - (grad ahat, a u) dx; for 0-forms (CG) it is the centred
  Galerkin advection (u . grad a, ahat), with no upwinding;
- covector-valued top forms (the Lie-Poisson momentum m, bundle 'CV', degree = dim): the
  componentwise top-form transport plus the connection term m_j d_i u_j.

Covector-valued forms of lower degree raise NotImplementedError (they need vector-valued
Hcurl/Hdiv spaces). Vector-valued forms (bundle 'VV') are not implemented for any degree.

On immersed surfaces (spheres) densities and 0-forms are supported (dimswe.dg_forms.facet_velocity), and covector-valued top
forms with Cartesian components whose velocity and test function are tangential at every point (_surface_covector_terms); 1-forms
raise NotImplementedError there (check_immersed).

``SVLieDerivative`` and ``CVLieDerivative`` are the previous interface, kept as thin wrappers over
``lie_derivative`` that reproduce the previous forms (``VVLieDerivative`` raises).
``DG1LimiterTransport`` wraps upwind transport of the DG tracer densities of the H1 formulation
into a ``ForcingBase``; it is listed as ``'dg1limiter'`` in ``model.forcing_terms``.
"""
import functools
from dataclasses import dataclass
from typing import Any

from firedrake import dot, grad, inner, outer, sign
from ufl import as_ufl, avg
from ufl.checks import is_cellwise_constant
from ufl.classes import Zero

from .dg_forms import (UpwindSwitch, cellwise_weak_d, exterior_facet_pairing, exterior_llf_flux,
                       exterior_upwind_trace, facet_normal_vector, facet_velocity, llf_facet_flux, normal_component, upwind_trace)
from .differential_forms import (FormType, boundary_pairing, exterior_derivative, immersed_domain, interior_product,
                                 interior_product_adjoint)
from .meshes import is_surface_mesh
from .operators import ForcingBase
from .tangency import surface_divergence, surface_gradient, tangential

# Where the missing cases are planned.
PLAN_REFERENCE = "see todo/TODO-diff-forms.md"


@dataclass(frozen=True)
class TransportVelocity:
    """Velocity that transports an advected form, with its cell, facet and upwinding values.

    Attributes:
        cell: velocity in cell interiors (an expression that can also be restricted to the two
            sides of a facet, for example u, F / rho or a test function).
        facet: single-valued velocity on interior facets (for example avg(u) or avg(F) / avg(rho); on immersed
            surfaces with dimswe.dg_forms.facet_velocity in place of avg).
        upwind: the field whose normal component picks the upwind side of the advected form.
        field: the velocity-like field before any division (F, or a test function), for the split form.

    The Lie-Poisson bracket transports with u (cell = u, facet = avg(u)); the curl-form bracket
    with F / rho (cell = F / rho, facet = avg(F) / avg(rho)), upwinded with the velocity v.
    """
    cell: Any
    facet: Any
    upwind: Any
    field: Any = None

    @classmethod
    def from_field(cls, w, scale=None, upwind=None):
        """Transport velocity w / scale, averaged on facets as avg(w) / avg(scale) (facet_velocity(w) for avg(w)).

        Args:
            w: the velocity-like field (vector, or scalar in 1D).
            scale: optional scalar divisor (the total density of the curl-form bracket).
            upwind: field that decides the upwind side; defaults to w.
        """
        if scale is None:
            return cls(cell=w, facet=facet_velocity(w), upwind=w if upwind is None else upwind, field=w)
        return cls(cell=w / scale, facet=facet_velocity(w) / avg(scale), upwind=w if upwind is None else upwind, field=w)

    @classmethod
    def from_tangential_field(cls, w, n, upwind=None):
        """Transport velocity w of a discontinuous field with Cartesian components, tangential to a sphere at every point (from_field on a flat mesh).

        Both values of w on a facet lie in the tangent plane of the sphere at the same point, so their average is a tangential vector there. The
        normal flux of the facet value is avg(w) . (n^+ - n^-) / 2, seen with opposite signs from the two cells. Only this flux of the facet value
        is meaningful (it has no part along the facet), which is all that densities and covector-valued top forms use.

        Args:
            w: the velocity: tangential(u), or that of a test function.
            n: the FacetNormal.
            upwind: field that decides the upwind side; defaults to w.
        """
        if immersed_domain(w) is None:
            return cls.from_field(w, upwind=upwind)
        flux = 0.5 * dot(avg(w), n('+') - n('-'))
        return cls(cell=w, facet=flux * facet_normal_vector(n), upwind=w if upwind is None else upwind, field=w)


def _scaled(w, scale):
    """w / scale, or w itself when scale is the number 1 (the default of the old interface)."""
    if isinstance(scale, (int, float)) and scale == 1:
        return w
    return w / scale


def _skip(skip_cell_terms, factor):
    """Whether to drop a cell term: as forced by skip_cell_terms, else if factor is cellwise constant.

    A cell term of the weak Lie derivative contains a derivative of factor (the test function, or
    the velocity in the connection term), so it vanishes when factor is piecewise constant (DG0).
    """
    if skip_cell_terms is not None:
        return bool(skip_cell_terms)
    return is_cellwise_constant(as_ufl(factor))


def _components(expr):
    """The scalar components of a vector expression, or [expr] for a scalar (1D) expression."""
    expr = as_ufl(expr)
    if len(expr.ufl_shape) == 0:
        return [expr]
    return [expr[i] for i in range(expr.ufl_shape[0])]


def _product(a, b):
    """a . b for vectors, a b for scalars (1D)."""
    a = as_ufl(a)
    return a * b if len(a.ufl_shape) == 0 else dot(a, b)


def _top_form_transport(form, velocity, a, a_trace, ahat, n, dx, dS, skip_cell_term, facet_flux=None):
    """Weak d(i_u a) of a scalar k-form a (k >= 1) with a given facet trace, tested with ahat.

    i_u a is the (k-1)-form "flux"; its cellwise weak exterior derivative uses the facet value
    i_{u~} a~ (TODO-diff-forms §1.3, first line). For a top form (k = dim) the flux is a u (in the
    curl-div complex and in 1D and 3D) and the result is
    sum_K (a u, -grad ahat)_K + sum_F sum_{+-} (a~ u~ . n^{+-}) ahat^{+-}.

    facet_flux, if given, is the facet value of the flux itself (the LLF flux of a density,
    dimswe.dg_forms.llf_facet_flux); a_trace is then not used.
    """
    k, dim, cx = form.degree, form.dim, form.complex
    flux = interior_product(velocity.cell, a, k, dim, cx)
    flux_trace = interior_product(velocity.facet, a_trace, k, dim, cx) if facet_flux is None else facet_flux
    return cellwise_weak_d(flux, flux_trace, ahat, k - 1, dim, cx, n, dx, dS, skip_cell_term=skip_cell_term)


def _is_llf(alpha_s):
    """True if the upwind switch is the smooth local Lax-Friedrichs flux ('llf')."""
    return isinstance(alpha_s, UpwindSwitch) and alpha_s.is_flux_form


def _require_density_for_llf(form, alpha_s):
    """Raise unless 'llf' is used for a scalar density (degree = dim), the only form it applies to."""
    if _is_llf(alpha_s) and not (form.bundle == 'S' and form.degree == form.dim):
        raise ValueError("upwind switch 'llf' applies only to scalar densities (degree = dim); got a "
                         + str(form.degree) + "-form in " + str(form.dim) + "D (bundle " + form.bundle + ")")


def check_implemented(form):
    """Raise NotImplementedError unless lie_derivative supports the form type.

    Supported: scalar-valued forms of every degree, and covector-valued top forms (degree = dim).
    Vector-valued forms are not implemented for any degree; covector-valued forms of lower degree
    need vector-valued Hcurl/Hdiv spaces.
    """
    if form.bundle == 'VV':
        raise NotImplementedError("Lie derivatives of vector-valued forms are not implemented for any degree "
                                  "(" + PLAN_REFERENCE + ")")
    if form.bundle == 'CV' and form.degree != form.dim:
        raise NotImplementedError("Lie derivative of covector-valued " + str(form.degree) + "-forms in "
                                  + str(form.dim) + "D needs vector-valued Hcurl/Hdiv spaces (" + PLAN_REFERENCE + ")")


def check_immersed(form, *exprs):
    """Raise NotImplementedError for the form types that lie_derivative does not support on immersed surfaces.

    Densities, 0-forms and covector-valued top forms (with tangential fields, see _surface_covector_terms) work there. The facet
    terms of 1-forms combine vectors of two cells with different tangent planes.

    Args:
        form: the FormType.
        exprs: expressions that live on the mesh.
    """
    if immersed_domain(*exprs) is None:
        return
    if 0 < form.degree < form.dim:
        raise NotImplementedError("the transport of 1-forms is not available on immersed surfaces (spheres, torus, cylinder-surface); "
                                  "densities and 0-forms are")


def _scalar_boundary_terms(form, boundary, a, ahat, alpha_s, n, flux=None):
    """Exterior-facet terms of the weak Lie derivative of a scalar k-form (natural boundary faces).

    With the boundary value a~_b = exterior_upwind_trace(a, a_ext, u_b) and the boundary velocity u_b:

    - k >= 1: the boundary part of the weak d(i_u a), B_{k-1}(i_{u_b} a~_b, ahat). For densities
      this is the mass flux a~_b (u_b . n) ahat: outflow carries the interior value, inflow the data.
    - k < dim: the upwind correction B_k(a~_b - a, i_{u_b}^* ahat) of the strong i_u(d a) term,
      whose trace is otherwise the interior one (for 0-forms the classical inflow term
      (a_ext - a) (u_b . n) ahat on inflow facets). It vanishes when a_ext = a.

    With a_ext = a (exact or extrapolated data) both are consistent: the weak form equals the strong
    int ahat . L_u a for continuous fields.

    flux: the boundary value of the flux i_u a of a density, instead of the one from its trace (see lie_derivative, fluxes).
    """
    k, dim, cx = form.degree, form.dim, form.complex
    u_b = boundary.velocity
    if _is_llf(alpha_s) or flux is not None:
        # densities only (k = dim): the given flux, or the LLF boundary flux: interior value on outflow, data on inflow
        _require_density_for_llf(form, alpha_s)
        flux_b = exterior_llf_flux(a, boundary.exterior, u_b, n, alpha_s.width, dim, cx) if flux is None else flux
        integrand = exterior_facet_pairing(flux_b, ahat, k - 1, dim, cx, n)
        if isinstance(as_ufl(integrand), Zero):
            return 0
        return integrand * boundary.measure
    a_b = exterior_upwind_trace(a, boundary.exterior, u_b, n, alpha_s)
    integrand = 0
    if k >= 1:
        integrand = exterior_facet_pairing(interior_product(u_b, a_b, k, dim, cx), ahat, k - 1, dim, cx, n)
    if k < dim and boundary.exterior is not None:
        correction = boundary_pairing(a_b - a, interior_product_adjoint(u_b, ahat, k + 1, dim, cx), k, dim, cx, n)
        integrand = correction if k == 0 else integrand + correction
    if isinstance(integrand, int) or isinstance(as_ufl(integrand), Zero):
        # Zero data (for example a wall velocity given as 0) give a domain-free UFL zero, which
        # cannot be integrated over the boundary.
        return 0
    return integrand * boundary.measure


def _scalar_lie_derivative(form, velocity, a, ahat, alpha_s, n, dx, dS, skip_cell_terms, boundary=None,
                           facet_normal_velocity=None, fluxes=None):
    """Weak Lie derivative of a scalar-valued k-form a in its conforming space, k = 0, ..., dim.

    Cartan's formula L_u a = d(i_u a) + i_u(d a) (TODO-diff-forms §1.3):

    - d(i_u a), for k >= 1: the cellwise weak exterior derivative of the flux i_u a, with the facet
      value i_{u~} a~ built from the upwind trace a~. i_u a is not conforming in the (k-1)-forms,
      so this is where upwinding enters; for densities (k = dim) it is the upwind DG scheme.
    - i_u(d a), for k < dim: d a is a conforming (global) derivative, since V^k makes the trace of
      a that d needs continuous, so this term is the strong (i_u d a, ahat) dx with no facet terms.
      For 0-forms (CG) it is the centred Galerkin advection (u . grad a, ahat), with no upwinding.

    skip_cell_terms applies to the cell term of the first part (which differentiates ahat).
    boundary (a BoundaryTrace) adds the exterior-facet terms of the natural boundary faces
    (_scalar_boundary_terms). With the 'llf' switch (densities only) the facet flux is the smooth local
    Lax-Friedrichs flux instead of the upwinded trace. facet_normal_velocity: see upwind_weight. fluxes: see lie_derivative.
    """
    k, dim, cx = form.degree, form.dim, form.complex
    _require_density_for_llf(form, alpha_s)
    expr = 0
    if k >= 1:
        skip = _skip(skip_cell_terms, ahat)
        if fluxes is not None:
            expr = _top_form_transport(form, velocity, a, None, ahat, n, dx, dS, skip, facet_flux=fluxes[0])
        elif _is_llf(alpha_s):
            facet_flux = llf_facet_flux(a, velocity.facet, n, alpha_s.width, dim, cx, facet_normal_velocity)
            expr = _top_form_transport(form, velocity, a, None, ahat, n, dx, dS, skip, facet_flux=facet_flux)
        else:
            a_trace = upwind_trace(a, velocity.upwind, n, alpha_s, facet_normal_velocity)
            expr = _top_form_transport(form, velocity, a, a_trace, ahat, n, dx, dS, skip)
    if k < dim:
        da = exterior_derivative(a, k, dim, cx)
        strong = inner(interior_product(velocity.cell, da, k + 1, dim, cx), ahat) * dx
        expr = strong if k == 0 else expr + strong
    if boundary is not None:
        boundary_terms = _scalar_boundary_terms(form, boundary, a, ahat, alpha_s, n, None if fluxes is None else fluxes[1])
        if not isinstance(boundary_terms, int):
            expr = expr + boundary_terms
    return expr


def _surface_covector_terms(velocity, a, ahat, a_trace, n, dx, dS):
    """The weak Lie derivative of the momentum on a sphere, for fields with Cartesian components (plans/embedded-manifolds-h1-lp-plan.md 2.3).

    -(a, (grad ahat) u - (grad u) ahat) dx + ((avg(u) . d) [ahat] - (avg(ahat) . d) [u]) . a~ dS,    d = (n^+ - n^-) / 2, [w] = w^+ - w^-.

    These are the terms of _covector_lie_derivative. Two things differ:

    - The connection of the sphere. Each of the two parts d(i_u a) and a_j d_i u_j contains Christoffel symbols, which cancel in the sum only.
      The components here use the flat connection of R^3, which differs from that of the sphere by a vector along the normal. In the commutator of
      two vector fields (grad ahat) u - (grad u) ahat that normal part vanishes if both are tangential at every point, not only at the nodes. So u
      and ahat must be dimswe.tangency.tangential(...). The gradients are taken along the cell (surface_gradient).
    - The facet normals of two cells are not opposite, so both sides use d. [u] and [ahat] are differences of vectors in one tangent plane, that
      of the sphere at that point, and need no transport between planes.

    It is antisymmetric in (u, ahat) for a fixed trace.

    Args:
        velocity: TransportVelocity.from_tangential_field(u, n).
        a: the momentum; ahat: tangential test function; a_trace: the facet value of a.
        n, dx, dS: the FacetNormal and the measures.
    """
    u = velocity.cell
    un, wn = normal_component(velocity.facet, n('+')), 0.5 * dot(avg(ahat), n('+') - n('-'))
    facet = un * dot(a_trace, ahat('+') - ahat('-')) - wn * dot(a_trace, u('+') - u('-'))
    return facet * dS - dot(a, dot(surface_gradient(ahat), u) - dot(surface_gradient(u), ahat)) * dx


def _covector_lie_derivative(form, velocity, a, ahat, alpha_s, n, dx, dS, skip_cell_terms, boundary=None,
                             facet_normal_velocity=None, traces=None):
    """Weak Lie derivative of a covector-valued top form (the momentum m), tested with ahat.

    (L_u a)_i = d_j(u_j a_i) + a_j d_i u_j (TODO-diff-forms §1.4): the componentwise top-form
    transport of every a_i, plus the connection term a_j d_i u_j. For a discontinuous u the
    connection term is integrated cellwise, with the facet term
    - sum_{+-} (u^{+-} . a~) (avg(ahat) . n^{+-}). The form is antisymmetric in (u, ahat) for a
    fixed upwind velocity, as the Lie-Poisson bracket needs.

    boundary (a BoundaryTrace) adds the componentwise boundary flux (a~_b . ahat)(u_b . n) on the
    natural faces; the connection term needs none (it is not integrated by parts at the boundary).
    facet_normal_velocity: see upwind_weight. traces: see lie_derivative.
    """
    _require_density_for_llf(form, alpha_s)
    a_trace, a_boundary = (upwind_trace(a, velocity.upwind, n, alpha_s, facet_normal_velocity), None) if traces is None else traces
    if immersed_domain(a, ahat, velocity.cell) is not None:
        if boundary is not None:
            raise NotImplementedError("the momentum on an immersed surface with boundaries")
        return _surface_covector_terms(velocity, a, ahat, a_trace, n, dx, dS)
    scalar_form = FormType(form.degree, form.dim, 'S', form.complex)
    skip_transport = _skip(skip_cell_terms, ahat)
    # Componentwise transport: sum_i of the scalar top-form transport of a_i, tested with ahat_i.
    terms = [_top_form_transport(scalar_form, velocity, a_i, a_trace_i, ahat_i, n, dx, dS, skip_transport)
             for a_i, a_trace_i, ahat_i in zip(_components(a), _components(a_trace), _components(ahat))]
    expr = terms[0]
    for term in terms[1:]:
        expr = expr + term
    # Connection term a_j d_i u_j, with the facet term of the discontinuous velocity.
    u = velocity.cell
    ahat_avg = avg(ahat)
    expr = expr - (_product(u('+'), a_trace) * normal_component(ahat_avg, n('+'))
                   + _product(u('-'), a_trace) * normal_component(ahat_avg, n('-'))) * dS
    if not _skip(skip_cell_terms, u):
        # grad(u)[i, j] = d_j u_i in UFL, so outer(a, ahat) : grad(u) = a_i ahat_j d_j u_i.
        if len(as_ufl(a).ufl_shape) == 0:
            expr = expr + a * ahat * u.dx(0) * dx
        else:
            expr = expr + inner(outer(a, ahat), grad(u)) * dx
    if boundary is not None:
        boundary_terms = _covector_boundary_terms(boundary, a, ahat, alpha_s, n, a_boundary)
        if not isinstance(boundary_terms, int):
            expr = expr + boundary_terms
    return expr


def _covector_boundary_terms(boundary, a, ahat, alpha_s, n, a_boundary=None):
    """Exterior-facet term (a~_b . ahat)(u_b . n) of a covector-valued top form (0 for zero data), a~_b = a_boundary if given."""
    a_b = exterior_upwind_trace(a, boundary.exterior, boundary.velocity, n, alpha_s) if a_boundary is None else a_boundary
    integrand = _product(a_b, ahat) * normal_component(boundary.velocity, n)
    if isinstance(as_ufl(integrand), Zero):   # zero wall velocity: no flux
        return 0
    return integrand * boundary.measure


def boundary_transport_terms(form, boundary, a, ahat, alpha_s, n, flux=None):
    """The exterior-facet (natural boundary) terms that lie_derivative adds for a BoundaryTrace.

    These are exactly the boundary terms of ``lie_derivative(form, ..., boundary=boundary)``, built
    by the same code, so that quantities derived from them (the boundary-flux statistics) agree with
    the brackets to round-off. Tested with ahat = 1 (a Function in the space of a density) they are
    the outward flux of the density, since all other terms of its weak Lie derivative vanish.
    flux: the boundary value of the flux of a density, if it is not the one from its trace (lie_derivative, fluxes).

    Returns:
        A UFL form, or the integer 0 when there are no boundary terms (for example zero data).
    """
    check_implemented(form)
    if form.bundle == 'S':
        return _scalar_boundary_terms(form, boundary, a, ahat, alpha_s, n, flux)
    _require_density_for_llf(form, alpha_s)
    return _covector_boundary_terms(boundary, a, ahat, alpha_s, n)


def lie_derivative(form, velocity, a, ahat, alpha_s, n, dx, dS, skip_cell_terms=None, boundary=None,
                   facet_normal_velocity=None, traces=None, fluxes=None):
    """Weak Lie derivative int ahat . L_u a of an advected form a, with upwinded facet traces.

    Args:
        form: FormType of a (degree, dim, bundle, complex).
        velocity: TransportVelocity (cell and facet values of u, and the upwinding field).
        a: the advected form (a proxy of the type given by form).
        ahat: the form it is tested with (same type as a), usually a test function. In the diamond
            term of a bracket the roles change: the velocity slot holds a test function and ahat
            the functional derivative B_a (TODO-diff-forms §1.1).
        alpha_s: upwinding weight (1 = full upwinding, 0 = centred): a number (sign switch) or a
            ``dimswe.dg_forms.UpwindSwitch`` (sign, or a smooth tanh / algebraic switch, or 'llf': the
            smooth local Lax-Friedrichs flux, scalar densities only).
        n: FacetNormal.
        dx, dS: cell and interior-facet measures (dS_h + dS_v on extruded meshes).
        skip_cell_terms: None (default) drops each cell term whose differentiated factor (ahat,
            or u in the connection term) is cellwise constant; True/False forces dropping or
            keeping all cell terms (the old ``order > 1`` switch).
        boundary: optional ``dimswe.dg_forms.BoundaryTrace`` with the natural boundary faces, the
            boundary velocity and the exterior value of a. Brackets pass it for the transport terms
            only, not for the diamond terms, whose continuous counterpart (for example h grad B)
            has no boundary term (TODO-diff-forms §1.6).
        facet_normal_velocity: optional single-valued normal velocity on interior facets (oriented with
            n^+) that decides the upwind side instead of velocity.upwind, for example avg(u) . n^+
            (plans/dg-positivity-limiter-plan.md 3.3). Also used as u_n of the 'llf' flux.
        traces: covector-valued forms only: (facet value, boundary value or None) of a that replace the upwind traces with
            alpha_s (dimswe.dg_forms.product_trace). The form stays antisymmetric in (u, ahat) for any trace.
        fluxes: densities only: the facet values (interior facets, boundary or None) of the flux i_u a that replace those
            from the trace of a (dimswe.dg_forms.consistent_facet_flux, exterior_consistent_flux).

    Returns:
        A UFL form.

    Raises:
        NotImplementedError: vector-valued forms (every degree) and covector-valued forms below
            top degree; on immersed surfaces also 1-forms (check_immersed).
        ValueError: the 'llf' switch for anything but a scalar density.
    """
    check_implemented(form)
    check_immersed(form, a, ahat, velocity.cell)
    if form.bundle == 'S':
        if traces is not None:
            raise ValueError("lie_derivative: traces is an option of covector-valued forms")
        if fluxes is not None and form.degree != form.dim:
            raise ValueError("lie_derivative: fluxes is an option of densities")
        return _scalar_lie_derivative(form, velocity, a, ahat, alpha_s, n, dx, dS, skip_cell_terms, boundary,
                                      facet_normal_velocity, fluxes)
    if fluxes is not None:
        raise ValueError("lie_derivative: fluxes is an option of densities")
    return _covector_lie_derivative(form, velocity, a, ahat, alpha_s, n, dx, dS, skip_cell_terms, boundary,
                                    facet_normal_velocity, traces)


# ---------------------------------------------------------------------------------------------
# Previous interface (deprecated wrappers over lie_derivative)
# ---------------------------------------------------------------------------------------------

def _wrapper_arguments(degree, dim, bundle, u, afac_edge, afac, v, order):
    """FormType, TransportVelocity and skip_cell_terms equivalent to the old positional arguments.

    The old functions scaled the advected form by 1/afac in cells and 1/afac_edge on facets; the
    equivalent velocity is u / afac in cells and avg(u) / afac_edge on facets. In 2D the old
    operators produced the Hdiv flux a u, which is the curl-div complex. order > 1 kept the cell
    terms.
    """
    form = FormType(degree, dim, bundle, 'curl-div')
    # Fail before touching the (possibly unused) velocity arguments, as the old functions did.
    check_implemented(form)
    velocity = TransportVelocity(cell=_scaled(u, afac), facet=_scaled(avg(u), afac_edge), upwind=v)
    return form, velocity, not order > 1


def SVLieDerivative(degree, dim, u, a, ahat, afac_edge, afac, v, alpha_s, n, order, dx, dS):
    """Weak Lie derivative of a scalar-valued form a, tested with ahat (deprecated interface).

    Equivalent to ``lie_derivative`` with ``FormType(degree, dim, 'S', 'curl-div')`` and the
    transport velocity u / afac (cells), avg(u) / afac_edge (facets), upwinded with v. Every
    degree is supported (in 2D with the curl-div complex).

    Args:
        degree: differential-form degree of ``a``.
        dim: spatial dimension.
        u: transporting velocity (or the test function in the velocity slot of a diamond term).
        a: scalar-valued form being advected.
        ahat: form it is tested with.
        afac_edge: divisor of the velocity on facets.
        afac: divisor of the velocity in cell interiors.
        v: upwinding velocity (decides the upwind side via its normal component).
        alpha_s: upwinding weight (1 = full upwind, 0 = centred).
        n: facet outward normal.
        order: polynomial order; cell terms are kept only for order > 1.
        dx: cell quadrature measure.
        dS: interior-facet quadrature measure.

    Returns:
        UFL form for the Lie derivative contribution.
    """
    form, velocity, skip = _wrapper_arguments(degree, dim, 'S', u, afac_edge, afac, v, order)
    return lie_derivative(form, velocity, a, ahat, alpha_s, n, dx, dS, skip_cell_terms=skip)


def VVLieDerivative(degree, dim, u, a, ahat, afac_edge, afac, v, alpha_s, n, order, dx, dS):
    """Weak Lie derivative of a vector-valued form: not implemented for any degree.

    Always raises NotImplementedError (TODO-diff-forms §4.3). The signature matches
    ``SVLieDerivative`` so that callers still resolve.
    """
    raise NotImplementedError("Lie derivatives of vector-valued forms are not implemented for any degree "
                              "(" + PLAN_REFERENCE + ")")


def CVLieDerivative(degree, dim, u, a, ahat, afac_edge, afac, v, alpha_s, n, order, dx, dS):
    """Weak Lie derivative of a covector-valued form a, tested with ahat (deprecated interface).

    For volume forms (degree == dim) this discretizes int ahat . L_u a dx, where
    (L_u a)_i = d_j(u_j a_i) + a_j d_i u_j. The form is antisymmetric in (u, ahat), as needed by the
    Lie-Poisson bracket. The facet value of a is upwinded with velocity v (alpha_s = 1 gives full
    upwinding, 0 centred). Equivalent to ``lie_derivative`` with
    ``FormType(degree, dim, 'CV', 'curl-div')``; arguments as for ``SVLieDerivative``.

    With afac = afac_edge = 1 (the Lie-Poisson bracket) the result equals the previous
    implementation. For other divisors the connection term now differentiates the scaled velocity
    u / afac (the actual transport velocity), where the previous code scaled a instead.
    """
    form, velocity, skip = _wrapper_arguments(degree, dim, 'CV', u, afac_edge, afac, v, order)
    return lie_derivative(form, velocity, a, ahat, alpha_s, n, dx, dS, skip_cell_terms=skip)


#THIS IS USEFUL FOR EVENTUAL ADVECTION MODEL
# #EVENTUALLY ADD SOME TENSOR-VALUED BUNDLES ALSO? Unclear...
#
# #ADD THIS EVENTUALLY
# class LieDerivTransport(ForcingBase):
#     def __init__(self, parameters, vars, spaces):
#         self.vars = vars
#         self.spaces = spaces
# #THIS NEEDS TO BE MODIFIED- SHOULD REALLY JUST BE SOME SET OF TRACERS
#         self.inactive_advected_vars = vars.inactive_advected_vars
#         self.name = 'lietransport'
#
#     def rhs(self, xvars, xhats):
#         return 0
#
#     def linear_rhs(self, const_state, xvars, xhats):
#         raise NotImplementedError
#
# (The former CGTransport forcing term was removed: the CG tracers of the H1 model are transported
# by AdvDensCF_H1_Dynamics._rhs with the mass flux F, like the active densities.)



class DG1LimiterTransport(ForcingBase):
    """Upwind DG transport of the DG tracer densities of the H1 model, with the positivity limiter.

    The DG tracers (``vars.dg_inactive_density_names``: Qv, Qc, Qr and ``model.dg_tracer_names``) are
    transported by the CG velocity v, which stays frozen in the term's own LieSplit substep.

    - **Unlimited densities** (``positivity_limiter.densities: []``): the upwind DG scheme with the trace weight ``alpha_s sign(v . n)``, as before.
    - **Limited densities** (plan section 4.5): the transport acts on the limited density Lambda(q) with
      the smooth local Lax-Friedrichs flux ``u_n {Lambda q} + lambda (Lambda q^+ - Lambda q^-) / 2``,
      ``u_n = v . n^+``, ``lambda = sqrt(u_n^2 + upwind_width^2)`` (``flux: llf``), or exact upwinding
      (``flux: sign``). With an SSP integrator under the positivity CFL condition the cell means stay
      non-negative. The term owns the bound aux variables of its densities (``<dens>_bern<j>``, or
      ``<dens>_mean`` and ``<dens>_npow``), whose right-hand sides depend only on the state.

    - **Split form** (``use_split_form: {<dens>: true}``, dimswe.split_form): the cell term of the density is the split one.
      Densities without an entry use the plain form.

    On a sphere the velocity enters as its tangential part at every point (dimswe.tangency.tangential), and both cells of a facet see the
    normal velocity of dg_forms.continuous_normal_velocity, so the totals are conserved.

    On open faces (``boundary``) the tracers get the boundary flux of a density with the data of the initial condition, with the
    same switch as between the cells. Walls need no terms, since v . n = 0. ``linear_rhs`` raises.

    Args:
        parameters: the cfg dict (spatial-discretization: alpha_s, upwind_width, positivity_limiter).
        vars: the H1 variable set.
        spaces: the DeRhamComplex (or None during symbolic tracing).
        boundary: the dimswe.metriplectic_bcs.H1Boundary of the model, or None.
    """
    def __init__(self, parameters, vars, spaces, boundary=None):
        from .dg_forms import shallow_water_upwind_switch
        from .positivity_limiter import (check_ssp_integrators, density_degree, limited_flux_switch, make_bound,
                                         shallow_water_limiter)
        self.vars = vars
        self.spaces = spaces

        self.dg_density_names = vars.dg_inactive_density_names
        self.alpha_s = parameters['spatial-discretization']['alpha_s']
        self.name = 'dg1limiter'
        # positivity limiter of the DG tracers
        self.limiter, self.limited = shallow_water_limiter(parameters, self.dg_density_names)
        check_ssp_integrators(parameters, [self.name], self.limited)
        self.limited_switch = limited_flux_switch(self.limiter, shallow_water_upwind_switch(parameters).width)
        self.bounds = {}
        self.boundary = boundary if boundary is not None and boundary.has_data_faces else None
        if self.boundary is not None and self.limited:
            from firedrake import Constant
            from .positivity_limiter import check_boundary_data
            data = self.boundary.initial_values(Constant(0.0))
            check_boundary_data({name: data[name] for name in self.limited}, self.boundary.measure)

        if not spaces is None:
            self.dx = spaces.dx
            self.dS = spaces.dS
            self.ds = spaces.ds
            for name in self.limited:
                space = vars.get_spacelist()[vars.get_varlist().index(name)]
                self.bounds[name] = make_bound(spaces, density_degree(space), name, self.limiter)

        # densities in split form. use_split_form also lists the CG densities of the model's own transport, so only
        # the entries of the DG tracers are read here
        split = parameters['spatial-discretization'].get('use_split_form') or {}
        self.split_names = [name for name in self.dg_density_names if (split if isinstance(split, bool) else split.get(name, False))]
        self.form = FormType(parameters['mesh']['dim'], parameters['mesh']['dim'], 'S', 'curl-div')

    def get_aux_vars_list(self):
        """The bound aux variables of the limited DG tracers."""
        return [name for bound in self.bounds.values() for name in bound.aux_names]

    def get_spacelist(self):
        """The spaces of the aux variables, in get_aux_vars_list order."""
        return [space for bound in self.bounds.values() for space in bound.aux_spaces]

    def compute_aux_expressions(self, xvars, t, coeff, xhats, expressions):
        """Add the bound aux equations of the limited DG tracers."""
        for name, bound in self.bounds.items():
            expressions.update(bound.aux_expressions(xvars[name], xhats, xvars))

    def _split_terms(self, name, q, v, qhat):
        """The split cell terms of a DG tracer (dimswe.split_form). (An exterior-facet part with open faces only: v . n = 0 on walls.)"""
        from .split_form import split_cell_terms
        return split_cell_terms(self.form, v, q, qhat, self.spaces.n, self.dx, self.dS, None if self.boundary is None else self.ds,
                                divergence=None if immersed_domain(v) is None else surface_divergence)

    def get_dependent_aux(self):
        """[(name, space)] of the defects that keep the mass of the split DG tracers exact on a sphere (dimswe.split_form)."""
        from .split_form import cell_mean_fields
        if self.spaces is None or not is_surface_mesh(self.spaces.mesh):
            return []
        return [field for name in self.split_names for field in cell_mean_fields(self.spaces, name)]

    def compute_dependent_aux_expressions(self, xvars, t, coeff, hats, expressions):
        """Add the equations of get_dependent_aux."""
        from .split_form import cell_mean_expressions
        v = tangential(xvars['v'] if 'v' in xvars else xvars['u'])
        for name in self.split_names:
            q = self._transported_value(name, xvars)
            expressions.update(cell_mean_expressions(name, functools.partial(self._split_terms, name, q, v), xvars, hats, self.dx))

    def _transported_value(self, name, xvars):
        """The transported value of a DG tracer: Lambda(q) if it is limited, else q."""
        return self.bounds[name].limited(xvars[name], xvars) if name in self.bounds else xvars[name]

    def _cell_terms(self, name, q, v, qhat, xvars):
        """The cell terms of a DG tracer's transport, plain or split (on a sphere without the cell mean, for exact mass)."""
        if name in self.split_names:
            terms = self._split_terms(name, q, v, qhat)
            if immersed_domain(v) is not None:
                from .split_form import defect_name
                terms = terms - inner(qhat, xvars[defect_name(name)]) * self.dx
            return terms
        return -inner(grad(qhat), q * v) * self.dx

    def _limited_transport(self, name, v, n, xvars, xhats):
        """The transport form of one limited DG tracer: the LLF (or upwind) flux of Lambda(q).

        rhs = sum_F (qhat^+ - qhat^-) Fhat dS - (grad qhat, Lambda(q) v) dx, with the facet flux Fhat
        along n^+ (the time steppers' convention M dq/dt = -rhs).
        """
        from .dg_forms import continuous_normal_velocity, llf_speed
        qhat = xhats[name]
        q = self._transported_value(name, xvars)
        un = continuous_normal_velocity(v, n)
        if self.limited_switch.kind == 'llf':
            flux = un * avg(q) + 0.5 * llf_speed(un, self.limited_switch.width) * (q('+') - q('-'))
        else:
            weight = sign(un)
            flux = un * 0.5 * ((1. + weight) * q('+') + (1. - weight) * q('-'))
        return (qhat('+') - qhat('-')) * flux * self.dS + self._cell_terms(name, q, v, qhat, xvars)

    def rhs(self, xvars, t, coeff, xhats):
        """Assemble upwind DG transport terms for all DG tracer densities.

        Loops over ``vars.dg_inactive_density_names``: limited densities use _limited_transport, the
        others the standard upwind DG divergence form (interior-facet flux plus broken cell-gradient
        term). The advecting velocity is taken from ``xvars['v']`` if present, otherwise ``xvars['u']``.

        Args:
            xvars: dict of state functions; must contain the velocity (``'v'`` or ``'u'``), each tracer
                named in ``dg_inactive_density_names`` and the bound aux of the limited ones.
            t: current time (of the data on open faces).
            coeff: coefficient dict (unused).
            xhats: dict of test functions keyed by variable name.

        Returns:
            UFL form: sum of transport terms for all DG tracers.
        """
        if 'v' in xvars.keys():
            v = xvars['v']
        elif 'u' in xvars.keys():
            v = xvars['u']
        from .dg_forms import continuous_normal_velocity
        v = tangential(v)
        on_surface = immersed_domain(v) is not None

        rhs_expr = 0
        n = self.spaces.n
        un = continuous_normal_velocity(v, n)
        alpha = self.alpha_s * sign(un)
        state = None if self.boundary is None else self.boundary.evaluate(xvars, t)
        for dens_name in self.dg_density_names:
            if state is not None:
                switch = self.limited_switch if dens_name in self.bounds else self.alpha_s
                rhs_expr = rhs_expr + boundary_transport_terms(self.form, state.trace(dens_name), self._transported_value(dens_name, xvars),
                                                               xhats[dens_name], switch, n)
            if dens_name in self.bounds:
                rhs_expr = rhs_expr + self._limited_transport(dens_name, v, n, xvars, xhats)
                continue
            denstest = xhats[dens_name]
            dens = xvars[dens_name]
            denstilde = 0.5 * ((1. + alpha) * dens('+') + (1. - alpha)*dens('-'))
            if on_surface:
                rhs_expr = rhs_expr + (denstest('+') - denstest('-'))*un*denstilde*self.dS
            else:
                rhs_expr = rhs_expr + (denstest('+')*inner(v('+'), n('+')) + denstest('-')*inner(v('-'), n('-')))*denstilde*self.dS
            rhs_expr = rhs_expr + self._cell_terms(dens_name, dens, v, denstest, xvars)
        return rhs_expr



#THIS IS BROKEN!
    def linear_rhs(self, const_state, xvars, xhats):
        """Not implemented: raises NotImplementedError."""
        raise NotImplementedError
