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

``SVLieDerivative`` and ``CVLieDerivative`` are the previous interface, kept as thin wrappers over
``lie_derivative`` that reproduce the previous forms (``VVLieDerivative`` raises).
``DG1LimiterTransport`` wraps upwind transport of the DG tracer densities of the H1 formulation
into a ``ForcingBase``; it is listed as ``'dg1limiter'`` in ``model.forcing_terms``.
"""
from dataclasses import dataclass
from typing import Any

from firedrake import dot, grad, inner, outer, sign
from ufl import as_ufl, avg
from ufl.checks import is_cellwise_constant

from .dg_forms import cellwise_weak_d, normal_component, upwind_trace
from .differential_forms import FormType, exterior_derivative, interior_product
from .operators import ForcingBase

# Where the missing cases are planned.
PLAN_REFERENCE = "see TODO-diff-forms.md"


@dataclass(frozen=True)
class TransportVelocity:
    """Velocity that transports an advected form, with its cell, facet and upwinding values.

    Attributes:
        cell: velocity in cell interiors (an expression that can also be restricted to the two
            sides of a facet, for example u, F / rho or a test function).
        facet: single-valued velocity on interior facets (for example avg(u) or avg(F) / avg(rho)).
        upwind: the field whose normal component picks the upwind side of the advected form.

    The Lie-Poisson bracket transports with u (cell = u, facet = avg(u)); the curl-form bracket
    with F / rho (cell = F / rho, facet = avg(F) / avg(rho)), upwinded with the velocity v.
    """
    cell: Any
    facet: Any
    upwind: Any

    @classmethod
    def from_field(cls, w, scale=None, upwind=None):
        """Transport velocity w / scale, averaged on facets as avg(w) / avg(scale).

        Args:
            w: the velocity-like field (vector, or scalar in 1D).
            scale: optional scalar divisor (the total density of the curl-form bracket).
            upwind: field that decides the upwind side; defaults to w.
        """
        if scale is None:
            return cls(cell=w, facet=avg(w), upwind=w if upwind is None else upwind)
        return cls(cell=w / scale, facet=avg(w) / avg(scale), upwind=w if upwind is None else upwind)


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


def _top_form_transport(form, velocity, a, a_trace, ahat, n, dx, dS, skip_cell_term):
    """Weak d(i_u a) of a scalar k-form a (k >= 1) with a given facet trace, tested with ahat.

    i_u a is the (k-1)-form "flux"; its cellwise weak exterior derivative uses the facet value
    i_{u~} a~ (TODO-diff-forms §1.3, first line). For a top form (k = dim) the flux is a u (in the
    curl-div complex and in 1D and 3D) and the result is
    sum_K (a u, -grad ahat)_K + sum_F sum_{+-} (a~ u~ . n^{+-}) ahat^{+-}.
    """
    k, dim, cx = form.degree, form.dim, form.complex
    flux = interior_product(velocity.cell, a, k, dim, cx)
    flux_trace = interior_product(velocity.facet, a_trace, k, dim, cx)
    return cellwise_weak_d(flux, flux_trace, ahat, k - 1, dim, cx, n, dx, dS, skip_cell_term=skip_cell_term)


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


def _scalar_lie_derivative(form, velocity, a, ahat, alpha_s, n, dx, dS, skip_cell_terms):
    """Weak Lie derivative of a scalar-valued k-form a in its conforming space, k = 0, ..., dim.

    Cartan's formula L_u a = d(i_u a) + i_u(d a) (TODO-diff-forms §1.3):

    - d(i_u a), for k >= 1: the cellwise weak exterior derivative of the flux i_u a, with the facet
      value i_{u~} a~ built from the upwind trace a~. i_u a is not conforming in the (k-1)-forms,
      so this is where upwinding enters; for densities (k = dim) it is the upwind DG scheme.
    - i_u(d a), for k < dim: d a is a conforming (global) derivative, since V^k makes the trace of
      a that d needs continuous, so this term is the strong (i_u d a, ahat) dx with no facet terms.
      For 0-forms (CG) it is the centred Galerkin advection (u . grad a, ahat), with no upwinding.

    skip_cell_terms applies to the cell term of the first part (which differentiates ahat).
    """
    k, dim, cx = form.degree, form.dim, form.complex
    expr = 0
    if k >= 1:
        a_trace = upwind_trace(a, velocity.upwind, n, alpha_s)
        expr = _top_form_transport(form, velocity, a, a_trace, ahat, n, dx, dS, _skip(skip_cell_terms, ahat))
    if k < dim:
        da = exterior_derivative(a, k, dim, cx)
        strong = inner(interior_product(velocity.cell, da, k + 1, dim, cx), ahat) * dx
        expr = strong if k == 0 else expr + strong
    return expr


def _covector_lie_derivative(form, velocity, a, ahat, alpha_s, n, dx, dS, skip_cell_terms):
    """Weak Lie derivative of a covector-valued top form (the momentum m), tested with ahat.

    (L_u a)_i = d_j(u_j a_i) + a_j d_i u_j (TODO-diff-forms §1.4): the componentwise top-form
    transport of every a_i, plus the connection term a_j d_i u_j. For a discontinuous u the
    connection term is integrated cellwise, with the facet term
    - sum_{+-} (u^{+-} . a~) (avg(ahat) . n^{+-}). The form is antisymmetric in (u, ahat) for a
    fixed upwind velocity, as the Lie-Poisson bracket needs.
    """
    a_trace = upwind_trace(a, velocity.upwind, n, alpha_s)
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
    return expr


def lie_derivative(form, velocity, a, ahat, alpha_s, n, dx, dS, skip_cell_terms=None):
    """Weak Lie derivative int ahat . L_u a of an advected form a, with upwinded facet traces.

    Args:
        form: FormType of a (degree, dim, bundle, complex).
        velocity: TransportVelocity (cell and facet values of u, and the upwinding field).
        a: the advected form (a proxy of the type given by form).
        ahat: the form it is tested with (same type as a), usually a test function. In the diamond
            term of a bracket the roles change: the velocity slot holds a test function and ahat
            the functional derivative B_a (TODO-diff-forms §1.1).
        alpha_s: upwinding weight (1 = full upwinding, 0 = centred).
        n: FacetNormal.
        dx, dS: cell and interior-facet measures (dS_h + dS_v on extruded meshes).
        skip_cell_terms: None (default) drops each cell term whose differentiated factor (ahat,
            or u in the connection term) is cellwise constant; True/False forces dropping or
            keeping all cell terms (the old ``order > 1`` switch).

    Returns:
        A UFL form.

    Raises:
        NotImplementedError: vector-valued forms (every degree) and covector-valued forms below
            top degree.
    """
    check_implemented(form)
    if form.bundle == 'S':
        return _scalar_lie_derivative(form, velocity, a, ahat, alpha_s, n, dx, dS, skip_cell_terms)
    return _covector_lie_derivative(form, velocity, a, ahat, alpha_s, n, dx, dS, skip_cell_terms)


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
# class CGTransport(ForcingBase):
#     def __init__(self, parameters, vars, spaces):
#         self.vars = vars
#         self.spaces = spaces
# #THIS NEEDS TO BE MODIFIED- SHOULD REALLY JUST BE SOME SET OF TRACERS
#         self.density_names = vars.cg_inactive_density_names
#         self.name = 'cgtransport'
#         self.use_split_form = parameters['spatial-discretization']['use_split_form']
#
#         if not spaces is None:
#             self.dx = spaces.dx
#
#     def rhs(self, xvars, t, coeff, qvars, xhats):
#         v = xvars['v']
#         rhs_expr = 0
#         for dens_name in self.density_names:
#             denstest = xhats[dens_name]
#             dens = xvars[dens_name]
#             if self.use_split_form[dens_name]:
#                 rhs_expr = rhs_expr + inner(denstest, 0.5 *( div(dens*v) + dot(grad(dens),v) + dens * div(v)))*self.dx
#             else:
#                 rhs_expr = rhs_expr + inner(denstest, div(dens*v))*self.dx
#         return rhs_expr
#
# #THIS IS BROKEN!
#     def linear_rhs(self, const_state, xvars, xhats):
#         raise NotImplementedError



class DG1LimiterTransport(ForcingBase):
    """Upwind DG transport of the DG tracer densities of the H1 model (no limiter is applied)."""
    def __init__(self, parameters, vars, spaces):
        self.vars = vars
        self.spaces = spaces

        self.dg_density_names = vars.dg_inactive_density_names
        self.alpha_s = parameters['spatial-discretization']['alpha_s']
        self.name = 'dg1limiter'

        if not spaces is None:
            self.dx = spaces.dx
            self.dS = spaces.dS
            self.ds = spaces.ds

    def rhs(self, xvars, t, coeff, xhats):
        """Assemble upwind DG transport terms for all DG tracer densities.

        Loops over ``vars.dg_inactive_density_names`` and builds the standard
        upwind DG divergence form for each tracer: interior-facet flux plus broken
        cell-gradient term.  The advecting velocity is taken from ``xvars['v']`` if
        present, otherwise ``xvars['u']``.

        Args:
            xvars: dict of state functions; must contain the velocity (``'v'`` or ``'u'``)
                and each tracer named in ``dg_inactive_density_names``.
            t: current time (unused, present for interface compatibility).
            coeff: coefficient dict (unused).
            xhats: dict of test functions keyed by variable name.

        Returns:
            UFL form: sum of transport terms for all DG tracers.
        """
        if 'v' in xvars.keys():
            v = xvars['v']
        elif 'u' in xvars.keys():
            v = xvars['u']

        n = self.spaces.n

        rhs_expr = 0
        n = self.spaces.n
        alpha = self.alpha_s * sign(dot(v('+'),n('+')))
        for dens_name in self.dg_density_names:
            denstest = xhats[dens_name]
            dens = xvars[dens_name]
#MISSING BOUNDARY TERMS- ds
            denstilde = 0.5 * ((1. + alpha) * dens('+') + (1. - alpha)*dens('-'))
            rhs_expr = rhs_expr + (denstest('+')*inner(v('+'), n('+')) + denstest('-')*inner(v('-'), n('-')))*denstilde*self.dS
            rhs_expr = rhs_expr - inner(grad(denstest), dens * v   )*self.dx
        return rhs_expr



#THIS IS BROKEN!
    def linear_rhs(self, const_state, xvars, xhats):
        """Not implemented: raises NotImplementedError."""
        raise NotImplementedError
