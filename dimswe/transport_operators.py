"""DG upwind Lie-derivative transport operators and the DG1 limiter transport forcing term.

This module provides low-level UFL helper functions ``SVLieDerivative``,
``VVLieDerivative`` and ``CVLieDerivative`` that return weak DG forms of Lie
derivatives for scalar-, vector-, and covector-valued differential forms
respectively.  ``DG1LimiterTransport`` wraps the scalar (SV) case into a
``ForcingBase`` for upwind transport of the DG tracer densities of the H1
formulation; it is listed as ``'dg1limiter'`` in ``model.forcing_terms``.
"""
from firedrake import inner, sign, dot, grad, div, outer
from .operators import ForcingBase


#             denstilde = 0.5 * ((1. + alpha) * dens('+') + (1. - alpha)*dens('-'))
#             rhs_expr = rhs_expr + (denstest('+')*inner(F('+'), n('+')) + denstest('-')*inner(F('-'), n('-')))*denstilde/total_dens_avg*self.dS
#             rhs_expr = rhs_expr - (Bdens('+')*inner(vtest('+'), n('+')) + Bdens('-')*inner(vtest('-'), n('-')))*denstilde/total_dens_avg*self.dS
#             if self.spaces.order >1:
#                 rhs_expr = rhs_expr + inner(grad(Bdens   ), dens/total_dens * vtest)*self.dx
#                 rhs_expr = rhs_expr - inner(grad(denstest), dens/total_dens * F   )*self.dx

def SVLieDerivative(degree, dim, u, a, ahat, afac_edge, afac, v, alpha_s, n, order, dx, dS):
    """Return the DG weak form of the Lie derivative of a scalar-valued form a, tested with ahat.

    For volume forms (``degree == dim``) this discretizes the upwinded DG divergence form
    with an optional cell-volume term when ``order > 1``.  Degrees other than ``dim`` raise
    ``NotImplementedError``.

    Args:
        degree: differential-form degree of ``a``.
        dim: spatial dimension.
        u: advecting velocity (UFL expression, used for cell-interior terms when ``order > 1``).
        a: scalar-valued form being advected.
        ahat: test function for ``a``.
        afac_edge: scaling factor for ``a`` on facets.
        afac: scaling factor for ``a`` in cell interiors.
        v: upwinding velocity (used to determine facet orientation via sign).
        alpha_s: upwinding weight (1 = full upwind, 0 = centred).
        n: facet outward normal.
        order: polynomial order; enables cell-volume terms when greater than 1.
        dx: cell quadrature measure.
        dS: interior-facet quadrature measure.

    Returns:
        UFL form for the Lie derivative contribution.
    """
    alpha = alpha_s * sign(dot(v('+'),n('+')))
    atilde = 0.5 * ((1. + alpha) * a('+') + (1. - alpha)*a('-'))
#SHOULD WE BE USING UPWINDED U HERE?
#THIS IS A CHOICE WE CAN MAKE...
    uavg = (u('+') + u('-'))/2.0
    #0-forms
    if degree == 0:
        raise NotImplementedError
    #volume forms
    elif degree == dim:
#MISSING BOUNDARY TERMS- ds
        expr = (ahat('+')*inner(uavg, n('+')) + ahat('-')*inner(uavg, n('-')))*atilde/afac_edge*dS
        if order > 1:
            expr = expr - inner(grad(ahat), a/ afac * u)*dx

#PROBABLY NEED TOu('-') DISTINGUISH BETWEEN 1-FORMS AND N-1 FORMS HERE!
    #1-forms in 2D
    elif degree == 1 and dim == 2:
        raise NotImplementedError
    #1-forms in 3D
    elif degree == 1 and dim == 3:
        raise NotImplementedError
    #2-forms in 3D
    elif degree == 2 and dim == 3:
        raise NotImplementedError
    return expr

#MISSING LOTS OF THESE EXPRESSIONS...
def VVLieDerivative(degree, dim, u, a, ahat, afac_edge, afac, v, alpha_s, n, order, dx, dS):
    """Return the DG weak form of the Lie derivative of a vector-valued form a, tested with ahat.

    All degree/dimension combinations currently raise ``NotImplementedError``; the function
    is a placeholder for future implementation.  Shares the same signature as
    ``SVLieDerivative``; see its docstring for argument descriptions.
    """
    alpha = alpha_s * sign(dot(v('+'),n('+')))
    atilde = 0.5 * ((1. + alpha) * a('+') + (1. - alpha)*a('-'))
    #0-forms
    if degree == 0:
        raise NotImplementedError
    #volume forms
    elif degree == dim:
        raise NotImplementedError
#PROBABLY NEED TO DISTINGUISH BETWEEN 1-FORMS AND N-1 FORMS HERE!
    #1-forms in 2D
    elif degree == 1 and dim == 2:
        raise NotImplementedError
    #1-forms in 3D
    elif degree == 1 and dim == 3:
        raise NotImplementedError
    #2-forms in 3D
    elif degree == 2 and dim == 3:
        raise NotImplementedError
    return expr


# #FIX THIS STUFF UP!
#         mtilde = 0.5 * ((1. + alpha) * m('+') + (1. - alpha)*m('-'))
#         rhs_expr = (mtest('+')*inner(u('+'), n('+')) + mtest('-')*inner(u('-'), n('-')))*mtilde*self.dS
#         rhs_expr = rhs_expr - (u('+')*inner(mtest('+'), n('+')) + u('-')*inner(mtest('-'), n('-')))*mtilde*self.dS
#
# #FIX THIS STUFF UP!
# #super unclear if this is the correct notation
# #probably need some sort of tensor product type thing for u*m, etc.
# #could write in terms of coordinates pretty easy, so maybe do that?
#         if self.spaces.order >1:
#             rhs_expr = rhs_expr - inner(grad(mtest), outer(u,m))*self.dx
#             rhs_expr = rhs_expr + inner(grad(u), outer(mtest,m))*self.dx
#

#MISSING LOTS OF THESE EXPRESSIONS...
def CVLieDerivative(degree, dim, u, a, ahat, afac_edge, afac, v, alpha_s, n, order, dx, dS):
    """Return the DG weak form of the Lie derivative of a covector-valued form a, tested with ahat.

    For volume forms (degree == dim) this discretizes int ahat . L_u (a/afac) dx, where
    (L_u a)_i = d_j(u_j a_i) + a_j d_i u_j. The form is antisymmetric in (u, ahat), as needed by
    the Lie-Poisson bracket. The facet value of a is upwinded with velocity v (alpha_s = 1 gives
    full upwinding, 0 centered), and afac_edge / afac scale a on facets / in cells.
    """
    alpha = alpha_s * sign(dot(v('+'),n('+')))
    atilde = 0.5 * ((1. + alpha) * a('+') + (1. - alpha)*a('-'))
    uavg = (u('+') + u('-'))/2.0
    ahatavg = (ahat('+') + ahat('-'))/2.0
    #0-forms
    if degree == 0:
        raise NotImplementedError
    #volume forms
#MISSING BOUNDARY TERMS!
    elif degree == dim:
        expr = (dot(ahat('+'),atilde/afac_edge)*inner(uavg, n('+')) + dot(ahat('-'),atilde/afac_edge)*inner(uavg, n('-')))*dS
        expr = expr - (dot(u('+'),atilde/afac_edge)*inner(ahatavg, n('+')) + dot(u('-'),atilde/afac_edge)*inner(ahatavg, n('-')))*dS

        # Broken volume terms of the weak Lie derivative, with (L_u a)_i = d_j(u_j a_i) + a_j d_i u_j.
        # Since grad(w)[i, j] = d_j w_i in UFL, the covector a must be the first argument of outer:
        # outer(a, u) : grad(ahat) = a_i u_j d_j ahat_i. Reversing it (outer(u, a)) still gives an
        # antisymmetric bracket, but the wrong dynamics.
        if order >1:
            expr = expr - inner(outer(a/afac, u), grad(ahat))*dx
            expr = expr + inner(outer(a/afac, ahat), grad(u))*dx
#PROBABLY NEED TO DISTINGUISH BETWEEN 1-FORMS AND N-1 FORMS HERE!
    #1-forms in 2D
    elif degree == 1 and dim == 2:
        raise NotImplementedError
    #1-forms in 3D
    elif degree == 1 and dim == 3:
        raise NotImplementedError
    #2-forms in 3D
    elif degree == 2 and dim == 3:
        raise NotImplementedError
    return expr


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
