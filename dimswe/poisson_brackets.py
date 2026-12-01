"""Poisson bracket operators for advected quantities in DIMSWE.

This module provides the two concrete Poisson bracket implementations used by
``MetriplecticDynamics``:

- ``LiePoisson_AdvectedQuantities_Bracket`` – the Lie-Poisson (LP) bracket in the DG
  momentum ``m``;
- ``CurlForm_AdvectedQuantities_Bracket`` – the curl-form (CF) bracket in the ``H(div)``
  velocity ``v`` and mass flux ``F``, with an upwinded vorticity term (or, with
  ``upwind_v: false``, the potential vorticity ``q`` as an auxiliary variable, which is not
  supported by the time steppers yet).

Both are written with the differential-forms operators (TODO-diff-forms step 4): every advected
quantity of the variable set (a ``dimswe.variables.FormVariable``) is transported by
``dimswe.transport_operators.lie_derivative``, and the active ones enter the momentum equation
through the diamond term, which is the same Lie derivative with the test function in the
velocity slot. The vorticity and Coriolis terms use ``interior_product`` and the cellwise weak
exterior derivative of ``dimswe.dg_forms``. The brackets work in 1D, 2D and 3D; the Coriolis term
exists only in 2D, and the CF vorticity term only in 2D and 3D.

Both inherit from ``PoissonBracket`` (and thereby ``BracketBase``). The main entry point for
time-stepping is ``rhs``; ``compute_q_expressions`` is called first by ``MetriplecticDynamics``
to solve for auxiliary variables.
"""
import warnings

from firedrake import Function, inner
from ufl import as_ufl
from ufl.classes import Zero

from .dg_forms import cellwise_weak_d, exterior_facet_pairing, exterior_upwind_trace, upwind_trace
from .differential_forms import codifferential, form_space, interior_product, interior_product_adjoint
from .operators import BracketBase
from .transport_operators import TransportVelocity, lie_derivative
# The velocity and momentum components are grad-curl 1-form proxies; the variable spaces use the
# curl-div complex (both conventions are defined in dimswe.variables).
from .variables import COVECTOR_COMPLEX

# Dimensions in which the brackets are enabled (TODO-diff-forms step 6 added 1D and 3D).
SUPPORTED_DIMENSIONS = (1, 2, 3)


def _is_zero(value):
    """True for a Python zero or a UFL Zero, False for anything else (including unknown expressions)."""
    if isinstance(value, (int, float)):
        return value == 0
    return isinstance(as_ufl(value), Zero)


class PoissonBracket(BracketBase):
    """Common base for Poisson bracket operators.

    For Poisson brackets the linearized RHS is structurally the same as the nonlinear
    RHS evaluated at the linearization point, so ``linear_rhs`` simply delegates to
    ``rhs``.
    """

    def linear_rhs(self, const_state, dfdx_linear_vars, xhats):
        """Return the linearized bracket RHS by calling ``rhs`` on ``dfdx_linear_vars``.

        Args:
            const_state: dict of state variables at the linearization point.
            dfdx_linear_vars: dict of linearized functional-derivative expressions,
                used as the ``xvars`` argument to ``rhs``.
            xhats: dict of test functions.

        Returns:
            The UFL form returned by ``self.rhs(const_state, dfdx_linear_vars, xhats)``.
        """
        return self.rhs(const_state, dfdx_linear_vars, xhats)


class AdvectedQuantitiesBracket(PoissonBracket):
    """Shared part of the LP and CF brackets: advected quantities, Coriolis field and measures.

    Args:
        spaces: DeRhamComplex (or ``None`` during symbolic tracing).
        vars: a ``dimswe.variables.FormVariableSet`` (its first variable is the momentum or
            velocity; the others are the active and inactive advected quantities) providing
            ``get_total_density_expr``.
        parameters: configuration dict; reads ``mesh.dim`` and ``spatial-discretization.alpha_s``.
        boundary: optional ``dimswe.metriplectic_bcs.BoundaryData`` of the natural boundary faces
            (None on periodic meshes). Only the transport terms get boundary terms; the diamond
            terms have none, like their continuous counterparts (TODO-diff-forms §1.6).
    """

    def __init__(self, spaces, vars, parameters, boundary=None):
        self.spaces = spaces
        self.vars = vars
        self.boundary = boundary
        self.dim = parameters['mesh']['dim']
        self.total_density_func = vars.get_total_density_expr
        self.momentum = vars.momentum
        self.active = [var for var in vars.variables if var.role == 'active']
        self.inactive = [var for var in vars.variables if var.role == 'inactive']
#THIS STUFF SHOULD REALLY BE CONFIGURABLE PER ADVECTED QUANTITY I THINK..
        self.alpha_s = parameters['spatial-discretization']['alpha_s']
        # The Coriolis parameter is a 2-form in 2D (a CG proxy, as the vorticity of CF lives in
        # CG); 1D and 3D models have no Coriolis term (TODO-diff-forms §1.5).
        self.has_coriolis = self.dim == 2
        if spaces is not None:
            if self.has_coriolis:
                self.coriolis = Function(spaces.CG)
            self.dx = spaces.dx
            self.dS = spaces.dS
            self.ds = spaces.ds
            self.n = spaces.n
            self.order = spaces.order

    def check_dimension(self):
        """Raise NotImplementedError outside the enabled dimensions (1D, 2D and 3D)."""
        if self.dim not in SUPPORTED_DIMENSIONS:
            raise NotImplementedError(str(self.dim) + "D " + type(self).__name__ + " is not enabled yet "
                                      "(step 6, see TODO-diff-forms.md)")

    def initialize(self, varexpr):
        """Interpolate the Coriolis field (2D), or warn that a nonzero one is ignored (1D, 3D).

        Args:
            varexpr: dict of UFL expressions; reads ``varexpr['coriolis']`` if present.
        """
        coriolis = varexpr.get('coriolis', 0)
        if self.has_coriolis:
            self.coriolis.interpolate(coriolis)
        elif not _is_zero(coriolis):
            warnings.warn(str(self.dim) + "D " + type(self).__name__ + " has no Coriolis term; "
                          "the initial condition's coriolis value is ignored")

    def skip_cell_terms(self, var):
        """Whether the cell terms of var's Lie derivative vanish: DG top forms of degree 0 (order 1).

        The densities and the LP momentum live in DG(order - 1), so for order 1 their test
        functions and functional derivatives are piecewise constant and the cell terms (which
        differentiate them, or the DG velocity in the connection term) vanish.
        """
        return var.degree == self.dim and self.order <= 1

    def boundary_state(self, xvars, t):
        """Boundary data at time t (``BoundaryState``), or None without natural boundary faces."""
        return None if self.boundary is None else self.boundary.evaluate(xvars, t)

    def transport_terms(self, xvars, xhats, velocity, test_velocity, boundary_state=None):
        """Transport of every advected quantity, and the diamond terms of the active ones.

        sum_a [ (ahat, L_u a) - (B_a, L_what a) ] over the active quantities, plus (ahat, L_u a)
        over the inactive ones, where velocity transports the state and test_velocity holds the
        momentum test function in its velocity slot (the diamond term, TODO-diff-forms §1.1).
        With boundary_state, the transport terms get the boundary fluxes of the natural faces.
        """
        terms = []
        for var in self.active + self.inactive:
            skip = self.skip_cell_terms(var)
            a = xvars[var.name]
            trace = None if boundary_state is None else boundary_state.trace(var.name)
            terms.append(lie_derivative(var.form, velocity, a, xhats[var.name], self.alpha_s, self.n,
                                        self.dx, self.dS, skip_cell_terms=skip, boundary=trace))
            if var.role == 'active':
                terms.append(-lie_derivative(var.form, test_velocity, a, xvars[var.dfdx_name], self.alpha_s,
                                             self.n, self.dx, self.dS, skip_cell_terms=skip))
        if not terms:
            return 0
        expr = terms[0]
        for term in terms[1:]:
            expr = expr + term
        return expr


class LiePoisson_AdvectedQuantities_Bracket(AdvectedQuantitiesBracket):
    """Lie-Poisson bracket for the momentum and the advected differential forms.

    The momentum m (a covector-valued top form in DGV, with u = dH/dm) is transported by its own
    Lie derivative; every advected quantity is transported by u, and the active ones add their
    diamond term to the momentum equation. In 2D the Coriolis term is rho i_u(f) = rho f rot(u).

    Args:
        spaces: DeRhamComplex (or ``None`` during symbolic tracing).
        vars: the LP ``FormVariableSet`` (see ``AdvectedQuantitiesBracket``).
        parameters: configuration dict; reads ``mesh.dim`` and ``spatial-discretization.alpha_s``.
        boundary: optional ``dimswe.metriplectic_bcs.BoundaryData`` (see ``AdvectedQuantitiesBracket``).
    """

    def rhs(self, xvars, t, coeff, xhats):
        """Assemble the LP bracket's right-hand-side contribution.

        Args:
            xvars: dict containing at minimum ``'m'``, ``'u'``, the advected quantity fields,
                and the functional derivatives ``'B_<name>'`` of the active ones.
            t: current time (a Firedrake ``Constant``); not used directly.
            coeff: dict of coefficient functions; not used directly.
            xhats: dict of test functions keyed like ``xvars``.

        Returns:
            A UFL form: the sum of all LP bracket terms tested against the test functions in
            ``xhats``.
        """
        self.check_dimension()
        momentum = self.momentum
        m = xvars[momentum.name]
        u = xvars[momentum.dfdx_name]
        mtest = xhats[momentum.name]
        total_dens = self.total_density_func(xvars)

        velocity = TransportVelocity.from_field(u)
        # Diamond terms: the momentum test function in the velocity slot, still upwinded with u.
        test_velocity = TransportVelocity.from_field(mtest, upwind=u)
        boundary_state = self.boundary_state(xvars, t)
        trace = None if boundary_state is None else boundary_state.trace(momentum.name)
        rhs_expr = lie_derivative(momentum.form, velocity, m, mtest, self.alpha_s, self.n, self.dx, self.dS,
                                  skip_cell_terms=self.skip_cell_terms(momentum), boundary=trace)
        rhs_expr = rhs_expr + self.transport_terms(xvars, xhats, velocity, test_velocity, boundary_state)
        if self.has_coriolis:
            coriolis_force = interior_product(u, self.coriolis, 2, 2, COVECTOR_COMPLEX)
            rhs_expr = rhs_expr + inner(mtest, total_dens * coriolis_force) * self.dx
        return rhs_expr


class CurlForm_AdvectedQuantities_Bracket(AdvectedQuantitiesBracket):
    """Curl-form Poisson bracket for the velocity and the advected differential forms.

    The velocity v is the (n-1)-form in ``H(div)`` with the mass flux F = dH/dv. The advected
    quantities are transported by F / rho (upwinded with v), and the active ones add their diamond
    term (divided by rho) to the momentum equation. The vorticity term (vtest, i_F(omega) / rho),
    with the vorticity 2-form omega = d v of the velocity as a (grad-curl) 1-form (curl2D v in 2D,
    curl v in 3D; 1D has none), is (omega, phi) with phi = i_F^*(vtest / rho) (vtest . F^perp / rho
    in 2D, F x vtest / rho in 3D). It is computed with an upwinded v on facets
    (``upwind_v: true``, the only setting that currently works), as the cellwise weak exterior
    derivative of v with the upwind trace (TODO-diff-forms §1.3). In 2D the Coriolis 2-form f adds
    (vtest, i_F(f) / rho).
    ``upwind_v: false`` would solve for the potential vorticity ``q`` as an auxiliary variable
    (``compute_q_expressions``), but the constructor raises ``NotImplementedError`` for it, since
    auxiliary variables with a non-constant left-hand side are not supported by the time steppers.

    Args:
        spaces: DeRhamComplex (or ``None`` during symbolic tracing).
        vars: the CF ``FormVariableSet`` (see ``AdvectedQuantitiesBracket``).
        parameters: configuration dict; reads ``mesh.dim``,
            ``spatial-discretization.upwind_v``, and ``spatial-discretization.alpha_s``.
        boundary: optional ``dimswe.metriplectic_bcs.BoundaryData`` (see ``AdvectedQuantitiesBracket``).
    """

    def __init__(self, spaces, vars, parameters, boundary=None):
        AdvectedQuantitiesBracket.__init__(self, spaces, vars, parameters, boundary)
        self.upwind_v = parameters['spatial-discretization']['upwind_v']
        if not self.upwind_v:
            raise NotImplementedError('Auxiliary variables with non-constant lhs (ex. q in curl-form bracet) are not properly implemented in timestepping')
        # The potential vorticity is stored in the (n-2)-forms of the curl-div complex (CG in 2D,
        # Hcurl in 3D), whose proxies are those of the vorticity 2-form in the grad-curl convention.
        self.vorticity_degree = self.dim - 2
        if spaces is not None and self.dim >= 2:
            self.q_space = form_space(spaces, self.vorticity_degree, self.dim, self.momentum.form.complex)

    def get_aux_vars_list(self):
        """Return the list of auxiliary variable names required by this bracket.

        Returns ``['q']`` when ``upwind_v`` is ``False`` and the mesh dimension is at least 2 (the
        CF path where ``q`` is solved implicitly); returns an empty list when upwinding is enabled.
        """
        if self.dim >= 2 and not self.upwind_v:
            return ['q',]
        else:
#WHAT SHOULD ACTUALLY BE DONE HERE?
            return []

    def get_spacelist(self):
        """Return the function spaces corresponding to the auxiliary variables.

        Returns the space of ``q`` (the (n-2)-forms: CG in 2D, Hcurl in 3D) when ``upwind_v`` is
        ``False``; returns an empty list otherwise.
        """
        if self.dim >= 2 and not self.upwind_v:
            return [self.q_space,]
        else:
#WHAT SHOULD ACTUALLY BE DONE HERE?
            return []

    def compute_q_expressions(self, xvars, t, coeff, xhats, expressions):
        """Populate ``expressions`` with the weak-form pair for the potential vorticity ``q``.

        Only active when ``upwind_v`` is ``False``. Builds the mass-weighted ``q`` system
        ``(qhat, rho q) = (v, delta qhat) + (qhat, f)``: (d v, qhat) for the vorticity 2-form d v
        of the (grad-curl) 1-form v, integrated by parts (delta qhat = -skewgrad qhat in 2D,
        curl qhat in 3D), with the Coriolis term only in 2D.

        Args:
            xvars: dict of state variables; reads ``'v'``, ``'q'``, and quantities
                needed by ``total_density_func``.
            t: current time; not used.
            coeff: coefficient dict; not used.
            xhats: dict of test functions; reads ``xhats['q']``.
            expressions: dict updated in-place with key ``'q'``.
        """
        if not self.upwind_v:
            v = xvars[self.momentum.name]
            q = xvars['q']
            total_dens = self.total_density_func(xvars)
            qhat = xhats['q']
    #MISSING BOUNDARY TERMS...
            rhs = inner(v, codifferential(qhat, 2, self.dim, COVECTOR_COMPLEX)) * self.dx
            if self.has_coriolis:
                rhs = rhs + inner(qhat, self.coriolis) * self.dx
            expressions['q'] = [inner(qhat, total_dens * q) * self.dx, rhs]

    def rhs(self, xvars, t, coeff, xhats):
        """Assemble the CF bracket's right-hand-side contribution.

        With ``upwind_v = True``: the upwinded vorticity term, the Coriolis term
        (f / rho) vtest . F^perp, and the transport and diamond terms of the advected quantities
        (velocity F / rho, upwinded with v). With ``upwind_v = False`` the vorticity and Coriolis
        terms use the pre-computed ``q``.

        Args:
            xvars: dict containing at minimum ``'v'``, ``'F'``, the advected quantity fields,
                their functional-derivative fields ``'B_<name>'``, and ``'q'`` when
                ``upwind_v`` is ``False``.
            t: current time (a Firedrake ``Constant``); not used directly.
            coeff: dict of coefficient functions; not used directly.
            xhats: dict of test functions keyed like ``xvars``.

        Returns:
            A UFL form: the sum of all CF bracket terms tested against the test functions in
            ``xhats``.
        """
        self.check_dimension()
        momentum = self.momentum
        v = xvars[momentum.name]
        F = xvars[momentum.dfdx_name]
        vtest = xhats[momentum.name]
        total_dens = self.total_density_func(xvars)
        dim = self.dim
        boundary_state = self.boundary_state(xvars, t)

        rhs_expr = 0
        if dim >= 2 and self.upwind_v:
#TO DO THIS "RIGHT" SHOULD ACTUALLY COMPUTE FLOW VELOCITY U I THINK IE FOLLOWING GOLO PAPER!
            # (vtest, i_F(omega) / rho) = (omega, phi) with phi = i_F^*(vtest / rho) and the
            # vorticity 2-form omega = d v of the grad-curl 1-form v, computed cellwise with the
            # upwind trace of v (v's normal component is continuous, its tangential one upwinded).
            phi = interior_product_adjoint(F, vtest / total_dens, 2, dim, COVECTOR_COMPLEX)
            vtilde = upwind_trace(v, v, self.n, self.alpha_s)
            rhs_expr = cellwise_weak_d(v, vtilde, phi, 1, dim, COVECTOR_COMPLEX, self.n, self.dx, self.dS)
            if boundary_state is not None:
                # Exterior-facet part of the weak d v: the boundary trace of v is upwinded between
                # the interior and the exterior velocity (the tangential velocity data).
                v_exterior = None if boundary_state.homogeneous else boundary_state.velocity
                v_boundary = exterior_upwind_trace(v, v_exterior, boundary_state.transport_velocity, self.n, self.alpha_s)
                rhs_expr = rhs_expr + exterior_facet_pairing(v_boundary, phi, 1, dim, COVECTOR_COMPLEX, self.n) * boundary_state.measure
            if self.has_coriolis:
                coriolis_force = interior_product(F, self.coriolis / total_dens, 2, 2, COVECTOR_COMPLEX)
                rhs_expr = rhs_expr + inner(vtest, coriolis_force) * self.dx
        elif dim >= 2:
            q = xvars['q']  # q has the Coriolis parameter in it
            rhs_expr = inner(vtest, interior_product(F, q, 2, dim, COVECTOR_COMPLEX)) * self.dx

        # Transport by F / rho (upwinded with v); the diamond terms carry the test velocity / rho.
        velocity = TransportVelocity.from_field(F, scale=total_dens, upwind=v)
        test_velocity = TransportVelocity.from_field(vtest, scale=total_dens, upwind=v)
        transport = self.transport_terms(xvars, xhats, velocity, test_velocity, boundary_state)
        if isinstance(rhs_expr, int):  # 1D: no vorticity term
            return transport
        return rhs_expr + transport



#RESTORE THESE EVENTUALLY

# #THIS IS MISSING BOUNDARY CONDITION STUFF!
# class MaxwellBracket(PoissonBracket):
#     def __init__(self, spaces):
#         self.spaces = spaces
#         if not self.spaces is None:
#             self.dx = spaces.dx
#
# #THIS IS MISSING BOUNDARY CONDITION STUFF!
#     def rhs(self, qvars, dfdx_vars, xhats):
#         E, H = dfdx_vars['E'], dfdx_vars['H']
#         Dhat, Bhat = xhats['D'], xhats['B']
#         rhs_expr = inner(Bhat, curl(E))*self.dx - inner(curl(Dhat), H)*self.dx
#         return rhs_expr
#
#     def linear_rhs(self, const_state, dfdx_linear_vars, xhats):
#         return self.rhs(None, dfdx_linear_vars, xhats)
#
# class EulerMaxwellCouplingBracket_LP(PoissonBracket):
#     def __init__(self, spaces):
#         self.spaces = spaces
#
#
# class ScalarWaveBracket(PoissonBracket):
#     def __init__(self, spaces):
#         self.spaces = spaces
