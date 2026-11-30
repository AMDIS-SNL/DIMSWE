"""Poisson bracket operators for advected quantities in DIMSWE.

This module provides the two concrete Poisson bracket implementations used by
``MetriplecticDynamics``:

- ``LiePoisson_AdvectedQuantities_Bracket`` – the Lie-Poisson (LP) bracket, which
  uses discontinuous-Galerkin momentum ``m`` and Lie-derivative transport operators
  to advance advected scalar, vector-valued, and covector-valued differential forms.
- ``CurlForm_AdvectedQuantities_Bracket`` – the curl-form (CF) bracket, which uses
  ``H(div)`` velocity ``v`` and mass-flux ``F``, with potential vorticity ``q``
  as an auxiliary variable when upwinding is disabled.

Both classes inherit from ``PoissonBracket`` (and thereby ``BracketBase``).  The
main entry point for time-stepping is ``rhs``; ``compute_q_expressions`` is called
first by ``MetriplecticDynamics`` to solve for auxiliary variables.
"""
from firedrake import derivative, TestFunction, inner, TrialFunction, curl, as_vector, Function, grad, div, dot, sign
from .ufl_helpers import skewgrad, curl2D, rot2D
from .transport_operators import SVLieDerivative, VVLieDerivative, CVLieDerivative
from .operators import BracketBase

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

class LiePoisson_AdvectedQuantities_Bracket(PoissonBracket):
    """Lie-Poisson bracket for momentum and advected differential forms.

    Implements the LP bracket using DG momentum ``m`` and velocity ``u``.
    Advected quantities (scalar ``'S'``, vector-valued ``'VV'``, or covector-valued
    ``'CV'`` bundles) are transported via the appropriate Lie-derivative operators
    (``SVLieDerivative``, ``VVLieDerivative``, ``CVLieDerivative``).  Coriolis
    acceleration is included for 2-D meshes via a ``rot2D(u)`` term.

    Args:
        spaces: Firedrake spaces object (or ``None`` during symbolic tracing).
        vars: variable-set object providing ``advected_quantity_names``,
            ``advected_quantity_bundles``, ``advected_quantity_degrees``,
            ``dhdx_var_list``, the inactive-quantity lists, and
            ``get_total_density_expr``.
        parameters: configuration dict; reads ``mesh.dim`` and
            ``spatial-discretization.alpha_s``.
    """

    def __init__(self, spaces, vars, parameters):
        self.spaces = spaces
        self.vars = vars
        self.advected_quantity_names = vars.advected_quantity_names
        self.advected_quantity_dhdx_names = vars.dhdx_var_list[1:]
        self.advected_quantity_bundles = vars.advected_quantity_bundles
        self.advected_quantity_degrees = vars.advected_quantity_degrees
        self.inactive_advected_quantity_names = vars.inactive_advected_quantity_names
        self.inactive_advected_quantity_bundles = vars.inactive_advected_quantity_bundles
        self.inactive_advected_quantity_degrees = vars.inactive_advected_quantity_degrees
        self.dim = parameters['mesh']['dim']
        self.total_density_func = vars.get_total_density_expr

#THIS STUFF SHOULD REALLY BE CONFIGURABLE PER ADVECTED QUANTITY I THINK..
        self.alpha_s = parameters['spatial-discretization']['alpha_s']

        if not spaces is None:
            if self.dim == 2:
                self.coriolis = Function(spaces.CG)

            elif self.dim == 3:
                self.coriolis = Function(spaces.CGV) #PRETTY UNCLEAR ACTUALLY- MAYBE H(curl) or even H(div)?

            self.dx = spaces.dx
            self.dS = spaces.dS
            self.ds = spaces.ds
            self.n = spaces.n
            self.order = spaces.order

    def initialize(self, varexpr):
        """Interpolate the Coriolis field from ``varexpr``.

        Args:
            varexpr: dict of UFL expressions; reads ``varexpr['coriolis']``.
        """
        if self.dim == 2 or self.dim == 3:
            self.coriolis.interpolate(varexpr['coriolis'])

    def rhs(self, xvars, t, coeff, xhats):
        """Assemble the LP bracket's right-hand-side contribution.

        Uses ``CVLieDerivative`` for the momentum ``m`` and the matching Lie-derivative
        operator for each advected quantity based on its bundle type.  For 3-D meshes
        this raises ``NotImplementedError``.

        Args:
            xvars: dict containing at minimum ``'m'``, ``'u'``, the advected quantity
                fields, and their functional-derivative fields ``'B_<name>'``.
            t: current time (a Firedrake ``Constant``); not used directly.
            coeff: dict of coefficient functions; not used directly.
            xhats: dict of test functions keyed like ``xvars``.

        Returns:
            A UFL form: the sum of all LP bracket terms tested against the
            test functions in ``xhats``.
        """

        m = xvars['m']
        u = xvars['u']
        mtest = xhats['m']
        total_dens = self.total_density_func(xvars)

        rhs_expr = CVLieDerivative(self.dim, self.dim, u, m, mtest, 1, 1, u, self.alpha_s, self.n, self.order, self.dx, self.dS)

#WHY IS SV LIE DERIVATIVE FAILING?
#ACTUALLY, DOES IT FAIL?
        #
        # alpha = self.alpha_s * sign(dot(u('+'),self.n('+')))
        # for densname, dhdx_name in zip(self.advected_quantity_names, self.advected_quantity_dhdx_names):
        #     dens = xvars[densname]
        #     Bdens = xvars[dhdx_name]
        #     denstest = xhats[densname]
        #     denstilde = 0.5 * ((1. + alpha) * dens('+') + (1. - alpha)*dens('-'))
        #     rhs_expr = rhs_expr + (denstest('+')*inner(u('+'), self.n('+')) + denstest('-')*inner(u('-'), self.n('-')))*denstilde*self.dS
        #     rhs_expr = rhs_expr - (Bdens('+')*inner(mtest('+'), self.n('+')) + Bdens('-')*inner(mtest('-'), self.n('-')))*denstilde*self.dS
        #     if self.spaces.order >1:
        #         rhs_expr = rhs_expr + inner(grad(Bdens   ), dens * mtest)*self.dx
        #         rhs_expr = rhs_expr - inner(grad(denstest), dens * u   )*self.dx
        #
        # for dens in self.inactive_advected_quantity_names:
        #     dens = xvars[densname]
        #     denstest = xhats[densname]
        #     denstilde = 0.5 * ((1. + alpha) * dens('+') + (1. - alpha)*dens('-'))
        #     rhs_expr = rhs_expr + (denstest('+')*inner(u('+'), self.n('+')) + denstest('-')*inner(u('-'), self.n('-')))*denstilde*self.dS
        #     if self.spaces.order >1:
        #         rhs_expr = rhs_expr - inner(grad(denstest), dens * u   )*self.dx


        for name, dhdx_name, bundle, degree in zip(self.advected_quantity_names, self.advected_quantity_dhdx_names, self.advected_quantity_bundles, self.advected_quantity_degrees):
            if bundle == 'S':
                rhs_expr = rhs_expr + SVLieDerivative(degree, self.dim, u, xvars[name], xhats[name], 1, 1, u, self.alpha_s, self.n, self.order, self.dx, self.dS)
                rhs_expr = rhs_expr - SVLieDerivative(degree, self.dim, mtest, xvars[name], xvars[dhdx_name], 1, 1, u, self.alpha_s, self.n, self.order, self.dx, self.dS)
            elif bundle == 'VV':
                rhs_expr = rhs_expr + VVLieDerivative(degree, self.dim, u, xvars[name], xhats[name], 1, 1, u, self.alpha_s, self.n, self.order, self.dx, self.dS)
                rhs_expr = rhs_expr - VVLieDerivative(degree, self.dim, mtest, xvars[name], xvars[dhdx_name], 1, 1, u, self.alpha_s, self.n, self.order, self.dx, self.dS)
            elif bundle == 'CV':
                rhs_expr = rhs_expr + CVLieDerivative(degree, self.dim, u, xvars[name], xhats[name], 1, 1, u, self.alpha_s, self.n, self.order, self.dx, self.dS)
                rhs_expr = rhs_expr - CVLieDerivative(degree, self.dim, mtest, xvars[name], xvars[dhdx_name], 1, 1, u, self.alpha_s, self.n, self.order, self.dx, self.dS)

        for name, bundle, degree in zip(self.inactive_advected_quantity_names, self.inactive_advected_quantity_bundles, self.inactive_advected_quantity_degrees):
            if bundle == 'S':
                rhs_expr = rhs_expr + SVLieDerivative(degree, self.dim, u, xvars[name], xhats[name], 1, 1, u, self.alpha_s, self.n, self.order, self.dx, self.dS)
            elif bundle == 'VV':
                rhs_expr = rhs_expr + VVLieDerivative(degree, self.dim, u, xvars[name], xhats[name], 1, 1, u, self.alpha_s, self.n, self.order, self.dx, self.dS)
            elif bundle == 'CV':
                rhs_expr = rhs_expr + CVLieDerivative(degree, self.dim, u, xvars[name], xhats[name], 1, 1, u, self.alpha_s, self.n, self.order, self.dx, self.dS)

        if self.dim == 2:
            rhs_expr = rhs_expr + inner(mtest, total_dens*self.coriolis*rot2D(u))*self.dx
        elif self.dim == 3:
            raise NotImplementedError()
        return rhs_expr

class CurlForm_AdvectedQuantities_Bracket(PoissonBracket):
    """Curl-form Poisson bracket for velocity and advected differential forms.

    Implements the CF bracket using ``H(div)`` velocity ``v`` and mass flux ``F``.
    With ``upwind_v: true`` (the only setting that currently works) the bracket uses an upwind
    interior-penalty scheme and no auxiliary variable. ``upwind_v: false`` would solve for the
    potential vorticity ``q`` as an auxiliary variable (``compute_q_expressions``), but the
    constructor raises ``NotImplementedError`` for it, since auxiliary variables with a
    non-constant left-hand side are not supported by the time steppers.

    For 3-D meshes ``rhs`` raises ``NotImplementedError``.

    Args:
        spaces: Firedrake spaces object (or ``None`` during symbolic tracing).
        vars: variable-set object providing advected-quantity metadata and
            ``get_total_density_expr``.
        parameters: configuration dict; reads ``mesh.dim``,
            ``spatial-discretization.upwind_v``, and
            ``spatial-discretization.alpha_s``.
    """

    def __init__(self, spaces, vars, parameters):
        self.spaces = spaces
        self.vars = vars
        self.advected_quantity_names = vars.advected_quantity_names
        self.advected_quantity_dhdx_names = vars.dhdx_var_list[1:]
        self.advected_quantity_bundles = vars.advected_quantity_bundles
        self.advected_quantity_degrees = vars.advected_quantity_degrees
        self.inactive_advected_quantity_names = vars.inactive_advected_quantity_names
        self.inactive_advected_quantity_bundles = vars.inactive_advected_quantity_bundles
        self.inactive_advected_quantity_degrees = vars.inactive_advected_quantity_degrees
        self.dim = parameters['mesh']['dim']
        self.total_density_func = vars.get_total_density_expr

        self.upwind_v = parameters['spatial-discretization']['upwind_v']
        if not self.upwind_v:
            raise NotImplementedError('Auxiliary variables with non-constant lhs (ex. q in curl-form bracet) are not properly implemented in timestepping')
#THIS STUFF SHOULD REALLY BE CONFIGURABLE PER ADVECTED QUANTITY I THINK..
        self.alpha_s = parameters['spatial-discretization']['alpha_s']

        if not spaces is None:
            if self.dim == 2:
                self.coriolis = Function(spaces.CG)
                self.q_space = self.spaces.CG

            elif self.dim == 3:
                self.coriolis = Function(spaces.CGV) #PRETTY UNCLEAR ACTUALLY- MAYBE H(curl) or even H(div)?
                self.q_space = self.spaces.CGV

            self.dx = spaces.dx
            self.dS = spaces.dS
            self.ds = spaces.ds
            self.n = spaces.n
            self.order = spaces.order


    def initialize(self, varexpr):
        """Interpolate the Coriolis field from ``varexpr``.

        Args:
            varexpr: dict of UFL expressions; reads ``varexpr['coriolis']``.
        """
        if self.dim == 2 or self.dim == 3:
            self.coriolis.interpolate(varexpr['coriolis'])

    def get_aux_vars_list(self):
        """Return the list of auxiliary variable names required by this bracket.

        Returns ``['q']`` when ``upwind_v`` is ``False`` and the mesh dimension is
        at least 2 (i.e. the standard CF path where ``q`` is solved implicitly);
        returns an empty list when upwinding is enabled.

        Returns:
            A list containing ``'q'`` or an empty list.
        """
        if self.dim >= 2 and not self.upwind_v:
            return ['q',]
        else:
#WHAT SHOULD ACTUALLY BE DONE HERE?
            return []

    def get_spacelist(self):
        """Return the function spaces corresponding to the auxiliary variables.

        Returns the CG (2-D) or CGV (3-D) space for ``q`` when ``upwind_v`` is
        ``False``; returns an empty list otherwise.

        Returns:
            A list containing the ``q`` function space, or an empty list.
        """
        if self.dim >= 2 and not self.upwind_v:
            return [self.q_space,]
        else:
#WHAT SHOULD ACTUALLY BE DONE HERE?
            return []

    def compute_q_expressions(self, xvars, t, coeff, xhats, expressions):
        """Populate ``expressions`` with the weak-form pair for the potential vorticity ``q``.

        Only active when ``upwind_v`` is ``False``.  Builds the mass-weighted ``q``
        system: ``lhs = integral(qhat * total_dens * q)`` and
        ``rhs = integral(-skewgrad(qhat) . v) + integral(qhat * coriolis)`` in 2-D,
        or the 3-D analogue with ``curl``.

        Args:
            xvars: dict of state variables; reads ``'v'``, ``'q'``, and quantities
                needed by ``total_density_func``.
            t: current time; not used.
            coeff: coefficient dict; not used.
            xhats: dict of test functions; reads ``xhats['q']``.
            expressions: dict updated in-place with key ``'q'``.
        """
        if not self.upwind_v:
            v = xvars['v']
            q = xvars['q']
            total_dens = self.total_density_func(xvars)
            qhat = xhats['q']
    #MISSING BOUNDARY TERMS...
            if self.dim == 2:
                expressions['q'] = [inner(qhat, total_dens * q)*self.dx, inner(-skewgrad(qhat), v)*self.dx + inner(qhat, self.coriolis)*self.dx]
            elif self.dim == 3:
                expressions['q'] = [inner(qhat, total_dens * q)*self.dx, inner(-curl(qhat), v)*self.dx + inner(qhat, self.coriolis)*self.dx]

    def rhs(self, xvars, t, coeff, xhats):
        """Assemble the CF bracket's right-hand-side contribution.

        In 2-D with ``upwind_v = True`` uses an upwind interior-penalty scheme;
        with ``upwind_v = False`` uses the pre-computed ``q`` field.  Advected
        quantities are transported via the matching Lie-derivative operator.
        For 3-D meshes raises ``NotImplementedError``.

        Args:
            xvars: dict containing at minimum ``'v'``, ``'F'``, the advected quantity
                fields, their functional-derivative fields ``'B_<name>'``, and ``'q'``
                when ``upwind_v`` is ``False``.
            t: current time (a Firedrake ``Constant``); not used directly.
            coeff: dict of coefficient functions; not used directly.
            xhats: dict of test functions keyed like ``xvars``.

        Returns:
            A UFL form: the sum of all CF bracket terms tested against the test
            functions in ``xhats``.
        """
        v = xvars['v']
        F = xvars['F']
        vtest = xhats['v']
        total_dens = self.total_density_func(xvars)

#MISSING BOUNDARY TERMS- ds
        rhs_expr = 0.0
        if self.dim == 2:
            if self.upwind_v:
                alpha = self.alpha_s * sign(dot(v('+'),self.n('+')))
#PROBABLY WRAP THIS UP IN ONE OF THE LIE DERIVATIVE CLASSES! OR SOME SORT OF INTERIOR PRODUCT...
#TO DO THIS "RIGHT" SHOULD ACTUALLY COMPUTE FLOW VELOCITY U I THINK IE FOLLOWING GOLO PAPER!
                nperp = rot2D(self.n)
                vtilde = 0.5 * ((1. + alpha) * v('+') + (1. - alpha)*v('-'))
                Fperp = rot2D(F)
                rhs_expr = rhs_expr + inner(vtest, self.coriolis / total_dens * Fperp)*self.dx
                Fpart = inner(vtest,Fperp)/total_dens
                rhs_expr = rhs_expr - inner(skewgrad(Fpart), v)*self.dx
                jump_term = Fpart('+')*nperp('+') + Fpart('-')*nperp('-')
                rhs_expr = rhs_expr + inner(jump_term,vtilde)*self.dS
            else:
                q = xvars['q']
                rhs_expr = rhs_expr + inner(vtest, q * rot2D(F))*self.dx #q has coriolis in it!
        elif self.dim == 3:
            raise NotImplementedError
        #print(F)
        #print(Fperp)
        #rhs_expr = inner(vtest, self.coriolis / total_dens * Fperp)*self.dx

#WHY IS SV LIE DERIVATIVE FAILING?
#ONLY FOR ORDER >1, SO SOMETHING IS WEIRD WITH THE GRADIENT STUFF...
        total_dens_avg = 0.5 * (total_dens('+') + total_dens('-'))


        # alpha = self.alpha_s * sign(dot(v('+'),self.n('+')))
        # for densname, dhdx_name in zip(self.advected_quantity_names, self.advected_quantity_dhdx_names):
        #     dens = xvars[densname]
        #     Bdens = xvars[dhdx_name]
        #     denstest = xhats[densname]
        #     denstilde = 0.5 * ((1. + alpha) * dens('+') + (1. - alpha)*dens('-'))
        #     rhs_expr = rhs_expr + (denstest('+')*inner(F('+'), self.n('+')) + denstest('-')*inner(F('-'), self.n('-')))*denstilde/total_dens_avg*self.dS
        #     rhs_expr = rhs_expr - (Bdens('+')*inner(vtest('+'), self.n('+')) + Bdens('-')*inner(vtest('-'), self.n('-')))*denstilde/total_dens_avg*self.dS
        #     if self.spaces.order >1:
        #         rhs_expr = rhs_expr + inner(grad(Bdens   ), dens/total_dens * vtest)*self.dx
        #         rhs_expr = rhs_expr - inner(grad(denstest), dens/total_dens * F   )*self.dx
        #

        # for dens in self.inactive_advected_quantity_names:
        #     dens = xvars[densname]
        #     denstest = xhats[densname]
        #     denstilde = 0.5 * ((1. + alpha) * dens('+') + (1. - alpha)*dens('-'))
        #     rhs_expr = rhs_expr + (denstest('+')*inner(F('+'), self.n('+')) + denstest('-')*inner(F('-'), self.n('-')))*denstilde/total_dens_avg*self.dS
        #     if self.spaces.order >1:
        #         rhs_expr = rhs_expr - inner(grad(denstest), dens/total_dens * F   )*self.dx
        #

        for name, dhdx_name, bundle, degree in zip(self.advected_quantity_names, self.advected_quantity_dhdx_names, self.advected_quantity_bundles, self.advected_quantity_degrees):
            if bundle == 'S':
                rhs_expr = rhs_expr + SVLieDerivative(degree, self.dim, F, xvars[name], xhats[name], total_dens_avg, total_dens, v, self.alpha_s, self.n, self.order, self.dx, self.dS)
                rhs_expr = rhs_expr - SVLieDerivative(degree, self.dim, vtest, xvars[name], xvars[dhdx_name], total_dens_avg, total_dens, v, self.alpha_s, self.n, self.order, self.dx, self.dS)
            elif bundle == 'VV':
                rhs_expr = rhs_expr + VVLieDerivative(degree, self.dim, F, xvars[name], xhats[name], total_dens_avg, total_dens, v, self.alpha_s, self.n, self.order, self.dx, self.dS)
                rhs_expr = rhs_expr - VVLieDerivative(degree, self.dim, vtest, xvars[name], xvars[dhdx_name], total_dens_avg, total_dens, v, self.alpha_s, self.n, self.order, self.dx, self.dS)
            elif bundle == 'CV':
                rhs_expr = rhs_expr + CVLieDerivative(degree, self.dim, F, xvars[name], xhats[name], total_dens_avg, total_dens, v, self.alpha_s, self.n, self.order, self.dx, self.dS)
                rhs_expr = rhs_expr - CVLieDerivative(degree, self.dim, vtest, xvars[name], xvars[dhdx_name], total_dens_avg, total_dens, v, self.alpha_s, self.n, self.order, self.dx, self.dS)

        for name, bundle, degree in zip(self.inactive_advected_quantity_names, self.inactive_advected_quantity_bundles, self.inactive_advected_quantity_degrees):
            if bundle == 'S':
                rhs_expr = rhs_expr + SVLieDerivative(degree, self.dim, F, xvars[name], xhats[name], total_dens_avg, total_dens, v, self.alpha_s, self.n, self.order, self.dx, self.dS)
            elif bundle == 'VV':
                rhs_expr = rhs_expr + VVLieDerivative(degree, self.dim, F, xvars[name], xhats[name], total_dens_avg, total_dens, v, self.alpha_s, self.n, self.order, self.dx, self.dS)
            elif bundle == 'CV':
                rhs_expr = rhs_expr + CVLieDerivative(degree, self.dim, F, xvars[name], xhats[name], total_dens_avg, total_dens, v, self.alpha_s, self.n, self.order, self.dx, self.dS)
        return rhs_expr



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
