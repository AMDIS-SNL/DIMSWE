"""Poisson bracket operators for advected quantities in DIMSWE.

This module provides the two concrete Poisson bracket implementations used by
``MetriplecticDynamics``:

- ``LiePoisson_AdvectedQuantities_Bracket`` – the Lie-Poisson (LP) bracket in the DG
  momentum ``m``;
- ``CurlForm_AdvectedQuantities_Bracket`` – the curl-form (CF) bracket in the ``H(div)``
  velocity ``v`` and mass flux ``F``, with an upwinded vorticity term (or, with
  ``upwind_v: false``, the potential vorticity ``q`` as an auxiliary variable, whose
  left-hand side (qhat, rho q) depends on the state).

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

from firedrake import Constant, Function, inner
from ufl import as_ufl
from ufl.classes import Zero

from .dg_forms import (BoundaryTrace, UpwindSwitch, cellwise_weak_d, exterior_facet_pairing, exterior_upwind_trace,
                       normal_component, shallow_water_upwind_switch, upwind_trace)
from .differential_forms import codifferential, form_space, interior_product, interior_product_adjoint
from .operators import BracketBase
from .positivity_limiter import (LimiterConfig, check_active_densities, check_boundary_data, check_ssp_integrators, density_degree, limited_flux_switch,
                                 make_bound, shallow_water_limiter)
from .ratio_limiter import RATIO_DENSITIES, TransportRatioLimiter, check_ratio_limiter_config
from .transport_operators import TransportVelocity, boundary_transport_terms, lie_derivative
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
        parameters: configuration dict; reads ``mesh.dim`` and ``spatial-discretization.alpha_s``,
            ``upwind_switch`` and ``upwind_width`` (``dimswe.dg_forms.UpwindSwitch``).
        boundary: optional ``dimswe.metriplectic_bcs.BoundaryData`` of the boundary faces (None
            on periodic meshes). On natural faces only the transport terms get boundary terms;
            the diamond terms have none, like their continuous counterparts (TODO-diff-forms
            §1.6). On essential faces (CF walls, F . n = v . n = 0) the transport terms get the
            wall terms of the interior state (wall_terms), and again the diamond terms none.

    Positivity limiter (plans/dg-positivity-limiter-plan.md section 3): every
    limited density (``spatial-discretization.positivity_limiter.densities``; ``auto`` = every density but
    ``Eta``) is transported as its limited value Lambda(a), and the bracket owns the bound aux variables
    (``<dens>_bern<j>``, or ``<dens>_mean`` and ``<dens>_npow``). Inactive densities use the smooth local
    Lax-Friedrichs flux (``flux: llf``, or ``sign``): monotone, so the cell means stay non-negative with an
    SSP integrator. Active densities use Lambda(a) in both the transport and the diamond term, with the
    same trace (``active_flux: smooth``, the switch of ``upwind_switch``, or ``sign``), so the energy still
    cancels exactly. Both decide the upwind side on the transport velocity's own facet normal component
    (avg(u) . n for LP, avg(F) / avg(rho) . n for CF), so that the flux is monotone where it can be.
    Unlimited quantities keep today's forms.

    Entropy form (plans/entropy-bounds-limiter-plan.md): Eta and Qv are limited by local bounds of their ratios to h
    (``positivity_limiter.ratio_bounds``, dimswe.ratio_limiter) instead of positivity. ``limited`` lists the
    positivity-limited densities, ``ratio_limited`` the others. Their limited values enter both terms like those of h, so
    the energy still cancels; the bounds are step fields (step_field_levels).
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
        # The upwind weight alpha_s s(v . n) of every upwinded trace: spatial-discretization.alpha_s
        # with the switch s of upwind_switch / upwind_width (default: a smooth tanh switch, so the
        # discrete operators are differentiable; 'sign' is the classical upwinding).
        self.alpha_s = shallow_water_upwind_switch(parameters)
        if self.alpha_s.kind == 'llf':
            raise ValueError("spatial-discretization.upwind_switch: llf is a flux for densities, but the CF/LP brackets "
                             "also upwind lower-degree forms and diamond terms; the positivity limiter chooses llf for "
                             "the limited inactive densities itself (positivity_limiter.flux)")
        # positivity limiter of the densities (plan section 3)
        densities = [var.name for var in self.active + self.inactive if var.is_density]
        entropy_form = 'Eta' in [var.name for var in self.active]
        ratios = entropy_form and LimiterConfig.from_parameters(parameters.get('spatial-discretization')).ratio_bounds != 'none'
        eligible = [name for name in densities if ratios or name != 'Eta']
        self.limiter, chosen = shallow_water_limiter(parameters, eligible)
        self.ratio_limited = [name for name in chosen if ratios and name in RATIO_DENSITIES]
        self.limited = [name for name in chosen if name not in self.ratio_limited]
        check_active_densities(self.limiter, chosen, [var.name for var in self.active if var.name in eligible],
                               ratio_limited=self.ratio_limited)
        if self.ratio_limited:
            check_ratio_limiter_config(self.limiter)
        check_ssp_integrators(parameters, ['model'], chosen)
        self.ratio_limiter = None
        # inactive limited densities: llf (or sign); active ones: the smooth switch of the bracket (or sign)
        self.limited_switch = limited_flux_switch(self.limiter, self.alpha_s.width)
        self.active_switch = self.alpha_s if self.limiter.active_flux == 'smooth' else UpwindSwitch(1.0, 'sign')
        self.bounds = {}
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
            for var in self.active + self.inactive:
                if var.name in self.limited:
                    self.bounds[var.name] = make_bound(spaces, density_degree(var.space(spaces)), var.name,
                                                       self.limiter)
            if self.bounds and boundary is not None and boundary.has_natural and not boundary.homogeneous:
                data = boundary.initial_values(Constant(0.0))
                nonnegative = list(self.bounds) + [name for name in self.ratio_limited if name == 'Qv']
                check_boundary_data({name: data[name] for name in nonnegative}, boundary.measure)
            if self.ratio_limited:
                self.ratio_limiter = TransportRatioLimiter(
                    spaces, {var.name: var for var in self.active if var.name in self.ratio_limited}, self.limiter, self.bounds['h'])

    def limited_flux(self, var):
        """The UpwindSwitch of a limited density: the bracket's trace (active) or the monotone flux (inactive)."""
        return self.active_switch if var.role == 'active' else self.limited_switch

    def _aux_bounds(self):
        """{density: bound} of every density whose bound values are aux variables of the stages."""
        return self.bounds if self.ratio_limiter is None else {**self.bounds, **self.ratio_limiter.aux_bounds()}

    def initial_bounds(self):
        """The bounds of the densities whose initial state is made non-negative (Qv in entropy form as well)."""
        bounds = dict(self.bounds)
        if self.ratio_limiter is not None and 'Qv' in self.ratio_limiter.aux_bounds():
            bounds['Qv'] = self.ratio_limiter.aux_bounds()['Qv']
        return bounds

    def step_field_levels(self):
        """The step fields of the ratio limiter (dimswe.timestepping.StepFields), level by level."""
        return [] if self.ratio_limiter is None else self.ratio_limiter.step_field_levels()

    def step_field_expressions(self, level, x, t, coeff, hats):
        """{name: right-hand side} of a level of the step fields. The boundary data count as neighbours."""
        state = self.boundary_state(x, t)
        boundary = None
        if state is not None and not state.homogeneous:
            boundary = (state.measure, {name: state.state[name] / state.state['h'] for name in self.ratio_limited})
        return self.ratio_limiter.step_field_expressions(level, x, hats, boundary)

    def limiter_aux_names(self):
        """The bound aux variables of the limited densities."""
        return [name for bound in self._aux_bounds().values() for name in bound.aux_names]

    def limiter_aux_spaces(self):
        """The spaces of the bound aux variables, in limiter_aux_names order."""
        return [space for bound in self._aux_bounds().values() for space in bound.aux_spaces]

    def get_aux_vars_list(self):
        """The bracket's aux variables: the bound aux of the limited densities."""
        return self.limiter_aux_names()

    def get_spacelist(self):
        """The spaces of get_aux_vars_list."""
        return self.limiter_aux_spaces()

    def compute_q_expressions(self, xvars, t, coeff, xhats, expressions):
        """Add the bound aux equations of the limited densities (right-hand sides depend only on the state)."""
        for name, bound in self._aux_bounds().items():
            expressions.update(bound.aux_expressions(xvars[name], xhats, xvars))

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
        if self.boundary is None or not self.boundary.has_natural:
            return None
        return self.boundary.evaluate(xvars, t)

    @property
    def wall_measure(self):
        """Facet measure of the essential faces (walls), or None without them."""
        if self.boundary is None or not self.boundary.has_essential:
            return None
        return self.boundary.essential_measure

    def wall_terms(self, var, velocity, a, ahat):
        """Wall (essential-face) terms of the transport of var: its exterior-facet terms with the interior state.

        The cellwise weak d(i_u a) of a k-form a (k >= 1) needs the boundary trace of i_u a,
        otherwise it imposes tr(i_u a) = 0 on the boundary. On a wall there is no inflow, so the
        interior values are used (boundary_transport_terms with no exterior value). Only degrees
        0 < k < dim have such a term: for the densities (k = dim) it is the flux a (u . n), which
        vanishes since F . n = 0 holds exactly on the walls of CF (and the rows of the momentum test
        functions with vtest . n != 0 there are constrained) and is left out for LP, whose u . n is 0 on the
        walls only weakly; 0-forms have none. Returns 0
        without walls or for those degrees.
        """
        measure = self.wall_measure
        if measure is None or not (1 <= var.form.degree < var.form.dim):
            return 0
        return boundary_transport_terms(var.form, BoundaryTrace(measure, velocity.cell, None), a, ahat, self.alpha_s, self.n)

    def transport_terms(self, xvars, xhats, velocity, test_velocity, boundary_state=None):
        """Transport of every advected quantity, and the diamond terms of the active ones.

        sum_a [ (ahat, L_u a) - (B_a, L_what a) ] over the active quantities, plus (ahat, L_u a)
        over the inactive ones, where velocity transports the state and test_velocity holds the
        momentum test function in its velocity slot (the diamond term, TODO-diff-forms §1.1).
        With boundary_state, the transport terms get the boundary fluxes of the natural faces;
        with essential walls, the wall terms (wall_terms). The diamond terms get neither: their
        cellwise weak form without boundary terms is already consistent with the pointwise
        diamond operator. So walls conserve energy exactly for densities and 0-forms (which have
        no wall term), while an active k-form with 0 < k < dim has the boundary energy flux
        -int B_{k-1}(i_u a, B_a) of the continuous system.
        """
        terms = []
        for var in self.active + self.inactive:
            skip = self.skip_cell_terms(var)
            a = xvars[var.name]
            trace = None if boundary_state is None else boundary_state.trace(var.name)
            if var.name in self.bounds or var.name in self.ratio_limited:
                terms += self._limited_terms(var, xvars, xhats, velocity, test_velocity, trace, skip)
                continue
            terms.append(lie_derivative(var.form, velocity, a, xhats[var.name], self.alpha_s, self.n,
                                        self.dx, self.dS, skip_cell_terms=skip, boundary=trace))
            wall = self.wall_terms(var, velocity, a, xhats[var.name])
            if not isinstance(wall, int):
                terms.append(wall)
            if var.role == 'active':
                terms.append(-lie_derivative(var.form, test_velocity, a, xvars[var.dfdx_name], self.alpha_s,
                                             self.n, self.dx, self.dS, skip_cell_terms=skip))
        if not terms:
            return 0
        expr = terms[0]
        for term in terms[1:]:
            expr = expr + term
        return expr

    def _limited_terms(self, var, xvars, xhats, velocity, test_velocity, trace, skip):
        """The transport (and, if active, diamond) terms of a limited density, as a list of forms.

        Both act on Lambda(a) and decide the upwind side on u_n = (facet transport velocity) . n^+: the
        inactive densities with the LLF (or sign) flux, the active ones with the same trace in both terms
        (active_switch), so (B_a, L_u Lambda(a)) - (B_a, L_u Lambda(a)) cancels for what = u (energy).
        Natural faces: the LLF boundary flux with the data (inactive), the boundary trace of the limited
        interior value (active). Densities have no wall terms.
        """
        if var.name in self.ratio_limited:
            a = self.ratio_limiter.limited(var.name, xvars)
        else:
            a = self.bounds[var.name].limited(xvars[var.name], xvars)
        un = normal_component(velocity.facet, self.n('+'))
        switch = self.limited_flux(var)
        terms = [lie_derivative(var.form, velocity, a, xhats[var.name], switch, self.n, self.dx, self.dS,
                                skip_cell_terms=skip, boundary=trace, facet_normal_velocity=un)]
        if var.role == 'active':
            terms.append(-lie_derivative(var.form, test_velocity, a, xvars[var.dfdx_name], switch, self.n, self.dx,
                                         self.dS, skip_cell_terms=skip, facet_normal_velocity=un))
        return terms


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
    (``upwind_v: true``), as the cellwise weak exterior derivative of v with the upwind trace
    (TODO-diff-forms §1.3). In 2D the Coriolis 2-form f adds (vtest, i_F(f) / rho).
    ``upwind_v: false`` instead solves for the potential vorticity ``q`` = (omega + f) / rho as an
    auxiliary variable (``compute_q_expressions``, in 2D and 3D) and uses (vtest, i_F(q)). Its
    left-hand side (qhat, rho q) depends on the state, which the time steppers handle by
    reassembling the aux operator and differentiating it in the adjoints (TODO-diff-forms step 8).

    Boundaries: on natural faces the weak vorticity gets the boundary term of the velocity data;
    on essential faces (walls, v . n = F . n = 0) it gets that of the interior velocity (free
    slip), and the advected quantities the wall terms of ``AdvectedQuantitiesBracket``.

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
        # The potential vorticity is stored in the (n-2)-forms of the curl-div complex (CG in 2D,
        # Hcurl in 3D), whose proxies are those of the vorticity 2-form in the grad-curl convention.
        self.vorticity_degree = self.dim - 2
        if spaces is not None and self.dim >= 2:
            self.q_space = form_space(spaces, self.vorticity_degree, self.dim, self.momentum.form.complex)

    def get_aux_vars_list(self):
        """Return the list of auxiliary variable names required by this bracket.

        ``'q'`` when ``upwind_v`` is ``False`` and the mesh dimension is at least 2 (the CF path where
        ``q`` is solved implicitly), followed by the bound aux of the limited densities.
        """
        if self.dim >= 2 and not self.upwind_v:
            return ['q',] + self.limiter_aux_names()
        else:
            return self.limiter_aux_names()

    def get_spacelist(self):
        """Return the function spaces corresponding to the auxiliary variables.

        The space of ``q`` (the (n-2)-forms: CG in 2D, Hcurl in 3D) when ``upwind_v`` is ``False``,
        followed by the spaces of the bound aux.
        """
        if self.dim >= 2 and not self.upwind_v:
            return [self.q_space,] + self.limiter_aux_spaces()
        else:
            return self.limiter_aux_spaces()

    def vorticity_boundary_terms(self, v, z, boundary_state):
        """Exterior-facet terms of the weak vorticity (d v, z) = sum_K (v, delta z)_K + boundary terms.

        On natural faces the boundary trace of v is upwinded between the interior and the
        exterior velocity of boundary_state (the tangential velocity data; the interior v in
        the 'homogeneous' mode); on essential faces (walls) it is the interior v (free slip).
        z is the 2-form proxy paired with d v (phi = i_F^*(vtest / rho), or the test function
        qhat of the q variant). Returns 0 without boundary faces.
        """
        dim = self.dim
        terms = 0
        if boundary_state is not None:
            v_exterior = None if boundary_state.homogeneous else boundary_state.velocity
            v_boundary = exterior_upwind_trace(v, v_exterior, boundary_state.transport_velocity, self.n, self.alpha_s)
            terms = exterior_facet_pairing(v_boundary, z, 1, dim, COVECTOR_COMPLEX, self.n) * boundary_state.measure
        if self.wall_measure is not None:
            wall = exterior_facet_pairing(v, z, 1, dim, COVECTOR_COMPLEX, self.n) * self.wall_measure
            terms = wall if isinstance(terms, int) else terms + wall
        return terms

    def compute_q_expressions(self, xvars, t, coeff, xhats, expressions):
        """Populate ``expressions`` with the weak-form pair for the potential vorticity ``q``.

        Also adds the bound aux equations of the limited densities (AdvectedQuantitiesBracket).
        The q equation only when ``upwind_v`` is ``False`` (2D and 3D). Builds the mass-weighted ``q``
        system ``(qhat, rho q) = (d v, qhat) + (qhat, f)``: (d v, qhat) for the vorticity 2-form
        d v of the (grad-curl) 1-form v, integrated by parts, (v, delta qhat) (delta qhat =
        -skewgrad qhat in 2D, curl qhat in 3D) plus the boundary terms of natural and essential
        faces (vorticity_boundary_terms), with the Coriolis term only in 2D. qhat is conforming
        (CG in 2D, Hcurl in 3D), so interior facets need no terms. The left-hand side depends on
        the state through rho.

        Args:
            xvars: dict of state variables; reads ``'v'``, ``'q'``, and quantities
                needed by ``total_density_func``.
            t: current time; not used.
            coeff: coefficient dict; not used.
            xhats: dict of test functions; reads ``xhats['q']``.
            expressions: dict updated in-place with key ``'q'``.
        """
        AdvectedQuantitiesBracket.compute_q_expressions(self, xvars, t, coeff, xhats, expressions)
        if not self.upwind_v:
            v = xvars[self.momentum.name]
            q = xvars['q']
            total_dens = self.total_density_func(xvars)
            qhat = xhats['q']
            rhs = inner(v, codifferential(qhat, 2, self.dim, COVECTOR_COMPLEX)) * self.dx
            boundary_terms = self.vorticity_boundary_terms(v, qhat, self.boundary_state(xvars, t))
            if not isinstance(boundary_terms, int):
                rhs = rhs + boundary_terms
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
            # Exterior-facet part of the weak d v (natural faces: upwinded with the velocity data;
            # walls: the interior v)
            boundary_terms = self.vorticity_boundary_terms(v, phi, boundary_state)
            if not isinstance(boundary_terms, int):
                rhs_expr = rhs_expr + boundary_terms
            if self.has_coriolis:
                coriolis_force = interior_product(F, self.coriolis / total_dens, 2, 2, COVECTOR_COMPLEX)
                rhs_expr = rhs_expr + inner(vtest, coriolis_force) * self.dx
        elif dim >= 2:
            # q = (omega + f) / rho has the Coriolis parameter in it; (F, i_F q) = 0, so the term
            # conserves energy for any q
            q = xvars['q']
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
