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
import dataclasses
import functools
import warnings

from firedrake import Constant, Function, inner
from ufl import as_ufl
from ufl.classes import Zero

from .dg_forms import (BoundaryTrace, UpwindSwitch, cellwise_weak_d, consistent_facet_flux, exterior_consistent_flux, exterior_facet_pairing, exterior_product_trace, exterior_upwind_trace,
                       normal_component, product_trace, shallow_water_upwind_switch, upwind_alpha, upwind_trace, upwind_weight)
from .differential_forms import codifferential, form_space, interior_product, interior_product_adjoint
from .meshes import is_surface_mesh
from .operators import BracketBase
from .positivity_limiter import (BernsteinBound, DepthRatioBound, LimiterConfig, check_active_densities, check_boundary_data, check_ssp_integrators, density_degree, limited_flux_switch,
                                 make_bound, shallow_water_limiter)
from .pv_stabilization import PROJECTED_ADVECTION, PVStabilization, pv_stabilization_kind
from .ratio_limiter import RATIO_DENSITIES, TransportRatioLimiter, check_ratio_limiter_config
from .split_form import (cell_mean_expressions, cell_mean_fields, defect_name, potential_mean_name, ratio_expressions, ratio_name, split_cell_terms,
                         split_form_densities)
from .tangency import surface_divergence, tangential
from .transport_operators import TransportVelocity, boundary_transport_terms, lie_derivative
from .variance_form import (DEPTH_TENDENCY, advective_terms, facet_mass_flux, ratio_equation, ratio_to_depth_name, uses_variance_form, variance_dissipation,
                            weighted_potential_name)
# The velocity and momentum components are grad-curl 1-form proxies; the variable spaces use the
# curl-div complex (both conventions are defined in dimswe.variables).
from .variables import COVECTOR_COMPLEX

# Dimensions in which the brackets are enabled (TODO-diff-forms step 6 added 1D and 3D).
SUPPORTED_DIMENSIONS = (1, 2, 3)

#: Allowed values of spatial-discretization.density_velocity and vorticity_velocity (CF): the velocity of the density
#: and of the vorticity and Coriolis terms.
TRANSPORT_VELOCITIES = ('F', 'U')
#: Name of the dependent aux variable of the U forms: the density-weighted part of the momentum equation.
WEIGHTED_MOMENTUM = 'momentum_U'


def transport_velocity_option(parameters, key, default):
    """The validated ``spatial-discretization.<key>`` ('F' or 'U'; key: density_velocity, vorticity_velocity), or default if unset."""
    value = parameters['spatial-discretization'].get(key)
    if value is None:
        return default
    if value not in TRANSPORT_VELOCITIES:
        raise ValueError("spatial-discretization." + key + " must be one of " + str(list(TRANSPORT_VELOCITIES))
                         + ", got " + repr(value))
    return value


def check_no_u_form(parameters):
    """Raise ValueError if a U form, the PV stabilization or the variance form is requested from a model other than the CF bracket, the only one
    that has them."""
    for key in ('density_velocity', 'vorticity_velocity'):
        if transport_velocity_option(parameters, key, default='F') == 'U':
            raise ValueError("spatial-discretization." + key + ": U is an option of the CF bracket only")
    if pv_stabilization_kind(parameters) != 'none':
        raise ValueError("spatial-discretization.pv_stabilization is an option of the CF bracket only")
    if uses_variance_form(parameters) or parameters['spatial-discretization'].get('alpha_depth') is not None:
        raise ValueError("spatial-discretization.variance_form and alpha_depth are options of the CF bracket only")


def has_exterior_facets(parameters, boundary):
    """Whether the mesh may have exterior facets: it has registered faces, or is a 'file' mesh (which registers none)."""
    from .meshes import get_mesh_type_dimension
    return boundary is not None or get_mesh_type_dimension(parameters['mesh']['type']) is None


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
            ``alpha_density``, ``alpha_velocity``, ``upwind_switch`` and ``upwind_width`` (``dimswe.dg_forms.UpwindSwitch``).
        boundary: optional ``dimswe.metriplectic_bcs.BoundaryData`` of the boundary faces (None
            on periodic meshes). On natural faces only the transport terms get boundary terms;
            the diamond terms have none, like their continuous counterparts (TODO-diff-forms
            §1.6). On walls (CF: F . n = v . n = 0) the transport terms get the
            wall terms of the interior state (wall_terms), and again the diamond terms none. Open essential faces
            have the terms of natural faces; the normal velocity on them is imposed by the time steppers (CF).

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

    Upwinding weights: ``alpha_density`` for the advected quantities (the same one for all of them, so that the ratios to the
    depth are transported consistently) and ``alpha_velocity`` for the velocity (CF: its tangential trace in the vorticity term;
    LP: the velocity factor of the momentum). Both default to ``alpha_s``, and the energy cancels for any values. On LP
    ``alpha_m`` instead upwinds the momentum as a whole, without splitting its jump into depth and velocity. The
    monotone flux of the limited inactive densities is always fully upwinded, which their positivity needs.

    Consistent tracers (``positivity_limiter.flux: consistent``, the default where h is limited): a limited inactive density A is transported by the mass flux
    of the depth times the upwinded ratio A_L / h_L (dimswe.dg_forms.consistent_facet_flux), with A_L limited by that ratio
    (DepthRatioBound). A constant multiple of h then stays one to round-off, for any weights and also where the depth is
    limited, and the cell means stay non-negative as with llf.

    Split form (``spatial-discretization.use_split_form``, dimswe.split_form): the transport and the diamond term of a
    density get the same split cell terms, so the bracket stays antisymmetric. When the densities are transported by a
    mass flux (the F form of CF) they hold its discrete ratio to the total density, a dependent aux variable
    (get_dependent_aux). Where the flux is not a polynomial (LP on a sphere: split_divergence is set), the cell means are taken
    out of the split terms, with two more dependent aux variables, so that the mass is exact (corrected_quantities).
    """

    #: whether the densities are transported by a mass flux divided by the total density (the F form of CF)
    divides_by_density = False
    #: the divergence of the split form where that of UFL does not apply (split_cell_terms), or None
    split_divergence = None

    def __init__(self, spaces, vars, parameters, boundary=None):
        self.spaces = spaces
        self.vars = vars
        self.boundary = boundary
        self.dim = parameters['mesh']['dim']
        self.total_density_func = vars.get_total_density_expr
        self.momentum = vars.momentum
        # CF: the velocity of the densities ('F': F / rho, 'U': the recovered velocity). LP transports by dH/dm
        self.density_velocity = 'F'
        self.active = [var for var in vars.variables if var.role == 'active']
        self.inactive = [var for var in vars.variables if var.role == 'inactive']
#THIS STUFF SHOULD REALLY BE CONFIGURABLE PER ADVECTED QUANTITY I THINK..
        # The upwind weight alpha_s s(v . n) of the advected quantities' traces: spatial-discretization.alpha_density
        # (default alpha_s) with the switch s of upwind_switch / upwind_width (default: a smooth tanh switch, so the
        # discrete operators are differentiable; 'sign' is the classical upwinding). velocity_switch: the same for
        # the velocity (alpha_velocity).
        self.alpha_s = shallow_water_upwind_switch(parameters, 'alpha_density')
        self.velocity_switch = shallow_water_upwind_switch(parameters, 'alpha_velocity')
        # the depth's own weight, and the densities in variance form: options of CF
        self.depth_switch = self.alpha_s
        self.variance_names = []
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
        # densities in split form. The active ones are split together: the diamond terms of a lake at rest cancel
        # between h and S (or Eta, Qv) only if they are discretized alike
        self.split_names = split_form_densities(parameters, densities)
        active = [var.name for var in self.active if var.is_density]
        if any(name in self.split_names for name in active) and not all(name in self.split_names for name in active):
            raise ValueError("spatial-discretization.use_split_form: the active densities " + str(active) + " must use the "
                             "split form together or not at all (a lake at rest is not balanced otherwise)")
        if spaces is not None and spaces.order <= 1:
            self.split_names = []   # DG0 densities: the split form equals the plain one
        # flux: auto becomes consistent where the depth is limited in the way it needs, else llf
        self.limiter = self.limiter.resolve_flux(depth_limited='h' in self.limited)
        # inactive limited densities: consistent, llf or sign; active ones: the smooth switch of the bracket (or sign)
        self.consistent = [var.name for var in self.inactive if var.name in self.limited] if self.limiter.flux == 'consistent' else []
        if self.consistent and 'h' not in self.limited:
            raise ValueError("spatial-discretization.positivity_limiter.flux: consistent limits the tracers in terms of the depth, so h (and the "
                             "other active densities) must be limited too")
        self.limited_switch = (UpwindSwitch(1.0, 'llf', self.alpha_s.width) if self.limiter.flux == 'consistent'
                               else limited_flux_switch(self.limiter, self.alpha_s.width))
        self.active_switch = self.alpha_s if self.limiter.active_flux == 'smooth' else UpwindSwitch(self.alpha_s.alpha_s, 'sign')
        monotone = [var.name for var in self.inactive if var.name in self.limited and var.name not in self.consistent]
        if monotone and self.alpha_s.alpha_s != 1:
            warnings.warn("spatial-discretization: the limited densities " + str(monotone) + " keep their fully upwinded flux, but the depth "
                          "is upwinded with the weight " + str(self.alpha_s.alpha_s) + ". Their ratios to the depth are then not transported "
                          "consistently (a constant mixing ratio does not stay constant)", stacklevel=2)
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
                if var.name in self.consistent:   # after the active densities, so h has its bound
                    self.bounds[var.name] = DepthRatioBound(spaces, density_degree(var.space(spaces)), var.name, self.limiter, self.bounds['h'])
                elif var.name in self.limited:
                    self.bounds[var.name] = make_bound(spaces, density_degree(var.space(spaces)), var.name,
                                                       self.limiter)
            if self.bounds and boundary is not None and boundary.has_data_faces and not boundary.homogeneous:
                data = boundary.initial_values(Constant(0.0))
                nonnegative = list(self.bounds) + [name for name in self.ratio_limited if name == 'Qv']
                check_boundary_data({name: data[name] for name in nonnegative}, boundary.measure)
            if self.ratio_limited:
                self.ratio_limiter = TransportRatioLimiter(
                    spaces, {var.name: var for var in self.active if var.name in self.ratio_limited}, self.limiter, self.bounds['h'])
            # every exterior facet, for the split form
            self.exterior_measure = self.ds if has_exterior_facets(parameters, boundary) else None

    def density_transport_velocity(self, xvars):
        """The TransportVelocity of the densities."""
        raise NotImplementedError

    def ratio_quantities(self):
        """The split densities whose cell terms hold the discrete ratio to the total density."""
        return [var for var in self.active + self.inactive if var.name in self.split_names] if self.divides_by_density else []

    def corrected_quantities(self):
        """The split densities whose split terms lose their cell means (dimswe.split_form, curved cells)."""
        return [var for var in self.active + self.inactive if var.name in self.split_names] if self.split_divergence is not None else []

    def get_dependent_aux(self):
        """[(name, space)] of the bracket's aux variables that depend on other aux variables (DependentAux)."""
        fields = [(ratio_name(var.name), var.space(self.spaces)) for var in self.ratio_quantities()]
        for var in self.corrected_quantities():
            fields += cell_mean_fields(self.spaces, var.name, var.dfdx_name if var.role == 'active' else None)
        return fields

    def compute_dependent_aux_expressions(self, xvars, t, coeff, hats, expressions):
        """Add the [lhs, rhs] pairs of get_dependent_aux to expressions: the discrete ratios and the cell means of the split form."""
        for var in self.corrected_quantities():
            derivative = var.dfdx_name if var.role == 'active' else None
            expressions.update(cell_mean_expressions(
                var.name, functools.partial(self._split_terms, var, xvars, self.density_transport_velocity(xvars)), xvars, hats, self.dx,
                derivative, None if derivative is None else xvars[derivative]))
        for var in self.ratio_quantities():
            expressions[ratio_name(var.name)] = ratio_expressions(var.name, self.transported_value(var, xvars),
                                                                  self.total_density_func(xvars), xvars, hats, self.dx)

    def transported_value(self, var, xvars):
        """The transported value of an advected quantity: its limited value if it is limited, else the state's."""
        if var.name in self.ratio_limited:
            return self.ratio_limiter.limited(var.name, xvars)
        if var.name in self.bounds:
            return self.bounds[var.name].limited(xvars[var.name], xvars)
        return xvars[var.name]

    def _facet_options(self, var, velocity):
        """(upwind switch, facet normal velocity) of a quantity's trace, the same in its transport and diamond terms.

        A limited density decides the upwind side on u_n = (facet transport velocity) . n^+, the others on
        velocity.upwind.
        """
        if var.name in self.bounds or var.name in self.ratio_limited:
            return self.limited_flux(var), normal_component(velocity.facet, self.n('+'))
        return self.depth_switch if var.name == 'h' else self.alpha_s, None

    def limited_flux(self, var):
        """The UpwindSwitch of a limited density: the bracket's trace (active) or the monotone flux (inactive)."""
        return self.active_switch if var.role == 'active' else self.limited_switch

    def _aux_bounds(self):
        """{density: bound} of every density whose bound values are aux variables of the stages."""
        return self.bounds if self.ratio_limiter is None else {**self.bounds, **self.ratio_limiter.aux_bounds()}

    def initial_bounds(self):
        """The bounds of the densities whose initial state is made non-negative (Qv in entropy form as well).

        Each density is limited on its own there (InitialStateLimiter), so the consistent tracers get their plain bounds.
        """
        bounds = {name: BernsteinBound(self.spaces, bound.degree, name, self.limiter) if name in self.consistent else bound
                  for name, bound in self.bounds.items()}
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
                                      "(step 6, see todo/TODO-diff-forms.md)")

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
        """Boundary data at time t (``BoundaryState``), or None without natural or open essential faces."""
        if self.boundary is None or not self.boundary.has_data_faces:
            return None
        return self.boundary.evaluate(xvars, t)

    @property
    def wall_measure(self):
        """Facet measure of the walls (essential faces without normal velocity), or None without them."""
        return None if self.boundary is None else self.boundary.wall_measure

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

        With ``density_velocity: U`` the densities are transported by U instead, and their diamond terms are left
        out here (CurlForm_AdvectedQuantities_Bracket adds them, density-weighted).

        A quantity without an entry in xhats gets no transport terms: with the test function of the momentum alone this is the
        momentum equation.
        """
        terms = []
        for var in self.active + self.inactive:
            tested = var.name in xhats
            if var.name in self.variance_names:
                if tested:
                    terms += self._variance_transport(var, xvars, xhats[var.name], velocity)
                if var.role == 'active':
                    terms += [-term for term in self._variance_diamond(var, xvars, velocity, test_velocity)]
                continue
            u_form = var.is_density and self.density_velocity == 'U'
            own_velocity = self.density_transport_velocity(xvars) if u_form else velocity
            trace = None if boundary_state is None else boundary_state.trace(var.name)
            fluxes = self.consistent_fluxes(var, xvars, own_velocity, boundary_state) if var.name in self.consistent else None
            if tested:
                terms += self._transport(var, xvars, xhats[var.name], own_velocity, trace, fluxes)
            if var.role == 'active' and not u_form:
                terms += [-term for term in self._diamond(var, xvars, own_velocity, test_velocity)]
        if not terms:
            return 0
        expr = terms[0]
        for term in terms[1:]:
            expr = expr + term
        return expr

    def _split_terms(self, var, xvars, velocity, ahat):
        """The split cell terms of a density for a TransportVelocity (its field, with the discrete ratio, or its cell value)."""
        if self.divides_by_density:
            field, a = velocity.field, xvars[ratio_name(var.name)]
        else:
            field, a = velocity.cell, self.transported_value(var, xvars)
        return split_cell_terms(var.form, field, a, ahat, self.n, self.dx, self.dS, self.exterior_measure, divergence=self.split_divergence)

    def consistent_fluxes(self, var, xvars, velocity, boundary_state):
        """The facet values (interior facets, natural faces or None) of the flux of a consistent tracer, from those of h.

        The depth's facet value is that of its own transport (_facet_options), so h and the tracer see one mass flux.
        """
        depth = self.vars.get_variable('h')
        h, a = self.transported_value(depth, xvars), self.transported_value(var, xvars)
        switch, un = self._facet_options(depth, velocity)
        dim, cx, width = var.form.dim, var.form.complex, self.limited_switch.width
        facet = consistent_facet_flux(a, h, upwind_trace(h, velocity.upwind, self.n, switch, un), velocity.facet, self.n, width,
                                      dim, cx, un)
        if boundary_state is None:
            return facet, None
        a_exterior, h_exterior = boundary_state.trace(var.name).exterior, boundary_state.trace('h').exterior
        return facet, exterior_consistent_flux(a, h, a_exterior, h_exterior, boundary_state.transport_velocity, self.n, switch,
                                               width, dim, cx)

    def _transport(self, var, xvars, ahat, velocity, trace, fluxes=None):
        """The transport terms (ahat, L_u a) of one quantity, as a list of forms.

        A limited density is transported as Lambda(a), inactive ones with the LLF (or sign) flux and active ones with
        the same trace as their diamond term (active_switch). Natural faces (trace): the LLF boundary flux with the
        data (inactive), the boundary trace of the interior value (active). Densities have no wall terms.
        fluxes: the facet fluxes of a consistent tracer (consistent_fluxes).
        """
        a = self.transported_value(var, xvars)
        switch, un = self._facet_options(var, velocity)
        split = var.name in self.split_names
        terms = [lie_derivative(var.form, velocity, a, ahat, switch, self.n, self.dx, self.dS,
                                skip_cell_terms=split or self.skip_cell_terms(var), boundary=trace, facet_normal_velocity=un,
                                fluxes=fluxes)]
        wall = self.wall_terms(var, velocity, a, ahat)
        if not isinstance(wall, int):
            terms.append(wall)
        if split:
            terms.append(self._split_terms(var, xvars, velocity, ahat))
            if self.split_divergence is not None:
                terms.append(-inner(ahat, xvars[defect_name(var.name)]) * self.dx)
        return terms

    def _diamond(self, var, xvars, velocity, test_velocity):
        """The terms (B_a, L_what a) of one active quantity, as a list of forms: _transport with B_a as the test function.

        test_velocity holds what in the velocity slot; velocity is the transport velocity, which decides the upwind
        side. So for what = u the terms equal those of _transport tested with B_a, and the energy cancels.
        """
        a = self.transported_value(var, xvars)
        switch, un = self._facet_options(var, velocity)
        split = var.name in self.split_names
        terms = [lie_derivative(var.form, test_velocity, a, xvars[var.dfdx_name], switch, self.n, self.dx, self.dS,
                                skip_cell_terms=split or self.skip_cell_terms(var), facet_normal_velocity=un)]
        if split:
            potential = xvars[var.dfdx_name]
            if self.split_divergence is not None:
                potential = potential - xvars[potential_mean_name(var.dfdx_name)]
            terms.append(self._split_terms(var, xvars, test_velocity, potential))
        return terms

    # ---- variance form (dimswe.variance_form)
    def _depth_terms(self, xvars, velocity, slot_velocity, ahat):
        """-M(w; ahat), the transport terms of the depth for the mass flux of slot_velocity: velocity itself, or the momentum test function.

        velocity is the state's transport velocity, which decides the upwind side.
        """
        depth = self.vars.get_variable('h')
        switch, un = self._facet_options(depth, velocity)
        return lie_derivative(depth.form, slot_velocity, xvars['h'], ahat, switch, self.n, self.dx, self.dS,
                              skip_cell_terms=self.skip_cell_terms(depth), facet_normal_velocity=un)

    def _facet_mass_flux(self, xvars, velocity, slot_velocity):
        """The normal flux w_n of _depth_terms on interior facets, oriented with n^+."""
        switch, un = self._facet_options(self.vars.get_variable('h'), velocity)
        return facet_mass_flux(slot_velocity, upwind_trace(xvars['h'], velocity.upwind, self.n, switch, un), self.n)

    def _variance_terms(self, var, xvars, velocity, slot_velocity, ahat):
        """The terms that the transport (slot_velocity = velocity) and the momentum terms of a density in variance form share."""
        return advective_terms(var.form, slot_velocity.field, self._facet_mass_flux(xvars, velocity, slot_velocity),
                               normal_component(velocity.facet, self.n('+')), xvars[ratio_to_depth_name(var.name)], ahat, self.alpha_s,
                               self.n, self.dx, self.dS, skip_cell_terms=self.skip_cell_terms(var))

    def _variance_transport(self, var, xvars, ahat, velocity, slot_velocity=None, depth_tendency=None):
        """The transport terms of a density in variance form, as a list of forms: _transport for these densities.

        slot_velocity, depth_tendency: another mass flux than that of velocity and its dh/dt (mass_flux_terms); velocity still decides the upwind side.
        """
        ratio = xvars[ratio_to_depth_name(var.name)]
        slot_velocity = velocity if slot_velocity is None else slot_velocity
        depth_tendency = xvars[DEPTH_TENDENCY] if depth_tendency is None else depth_tendency
        return [self._variance_terms(var, xvars, velocity, slot_velocity, ahat), -0.5 * inner(ahat * ratio, depth_tendency) * self.dx]

    def _variance_diamond(self, var, xvars, velocity, test_velocity):
        """The momentum terms of an active density in variance form, as a list of forms: _diamond for these densities.

        For test_velocity = velocity they equal _variance_transport tested with B_a, because (B_a b, dh/dt) = (Y, dh/dt) = M(w; Y).
        """
        return [self._variance_terms(var, xvars, velocity, test_velocity, xvars[var.dfdx_name]),
                0.5 * self._depth_terms(xvars, velocity, test_velocity, xvars[weighted_potential_name(var.name)])]

    def variance_dissipation(self, name, xvars):
        """The rate at which upwinding removes the variance of the density name, as a form (dimswe.variance_form). xvars needs F and the ratio."""
        velocity = self.density_transport_velocity(xvars)
        return variance_dissipation(self._facet_mass_flux(xvars, velocity, velocity), normal_component(velocity.facet, self.n('+')),
                                    xvars[ratio_to_depth_name(name)], self.alpha_s, self.n, self.dS)


class LiePoisson_AdvectedQuantities_Bracket(AdvectedQuantitiesBracket):
    """Lie-Poisson bracket for the momentum and the advected differential forms.

    The momentum m (a covector-valued top form in DGV, with u = dH/dm) is transported by its own
    Lie derivative; every advected quantity is transported by u, and the active ones add their
    diamond term to the momentum equation. In 2D the Coriolis term is rho i_u(f) = rho f rot(u).

    On a sphere m, u and the test function have three Cartesian components. The mass solves keep them tangential at the nodes, and in the forms u
    and the test function enter as their tangential parts at every point (dimswe.tangency). This is what the connection of the sphere amounts to
    here (dimswe.transport_operators._surface_covector_terms). All facet terms use the one normal flux of
    TransportVelocity.from_tangential_field, which also decides the upwind side. Both velocity slots are replaced alike, so the bracket stays
    antisymmetric.

    Args:
        spaces: DeRhamComplex (or ``None`` during symbolic tracing).
        vars: the LP ``FormVariableSet`` (see ``AdvectedQuantitiesBracket``).
        parameters: configuration dict; reads ``mesh.dim`` and ``spatial-discretization.alpha_s``, ``alpha_density`` and
            ``alpha_velocity`` or ``alpha_m`` (momentum_traces).
        boundary: optional ``dimswe.metriplectic_bcs.BoundaryData`` (see ``AdvectedQuantitiesBracket``).
    """

    def __init__(self, spaces, vars, parameters, boundary=None):
        check_no_u_form(parameters)
        AdvectedQuantitiesBracket.__init__(self, spaces, vars, parameters, boundary)
        # alpha_m: the momentum is upwinded as a whole
        self.whole_momentum = parameters['spatial-discretization'].get('alpha_m') is not None
        if self.whole_momentum:
            if parameters['spatial-discretization'].get('alpha_velocity') is not None:
                raise ValueError("spatial-discretization: give alpha_m (the momentum as a whole) or alpha_velocity (its velocity part), not both")
            self.velocity_switch = shallow_water_upwind_switch(parameters, 'alpha_m')
        self.on_surface = spaces is not None and is_surface_mesh(spaces.mesh)
        if self.on_surface:
            self.split_divergence = surface_divergence

    def _velocity(self, w, upwind=None):
        """The TransportVelocity of u or of the momentum test function (its tangential part at every point on a sphere)."""
        return TransportVelocity.from_tangential_field(w, self.n, upwind) if self.on_surface else TransportVelocity.from_field(w, upwind=upwind)

    def _facet_options(self, var, velocity):
        """As the base class. On a sphere every quantity decides the upwind side on the facet's normal flux, which both cells share."""
        switch, un = AdvectedQuantitiesBracket._facet_options(self, var, velocity)
        return switch, normal_component(velocity.facet, self.n('+')) if self.on_surface else un

    def density_transport_velocity(self, xvars):
        """u = dH/dm, which transports everything."""
        return self._velocity(tangential(xvars[self.momentum.dfdx_name]))

    def momentum_traces(self, xvars, velocity, boundary_state):
        """(facet value, boundary value or None) of m with separate weights for depth and velocity, or None if they are equal.

        m = rho u: the depth part of its jump gets the weight of the transported depth itself, the velocity part
        ``alpha_velocity`` (dimswe.dg_forms.product_trace). So a uniform velocity stays uniform for any weights.
        With ``alpha_m`` there is no split: the plain upwind trace of m (None). Then a uniform velocity stays uniform only
        where alpha_m equals alpha_density.
        """
        if self.whole_momentum or self.velocity_switch.alpha_s == self.alpha_s.alpha_s:
            return None
        depth, m = self.vars.get_variable('h'), xvars[self.momentum.name]
        rho = self.transported_value(depth, xvars)
        switch, un = self._facet_options(depth, velocity)
        interior = product_trace(m, rho, upwind_weight(velocity.upwind, self.n, switch, un),
                                 upwind_weight(velocity.upwind, self.n, self.velocity_switch, un))
        if boundary_state is None or boundary_state.homogeneous:
            return interior, None
        un = normal_component(boundary_state.transport_velocity, self.n)
        exterior = exterior_product_trace(m, boundary_state.state[self.momentum.name], rho, boundary_state.state['h'],
                                          upwind_alpha(switch, un), upwind_alpha(self.velocity_switch, un))
        return interior, exterior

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
        # tangential parts on a sphere, the fields themselves on a flat mesh
        u, mtest = tangential(xvars[momentum.dfdx_name]), tangential(xhats[momentum.name])
        total_dens = self.total_density_func(xvars)

        velocity = self._velocity(u)
        # Diamond terms: the momentum test function in the velocity slot, still upwinded with u.
        test_velocity = self._velocity(mtest, upwind=u)
        boundary_state = self.boundary_state(xvars, t)
        trace = None if boundary_state is None else boundary_state.trace(momentum.name)
        rhs_expr = lie_derivative(momentum.form, velocity, m, mtest, self.velocity_switch, self.n, self.dx, self.dS,
                                  skip_cell_terms=self.skip_cell_terms(momentum), boundary=trace,
                                  facet_normal_velocity=normal_component(velocity.facet, self.n('+')) if self.on_surface else None,
                                  traces=self.momentum_traces(xvars, velocity, boundary_state))
        rhs_expr = rhs_expr + self.transport_terms(xvars, xhats, velocity, test_velocity, boundary_state)
        pressure = None if boundary_state is None else boundary_state.pressure_term(total_dens * mtest, self.n)
        if pressure is not None:
            rhs_expr = rhs_expr + pressure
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

    U forms: ``spatial-discretization.density_velocity`` (the density terms) and ``vorticity_velocity`` (the vorticity and
    Coriolis terms) are each ``F`` (as above) or ``U`` (default): the flow velocity recovered from the mass flux, of Wimmer,
    Cotter and Bauer (2020). U(w) in H(div) solves (rho z, U(w)) = (z, w) for all z, a discrete division by rho. F / rho
    and vtest / rho are replaced by U(F) and U(vtest), so the bracket stays antisymmetric.

    - F is the projection of rho v with the same measure, so U(F) = v to round-off. The densities are simply transported by
      v, whose normal component is single valued, so that the fluxes a U are polynomials.
    - U(vtest) needs no solve per test function. The terms of the momentum equation are G(U(vtest)), with
      G(z) = (omega + f, i_v^*(rho z)) - sum_a (B_a, L_z a) (the parts in U form). The dependent aux variable ``momentum_U``
      is P in H(div) with (rho z, P) = G(z) for all z, and then G(U(vtest)) = (rho P, U(vtest)) = (P, vtest).
    - Energy: (P, F) = (rho P, v) = G(v). The diamond part cancels the transport terms, and i_v^*(rho v) = 0.

    ``vorticity_velocity: U`` needs ``upwind_v: true``: the q variant has no division by rho to replace. There, and in 1D
    (no vorticity), the default is ``F``. The upwinded vorticity term in F form breaks down after bores have formed
    (spikes/density_advection/README.md).

    PV stabilization (``spatial-discretization.pv_stabilization``, 2D with ``upwind_v: false``): the vorticity term uses
    q* = q - tau (r - pi) of dimswe.pv_stabilization instead of q, which removes grid-scale potential vorticity and conserves
    energy as well. ``projected`` adds the dependent aux variable ``q_advection`` (pi). Its enstrophy guarantee needs h to be
    transported by the mass flux F that q sees (shares_mass_flux); otherwise the constructor warns.

    Variance form (``spatial-discretization.variance_form``, with ``density_velocity: F`` and no limited densities): every density but the
    depth is transported by the depth's mass flux times its ratio to the depth, in the form of dimswe.variance_form, which
    controls the variance of that ratio. ``alpha_depth`` (default ``alpha_density``) is then the depth's own upwinding weight; 0 gives h and q
    a common mass flux while the buoyancy stays upwinded. The ratios (``S_b``) are aux variables, dh/dt (``h_dot``) and the weighted
    potentials (``S_Y``) dependent ones.

    Boundaries: on natural and open essential faces the weak vorticity gets the boundary term of the velocity data;
    on walls (v . n = F . n = 0) it gets that of the interior velocity (free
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
        if parameters['spatial-discretization'].get('alpha_m') is not None:
            raise ValueError("spatial-discretization.alpha_m is an option of the LP bracket (CF has no momentum variable); use alpha_velocity")
        self.upwind_v = parameters['spatial-discretization']['upwind_v']
        has_u_vorticity = self.dim >= 2 and self.upwind_v
        self.density_velocity = transport_velocity_option(parameters, 'density_velocity', default='U')
        self.vorticity_velocity = transport_velocity_option(parameters, 'vorticity_velocity', default='U' if has_u_vorticity else 'F')
        self.divides_by_density = self.density_velocity == 'F'
        if self.vorticity_velocity == 'U' and not has_u_vorticity:
            raise ValueError("spatial-discretization.vorticity_velocity: U needs a vorticity term (2D or 3D) with upwind_v: true")
        self._set_variance_form(parameters, boundary)
        # The potential vorticity is stored in the (n-2)-forms of the curl-div complex (CG in 2D,
        # Hcurl in 3D), whose proxies are those of the vorticity 2-form in the grad-curl convention.
        self.vorticity_degree = self.dim - 2
        if spaces is not None and self.dim >= 2:
            self.q_space = form_space(spaces, self.vorticity_degree, self.dim, self.momentum.form.complex)
        if pv_stabilization_kind(parameters) != 'none' and (self.dim != 2 or self.upwind_v):
            raise ValueError("spatial-discretization.pv_stabilization needs a 2D model with upwind_v: false (the potential vorticity as an auxiliary variable)")
        self.pv_stabilization = PVStabilization.from_parameters(parameters, self.alpha_s.width, spaces)
        if self.pv_stabilization is not None and not self.shares_mass_flux():
            warnings.warn("spatial-discretization.pv_stabilization: the depth and the potential vorticity see different mass fluxes, so the "
                          "potential enstrophy can grow in spite of the stabilization. Set density_velocity: F, variance_form: true, alpha_depth: 0 and "
                          "positivity_limiter: {densities: []} for a common flux", stacklevel=2)

    def _set_variance_form(self, parameters, boundary):
        """Read and check ``variance_form`` and ``alpha_depth``; set variance_names (every density but h) and depth_switch."""
        key = "spatial-discretization."
        if parameters['spatial-discretization'].get('alpha_depth') is not None:
            self.depth_switch = shallow_water_upwind_switch(parameters, 'alpha_depth')
        if not uses_variance_form(parameters):
            if self.depth_switch != self.alpha_s:
                raise ValueError(key + "alpha_depth other than alpha_density needs variance_form: true (otherwise a buoyancy that is "
                                 "uniform does not stay uniform)")
            return
        densities = [var.name for var in self.active + self.inactive if var.is_density]
        if 'Eta' in densities:
            raise ValueError(key + "variance_form is not available for the entropy form (model.thermo_variable: entropy)")
        if self.density_velocity != 'F':
            raise ValueError(key + "variance_form needs density_velocity: F")
        if self.limited or self.ratio_limited:
            raise ValueError(key + "variance_form does not work with limited densities yet: set positivity_limiter: {densities: []}; the limiter has "
                             + str(self.limited + self.ratio_limited))
        if self.split_names:
            raise ValueError(key + "variance_form replaces the split form: set use_split_form: false")
        if boundary is not None and boundary.has_data_faces:
            raise ValueError(key + "variance_form is not available with natural or open boundary faces yet, only with walls and periodic meshes")
        self.variance_names = [name for name in densities if name != 'h']

    def shares_mass_flux(self):
        """Whether h is transported by the mass flux F of the vorticity term, dh/dt = -div F: density_velocity F, centred and not limited."""
        return self.density_velocity == 'F' and self.depth_switch.alpha_s == 0 and 'h' not in self.limited

    def get_aux_vars_list(self):
        """Return the list of auxiliary variable names required by this bracket.

        ``'q'`` when ``upwind_v`` is ``False`` and the mesh dimension is at least 2 (the CF path where
        ``q`` is solved implicitly), followed by the bound aux of the limited densities and the ratios of the variance form.
        """
        names = self.limiter_aux_names() + [ratio_to_depth_name(name) for name in self.variance_names]
        return ['q',] + names if self.dim >= 2 and not self.upwind_v else names

    def get_spacelist(self):
        """Return the function spaces corresponding to the auxiliary variables.

        The space of ``q`` (the (n-2)-forms: CG in 2D, Hcurl in 3D) when ``upwind_v`` is ``False``,
        followed by the spaces of the bound aux and of the ratios of the variance form.
        """
        spaces = self.limiter_aux_spaces() + [self.vars.get_variable(name).space(self.spaces) for name in self.variance_names]
        return [self.q_space,] + spaces if self.dim >= 2 and not self.upwind_v else spaces

    def density_transport_velocity(self, xvars):
        """U(F) = v (``density_velocity: U``) or F / rho, both upwinded with v."""
        v = xvars[self.momentum.name]
        if self.density_velocity == 'U':
            return TransportVelocity.from_field(v)
        return TransportVelocity.from_field(xvars[self.momentum.dfdx_name], scale=self.total_density_func(xvars), upwind=v)

    def weighted_diamond_quantities(self):
        """The active densities whose diamond terms are in U form."""
        return [var for var in self.active if var.is_density] if self.density_velocity == 'U' else []

    def has_weighted_momentum(self):
        """Whether the momentum equation has terms in U form, and so the dependent aux variable ``momentum_U``."""
        return self.vorticity_velocity == 'U' or bool(self.weighted_diamond_quantities())

    def has_projected_advection(self):
        """Whether the PV stabilization needs its projected advection pi, the dependent aux variable ``q_advection``."""
        return self.pv_stabilization is not None and self.pv_stabilization.kind == 'projected'

    def weighted_potential_quantities(self):
        """The active densities in variance form, which have the weighted potential Y = P(b B_a)."""
        return [var for var in self.active if var.name in self.variance_names]

    def get_dependent_aux(self):
        """The base class's fields, dh/dt and the weighted potentials of the variance form, with a U form the density-weighted part P of the
        momentum equation, and pi of the PV stabilization (class doc)."""
        fields = AdvectedQuantitiesBracket.get_dependent_aux(self)
        if self.variance_names:
            space = self.vars.get_variable('h').space(self.spaces)
            fields = fields + [(name, space) for name in [DEPTH_TENDENCY] + [weighted_potential_name(var.name) for var in self.weighted_potential_quantities()]]
        if self.has_weighted_momentum():
            fields = fields + [(WEIGHTED_MOMENTUM, self.momentum.space(self.spaces))]
        if self.has_projected_advection():
            fields = fields + [(PROJECTED_ADVECTION, self.q_space)]
        return fields

    def compute_dependent_aux_expressions(self, xvars, t, coeff, hats, expressions):
        """Add the base class's equations, those of the variance form, (rho z, P) = G(z), z the test function of P, and the equation of pi (class doc)."""
        AdvectedQuantitiesBracket.compute_dependent_aux_expressions(self, xvars, t, coeff, hats, expressions)
        if self.variance_names:
            velocity, hhat = self.density_transport_velocity(xvars), hats[DEPTH_TENDENCY]
            expressions[DEPTH_TENDENCY] = [inner(hhat, xvars[DEPTH_TENDENCY]) * self.dx, -self._depth_terms(xvars, velocity, velocity, hhat)]
            for var in self.weighted_potential_quantities():
                name = weighted_potential_name(var.name)
                expressions[name] = [inner(hats[name], xvars[name]) * self.dx,
                                     inner(hats[name], xvars[ratio_to_depth_name(var.name)] * xvars[var.dfdx_name]) * self.dx]
        if self.has_projected_advection():
            expressions[PROJECTED_ADVECTION] = self.pv_stabilization.projection_expressions(
                xvars['q'], xvars[self.momentum.dfdx_name], self.total_density_func(xvars), xvars[PROJECTED_ADVECTION],
                hats[PROJECTED_ADVECTION], self.dx)
        if not self.has_weighted_momentum():
            return
        z, rho = hats[WEIGHTED_MOMENTUM], self.total_density_func(xvars)
        velocity = self.density_transport_velocity(xvars)
        test_velocity = TransportVelocity.from_field(z, upwind=velocity.upwind)
        # the right-hand side has the signs of rhs (M dv/dt = -rhs)
        terms = [-term for var in self.weighted_diamond_quantities() for term in self._diamond(var, xvars, velocity, test_velocity)]
        if self.vorticity_velocity == 'U':
            terms.append(self.vorticity_terms(xvars, xvars[self.momentum.name], rho * z, self.boundary_state(xvars, t)))
        expressions[WEIGHTED_MOMENTUM] = [inner(z, rho * xvars[WEIGHTED_MOMENTUM]) * self.dx, sum(terms[1:], terms[0])]

    def vorticity_terms(self, xvars, flow, test, boundary_state):
        """The upwinded vorticity term and the Coriolis term, (omega + f, i_flow^* test) (2D and 3D, ``upwind_v: true``).

        (test, i_flow(omega)) = (omega, phi) with phi = i_flow^*(test) and the vorticity 2-form omega = d v of the
        grad-curl 1-form v, computed cellwise with the upwind trace of v (v's normal component is continuous, its
        tangential one upwinded). It is antisymmetric in (flow, test), so it conserves energy.

        Args:
            xvars: the state.
            flow, test: F and vtest / rho (F form), or v and rho z (U form).
            boundary_state: the BoundaryState of the natural faces, or None.
        """
        dim, v = self.dim, xvars[self.momentum.name]
        phi = interior_product_adjoint(flow, test, 2, dim, COVECTOR_COMPLEX)
        vtilde = upwind_trace(v, v, self.n, self.velocity_switch)
        expr = cellwise_weak_d(v, vtilde, phi, 1, dim, COVECTOR_COMPLEX, self.n, self.dx, self.dS)
        # Exterior-facet part of the weak d v (natural faces: upwinded with the velocity data; walls: the interior v)
        boundary_terms = self.vorticity_boundary_terms(v, phi, boundary_state)
        if not isinstance(boundary_terms, int):
            expr = expr + boundary_terms
        if self.has_coriolis:
            expr = expr + inner(test, interior_product(flow, self.coriolis, 2, 2, COVECTOR_COMPLEX)) * self.dx
        return expr

    def boundary_state(self, xvars, t):
        """As the base class; the U form also transports through homogeneous natural faces with U(F) = v."""
        state = AdvectedQuantitiesBracket.boundary_state(self, xvars, t)
        if state is not None and state.homogeneous and self.density_velocity == 'U':
            state = dataclasses.replace(state, transport_velocity=xvars[self.momentum.name])
        return state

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
            v_boundary = exterior_upwind_trace(v, v_exterior, boundary_state.transport_velocity, self.n, self.velocity_switch)
            terms = exterior_facet_pairing(v_boundary, z, 1, dim, COVECTOR_COMPLEX, self.n) * boundary_state.measure
        if self.wall_measure is not None:
            wall = exterior_facet_pairing(v, z, 1, dim, COVECTOR_COMPLEX, self.n) * self.wall_measure
            terms = wall if isinstance(terms, int) else terms + wall
        return terms

    def compute_q_expressions(self, xvars, t, coeff, xhats, expressions):
        """Populate ``expressions`` with the weak-form pair for the potential vorticity ``q``.

        Also adds the bound aux equations of the limited densities (AdvectedQuantitiesBracket) and the ratios of the variance form.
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
            expressions['q'] = self.potential_vorticity_equation(xvars, t, xvars['q'], xhats['q'])
        for name in self.variance_names:
            ratio = ratio_to_depth_name(name)
            expressions[ratio] = self.ratio_to_depth_equation(name, xvars, xvars[ratio], xhats[ratio])

    def ratio_to_depth_equation(self, name, xvars, b, bhat):
        """[lhs, rhs] of the ratio b of the density name to the depth, with the test function bhat (dimswe.variance_form)."""
        return ratio_equation(xvars[name], xvars['h'], b, bhat, self.dx)

    def potential_vorticity_equation(self, xvars, t, q, qhat):
        """[lhs, rhs] of the equation of the potential vorticity q with the test function qhat (compute_q_expressions)."""
        v = xvars[self.momentum.name]
        rhs = inner(v, codifferential(qhat, 2, self.dim, COVECTOR_COMPLEX)) * self.dx
        boundary_terms = self.vorticity_boundary_terms(v, qhat, self.boundary_state(xvars, t))
        if not isinstance(boundary_terms, int):
            rhs = rhs + boundary_terms
        if self.has_coriolis:
            rhs = rhs + inner(qhat, self.coriolis) * self.dx
        return [inner(qhat, self.total_density_func(xvars) * q) * self.dx, rhs]

    def transported_vorticity(self, xvars):
        """The potential vorticity of the vorticity term of the q variant: q, or the stabilized q*."""
        if self.pv_stabilization is None:
            return xvars['q']
        return self.pv_stabilization.stabilized(xvars['q'], xvars[self.momentum.dfdx_name], self.total_density_func(xvars), xvars.get(PROJECTED_ADVECTION))

    def has_common_mass_flux_form(self):
        """Whether every term of the bracket is linear in one mass flux, which mass_flux_terms needs: the q variant with the variance form."""
        return self.dim == 2 and not self.upwind_v and bool(self.variance_names)

    def _extra_flux_velocity(self, xvars, flux):
        """(the state's transport velocity, that of an extra mass flux, upwinded to the same side)."""
        velocity = self.density_transport_velocity(xvars)
        return velocity, TransportVelocity.from_field(flux, scale=self.total_density_func(xvars), upwind=velocity.upwind)

    def depth_tendency_equation(self, xvars, flux, tendency, hhat):
        """The form (hhat, tendency) - M(flux; hhat), which vanishes for the dh/dt that an extra mass flux causes."""
        velocity, extra = self._extra_flux_velocity(xvars, flux)
        return inner(hhat, tendency) * self.dx + self._depth_terms(xvars, velocity, extra, hhat)

    def mass_flux_terms(self, xvars, xhats, flux, depth_tendency):
        """What an extra mass flux adds to rhs, in the equations of h, the other advected quantities and, through q flux^perp, the velocity.

        So h, S, the tracers and the potential vorticity all see F + flux. The terms are those of rhs with flux in place of F. The pressure part
        of the momentum equation does not contain F, and the upwind sides and the stabilized q stay those of F.

        Args:
            xvars: the state and aux variables.
            xhats: the test functions.
            flux: the extra mass flux, in H(div) with no normal component on walls.
            depth_tendency: the dh/dt that it causes (depth_tendency_equation).
        """
        velocity, extra = self._extra_flux_velocity(xvars, flux)
        vtest = xhats[self.momentum.name]
        terms = [inner(vtest, interior_product(flux, self.transported_vorticity(xvars), 2, self.dim, COVECTOR_COMPLEX)) * self.dx,
                 self._depth_terms(xvars, velocity, extra, xhats['h'])]
        for var in self.active + self.inactive:
            if var.name in self.variance_names:
                terms += self._variance_transport(var, xvars, xhats[var.name], velocity, extra, depth_tendency)
            elif var.name != 'h':   # tracers that are no densities
                terms += self._transport(var, xvars, xhats[var.name], extra, None)
        return sum(terms[1:], terms[0])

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
            xhats: dict of test functions keyed like ``xvars``. With that of the velocity alone it is the momentum equation.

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
            if self.vorticity_velocity == 'F':
                rhs_expr = self.vorticity_terms(xvars, F, vtest / total_dens, boundary_state)
            # (vorticity_velocity: U is part of momentum_U, below)
        elif dim >= 2:
            # q = (omega + f) / rho has the Coriolis parameter in it; (F, i_F q) = 0, so the term
            # conserves energy for any q, also for the stabilized one
            rhs_expr = inner(vtest, interior_product(F, self.transported_vorticity(xvars), 2, dim, COVECTOR_COMPLEX)) * self.dx

        # Transport by F / rho (upwinded with v); the diamond terms carry the test velocity / rho.
        velocity = TransportVelocity.from_field(F, scale=total_dens, upwind=v)
        test_velocity = TransportVelocity.from_field(vtest, scale=total_dens, upwind=v)
        transport = self.transport_terms(xvars, xhats, velocity, test_velocity, boundary_state)
        pressure = None if boundary_state is None else boundary_state.pressure_term(vtest, self.n)
        if pressure is not None:
            transport = transport + pressure
        if self.has_weighted_momentum():
            # the terms in U form: G(U(vtest)) = (P, vtest)
            transport = transport + inner(vtest, xvars[WEIGHTED_MOMENTUM]) * self.dx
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
