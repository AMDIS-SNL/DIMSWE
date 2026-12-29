"""Diagnostics of the positivity limiter (plans/dg-positivity-limiter-plan.md section 4.9).

The limiter keeps the cell means of a limited density non-negative only while the step satisfies a CFL
condition of its own. LimiterDiagnostics measures that condition, and how hard the limiter works, from
the state at the output steps:

- ``positivity_courant``: the positivity Courant number of the transport substep, the largest value over the
  cells. The cell means are guaranteed to stay non-negative while it is at most the SSP coefficient C of the
  integrator; a larger value gives one warning (the means may still stay non-negative: the condition is
  sufficient, not necessary). For tracers with ``flux: consistent`` it includes the ratio of the depth's facet value
  to the depth in the cell (ConsistentCourantRate).
- ``<dens>_limited_fraction``: the fraction of cells where the limiter raises the density's whole-cell
  minimum by more than its width.
- ``<dens>_theta_min``: the smallest scaling factor theta_K over those cells (1 without any).
- ``<dens>_limited_min``: the domain minimum of the whole-cell lower bound of Lambda(q). It is non-negative with
  ``bound: bernstein`` while the cell means are. With ``bound: zhang-shu`` positivity holds at the point set
  only, so it may be slightly negative.
- the DG0 field ``<dens>_theta``.

The Courant number is evaluated with the velocity of the state (v on CF and H1, m / h on LP, the prescribed
velocity of the advection model). The brackets transport with the projected flux of each stage, which differs
from it by the projection error.

The models build the object (limiter_diagnostics) and pass it to their statistics and diagnostics, which also
use it for the boundary fluxes of limited densities: they need Lambda(q), so the bound's aux variables.

RatioLimiterDiagnostics does the same for Eta and Qv in entropy form, which the CF/LP brackets limit by their ratios to h
(dimswe.ratio_limiter). There the limited value also needs the local bounds, which are step fields. Its statistics are

- ``<dens>_limited_fraction``: the fraction of cells where the transport's limiter acts: a Bernstein coefficient leaves the
  local bounds by more than the width;
- ``<dens>_theta_min``: the smallest scaling factor over those cells (1 without any);
- ``<dens>_ratio_min``, ``<dens>_ratio_max``: the domain extrema of the cell-mean ratio, which the limiter keeps from
  growing without sources (an entropy has no meaningful smallest value of its own, so there is no ``_limited_min``);

and the DG0 field ``<dens>_theta``.
"""
import warnings
from dataclasses import dataclass

import numpy as np

#: statistics of every limited density, in output order
DENSITY_STATISTICS = ('limited_fraction', 'theta_min', 'limited_min')
#: name of the positivity Courant number among the statistics
COURANT_NAME = 'positivity_courant'
#: statistics of every density limited by its ratio to h, in output order
RATIO_STATISTICS = ('limited_fraction', 'theta_min', 'ratio_min', 'ratio_max')


# ---------------------------------------------------------------------------------------------
# The substep that transports the limited densities
# ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class TransportSubstep:
    """How the time stepper advances a transport term.

    Attributes:
        method: the name of the Runge-Kutta method.
        fraction: its step as a fraction of timestepping.dt (1 / the entry's subcycle count).
        ssp_coefficient: the SSP coefficient C of the method (0 if it is not SSP).
    """
    method: str
    fraction: float
    ssp_coefficient: float


def transport_substep(parameters, terms):
    """The TransportSubstep that advances one of terms, or None if no integrator does.

    With several LieSplit entries, the one with the largest step relative to its SSP coefficient is returned.

    Args:
        parameters: the cfg dict (its timestepping section).
        terms: the names of the transport terms (['model'], or ['dg1limiter'] for the H1 tracers).
    """
    from .rk_tableaux import EXPLICIT_TABLEAUX
    timestepping = parameters.get('timestepping') or {}
    method = timestepping.get('method')
    if method == 'LieSplit':
        termlist = timestepping.get('termlist', [])
        subcycles = timestepping.get('subcycle_list') or [1] * len(termlist)
        entries = []
        for name, selected, subcycle in zip(timestepping.get('timestepper_list', []), termlist, subcycles):
            selected = selected if isinstance(selected, (list, tuple)) else [selected]
            if 'all' in selected or any(term in selected for term in terms):
                entries.append((name, 1.0 / int(subcycle)))
    else:
        entries = [(method, 1.0)] if method is not None else []
    substeps = []
    for name, fraction in entries:
        tableau = EXPLICIT_TABLEAUX.get(name)
        substeps.append(TransportSubstep(name, fraction, float(tableau.ssp_coefficient) if tableau is not None else 0.0))
    if not substeps:
        return None
    return max(substeps, key=lambda s: s.fraction / s.ssp_coefficient if s.ssp_coefficient > 0 else np.inf)


# ---------------------------------------------------------------------------------------------
# The positivity CFL condition
# ---------------------------------------------------------------------------------------------

def reference_facet_normals(factors):
    """The unit normals of the reference facets of a product of simplices, up to sign (a list of arrays).

    Args:
        factors: the dimensions of the simplex factors (dimswe.bernstein_basis.cell_simplex_factors).
    """
    dimension = sum(factors)
    normals, start = [], 0
    for dim in factors:
        for i in range(dim):
            normal = np.zeros(dimension)
            normal[start + i] = 1.0
            normals.append(normal)
        if dim > 1:
            # the facet opposite the origin, sum of the coordinates = 1
            normal = np.zeros(dimension)
            normal[start:start + dim] = 1.0 / np.sqrt(dim)
            normals.append(normal)
        start += dim
    return normals


class BernsteinCourantRate:
    """The positivity Courant number per unit time with the Bernstein bound (plan section 2.4).

    max_K max_j int_dK lambda B_j ds / Q_K(B_j), with the model's cell and facet rules and
    lambda = sqrt((u . n)^2 + width^2) of the facet velocity (the average of the two sides).

    Args:
        spaces: the DeRhamComplex.
        degree: the density's degree (int or tuple).
        velocity: the velocity expression (a scalar in 1D).
        width: the velocity scale of the flux (upwind_width).
        boundary_measure: the facet measure of the boundary faces with a flux, or None.
    """

    def __init__(self, spaces, degree, velocity, width, boundary_measure=None):
        from firedrake import FunctionSpace, TestFunction, as_vector, assemble, inner
        from .bernstein import BernsteinCoefficients
        self.spaces = spaces
        self.velocity = velocity
        self.width = width
        self.boundary_measure = boundary_measure
        coefficients = BernsteinCoefficients(spaces, degree)
        self.ncoeff = coefficients.ncoeff
        self.comm = spaces.mesh.comm
        test = TestFunction(coefficients.space)
        self.form = self.facet_form(inner(test, as_vector(coefficients.basis_functions)))
        volumes = assemble(TestFunction(FunctionSpace(spaces.mesh, 'DG', 0)) * spaces.dx).dat.data_ro
        weights = np.asarray(coefficients.mean_weights.dat.data_ro).reshape(-1, self.ncoeff)
        self.cell_integrals = weights * np.asarray(volumes).reshape(-1, 1)

    def facet_form(self, weighted):
        """The integral of lambda B_j over the facets of every cell; weighted = sum_j (test function j) B_j."""
        from firedrake import avg
        from .dg_forms import llf_speed, normal_component
        n = self.spaces.n
        speed = llf_speed(normal_component(avg(self.velocity), n('+')), self.width)
        form = (weighted('+') + weighted('-')) * speed * self.spaces.dS
        if self.boundary_measure is not None:
            form = form + weighted * llf_speed(normal_component(self.velocity, n), self.width) * self.boundary_measure
        return form

    def compute(self):
        """The rate at the current values of the velocity, the maximum over all ranks (1 / time)."""
        from firedrake import assemble
        facet_integrals = np.asarray(assemble(self.form).dat.data_ro).reshape(-1, self.ncoeff)
        return _global_max(facet_integrals / self.cell_integrals, self.comm)


class ConsistentCourantRate(BernsteinCourantRate):
    """The positivity Courant number per unit time of tracers with ``positivity_limiter.flux: consistent``.

    Their facet flux is h~ (u_n {r} + lambda [r] / 2) with r = A_L / h_L and h~ the facet value of the depth
    (dimswe.dg_forms.consistent_facet_flux). With u_n outward from the cell K it takes A_L h~ / h_K (u_n + lambda) / 2 out of K, and
    what it takes from the neighbour's ratio only adds to K. So the cell mean stays non-negative for dt times

        max_K max_j int_dK (h~ / h_K) (u_n + lambda) / 2 B_j ds / Q_K(B_j)  <= 1.

    h~ / h_K is about 1 on the outflow side of a fully upwinded depth, and (1 + h_neighbour / h_K) / 2 for a centred one: large where
    the depth rises steeply downstream. The factor (u_n + lambda) / 2 is kept, unlike the bound lambda of BernsteinCourantRate, because
    h~ / h_K can be large on inflow facets, where (u_n + lambda) / 2 is nearly 0.

    Args:
        spaces, degree, velocity, width: see BernsteinCourantRate.
        depth: the transported (limited) depth h_L, positive.
        depth_switch: the UpwindSwitch of the depth's facet value.
        boundary_state: the BoundaryState of the natural faces (their velocity and the depth outside), or None without them.
    """

    def __init__(self, spaces, degree, velocity, width, depth, depth_switch, boundary_state=None):
        self.depth = depth
        self.depth_switch = depth_switch
        self.boundary_state = boundary_state
        BernsteinCourantRate.__init__(self, spaces, degree, velocity, width)

    def facet_form(self, weighted):
        """The integral of (h~ / h_K) (u_n + lambda) / 2 B_j over the facets of every cell, u_n outward."""
        from firedrake import avg
        from .dg_forms import exterior_upwind_trace, llf_speed, normal_component, upwind_trace
        n, h = self.spaces.n, self.depth
        un = normal_component(avg(self.velocity), n('+'))
        speed = llf_speed(un, self.width)
        trace = upwind_trace(h, self.velocity, n, self.depth_switch, un)
        form = 0.5 * trace * (weighted('+') / h('+') * (speed + un) + weighted('-') / h('-') * (speed - un)) * self.spaces.dS
        state = self.boundary_state
        if state is not None:
            un = normal_component(state.transport_velocity, n)
            trace = exterior_upwind_trace(h, state.trace('h').exterior, state.transport_velocity, n, self.depth_switch)
            form = form + 0.5 * trace / h * weighted * (llf_speed(un, self.width) + un) * state.measure
        return form


class ZhangShuCourantRate:
    """The positivity Courant number per unit time with the Zhang-Shu point set (plan section 2.6).

    max_F sup_K sqrt((uhat . nhat_F)^2 + width^2 norm(J^-T nhat_F)^2) / t, where uhat = J^-1 u is the velocity in
    reference coordinates, nhat_F runs over the reference facet normals and t is the point set's CFL fraction:
    (u . n) ds = (uhat . nhat) abs(det J) dshat on every facet. The supremum is over the nodes of a DG space on the
    whole cell, so it is slightly larger than the value on the facets for a varying velocity.

    Args:
        spaces: the DeRhamComplex.
        bound: the density's ZhangShuBound (its point set).
        velocity, width: as for BernsteinCourantRate.
    """

    def __init__(self, spaces, bound, velocity, width):
        from firedrake import Function, FunctionSpace, as_vector, dot, sqrt
        from ufl.geometry import JacobianInverse
        from .bernstein_basis import cell_simplex_factors
        mesh = spaces.mesh
        self.comm = mesh.comm
        self.fraction = bound.point_set.cfl_fraction
        inverse = JacobianInverse(mesh)
        # a 1D velocity is a scalar
        vector = velocity if len(velocity.ufl_shape) else as_vector([velocity])
        reference_velocity = dot(inverse, vector)
        space = FunctionSpace(mesh, 'DG', max(spaces.order, 1))
        self.sample = Function(space)
        self.speeds = []
        for normal in reference_facet_normals(cell_simplex_factors(mesh.ufl_cell())):
            direction = as_vector([float(value) for value in normal])
            covector = dot(direction, inverse)
            self.speeds.append(sqrt(dot(direction, reference_velocity)**2 + width**2 * dot(covector, covector)))

    def compute(self):
        """The rate at the current values of the velocity, the maximum over all ranks (1 / time)."""
        largest = max(_global_max(self.sample.interpolate(speed).dat.data_ro, self.comm) for speed in self.speeds)
        return largest / self.fraction


def _global_max(values, comm):
    """The maximum of a numpy array over all ranks (-inf when it is empty everywhere)."""
    from mpi4py import MPI
    values = np.asarray(values)
    return comm.allreduce(float(values.max()) if values.size else -np.inf, op=MPI.MAX)


# ---------------------------------------------------------------------------------------------
# The diagnostics object
# ---------------------------------------------------------------------------------------------

class LimiterDiagnostics:
    """Limited values, scaling factors and the positivity Courant number of a state.

    One object serves the statistics and the diagnostics of a model. create() builds the solvers of the bound aux
    variables (the aux of the state belong to the time stepper's stages, so they are computed again here),
    compute() updates them, and statistics() evaluates the numbers.

    Args:
        spaces: the DeRhamComplex.
        config: the LimiterConfig.
        densities: the limited densities and their spaces, as (name, space) pairs.
        velocity: function (xn, t) -> the velocity expression that transports the densities.
        width: the velocity scale of their fluxes (upwind_width).
        substep: the TransportSubstep, or None (then there is no Courant number).
        dt: timestepping.dt (None with dt_type: cfl until set_timestep).
        switches: {density: the UpwindSwitch of its flux}, for the boundary fluxes.
        boundary_measure: the facet measure of the natural faces, or None.
        consistent: the densities with ``flux: consistent``. Their field of scaling factors is that of a - phibar h
            (dimswe.positivity_limiter.DepthRatioBound).
        boundary: the BoundaryData of the natural faces, or None: the condition of the consistent densities needs the depth outside.
    """

    def __init__(self, spaces, config, densities, velocity, width, substep, dt, switches=None, boundary_measure=None,
                 consistent=(), boundary=None):
        from firedrake import Function, FunctionSpace
        from .positivity_limiter import DepthRatioBound, density_degree, make_bound
        self.spaces = spaces
        self.config = config
        self.velocity = velocity
        self.velocity_width = width
        self.substep = substep
        self.dt = dt
        self.switches = dict(switches or {})
        self.boundary_measure = boundary_measure
        self.boundary = boundary
        self.densities = [name for name, _ in densities]
        self.degrees = {name: density_degree(space) for name, space in densities}
        self.bounds = {name: make_bound(spaces, self.degrees[name], name, config, suffix='_d') for name in self.densities}
        self.consistent = list(consistent)
        for name in self.consistent:   # limited in terms of the ratio to h, as in the bracket
            self.bounds[name] = DepthRatioBound(spaces, self.degrees[name], name, config, self.bounds['h'], suffix='_d')
        self.aux = {name: {aux: Function(space) for aux, space in zip(bound.aux_names, bound.aux_spaces)}
                    for name, bound in self.bounds.items()}
        self.DG0 = FunctionSpace(spaces.mesh, 'DG', 0)
        self.fields = {self.theta_name(name): Function(self.DG0, name=self.theta_name(name)) for name in self.densities}
        self.limited_minima = {name: Function(self.DG0) for name in self.consistent}
        self.solvers = []
        self.rates = []
        self.state = None
        self.warned = False

    @staticmethod
    def theta_name(density):
        """The name of the field of scaling factors of a density."""
        return density + '_theta'

    def field_names(self):
        """The names of the diagnostic fields."""
        return list(self.fields)

    def statistic_names(self):
        """The names of the statistics, in output order."""
        names = [density + '_' + suffix for density in self.densities for suffix in DENSITY_STATISTICS]
        return names + ([COURANT_NAME] if self.substep is not None else [])

    def set_timestep(self, dt):
        """Use the time step that is actually taken (Model.set_timestep, for dt_type: cfl)."""
        self.dt = dt

    def limited(self, density):
        """The limited value Lambda(q) of a density of the state given to create(), at the last compute()."""
        return self.bounds[density].limited(self.state[density], self._bound_aux(density))

    def _bound_aux(self, density):
        """What the bound of a density reads: its own aux Functions, and for a consistent one also h and those of h."""
        if density not in self.consistent:
            return self.aux[density]
        return {'h': self.state['h'], **self.aux['h'], **self.aux[density]}

    def boundary_flux(self, density, boundary_state, form, n):
        """The boundary value of the flux of a consistent density, or None: then the flux follows from its switch.

        Args:
            density: the density; form: its FormType.
            boundary_state: the BoundaryState; n: the FacetNormal.
        """
        if density not in self.consistent:
            return None
        from .dg_forms import exterior_consistent_flux
        return exterior_consistent_flux(self.limited(density), self.limited('h'), boundary_state.trace(density).exterior,
                                        boundary_state.trace('h').exterior, boundary_state.transport_velocity, n,
                                        self.switches['h'], self.switches[density].width, form.dim, form.complex)

    def create(self, xn, t):
        """Build the solvers and the Courant rates for the state xn (once; the statistics and diagnostics share it).

        Args:
            xn: dict of the state Functions.
            t: the time Constant.
        """
        if self.state is not None and all(xn[name] is self.state[name] for name in self.densities):
            return
        from firedrake import LinearVariationalProblem, LinearVariationalSolver, TestFunction, TrialFunction
        self.state = {name: xn[name] for name in self.densities}
        self.solvers = []
        for name, bound in self.bounds.items():
            hats = {aux: TestFunction(space) for aux, space in zip(bound.aux_names, bound.aux_spaces)}
            trials = {aux: TrialFunction(space) for aux, space in zip(bound.aux_names, bound.aux_spaces)}
            equations = bound.aux_expressions(xn[name], hats, trials)
            for aux, (lhs, rhs) in equations.items():
                problem = LinearVariationalProblem(lhs, rhs, self.aux[name][aux], constant_jacobian=True)
                self.solvers.append(LinearVariationalSolver(problem, solver_parameters={'ksp_type': 'preonly',
                                                                                       'pc_type': 'jacobi'}))
        self.rates = []
        if self.substep is not None:
            velocity = self.velocity(xn, t)
            # densities of one degree share the condition, and so do the consistent ones of one degree
            for name in {str(self.degrees[name]): name for name in self.consistent}.values():
                natural = self.boundary is not None and self.boundary.has_natural
                self.rates.append(ConsistentCourantRate(self.spaces, self.degrees[name], velocity, self.velocity_width, self.limited('h'),
                                                        self.switches['h'], self.boundary.evaluate(xn, t) if natural else None))
            for name in {str(degree): name for name, degree in self.degrees.items() if name not in self.consistent}.values():
                if self.config.bound == 'bernstein':
                    self.rates.append(BernsteinCourantRate(self.spaces, self.degrees[name], velocity, self.velocity_width,
                                                           self.boundary_measure))
                else:
                    self.rates.append(ZhangShuCourantRate(self.spaces, self.bounds[name], velocity, self.velocity_width))

    def compute(self):
        """Update the bound aux variables and the scaling factors from the current state."""
        # start from zero: the solver adds a correction to the old values, and the point sum of bound: zhang-shu
        # changes by many orders of magnitude, so the round-off of the old value could make the new one negative
        for aux in self.aux.values():
            for function in aux.values():
                function.assign(0.0)
        for solver in self.solvers:
            solver.solve()
        for name, bound in self.bounds.items():
            self.fields[self.theta_name(name)].interpolate(bound.theta(self._bound_aux(name)))
        for name, function in self.limited_minima.items():
            function.interpolate(self.bounds[name].limited_minimum(self._bound_aux(name)))

    def courant_number(self):
        """The positivity Courant number of the transport substep at the current state (one warning above C).

        Call compute() first: with consistent densities it depends on the limited depth.
        """
        if self.substep is None or not self.dt:
            return np.nan
        value = float(self.dt) * self.substep.fraction * max(rate.compute() for rate in self.rates)
        # a non-SSP substep is rejected by check_ssp_integrators, so C > 0 here
        if value > self.substep.ssp_coefficient and not self.warned:
            self.warned = True
            warnings.warn(f'the positivity Courant number {value:.3g} exceeds the SSP coefficient '
                          f'{self.substep.ssp_coefficient:.3g} of {self.substep.method}: the cell means of the limited '
                          f'densities {self.densities} may become negative. Use a smaller step (timestepping.dt, or more '
                          'subcycles of the transport)')
        return value

    def statistics(self, positivity):
        """{statistic name: value} at the current state; call compute() and positivity.compute() first.

        Args:
            positivity: the CellPositivity of the same state (its cell means and whole-cell minima).
        """
        from mpi4py import MPI
        comm = self.spaces.mesh.comm
        values = {}
        for name in self.densities:
            theta = np.asarray(self.fields[self.theta_name(name)].dat.data_ro)
            mean = np.asarray(positivity.fields[name + '_cellmean'].dat.data_ro)
            minimum = np.asarray(positivity.fields[name + '_cellmin'].dat.data_ro)
            # Lambda maps every Bernstein coefficient b to mean + theta (b - mean), so also the smallest one
            limited = mean + theta * (minimum - mean)
            if name in self.consistent:
                limited = np.asarray(self.limited_minima[name].dat.data_ro)
            # written so that a NaN counts as active and shows in the statistics
            active = ~(limited - minimum <= self.config.width_for(name))
            cells = comm.allreduce(int(theta.size), op=MPI.SUM)
            values[name + '_limited_fraction'] = comm.allreduce(int(np.count_nonzero(active)), op=MPI.SUM) / max(cells, 1)
            values[name + '_theta_min'] = comm.allreduce(float(np.min(theta[active])) if active.any() else 1.0, op=MPI.MIN)
            values[name + '_limited_min'] = comm.allreduce(float(np.min(limited)) if limited.size else np.inf, op=MPI.MIN)
        if self.substep is not None:
            values[COURANT_NAME] = self.courant_number()
        return values


# ---------------------------------------------------------------------------------------------
# The ratio-limited densities (entropy form)
# ---------------------------------------------------------------------------------------------

class RatioLimiterDiagnostics:
    """The values of Eta and Qv that the CF/LP bracket transports, at a state, and how hard their limiter works.

    One object serves the boundary fluxes and the statistics, and the diagnostics of a model, as LimiterDiagnostics.

    The bracket's limited value needs the Bernstein coefficients of h and of the density (aux variables of the stages) and
    the local bounds of the ratio (step fields). Both belong to the time stepper, so they are computed again here, with the
    bracket's own expressions. The bounds are those of a step that starts at the state, so the fluxes are those of
    the step's first stage.

    Args:
        spaces: the DeRhamComplex.
        bracket: the Poisson bracket, with a ratio_limiter.
    """

    def __init__(self, spaces, bracket):
        from firedrake import Function, FunctionSpace
        self.spaces = spaces
        self.bracket = bracket
        self.densities = list(bracket.ratio_limited)
        #: {density: the UpwindSwitch of its flux}
        self.switches = {var.name: bracket.limited_flux(var) for var in bracket.active if var.name in self.densities}
        self.solvers = []
        self.functions = []
        self.state = None
        self.values = None
        DG0 = FunctionSpace(spaces.mesh, 'DG', 0)
        self.fields = {self.theta_name(name): Function(DG0, name=self.theta_name(name)) for name in self.densities}
        self.ratios = {name: Function(DG0) for name in self.densities}
        self.excess = {name: Function(DG0) for name in self.densities}

    theta_name = staticmethod(LimiterDiagnostics.theta_name)

    def field_names(self):
        """The names of the diagnostic fields."""
        return list(self.fields)

    def statistic_names(self):
        """The names of the statistics, in output order."""
        return [density + '_' + suffix for density in self.densities for suffix in RATIO_STATISTICS]

    # The interface of a model that StepFields needs, for the bracket's step fields alone
    def get_step_field_levels(self, terms='all'):
        """The names of the bracket's step fields, level by level."""
        return self.bracket.step_field_levels()

    def compute_step_field_expressions(self, level, x, t, coeff, hats, terms='all'):
        """{name: right-hand side} of a level of the bracket's step fields."""
        return self.bracket.step_field_expressions(level, x, t, coeff, hats)

    def create(self, xn, t):
        """Build the solvers for the state xn (a dict of its Functions) and the time Constant t.

        Once per state: the statistics and the diagnostics share them.
        """
        if self.state is not None and all(xn[name] is function for name, function in self.state.items()):
            return
        self.state = dict(xn)
        from firedrake import Function, LinearVariationalProblem, LinearVariationalSolver, TestFunction, TrialFunction
        from .timestepping import StepFields
        self.solvers, self.functions, aux = [], [], {}

        def add(lhs, rhs, function):
            """One more linear problem with a cellwise diagonal mass matrix (DG0)."""
            problem = LinearVariationalProblem(lhs, rhs, function, constant_jacobian=True)
            self.solvers.append(LinearVariationalSolver(problem, solver_parameters={'ksp_type': 'preonly', 'pc_type': 'jacobi'}))
            self.functions.append(function)

        for name, bound in {'h': self.bracket.bounds['h'], **self.bracket.ratio_limiter.aux_bounds()}.items():
            hats = {a: TestFunction(space) for a, space in zip(bound.aux_names, bound.aux_spaces)}
            trials = {a: TrialFunction(space) for a, space in zip(bound.aux_names, bound.aux_spaces)}
            for (a, (lhs, rhs)), space in zip(bound.aux_expressions(xn[name], hats, trials).items(), bound.aux_spaces):
                aux[a] = Function(space)
                add(lhs, rhs, aux[a])
        fields = StepFields.create(self, 'all', dict(xn), t, None, self.spaces.dx)
        for k in range(fields.nlevels):
            add(*fields.equation(k), fields.functions[k])
        self.values = {**xn, **aux, **fields.values}

    def compute(self):
        """Update the coefficients, the bounds and the scaling factors from the current state.

        In order: each level of the bounds needs the lower ones.
        """
        for function, solver in zip(self.functions, self.solvers):
            # start from zero, as LimiterDiagnostics.compute: the power sums of the bounds span many orders of magnitude
            function.assign(0.0)
            solver.solve()
        for name in self.densities:
            ratio, theta, excess = self.bracket.ratio_limiter.activity(name, self.values)
            self.ratios[name].interpolate(ratio)
            self.fields[self.theta_name(name)].interpolate(theta)
            self.excess[name].interpolate(excess)

    def statistics(self):
        """{statistic name: value} at the last compute()."""
        from mpi4py import MPI
        comm = self.spaces.mesh.comm
        values = {}
        for name in self.densities:
            theta, ratio, excess = (np.asarray(function.dat.data_ro) for function in
                                    (self.fields[self.theta_name(name)], self.ratios[name], self.excess[name]))
            # written so that a NaN counts as active and shows in the statistics
            active = ~(excess <= self.bracket.limiter.width_for(name))
            cells = comm.allreduce(int(theta.size), op=MPI.SUM)
            values[name + '_limited_fraction'] = comm.allreduce(int(np.count_nonzero(active)), op=MPI.SUM) / max(cells, 1)
            values[name + '_theta_min'] = comm.allreduce(float(np.min(theta[active])) if active.any() else 1.0, op=MPI.MIN)
            values[name + '_ratio_min'] = -_global_max(-ratio, comm)
            values[name + '_ratio_max'] = _global_max(ratio, comm)
        return values

    def limited(self, density):
        """The limited value of a density of the state given to create(), at the last compute()."""
        return self.bracket.ratio_limiter.limited(density, self.values)
