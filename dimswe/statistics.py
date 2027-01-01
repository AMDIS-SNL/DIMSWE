"""Scalar statistics for advected-density models.

This module computes conserved and diagnostic scalar quantities—total energy (with the latent
energy of moist models), total density, per-density totals, total water (moist models), total
entropy (thermal shallow water), the entropy production of the metric brackets (in total and by process),
cell-positivity extrema and, with the positivity limiter, its activity and Courant number—
accumulated into NumPy arrays over the course of a simulation run.

The main class is ``AdvDensStatistics``.  Three thin subclasses,
``AdvDensStatistics_LP``, ``AdvDensStatistics_CF``, and ``AdvDensStatistics_CF_H1``,
exist as formulation-specific hooks but currently add no extra behaviour.
"""
import numpy as np
from firedrake import assemble, Function, TrialFunction, TestFunction, grad, inner
from firedrake import LinearVariationalProblem, LinearVariationalSolver
from .assembly import OperatorRefreshingSolver, replace_operators_for_solver
from .differential_forms import FormType
from .parameters import overall_solver_parameters
from .positivity import CellPositivity
from .transport_operators import boundary_transport_terms
#Advected density statistics

#nD: total densities, total energy, total momenta (per component)

#2D/3D: total "PV"

#hamiltonian/bracket specific: total entropy, various energy comparments, likely some magnetic ones
#2D swe specific: total potential enstrophy


def positive_density_names(density_names):
    """The densities whose positivity is tracked: all but the entropy density ``Eta`` (arbitrary datum)."""
    return [name for name in density_names if name != 'Eta']


def total_entropy_density(thermodynamics, xn, coeff=None):
    """The entropy density ``h η``: the state's ``Eta`` in entropy form, else ``h η(S/h, Q_v/h)``.

    Args:
        thermodynamics: the model's ModelThermodynamics.
        xn: dict of state functions.
        coeff: coefficient dict (optimizable L, alpha) or None.
    """
    if 'Eta' in xn:
        return xn['Eta']
    entropy = thermodynamics.entropy_for(coeff)
    h = xn['h']
    qv = xn['Qv'] / h if entropy.moist else None
    return h * entropy.eta(xn['S'] / h, qv)


#: solver of the derivative projections of the entropy-production statistic
PROJECTION_SOLVER = {'ksp_type': 'preonly', 'pc_type': 'lu'}


class TangentialProjection:
    """The solve of one projected derivative on a sphere whose nodal values are kept tangential, as in the dynamics (dimswe.tangency).

    Args:
        lhs, rhs: the bilinear and the linear form of the projection.
        unknown: the Function to write.
        tangency: the TangencyConstraint of its space.
    """

    def __init__(self, lhs, rhs, unknown, tangency):
        """Store the equation; the mass matrix is inverted on the first solve."""
        from .assembly import MassSolver
        self.rhs, self.unknown = rhs, unknown
        self.solver = MassSolver(lhs, PROJECTION_SOLVER, options_prefix=unknown.name() + 'stat', tangency=tangency)

    def solve(self):
        """Solve at the current values of the state."""
        self.solver.solve(self.unknown, assemble(self.rhs))


def projected_derivatives(sources, xn, t, coeff=None, bcs=None, tangency=None):
    """The projected functional derivatives a dissipative term reads, computed from a state.

    For each (functional, names) of ``sources`` (a Hamiltonian or an entropy and the names of its aux variables),
    the functional's own aux equations ``(q, x)_dx = (q, raw)`` are solved for the named derivatives with a
    linear solver per derivative, so the result is the dynamics' discrete derivative at the state.

    Args:
        sources: list of (functional, list of aux names).
        xn: dict of state Functions.
        t: time (passed to the functional).
        coeff: coefficient dict (or None).
        bcs: optional function of (name, space): the essential conditions of a derivative (CF walls).
        tangency: optional function of (name, space): the TangencyConstraint of a derivative, or None (velocities on spheres).

    Returns:
        (state, solvers): xn extended with one Function per named derivative, and the solvers to call before use.
    """
    import ufl
    state = dict(xn)
    solvers = []
    for functional, names in sources:
        if not names:
            continue
        aux_names = functional.get_aux_vars_list()
        unknowns = {name: Function(space, name=name) for name, space in zip(aux_names, functional.get_spacelist())}
        tests = {name: TestFunction(unknowns[name].function_space()) for name in aux_names}
        expressions = {}
        functional.compute_dfdx_expressions(dict(state, **unknowns), t, coeff, tests, expressions)
        for name in names:
            lhs, rhs = expressions[name]
            lhs = ufl.replace(lhs, {unknowns[name]: TrialFunction(unknowns[name].function_space())})
            rhs, operator_values = replace_operators_for_solver(rhs, unknowns[name])
            constraint = tangency(name, unknowns[name].function_space()) if tangency else None
            if constraint is not None:
                solver = TangentialProjection(lhs, rhs, unknowns[name], constraint)
            else:
                problem = LinearVariationalProblem(lhs, rhs, unknowns[name], bcs=bcs(name, unknowns[name].function_space()) if bcs else None)
                # direct: the affinity is a near-cancelling difference of these derivatives near saturation
                solver = LinearVariationalSolver(problem, solver_parameters=PROJECTION_SOLVER, options_prefix=name + 'stat')
            solvers.append(solver if operator_values is None else OperatorRefreshingSolver(solver, [operator_values]))
            state[name] = unknowns[name]
    return state, solvers


class AdvDensStatistics():
    """Accumulates scalar statistics for an advected-density model run.

    At construction the statistic name list and storage arrays are built.  Before
    time-stepping, call ``create_statistics`` to assemble the UFL integral expressions
    once.  Then call ``compute_statistics`` at every statistics output step to evaluate
    those integrals and store the results.

    Args:
        spaces: the ``Spaces`` object containing the mesh measures ``dx`` and ``ds``.
        hamiltonian: the ``Hamiltonian`` instance used to compute total energy and
            to access the variable set for the density sum expression.
        vars: the ``VariableSet`` instance providing ``density_names`` and ``varlist``.
        initcond: the initial-condition object (not used directly, stored for subclasses).
        nstat: total number of statistics output steps; each statistic is a NumPy array
            of length ``nstat``.

    Attributes:
        statistic_names: list of string keys; one entry per tracked scalar.
        statistics: dict mapping each name to a ``numpy.ndarray`` of length ``nstat``.
    """
    def __init__(self, spaces, hamiltonian, vars, initcond, nstat, boundary=None, alpha_s=1.0):
        """Build statistic arrays and configure positivity tracking.

        Args:
            spaces: the ``Spaces`` object containing the mesh measures ``dx`` and ``ds``.
            hamiltonian: the ``Hamiltonian`` instance.
            vars: the ``VariableSet`` instance.
            initcond: the initial-condition object.
            nstat: total number of statistics output steps.
            boundary: optional ``dimswe.metriplectic_bcs.BoundaryData``; with natural or open essential
                faces it adds ``boundary_flux_<dens>``, the outward flux of every density through
                them (the rate at which ``total_<dens>`` decreases), with the bracket's upwinding
                ``alpha_s``. It is computed by the brackets' own boundary terms and equals the
                bracket's mass rate to round-off.
            alpha_s: upwind weight of the boundary fluxes: a ``dimswe.dg_forms.UpwindSwitch``
                (the brackets' switch, as built by the model) or a number (sign switch).
        """
        self.spaces = spaces
        self.hamiltonian = hamiltonian
        self.vars = vars
        self.density_names = vars.density_names
        self.initcond = initcond

        self.nstat = nstat
        self.statistics = {}
        self.statistics['total_energy'] = np.zeros(nstat)
        self.statistics['total_density'] = np.zeros(nstat)
        self.statistic_names = ['total_energy', 'total_density']
        # extra energy parts of the Hamiltonian (a learned internal or potential energy), so the
        # energy exchange with the rest of the total energy can be checked
        self.energy_statistic_names = list(getattr(hamiltonian, 'energy_statistic_names', lambda: [])())
        for name in self.energy_statistic_names:
            self.statistic_names.append(name)
            self.statistics[name] = np.zeros(nstat)
        for dens in self.density_names:
            self.statistic_names.append('total_' + dens)
            self.statistics['total_' + dens] = np.zeros(nstat)
        # Advected quantities that are not densities (k-form tracers with k < dim, TODO-diff-forms
        # step 5) have no total mass or positivity; their L2 norm is tracked instead. Only the
        # form-based variable sets (CF, LP) have them.
        self.form_tracer_names = [var.name for var in getattr(vars, 'variables', [])
                                  if var.role != 'momentum' and not var.is_density]
        for name in self.form_tracer_names:
            self.statistic_names.append('l2norm_' + name)
            self.statistics['l2norm_' + name] = np.zeros(nstat)
        self.boundary = boundary
        self.alpha_s = alpha_s
        if boundary is not None and boundary.has_data_faces:
            for dens in self.density_names:
                self.statistic_names.append('boundary_flux_' + dens)
                self.statistics['boundary_flux_' + dens] = np.zeros(nstat)

        if 'Qv' in vars.varlist:
            self.statistic_names.append('total_water')
            self.statistics['total_water'] = np.zeros(nstat)
        # thermal shallow water: the total entropy ∫ h η (total_energy includes the latent energy of mtswe,
        # so it is the moist energy that the phase change conserves)
        self.thermodynamics = getattr(hamiltonian, 'thermodynamics', None)
        if self.thermodynamics is not None:
            self.statistic_names.append('total_entropy')
            self.statistics['total_entropy'] = np.zeros(nstat)
        # dissipative terms (the metric brackets) whose entropy production is recorded; set by the
        # model with set_dissipative_terms
        self.dissipative_terms = []
        self.monitored = []
        # the processes whose production is recorded separately (more than one process)
        self.recorded_processes = []

        # the LimiterDiagnostics of the limited densities (set_limiter), or None
        self.limiter = None
        # the RatioLimiterDiagnostics of the densities limited by their ratio to h (set_ratio_limiter), or None
        self.ratio_limiter = None

        # positivity statistics: domain min and max of the cell means and whole-cell lower bounds
        # of every density (an own CellPositivity, since statistics are computed every stat step).
        # The entropy density Eta is not a positive quantity (an entropy's datum is arbitrary): skipped.
        self.positivity = CellPositivity(spaces, vars, positive_density_names(self.density_names),
                                         spaces.dx if spaces is not None else None)
        for name in self.positivity.statistic_names():
            self.statistic_names.append(name)
            self.statistics[name] = np.zeros(nstat)

        if not self.spaces is None:
            self.dx = spaces.dx
            self.ds = spaces.ds

    def set_dissipative_terms(self, terms):
        """Record the entropy production of these dissipative terms as the statistic ``entropy_production``.

        Each term (the metric brackets on CF/LP, ThreeWayMetricPhysics on H1) names its processes
        (``production_processes``), gives the form of each one's part of ``(S, S)`` (``entropy_production_forms``) and
        the projected derivatives it reads (``derivative_sources``). The statistic projects those derivatives from the
        state at every statistics step, as the dynamics does, so it is the semi-discrete rate ``dS/dt`` of the brackets
        (≥ 0), with their conditions at walls (``F`` on CF, ``F_v`` on H1).
        With more than one process, each is recorded too, as ``entropy_production_<process>``. A term can also name
        derivatives whose smallest value over the domain is recorded, as ``<name>_min`` (``monitored_derivatives``), and
        expressions whose largest nodal value is, as ``<name>_max`` (``monitored_maxima``).

        Args:
            terms: list of dissipative terms (empty: no statistic).
        """
        self.dissipative_terms = list(terms)
        if self.dissipative_terms and 'entropy_production' not in self.statistics:
            self.statistic_names.append('entropy_production')
            self.statistics['entropy_production'] = np.zeros(self.nstat)
        processes = [process for term in self.dissipative_terms for process in term.production_processes()]
        self.recorded_processes = processes if len(processes) > 1 else []
        for process in self.recorded_processes:
            self.statistic_names.append('entropy_production_' + process)
            self.statistics['entropy_production_' + process] = np.zeros(self.nstat)
        self.monitored = sorted({name for term in self.dissipative_terms for name in getattr(term, 'monitored_derivatives', tuple)()})
        for name in self.monitored:
            self.statistic_names.append(name + '_min')
            self.statistics[name + '_min'] = np.zeros(self.nstat)
        for term in self.dissipative_terms:
            for name in getattr(term, 'monitored_maxima_names', tuple)():
                self.statistic_names.append(name + '_max')
                self.statistics[name + '_max'] = np.zeros(self.nstat)

    def set_limiter(self, limiter):
        """Add the statistics of the positivity limiter (dimswe.limiter_diagnostics).

        The boundary fluxes of limited densities then use the limited value and its flux, as the bracket does.

        Args:
            limiter: the LimiterDiagnostics, or None (no limited density).
        """
        self.limiter = limiter
        if limiter is not None:
            for name in limiter.statistic_names():
                self.statistic_names.append(name)
                self.statistics[name] = np.zeros(self.nstat)

    def set_ratio_limiter(self, limiter):
        """Add the statistics of the ratio limiter of Eta and Qv (dimswe.limiter_diagnostics).

        Their boundary fluxes then use the limited values and their fluxes, as the bracket does.

        Args:
            limiter: the RatioLimiterDiagnostics, or None.
        """
        self.ratio_limiter = limiter
        if limiter is not None:
            for name in limiter.statistic_names():
                self.statistic_names.append(name)
                self.statistics[name] = np.zeros(self.nstat)

    def get_statistics_list(self):
        """Return the list of statistic names.

        Returns:
            List of string keys identifying each tracked scalar statistic.
        """
        return self.statistic_names

    def get_statistics(self):
        """Return the statistics dict.

        Returns:
            Dict mapping each statistic name to its ``numpy.ndarray`` of values.
        """
        return self.statistics

    def initialize(self, varexpr):
        """Perform any initialization that requires the initial variable expressions.

        This base implementation is a no-op; subclasses may override it.

        Args:
            varexpr: dict of initial UFL expressions keyed by variable name.
        """
        pass

    def create_statistics(self, xn, t, coeff):
        """Assemble the UFL integral expressions for all statistics.

        Must be called once before the first ``compute_statistics`` call.  Builds
        ``total_energy_expression``, ``total_density_expression``, per-density
        integrals, and (for moist models) the total water integral.

        Args:
            xn: dict of current state ``Function`` objects keyed by variable name.
            t: current time (a Firedrake ``Constant``).
            coeff: dict of model coefficient ``Function`` objects.
        """
        # total_energy_form lets a Hamiltonian integrate parts of its energy on other measures
        # (a learned energy on its quadrature point space); older Hamiltonian classes lack it
        if hasattr(self.hamiltonian, 'total_energy_form'):
            self.total_energy_expression = self.hamiltonian.total_energy_form(xn, coeff, self.dx)
        else:
            self.total_energy_expression = self.hamiltonian.compute_total_energy(xn)*self.dx
        self.energy_statistic_expressions = (self.hamiltonian.energy_statistic_forms(xn, coeff, self.dx)
                                             if self.energy_statistic_names else {})
        self.total_density_expression = self.hamiltonian.vars.get_total_density_expr(xn)*self.dx
        self.total_density_expressions = {}
        for dens in self.density_names:
            self.total_density_expressions[dens] = xn[dens]*self.dx
        self.squared_norm_expressions = {name: inner(xn[name], xn[name])*self.dx for name in self.form_tracer_names}
        if self.limiter is not None:
            self.limiter.create(xn, t)
        if self.ratio_limiter is not None:
            self.ratio_limiter.create(xn, t)
        self.boundary_flux_expressions = {}
        if self.boundary is not None and self.boundary.has_data_faces:
            # The outward flux of a density is the boundary term of its weak Lie derivative tested
            # with 1, built by the same code as in the brackets (boundary_transport_terms) and with
            # 1 as a Function of the density's own space, so that the integrand, and hence the
            # quadrature, are those of the bracket's mass rate (they agree to round-off).
            state = self.boundary.evaluate(xn, t)
            for dens in self.density_names:
                form, space = self._density_form_and_space(dens)
                one = Function(space).assign(1.0)
                value, switch, flux = xn[dens], self._boundary_switch(dens), None
                if self.limiter is not None and dens in self.limiter.densities:
                    # the bracket transports Lambda(a), with the flux of the limited densities
                    value, switch = self.limiter.limited(dens), self.limiter.switches[dens]
                    flux = self.limiter.boundary_flux(dens, state, form, self.spaces.n)
                elif self.ratio_limiter is not None and dens in self.ratio_limiter.densities:
                    # Eta and Qv in entropy form: limited by the local bounds of their ratio to h
                    value, switch = self.ratio_limiter.limited(dens), self.ratio_limiter.switches[dens]
                terms = boundary_transport_terms(form, state.trace(dens), value, one, switch, self.spaces.n, flux=flux)
                # zero data (a wall velocity given as 0) give no boundary term: no flux
                self.boundary_flux_expressions[dens] = None if isinstance(terms, int) else terms
        if 'Qv' in self.vars.varlist:
            self.water_expression = (xn['Qv'] + xn['Qr'] + xn['Qc'])*self.dx
        if self.thermodynamics is not None:
            self.entropy_expression = total_entropy_density(self.thermodynamics, xn, coeff)*self.dx
        self.production_solvers = []
        self.production_forms = {}
        self.monitored_functions = {}
        self.monitored_maxima = {}
        for term in self.dissipative_terms:
            state, solvers = projected_derivatives(term.derivative_sources(), xn, t, coeff, self._wall_conditions, self._tangency)
            self.production_solvers += solvers
            self.production_forms.update(term.entropy_production_forms(state, coeff))
            self.monitored_functions.update({name: state[name] for name in self.monitored if name not in self.monitored_functions and name in state})
            for name, (expression, space) in (term.monitored_maxima(state, coeff) if hasattr(term, 'monitored_maxima') else {}).items():
                self.monitored_maxima[name] = (expression, Function(space, name=name))
        self.positivity.create(xn)

    def _density_form_and_space(self, name):
        """(FormType, function space) of a density."""
        variable = self.vars.get_variable(name)
        return variable.form, variable.space(self.spaces)

    def _boundary_switch(self, name):
        """The upwind weight of the boundary flux of a density that is not limited."""
        return self.alpha_s

    def _tangency(self, name, space):
        """The constraint of a projected derivative that is a velocity with Cartesian components on a sphere, else None."""
        from .hyperthermoviscous import VELOCITY_LAPLACIAN
        from .meshes import is_surface_mesh
        from .tangency import TangencyConstraint
        velocities = getattr(self.vars, 'cartesian_velocities', None)
        if velocities is None or name not in velocities[1] + (VELOCITY_LAPLACIAN,) or not is_surface_mesh(self.spaces.mesh):
            return None
        return TangencyConstraint(space)

    def _wall_conditions(self, name, space):
        """The conditions of a projected derivative on the walls, as in the dynamics (``F`` on CF, ``F_v`` on H1)."""
        return [] if self.boundary is None else self.boundary.essential_bcs(space, 0, faces=self.boundary.constrained_aux_faces(name))

    def compute_statistics(self, step, stat_step):
        """Evaluate all statistics integrals and store results at ``stat_step``.

        Args:
            step: current time-step index (not stored; available for subclasses).
            stat_step: index into the statistics arrays at which to store results.
        """
        if self.limiter is not None:
            # before the boundary fluxes, which use the limited values
            self.limiter.compute()
        if self.ratio_limiter is not None:
            self.ratio_limiter.compute()
        self.statistics['total_energy'][stat_step] = assemble(self.total_energy_expression)
        for name, form in self.energy_statistic_expressions.items():
            self.statistics[name][stat_step] = assemble(form)
        self.statistics['total_density'][stat_step] = assemble(self.total_density_expression)
        for dens in self.density_names:
            self.statistics['total_' + dens][stat_step] = assemble(self.total_density_expressions[dens])
        for name in self.form_tracer_names:
            self.statistics['l2norm_' + name][stat_step] = np.sqrt(assemble(self.squared_norm_expressions[name]))
        for dens, expression in self.boundary_flux_expressions.items():
            self.statistics['boundary_flux_' + dens][stat_step] = 0.0 if expression is None else assemble(expression)
        if 'Qv' in self.vars.varlist:
            self.statistics['total_water'][stat_step] = assemble(self.water_expression)
        if self.thermodynamics is not None:
            self.statistics['total_entropy'][stat_step] = assemble(self.entropy_expression)
        if self.dissipative_terms:
            for solver in self.production_solvers:
                solver.solve()
            production = {process: float(assemble(form)) for process, form in self.production_forms.items()}
            self.statistics['entropy_production'][stat_step] = sum(production.values())
            for process in self.recorded_processes:
                self.statistics['entropy_production_' + process][stat_step] = production[process]
            for name, function in self.monitored_functions.items():
                with function.dat.vec_ro as values:  # over every rank
                    self.statistics[name + '_min'][stat_step] = values.min()[1]
            for name, (expression, function) in self.monitored_maxima.items():
                with function.interpolate(expression).dat.vec_ro as values:
                    self.statistics[name + '_max'][stat_step] = values.max()[1]
        self.positivity.compute()
        for name, value in self.positivity.domain_extrema().items():
            self.statistics[name][stat_step] = value
        if self.limiter is not None:
            for name, value in self.limiter.statistics(self.positivity).items():
                self.statistics[name][stat_step] = value
        if self.ratio_limiter is not None:
            for name, value in self.ratio_limiter.statistics().items():
                self.statistics[name][stat_step] = value
#Unclear if there is anything that differs here
#probably for computing PV, etc. there will be
class AdvDensStatistics_LP(AdvDensStatistics):
    """Statistics for the Lie-Poisson (LP) formulation.

    Currently identical to ``AdvDensStatistics``; reserved for future LP-specific
    statistics such as potential-vorticity diagnostics.
    """
    pass
#ADD MOMENTUM CONS CHECK HERE!

class AdvDensStatistics_CF(AdvDensStatistics):
    """Statistics for the curl-form (CF) formulation: those of ``AdvDensStatistics``, and with the potential vorticity q as an auxiliary
    variable (``upwind_v: false``) the potential enstrophy ``(q, h q) / 2``, as ``potential_enstrophy``. With the variance form
    (dimswe.variance_form) the variance ``(b, h b) / 2`` of the buoyancy b (the ratio of S to h) as ``buoyancy_variance``, and its smallest value
    at a node as ``buoyancy_min``, since nothing keeps b positive there."""

    #: the CF bracket whose equation defines q, or None (no potential enstrophy)
    vorticity_bracket = None
    #: the CF bracket whose equation defines the buoyancy of the variance form, or None (no buoyancy variance)
    variance_bracket = None

    def set_vorticity_bracket(self, bracket):
        """Record ``potential_enstrophy``, with q from the bracket's own equation, solved at every statistics step.

        Args:
            bracket: the CF bracket (``upwind_v: false``).
        """
        self.vorticity_bracket = bracket
        self.statistic_names.append('potential_enstrophy')
        self.statistics['potential_enstrophy'] = np.zeros(self.nstat)

    def set_variance_bracket(self, bracket):
        """Record ``buoyancy_variance`` and ``buoyancy_min``, with the buoyancy from the bracket's own equation, solved at every statistics step.

        Args:
            bracket: the CF bracket (``variance_form: true``).
        """
        self.variance_bracket = bracket
        for name in ('buoyancy_variance', 'buoyancy_min'):
            self.statistic_names.append(name)
            self.statistics[name] = np.zeros(self.nstat)

    def create_statistics(self, xn, t, coeff):
        """As the base class, with the solvers of q and of the buoyancy."""
        super().create_statistics(xn, t, coeff)
        if self.variance_bracket is not None:
            space = self.variance_bracket.vars.get_variable('S').space(self.spaces)
            self.buoyancy = Function(space, name='buoyancy_statistic')
            lhs, rhs = self.variance_bracket.ratio_to_depth_equation('S', xn, TrialFunction(space), TestFunction(space))
            self.buoyancy_solver = LinearVariationalSolver(LinearVariationalProblem(lhs, rhs, self.buoyancy, constant_jacobian=False),
                                                           solver_parameters=overall_solver_parameters['qdiag'], options_prefix='bstat')
            self.buoyancy_variance_expression = 0.5 * xn['h'] * self.buoyancy ** 2 * self.dx
        if self.vorticity_bracket is None:
            return
        space = self.vorticity_bracket.q_space
        q = Function(space, name='q_statistic')
        lhs, rhs = self.vorticity_bracket.potential_vorticity_equation(xn, t, TrialFunction(space), TestFunction(space))
        # q's matrix depends on the state, so the solver assembles it at every solve (LinearVariationalSolver's default)
        self.vorticity_solver = LinearVariationalSolver(LinearVariationalProblem(lhs, rhs, q, constant_jacobian=False),
                                                        solver_parameters=overall_solver_parameters['qdiag'], options_prefix='qstat')
        self.potential_enstrophy_expression = 0.5 * self.hamiltonian.vars.get_total_density_expr(xn) * inner(q, q) * self.dx

    def compute_statistics(self, step, stat_step):
        """As the base class, with the potential enstrophy and the variance and minimum of the buoyancy."""
        super().compute_statistics(step, stat_step)
        if self.variance_bracket is not None:
            self.buoyancy_solver.solve()
            self.statistics['buoyancy_variance'][stat_step] = assemble(self.buoyancy_variance_expression)
            with self.buoyancy.dat.vec_ro as values:
                self.statistics['buoyancy_min'][stat_step] = values.min()[1]
        if self.vorticity_bracket is not None:
            self.vorticity_solver.solve()
            self.statistics['potential_enstrophy'][stat_step] = assemble(self.potential_enstrophy_expression)

class AdvDensStatistics_CF_H1(AdvDensStatistics):
    """Statistics for the H1 curl-form formulation: those of ``AdvDensStatistics``, with the H1 variable set."""

    def _density_form_and_space(self, name):
        """(FormType, function space) of a density, which the H1 variable set has no FormVariable for."""
        dim = self.spaces.mesh.topological_dimension
        dim = dim() if callable(dim) else dim   # a method in older Firedrake versions
        return FormType(dim, dim, 'S', 'curl-div'), self.vars.get_spacelist()[self.vars.varlist.index(name)]

    def _boundary_switch(self, name):
        """The DG tracers that are not limited keep the sign switch of dg1limiter."""
        return self.alpha_s.alpha_s if name in self.vars.dg_inactive_density_names else self.alpha_s

# #add maxwell energy
# class MaxwellStatistics():
#     def __init__(self, spaces, hamiltonian, nstat):
#         self.spaces = spaces
#         self.statistic_names = ['total_energy', 'total_charge']
#         self.hamiltonian = hamiltonian
#         self.nstat = nstat
#
#
#         self.nstat = nstat
#         self.statistics = {}
#         self.statistics['total_charge'] = np.zeros(nstat)
#         self.statistics['total_energy'] = np.zeros(nstat)
#
#         if not self.spaces is None:
#             self.dx = spaces.dx
#             self.ds = spaces.ds
#             self.dD = Function(self.spaces.CG)
#
#     def initialize(self, varexpr):
#         pass
#
#     def create(self, xn, t, coeff):
# #THIS ENERGY EXPRESSION IS WRONG FOR STAGGERED INTEGRATORS!!!
#         self.total_energy_expression = self.hamiltonian.compute_total_energy(xn)*self.dx
#
#         D = xn['D']
#         Qhat = TestFunction(self.spaces.CG)
#         Qtrial = TrialFunction(self.spaces.CG)
# #ADD BOUNDARY EXPRESSION
#         dD_expression = -inner(grad(Qhat), D)*self.dx
#         a = inner(Qhat, Qtrial)*self.dx
#         dD_problem = LinearVariationalProblem(a, dD_expression, self.dD)
#         self.dD_solver = LinearVariationalSolver(dD_problem, solver_parameters=overall_solver_parameters['dD'], options_prefix='dD')
#         self.total_charge_expression = self.dD*self.dx
#
#     def compute(self, step, stat_step):
#         self.dD_solver.solve()
#         self.statistics['total_energy'][stat_step] = assemble(self.total_energy_expression)
#         self.statistics['total_charge'][stat_step] = assemble(self.total_charge_expression)

# class EulerMaxwellStatistics():
#     def __init__(self, spaces, nstat):
#         self.spaces = spaces
#         self.statistic_names = []
#
#     def initialize(self, varexpr):
#         pass
#
#     def create(self, xn, t, coeff):
#         pass
#
#     def compute(self, step, stat_step):
#         pass
#
#
#
# class ScalarWaveStatistics():
#     def __init__(self, spaces, nstat):
#         self.spaces = spaces
#         self.statistic_names = []
#
#     def initialize(self, varexpr):
#         pass
#
#     def create(self, xn, t, coeff):
#         pass
#
#     def compute(self, step, stat_step):
#         pass
#
# class MHDStatistics():
#     def __init__(self, spaces, nstat):
#         self.spaces = spaces
#         self.statistic_names = []
#
#     def initialize(self, varexpr):
#         pass
#
#     def create(self, xn, t, coeff):
#         pass
#
#     def compute(self, step, stat_step):
#         pass
