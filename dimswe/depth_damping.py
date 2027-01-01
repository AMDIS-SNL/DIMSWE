"""The metric bracket ``depthdamping``: damping of grid-scale gravity waves in CF with a common mass flux (plans/pv-and-variance-transport-plan.md, section 3a).

The depth and the potential vorticity of CF see the same mass flux only if the depth is not upwinded (dimswe.pv_stabilization). Then nothing damps
the gravity waves, and behind bores the depth fills with grid-scale noise. Upwinding the depth within the Poisson bracket would bring the
mismatch back. This bracket damps the waves instead, leaves the potential vorticity alone and returns the energy that it takes as heat.

``form: divergence`` (divergence damping). With the mass flux F = dH/dv, the cellwise projection Pi that is defined below and

    r = div F - Pi div F,      nu = tau S / h,      tau = c_d Delta / (k c),      c = sqrt(S),

(Delta: cell size, k: degree of the densities + 1, c: the wave speed) the terms are

    (vhat, dv/dt) = -(div vhat, nu r),      (Shat, dS/dt) = (Shat / B_S, nu r^2).

- **Potential vorticity:** vhat = skewgrad(psi) has no divergence, so its equation does not change. Neither do those of h and of the tracers.
- **Energy:** (F, dv/dt) = -(div F, nu r) = -(1, nu r^2), since Pi is the projection with the weight nu. The heat returns exactly that.
- **Order:** Pi projects onto one degree less than that of div F. So only the highest degree in each cell is damped, and the
  term keeps the order of the scheme. Densities that are constant in the cells (order 1) have no such part: an error.
- It is a metric bracket: (A, B) = int nu T x[A] x[B] with x[A] = (1 - Pi) div A_v - (A_S / B_S) r and 1/T = S_S / B_S, so x[H] = 0, and the entropy
  production (S, S) = int nu r^2 S_S / B_S is not negative. The entropy's derivative cancels in the equations above.
- A steady flow with div F = 0, such as a lake at rest, is not changed.

``heat: false`` leaves the heat out. The total of S is then conserved, and the energy decreases.
"""
import dataclasses
import math
import warnings

from .operators import BracketBase, FunctionalBase
from .rk_tableaux import EXPLICIT_TABLEAUX
from .thermoviscous import DiffusiveTimeStep, lie_split_stage
from .ufl_helpers import ufl_attribute

DEPTHDAMPING = 'depthdamping'
#: Name of the dependent aux variable Pi div F.
RESOLVED_DIVERGENCE = 'div_F_resolved'
#: allowed values of depthdamping.form
FORMS = ('divergence',)
#: Largest eigenvalue times Delta^2 of (r[v], r[w]) with the velocity's mass matrix, by velocity element and degree of the densities: a cellwise bound,
#: on squares and on right isosceles triangles with unit legs. Families without an entry get no time-step check.
DAMPING_EIGENVALUES = {('RTCF', 1): 120.0, ('RTCF', 2): 331.7, ('RTCF', 3): 699.1, ('RT', 1): 128.6, ('RT', 2): 272.0, ('RT', 3): 468.9,
                       ('BDM', 1): 160.0, ('BDM', 2): 341.3}


@dataclasses.dataclass(frozen=True)
class DepthDampingConfig:
    """The parsed ``depthdamping`` block.

    Attributes:
        form: a name from FORMS.
        c_d: the constant of the time scale tau.
        heat: whether the energy that the damping takes returns as buoyancy.
    """

    form: str = 'divergence'
    c_d: float = 0.1
    heat: bool = True


def parse_depth_damping_config(parameters):
    """Parse and check the ``depthdamping`` block (absent: the defaults of DepthDampingConfig).

    Raises:
        ValueError: unknown keys or forms, a constant that is not a finite number ``> 0``, or a ``heat`` that is not a boolean.
    """
    block = dict(parameters.get(DEPTHDAMPING) or {})
    names = [field.name for field in dataclasses.fields(DepthDampingConfig)]
    unknown = sorted(set(block) - set(names))
    if unknown:
        raise ValueError("unknown " + DEPTHDAMPING + " keys " + str(unknown) + "; allowed: " + str(names))
    config = DepthDampingConfig(**block)
    if config.form not in FORMS:
        raise ValueError(DEPTHDAMPING + ".form must be one of " + str(list(FORMS)) + ", got " + repr(config.form))
    if isinstance(config.c_d, bool) or not isinstance(config.c_d, (int, float)) or not (math.isfinite(config.c_d) and config.c_d > 0):
        raise ValueError(DEPTHDAMPING + ".c_d must be a number > 0, got " + repr(config.c_d))
    if not isinstance(config.heat, bool):
        raise ValueError(DEPTHDAMPING + ".heat must be true or false, got " + repr(config.heat))
    return config


def check_depth_damping_formulation(names, formulation):
    """Require the CF model for ``depthdamping``.

    Args:
        names: the metric brackets of the model.
        formulation: ``'cf'``, ``'lp'`` or ``'h1'``.

    Raises:
        ValueError: for LP and H1.
    """
    if DEPTHDAMPING in names and formulation != 'cf':
        raise ValueError("model.metric_bracket " + DEPTHDAMPING + " is for the CF model (poisson_bracket: cf), got " + formulation.upper())


def damping_time_step(parameters, config, element, degree, cell_size, wave_speed, dt):
    """The explicit stability rule of the damping: ``dt_sub lambda_max <= beta_R``, the method's limit on the negative real axis.

    Around rest the damping is dv/dt = (c_d / k) Delta c grad(r), with lambda_max = c_d / (k Delta) c times DAMPING_EIGENVALUES. The eigenvalues of
    the waves are imaginary, so together with them the limit is somewhat smaller.

    Args:
        parameters: the full cfg dict.
        config: DepthDampingConfig.
        element: name of the velocity's element ('RTCF', 'RT', 'BDM').
        degree: degree of the densities.
        cell_size: the smallest cell.
        wave_speed: c.
        dt: the full time step.

    Returns:
        DiffusiveTimeStep, or None when the rule is not known: another element, a method without tableau, no numeric ``dt``, or no stage that
        advances the bracket.
    """
    method, constant = parameters['timestepping'].get('method'), DAMPING_EIGENVALUES.get((element, degree))
    stage = lie_split_stage(parameters, DEPTHDAMPING) if method == 'LieSplit' else (method, 1)
    if constant is None or stage is None or stage[0] not in EXPLICIT_TABLEAUX or isinstance(dt, bool) or not isinstance(dt, (int, float)):
        return None
    rate = config.c_d / (degree + 1) * constant * wave_speed / cell_size
    return DiffusiveTimeStep(stage[0], stage[1], dt / stage[1] * rate, EXPLICIT_TABLEAUX[stage[0]].real_limit)


class ResolvedDivergence(FunctionalBase):
    """``Pi div F`` of the module docstring: (p, nu Pi div F) = (p, nu div F) for all p of one degree less than div F in each cell.

    It reads F, which is an aux variable itself. So it is a dependent aux variable of the dynamics, and in the statistics it is
    solved after F (dimswe.statistics.projected_derivatives).

    Args:
        spaces: the model's spaces (None during symbolic tracing).
        degree: the degree of the densities, that of div F.
        weight: function of the state and aux variables that gives nu.
    """

    def __init__(self, spaces, degree, weight):
        """Store the spaces, the degree and the weight."""
        self.spaces, self.degree, self.weight = spaces, degree, weight

    def get_aux_vars_list(self):
        """``['div_F_resolved']``."""
        return [RESOLVED_DIVERGENCE]

    def get_spacelist(self):
        """The discontinuous space of one degree less than the densities, on the same kind of cells."""
        if self.spaces is None:
            return []
        from firedrake import FunctionSpace
        return [FunctionSpace(self.spaces.mesh, self.spaces.elements['DG'][0], self.degree - 1)]

    def compute_dfdx_expressions(self, xvars, t, coeff, xhats, expressions):
        """The weighted projection: one small system per cell, whose matrix depends on the state."""
        from firedrake import div, inner
        test, nu, dx = xhats[RESOLVED_DIVERGENCE], self.weight(xvars), self.spaces.dx
        expressions[RESOLVED_DIVERGENCE] = [inner(test, nu * xvars[RESOLVED_DIVERGENCE]) * dx, inner(test, nu * div(xvars['F'])) * dx]


class DepthDampingBracket(BracketBase):
    """Damping of grid-scale gravity waves of CF as a metric bracket (module docstring).

    Args:
        parameters: the configuration (``depthdamping`` block, ``timestepping``).
        spaces: the model's spaces (None during symbolic tracing).
        vars: the CF variable set in buoyancy form.
        hamiltonian: the model's Hamiltonian (its derivatives ``F`` and ``B_S`` are read).
        thermodynamics: the model's ModelThermodynamics (not used).
        entropy_functional: the model's MoistEntropy (``dSdS`` for the statistics).
        initcond: the initial condition (``g`` and ``H0`` give the wave speed of the time-step check).

    Raises:
        ValueError: an invalid block, the entropy form, a model that is not 2D, densities that are constant in the cells, or a
            ``LieSplit`` without an entry for the bracket.
    """

    name = DEPTHDAMPING

    def __init__(self, parameters, spaces, vars, hamiltonian, thermodynamics, entropy_functional, initcond):
        """Parse the block, check the model and set up the cell size and the filter."""
        self.config = parse_depth_damping_config(parameters)
        if vars.entropy_name != 'S':
            raise ValueError("model.metric_bracket " + self.name + " needs the buoyancy form (model.thermo_variable: buoyancy)")
        if parameters['mesh']['dim'] != 2:
            raise ValueError("model.metric_bracket " + self.name + " is for 2D models")
        if parameters['timestepping']['method'] == 'LieSplit' and lie_split_stage(parameters, self.name) is None:
            raise ValueError('model.metric_bracket lists ' + self.name + ', but no entry of timestepping.termlist advances it; list it with the '
                             'model: [model, ' + self.name + ']')
        self.parameters = parameters
        self.spaces = spaces
        self.hamiltonian = hamiltonian
        self.entropy_functional = entropy_functional
        self.rest_speed = math.sqrt(float(initcond.g) * float(initcond.H0))
        self.time_step = None
        if spaces is None:
            return
        from .meshes import cell_sizes
        from .metric_brackets import smallest_cell_size
        self.degree = spaces.elements['DG'][1]
        if self.degree < 1:
            raise ValueError("model.metric_bracket " + self.name + ": the densities are constant in each cell, so the divergence has no unresolved part; "
                             "use a higher spatial-discretization.order")
        self.cell_size, self.smallest_cell = cell_sizes(spaces.mesh), smallest_cell_size(spaces.mesh)
        self.filter = ResolvedDivergence(spaces, self.degree, self.viscosity)
        if parameters['timestepping'].get('dt_type', 'direct') == 'direct':
            self.set_timestep(parameters['timestepping'].get('dt'))

    def set_timestep(self, dt):
        """Check the time step against the stability limit of the damping, with the wave speed at rest (a warning beyond it).

        The model calls it again when ``dt_type: cfl`` has computed the step.
        """
        self.time_step = damping_time_step(self.parameters, self.config, self.spaces.elements['Hdiv'][0], self.degree, self.smallest_cell,
                                           self.rest_speed, dt)
        if self.time_step is not None and self.time_step.ratio > 1:
            warnings.warn(self.name + ': the time step is too large for the damping: ' + str(self.time_step) + '; reduce dt (or cfl_const) or c_d by the '
                          'factor ' + format(self.time_step.ratio, '.3g'), stacklevel=2)

    def setup_report(self):
        """Lines for the setup log: the form, the constant and the time-step ratio."""
        lines = [self.name + ': ' + self.config.form + ', c_d = ' + format(self.config.c_d, 'g') + ('' if self.config.heat else ', without heat')]
        return lines if self.time_step is None else lines + [self.name + ': ' + str(self.time_step)]

    # --- aux variables --------------------------------------------------------------------

    def hamiltonian_aux_names(self):
        """``F`` and, for the heat, ``B_S``."""
        return ['F', 'B_S'] if self.config.heat else ['F']

    def get_dependent_aux(self):
        """``div_F_resolved``, which reads F."""
        return list(zip(self.filter.get_aux_vars_list(), self.filter.get_spacelist()))

    def compute_dependent_aux_expressions(self, xvars, t, coeff, hats, expressions):
        """The equation of ``div_F_resolved`` (ResolvedDivergence)."""
        self.filter.compute_dfdx_expressions(xvars, t, coeff, hats, expressions)

    def derivative_sources(self):
        """[(functional, aux names)] that the entropy production reads, in the order in which the statistics solve them."""
        if not self.config.heat:
            return []
        return [(self.hamiltonian, ['F', 'B_S']), (self.entropy_functional, ['dSdS']), (self.filter, [RESOLVED_DIVERGENCE])]

    # --- the bracket ----------------------------------------------------------------------

    def viscosity(self, xvars):
        """``nu = tau S / h`` with ``tau = c_d Delta / (k sqrt(S))``: the coefficient of the divergence of the mass flux."""
        from firedrake import sqrt
        return self.config.c_d / (self.degree + 1) * self.cell_size * sqrt(xvars['S']) / xvars['h']

    def unresolved_divergence(self, xvars):
        """``r = div F - Pi div F``."""
        from firedrake import div
        return div(xvars['F']) - xvars[RESOLVED_DIVERGENCE]

    def energy_loss(self, xvars):
        """The density ``nu r^2`` of the rate at which the damping takes energy from the flow."""
        return self.viscosity(xvars) * self.unresolved_divergence(xvars) ** 2

    def rhs(self, xvars, t, coeff, xhats):
        """The terms of the module docstring, with the sign of ``M dx/dt + rhs = 0``."""
        from firedrake import div, inner
        form = inner(div(xhats['v']), self.viscosity(xvars) * self.unresolved_divergence(xvars)) * self.spaces.dx
        if self.config.heat:
            form = form - inner(xhats['S'], self.energy_loss(xvars) / xvars['B_S']) * self.spaces.dx
        return form

    # --- statistics -----------------------------------------------------------------------

    def production_processes(self):
        """``('waves',)``; none without heat, where the term is no metric bracket."""
        return ('waves',) if self.config.heat else ()

    def entropy_production_forms(self, xvars, coeff):
        """``{'waves': (S, S)}``, the integral of ``nu r^2 dSdS / B_S``."""
        if not self.config.heat:
            return {}
        return {'waves': self.energy_loss(xvars) * xvars['dSdS'] / xvars['B_S'] * self.spaces.dx}
