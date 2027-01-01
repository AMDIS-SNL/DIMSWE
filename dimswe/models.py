"""Model factory and top-level model classes for DIMSWE.

This module provides ``get_model`` (the main entry point), the abstract ``Model``
base class, and two concrete subclasses:

- ``AdvDensH1Model``: the H1 curl-form advected-density model (CG velocity, mixed
  CG/DG densities, ``advdens-cf-h1`` type).
- ``MetriplecticModel``: metriplectic (Poisson + metric bracket) advected-density
  model for the CF and LP formulations (``metriplectic`` type).

``get_forcing_terms`` assembles the list of ``ForcingBase`` objects requested in
``model.forcing_terms``.
"""
import math
import warnings

from .hamiltonians import ThermalShallowWater_Hamiltonian_CF, ThermalShallowWater_Hamiltonian_LP
from .hamiltonians import ThermalShallowWaterEntropy_Hamiltonian_CF, ThermalShallowWaterEntropy_Hamiltonian_LP
from .moist_thermodynamics import ModelThermodynamics, thermo_variable_name
from .depth_damping import DEPTHDAMPING, DepthDampingBracket, check_depth_damping_formulation
from .wave_speed_metric import WAVESPEEDMETRIC, WaveSpeedMetricBracket, check_wave_speed_formulation
from .neural_hamiltonians import (NeuralThermalShallowWater_Hamiltonian_CF, NeuralThermalShallowWater_Hamiltonian_LP,
                                  NeuralThermalShallowWaterEntropy_Hamiltonian_CF,
                                  NeuralThermalShallowWaterEntropy_Hamiltonian_LP)
from .black_box_physics import BlackBoxPhysics
from .neural_physics import NeuralThreeWayPhysics
from .variables import ThermalShallowWaterVariables_CF_H1, MoistThermalShallowWaterVariables_CF_H1
from .variables import ThermalShallowWaterVariables_CF, MoistThermalShallowWaterVariables_CF
from .variables import ThermalShallowWaterVariables_LP, MoistThermalShallowWaterVariables_LP
from .statistics import AdvDensStatistics_CF_H1, AdvDensStatistics_CF, AdvDensStatistics_LP
from .diagnostics import AdvDensDiagnostics_CF_H1, AdvDensDiagnostics_CF, AdvDensDiagnostics_LP
from .dynamics import AdvDensCF_H1_Dynamics, MetriplecticDynamics, complete_model_thermo_expressions
from .initial_conditions import get_advdens_initcond
from .meshes import cartesian_velocity_degree, get_mesh_and_spaces, is_surface_mesh, surface_mesh_degree
from .nondimensional import check_model_units
from .output_units import read_physical_scales
from .poisson_brackets import CurlForm_AdvectedQuantities_Bracket, LiePoisson_AdvectedQuantities_Bracket
from .entropies import EmptyEntropy, MoistEntropy
from .metric_brackets import (THERMOVISCOUSMETRIC, THREEWAYMETRIC, ThermoViscousMetricBracket, ThreeWayMetricBracket,
                              ThermoViscousMetricPhysics, ThreeWayMetricPhysics)
from .hyperthermoviscous import (HYPERTHERMOVISCOUSMETRIC, HYPERVISCOUS_MOMENTUM, VELOCITY_LAPLACIAN, HyperThermoViscousMetricBracket,
                                 HyperThermoViscousMetricPhysics, smooths_depth)
from .dissipation import Hyperviscosity
from .physics import ThreeWayPhysics
from .transport_operators import DG1LimiterTransport
from .ratio_limiter import RatioLimiter, check_ratio_limiter_entry
from .positivity_limiter import (LimiterConfig, PositivityLimiter, check_positivity_limiter_entry,
                                 limiter_report, shallow_water_limiter)
from .metriplectic_bcs import build_boundary_data, build_h1_boundary
from .assembly import zero_bc_rows
from .dg_forms import shallow_water_upwind_switch

from firedrake import Constant, inner, assemble

LEARNED_HAMILTONIAN_SUFFIX = '-nn'
#: model.metric_bracket values (one name or a list of them)
METRIC_BRACKETS = (THREEWAYMETRIC, THERMOVISCOUSMETRIC, WAVESPEEDMETRIC, HYPERTHERMOVISCOUSMETRIC, DEPTHDAMPING)
#: forcing terms that carry their own phase change (the fast limit, learned physics): not with threewaymetric
FAST_LIMIT_PHYSICS = ('threewayphysics', 'neuralthreewayphysics', 'blackboxphysics')


def metric_bracket_names(parameters):
    """The metric brackets of ``model.metric_bracket``, in cfg order, checked.

    The entry is one name, a list of names, or ``none`` (the default: no metric bracket).

    Returns:
        tuple of names from METRIC_BRACKETS.

    Raises:
        ValueError: an unknown or repeated name, or threewaymetric together with threewayphysics,
            neuralthreewayphysics or blackboxphysics (the phase change would be counted twice).
    """
    value = (parameters.get('model') or {}).get('metric_bracket') or 'none'
    names = tuple(value) if isinstance(value, (list, tuple)) else () if value == 'none' else (value,)
    unknown = [name for name in names if name not in METRIC_BRACKETS]
    if unknown:
        raise ValueError("model.metric_bracket must be none, or one or a list of " + str(list(METRIC_BRACKETS)) + ", got "
                         + repr(value))
    if len(set(names)) != len(names):
        raise ValueError("model.metric_bracket lists a bracket twice: " + repr(value))
    if THREEWAYMETRIC in names:
        both = [term for term in parameters['model'].get('forcing_terms') or [] if term in FAST_LIMIT_PHYSICS]
        if both:
            raise ValueError("model.metric_bracket threewaymetric already carries the phase change; remove "
                             + str(both) + " from model.forcing_terms")
    return names


def split_hamiltonian_name(name):
    """Split model.hamiltonian into (analytic name, learned).

    'tswe-nn' and 'mtswe-nn' select the analytic 'tswe'/'mtswe' variables with a learned potential
    or internal energy (dimswe.neural_hamiltonians, plans/jax-nn-plan.md section 4).
    """
    if name.endswith(LEARNED_HAMILTONIAN_SUFFIX):
        return name[:-len(LEARNED_HAMILTONIAN_SUFFIX)], True
    return name, False


def check_surface_support(parameters, mesh, initcond):
    """Raise on an immersed surface (sphere, torus, ...) for the shallow-water models and cases that do not work there.

    The CF model works there, whose velocity space H(div) is tangential to the surface, and the H1 and LP models, whose three velocity or
    momentum components are kept tangential by the mass solves (dimswe.tangency; spheres only). The initial condition must be written for surfaces
    (``IC.supports_surfaces``): the planar cases have two velocity components and a box as their domain.

    Args:
        parameters: the cfg dict.
        mesh: the model's mesh.
        initcond: the model's initial condition.

    Raises:
        ValueError: an unsupported model or initial condition.
    """
    if not is_surface_mesh(mesh):
        return
    where = " on immersed surfaces (mesh.type: " + str(parameters['mesh']['type']) + ")"
    name = {'advdens-cf-h1': 'H1', 'metriplectic': str(parameters['model']['poisson_bracket']).upper()}.get(parameters['model']['type'])
    if name not in ('CF', 'LP', 'H1'):
        raise ValueError("only the CF and LP models (model.type: metriplectic) and the H1 model (advdens-cf-h1) run" + where)
    if not getattr(initcond, 'supports_surfaces', False):
        raise ValueError("initial-conditions.name: " + str(parameters['initial-conditions'].get('name')) + " is a planar case and "
                         "is not defined" + where)
    order, degree = int(parameters['spatial-discretization']['order']), surface_mesh_degree(parameters)
    if name in ('H1', 'LP'):
        velocity_degree = cartesian_velocity_degree(parameters)
        if velocity_degree < 1:
            raise ValueError("the LP model needs a momentum that varies in the cells" + where + ", as a constant vector is not tangential to them: "
                             "use spatial-discretization.order: 2 or higher (family P+: 3 or higher)")
        if degree < velocity_degree:
            warnings.warn("mesh.degree: " + str(degree) + " is below the degree " + str(velocity_degree) + " of the " + name + " velocity, which reduces "
                          "the order of accuracy; leave mesh.degree out to use " + str(velocity_degree), stacklevel=2)
        elif name == 'H1' and degree > order:
            warnings.warn("mesh.degree: " + str(degree) + " is above the degree " + str(order) + " of the H1 velocity, so hyperviscosity slightly "
                          "damps solid-body rotation; leave mesh.degree out to use " + str(order), stacklevel=2)
    elif order >= 2 and degree < 2:
        warnings.warn("mesh.degree: 1 gives flat cells, which limit the accuracy to second order; use mesh.degree: 2 with "
                      "spatial-discretization.order " + str(parameters['spatial-discretization']['order']), stacklevel=2)


def thermal_shallow_water_hamiltonian(form, vars, spaces, parameters, initcond, learned, thermodynamics=None):
    """Build the CF or LP thermal shallow-water Hamiltonian, analytic or with a learned energy.

    The form of the thermodynamics follows the variable set: ``vars.entropy_name`` ``'S'`` (buoyancy form)
    or ``'Eta'`` (entropy form, ThermalShallowWaterEntropy_Hamiltonian_CF/_LP).

    Args:
        form: 'cf' or 'lp'.
        vars: the variable set.
        spaces: the DIMSWE spaces.
        parameters: the configuration (the learned Hamiltonian reads its 'neural_hamiltonian' block).
        initcond: the initial condition (default reference scales of the learned Hamiltonian).
        learned: build ``NeuralThermalShallowWater_Hamiltonian_CF`` or ``_LP`` instead of the analytic class.
        thermodynamics: the model's ModelThermodynamics (latent energy; entropy form), or None.

    In entropy form a learned Hamiltonian (``NeuralThermalShallowWaterEntropy_Hamiltonian_CF``/``_LP``) learns the
    thermodynamic energy ``ϖ h ϑ`` (energy parts ``equation_of_state`` and ``potential``, plan section 8.1).
    """
    entropy_form = getattr(vars, 'entropy_name', 'S') == 'Eta'
    if learned and entropy_form:
        cls = (NeuralThermalShallowWaterEntropy_Hamiltonian_CF if form == 'cf'
               else NeuralThermalShallowWaterEntropy_Hamiltonian_LP)
        return cls(vars, spaces, parameters, initcond, thermodynamics)
    if entropy_form:
        cls = ThermalShallowWaterEntropy_Hamiltonian_CF if form == 'cf' else ThermalShallowWaterEntropy_Hamiltonian_LP
        return cls(vars, spaces, thermodynamics)
    if learned:
        cls = NeuralThermalShallowWater_Hamiltonian_CF if form == 'cf' else NeuralThermalShallowWater_Hamiltonian_LP
        hamiltonian = cls(vars, spaces, parameters, initcond)
        hamiltonian.thermodynamics = thermodynamics
        return hamiltonian
    cls = ThermalShallowWater_Hamiltonian_CF if form == 'cf' else ThermalShallowWater_Hamiltonian_LP
    hamiltonian = cls(vars, spaces)
    hamiltonian.thermodynamics = thermodynamics
    return hamiltonian


def get_forcing_terms(parameters, vars, spaces, initcond, hamiltonian=None, thermodynamics=None, derivatives='projected',
                      positivity_densities=None, ratio_variables=None, depth_space=None, limiter=None, boundary=None):
    """Instantiate and return the list of forcing-term objects requested in ``model.forcing_terms``.

    Supported names are ``'hyperviscosity'``, ``'threewayphysics'``, ``'neuralthreewayphysics'``
    (learned rates, Firedrake main), ``'blackboxphysics'`` (free learned sources, Firedrake main), ``'dg1limiter'`` and ``'positivitylimiter'`` (the positivity limiter
    applied to the state, plans/dg-positivity-limiter-plan.md section 4.5).
    (The former ``'cgtransport'`` term is gone: the H1 dynamics transport the CG tracers of
    ``model.tracer_names`` themselves, and the CF/LP brackets transport all tracers.)

    Args:
        parameters: nested config dict.
        vars: variable-set object for the model.
        spaces: Firedrake spaces object.
        initcond: initial-condition object (passed to ``ThreeWayPhysics``).
        hamiltonian: the model's Hamiltonian (the moist physics reads its energy derivative ``B_S``).
        thermodynamics: the model's ModelThermodynamics (entropy, latent energy), or None.
        derivatives: ``'projected'`` (CF/LP: the physics reads the projected aux ``B_S``) or ``'raw'``
            (H1: the pointwise ``h/2 + b``, which is the discrete derivative there).
        positivity_densities: the densities ``positivitylimiter`` limits, as (name, space) pairs: the limited
            DG tracers (H1) or the limited inactive densities (CF/LP). It needs at least one.
        ratio_variables: {name: FormVariable} of h and the densities ``ratiolimiter`` limits (CF/LP entropy form).
        depth_space: the space of h (CF/LP), which ``positivity_limiter.flux: consistent`` needs.
        limiter: the LimiterConfig of the bracket (CF/LP), so that ``positivitylimiter`` and the transport use one flux
            setting. None (H1): that of the cfg.
        boundary: the H1Boundary of the H1 model (``dg1limiter``), or None.

    Returns:
        List of ``ForcingBase`` instances in the order given by ``model.forcing_terms``.
    """
    forcing_terms = []
    for forcing_term in parameters['model']['forcing_terms']:
        if forcing_term == 'hyperviscosity':
            forcing_terms.append(Hyperviscosity(parameters, vars, spaces))
        elif forcing_term == 'threewayphysics':
            forcing_terms.append(ThreeWayPhysics(parameters, vars, spaces, initcond, hamiltonian=hamiltonian,
                                                 thermodynamics=thermodynamics, derivatives=derivatives))
        elif forcing_term == 'neuralthreewayphysics':
            forcing_terms.append(NeuralThreeWayPhysics(parameters, vars, spaces, initcond, hamiltonian=hamiltonian,
                                                       thermodynamics=thermodynamics, derivatives=derivatives))
        elif forcing_term == 'blackboxphysics':
            forcing_terms.append(BlackBoxPhysics(parameters, vars, spaces, initcond, hamiltonian=hamiltonian,
                                                 thermodynamics=thermodynamics, derivatives=derivatives))
        elif forcing_term == 'dg1limiter':
            forcing_terms.append(DG1LimiterTransport(parameters, vars, spaces, boundary=boundary))
        elif forcing_term == 'positivitylimiter':
            if not positivity_densities:
                raise ValueError("model.forcing_terms lists positivitylimiter, but no density it may limit is limited: "
                                 "it limits the DG tracers (H1) or the inactive densities (CF/LP) of "
                                 "spatial-discretization.positivity_limiter.densities")
            check_positivity_limiter_entry(parameters)
            config = limiter if limiter is not None else LimiterConfig.from_parameters(parameters.get('spatial-discretization'))
            forcing_terms.append(PositivityLimiter(parameters, spaces, list(positivity_densities), config, depth_space=depth_space))
        elif forcing_term == 'ratiolimiter':
            if not ratio_variables:
                raise ValueError("model.forcing_terms lists ratiolimiter, but no density is limited by its ratio to h: it "
                                 "limits Eta and Qv of the CF/LP models in entropy form (model.thermo_variable: entropy, "
                                 "spatial-discretization.positivity_limiter.ratio_bounds)")
            check_ratio_limiter_entry(parameters)
            config = LimiterConfig.from_parameters(parameters.get('spatial-discretization'))
            forcing_terms.append(RatioLimiter(parameters, spaces, ratio_variables, config, hamiltonian=hamiltonian))
        else:
            raise ValueError("forcing term " + forcing_term + " is unknown")
    return forcing_terms

class Model():
    """Abstract base class for all DIMSWE time-dependent models.

    Thin delegation layer: every public method forwards to ``self.dynamics``
    (a ``Dynamics`` subclass), ``self.diagnostics`` or ``self.statistics``.
    Concrete subclasses (``AdvDensH1Model``, ``MetriplecticModel`` and
    ``dimswe.advection.AdvectionModel``) build those objects in their ``__init__``
    and may override ``create_initcond``.

    Attributes:
        limiter_diagnostics: the dimswe.limiter_diagnostics.LimiterDiagnostics that the statistics and the
            diagnostics share, or None (no limited density, or a model built without them).
        ratio_limiter_diagnostics: the same for Eta and Qv in entropy form, a RatioLimiterDiagnostics, or None.
    """

    limiter_diagnostics = None
    ratio_limiter_diagnostics = None

    def get_max_wavespeed(self):
        """Return the maximum wavespeed estimate from the dynamics object (used by dt_type: cfl).

        Raises:
            NotImplementedError: the model's dynamics provide no wave speed, so dt_type: cfl is
                not available for it.
        """
        if not hasattr(self.dynamics, 'get_max_wavespeed'):
            raise NotImplementedError("dt_type: cfl is not available for " + type(self).__name__
                                      + " (no maximum wave speed); use dt_type: direct")
        return self.dynamics.get_max_wavespeed()

    def set_timestep(self, dt):
        """Pass the time step to the terms and diagnostics that depend on it (ThreeWayPhysics; the check of
        thermoviscousmetric; the positivity Courant number).

        run_model calls this after dt_type: cfl has computed the step, before the time stepper
        builds any rhs form; terms without a ``set_timestep`` method are left unchanged.

        Args:
            dt: the time step (a positive float).
        """
        for term in self._terms():
            if hasattr(term, 'set_timestep'):
                term.set_timestep(dt)
        # the positivity Courant number of the statistics
        if self.limiter_diagnostics is not None:
            self.limiter_diagnostics.set_timestep(dt)

    def _terms(self):
        """The metric brackets and the forcing terms of the dynamics."""
        return list(getattr(self.dynamics, 'metric_brackets', [])) + list(getattr(self.dynamics, 'forcing_terms', []))

    def term_reports(self):
        """Lines the model's metric brackets and forcing terms give for the setup log (``setup_report``)."""
        return [line for term in self._terms() if hasattr(term, 'setup_report') for line in term.setup_report()]

    @property
    def initial_state_limiter(self):
        """The positivity limiter applied to the projected initial state, or None.

        A dimswe.positivity_limiter.InitialStateLimiter when the dynamics limit densities with
        positivity_limiter.initial_condition (the default). initialize applies it, and
        ParametricInitialCondition applies it with its derivatives, so both give the same state.
        """
        return getattr(self.dynamics, 'initial_state_limiter', None)

    def get_cfl_spacing(self, cell_spacing):
        """The length scale of dt_type: cfl, from the smallest cell spacing of the mesh.

        The default is the cell spacing itself (the convention of the advection model);
        high-order models may use a node spacing instead (see AdvDensModel).

        Args:
            cell_spacing: the smallest cell spacing (run_model.minimum_cell_spacing).

        Returns:
            The spacing in dt = cfl_const * spacing / max_wavespeed.
        """
        return cell_spacing

    def get_x_var(self, name):
        """Allocate and return a new state (x) variable Function and its sub/split views."""
        return self.dynamics.get_x_var(name)

    def get_full_var(self, name, split_x_and_aux=False):
        """Allocate and return a new full (state + auxiliary) variable Function and its views."""
        return self.dynamics.get_full_var(name, split_x_and_aux=split_x_and_aux)

    def get_aux_var(self, name):
        """Allocate and return a new auxiliary variable Function and its sub/split views."""
        return self.dynamics.get_aux_var(name)

    def get_coeff_var(self, name):
        """Allocate and return a new coefficient variable Function and its sub/split views."""
        return self.dynamics.get_coeff_var(name)

    def get_coeff_test_trial_vars(self):
        """Return test and trial functions for the coefficient space."""
        return self.dynamics.get_coeff_test_trial_vars()

    def get_x_spaces(self,):
        """Return the MixedFunctionSpace for the state variables."""
        return self.dynamics.get_x_spaces()

    def get_full_spaces(self):
        """Return the MixedFunctionSpace for the full (state + auxiliary) variables."""
        return self.dynamics.get_full_spaces()

    def get_aux_spaces(self):
        """Return the MixedFunctionSpace for the auxiliary variables."""
        return self.dynamics.get_aux_spaces()

    def get_coeff_spaces(self):
        """Return the MixedFunctionSpace for the model coefficients."""
        return self.dynamics.get_coeff_spaces()

    def get_t_var(self):
        """Return a new Firedrake Constant initialized to zero for the simulation time."""
        return Constant(0.)

    def has_aux(self):
        """Return True if the dynamics has auxiliary variables."""
        return self.dynamics.has_aux

    def has_coeff(self):
        """Return True if the dynamics has optimizable model coefficients."""
        return self.dynamics.has_coeff

    def get_x_test_vars(self):
        """Return a dict of test functions for the state variables."""
        return self.dynamics.get_x_test_vars()

    def get_x_trial_vars(self):
        """Return a dict of trial functions for the state variables."""
        return self.dynamics.get_x_trial_vars()

    def get_full_test_vars(self, split_x_and_aux=False):
        """Return a dict of test functions for the full (state + auxiliary) variables."""
        return self.dynamics.get_full_test_vars(split_x_and_aux=split_x_and_aux)

    def get_full_trial_vars(self, split_x_and_aux=False):
        """Return a dict of trial functions for the full (state + auxiliary) variables."""
        return self.dynamics.get_full_trial_vars(split_x_and_aux=split_x_and_aux)

    def get_aux_test_vars(self):
        """Return a dict of test functions for the auxiliary variables."""
        return self.dynamics.get_aux_test_vars()

    def get_aux_trial_vars(self):
        """Return a dict of trial functions for the auxiliary variables."""
        return self.dynamics.get_aux_trial_vars()

    def compute_aux_expressions(self, xk_sub, t, coeff_sub, xhats, terms='all'):
        """Populate auxiliary-variable weak-form expressions via the dynamics object."""
        return self.dynamics.compute_aux_expressions(xk_sub, t, coeff_sub, xhats, terms=terms)

    def compute_q_expressions(self, xk_sub, aux, t, coeff_sub, xhats, terms='all'):
        """Populate Hamiltonian-flux (q) weak-form expressions via the dynamics object."""
        return self.dynamics.compute_q_expressions(xk_sub, t, coeff_sub, xhats, terms=terms)

    def compute_dfdx_expressions(self, xk_sub, aux, t, coeff_sub, xhats, terms='all'):
        """Populate Hamiltonian-derivative (dH/dx) weak-form expressions via the dynamics object."""
        return self.dynamics.compute_dfdx_expressions(xk_sub, t, coeff_sub, xhats, terms=terms)

    def rhs(self, xk_split, t, coeff_split, xhat_subs, terms='all'):
        """Assemble and return the right-hand-side UFL form via the dynamics object."""
        return self.dynamics.rhs(xk_split, t, coeff_split, xhat_subs, terms=terms)

    def get_x_var_list(self):
        """Return the list of state variable names."""
        return self.dynamics.get_x_var_list()

    def get_full_var_list(self):
        """Return the list of full (state + auxiliary) variable names."""
        return self.dynamics.get_full_var_list()

    def get_coeff_list(self):
        """Return the list of coefficient variable names."""
        return self.dynamics.get_coeff_list()

    def get_q_aux_var_list(self, terms='all'):
        """Return the list of Hamiltonian-flux auxiliary variable names."""
        return self.dynamics.get_q_aux_var_list(terms=terms)

    def get_dfdx_aux_var_list(self, terms='all'):
        """Return the list of Hamiltonian-derivative auxiliary variable names."""
        return self.dynamics.get_dfdx_aux_var_list(terms=terms)

    def get_aux_var_list(self, terms='all'):
        """Return the combined list of all auxiliary variable names."""
        return self.dynamics.get_aux_var_list(terms=terms)

    def get_step_field_levels(self, terms='all'):
        """The step fields of the selected terms, as levels of names (dimswe.timestepping.StepFields; none by default)."""
        return getattr(self.dynamics, 'get_step_field_levels', lambda terms: [])(terms)

    def compute_step_field_expressions(self, level, x, t, coeff, hats, terms='all'):
        """{name: right-hand side form} of one level of the step fields (dimswe.timestepping.StepFields)."""
        return self.dynamics.compute_step_field_expressions(level, x, t, coeff, hats, terms=terms)

    def get_dependent_aux(self, terms='all'):
        """[(name, space)] of the aux variables that depend on other aux variables (dimswe.timestepping.DependentAux)."""
        return getattr(self.dynamics, 'get_dependent_aux', lambda terms: [])(terms)

    def compute_dependent_aux_expressions(self, x, t, coeff, hats, terms='all'):
        """{name: [lhs_form, rhs_form]} of the dependent aux variables."""
        return self.dynamics.compute_dependent_aux_expressions(x, t, coeff, hats, terms=terms)

    def get_aux_initial_guess(self, state, t, coeff, terms='all'):
        """{name: expression} of the initial guesses of Newton's method for auxiliary variables whose left-hand side is nonlinear in them; see Dynamics."""
        return self.dynamics.get_aux_initial_guess(state, t, coeff, terms=terms)

    def set_coeffs(self, parameters, coeff_sub):
        """Set coefficient values from parameters into the coefficient Functions."""
        self.dynamics.set_coeffs(parameters, coeff_sub)

    def create_diagnostics(self, xn_sub, t, coeff):
        """Create the diagnostic forms from the current state."""
        self.diagnostics.create_diagnostics(xn_sub, t, coeff)

    def create_statistics(self, xn_sub, t, coeff):
        """Create the statistics forms from the current state."""
        self.statistics.create_statistics(xn_sub, t, coeff)

    def compute_diagnostics(self):
        """Assemble and store all diagnostic values."""
        self.diagnostics.compute_diagnostics()

    def compute_statistics(self, step, stat_step):
        """Assemble and store statistics at the given time step index."""
        self.statistics.compute_statistics(step, stat_step)

    def get_diagnostics_list(self):
        """Return the list of diagnostic variable names."""
        return self.diagnostics.get_diagnostics_list()

    def get_statistics_list(self):
        """Return the list of statistics variable names."""
        return self.statistics.get_statistics_list()

    def get_statistics(self):
        """Return the assembled statistics values."""
        return self.statistics.get_statistics()

    def get_diagnostics(self):
        """Return the assembled diagnostics values."""
        return self.diagnostics.get_diagnostics()

    def create_initcond(self, parameters):
        """Create the initial condition object this model uses for the given parameters.

        Each model class chooses the family of initial conditions it supports. This is also used to
        rebuild the initial condition with different parameters, for example symbolic parameter
        values in dimswe.optimize_common.ParametricInitialCondition.
        """
        raise NotImplementedError

    def get_initial_expressions(self, parameters, t):
        """Return the initial-condition expressions for the given parameters, and set t to t0.

        A fresh initial condition is created from parameters, so the model's own initial condition
        (and the forcing-term data it was initialized with) is left unchanged.

        Raises:
            ValueError: the initial condition would change a constant of the model (``flow_constants``), for example
                an optimized ``Fr`` when the viscosity is given by ``Re``.
        """
        initcond = self.create_initcond(parameters)
        for name, value in self.flow_constants(initcond).items():
            own = self.flow_constants(self.initcond)[name]
            if not isinstance(value, (int, float)) or not math.isclose(value, own, rel_tol=1e-12):
                raise ValueError("this initial condition changes " + name + ", which is fixed when the model is built: a run with "
                                 "these initial-condition parameters would be a different model. Give the coefficient directly "
                                 "instead of the flow number")
        t.assign(initcond.get_t0())
        return initcond.get_value(self.mesh, t)

    def flow_constants(self, initcond):
        """The constants that the model's metric brackets and forcing terms take from an initial condition's flow numbers.

        Args:
            initcond: an initial condition (its ``flow``).

        Returns:
            ``{name: value}``; a value is symbolic when a flow number is.
        """
        flow, constants = getattr(initcond, 'flow', None), {}
        for term in self._terms():
            if flow is not None and hasattr(term, 'flow_constants'):
                constants.update(term.flow_constants(flow))
        return constants

    def initial_state_expressions(self, varexpr):
        """The expressions the prognostic state is projected from, given initial-condition ones.

        For the CF and LP models with ``spatial-discretization.well_balanced_init`` (the default)
        and a topography, h and the densities S, Qv, Qc, Qr are rebalanced against the model's
        discrete topography (``variables.well_balanced_expressions``), as in ``initialize``; the
        other models return varexpr unchanged. Paths that project initial-condition expressions
        themselves (``ParametricInitialCondition``, ``workflows.opt_helpers.project_initial_state``)
        use this so they match ``initialize``. The model must be initialized first.

        Args:
            varexpr: dict of initial-condition expressions (``get_initial_expressions``).

        Returns:
            dict of expressions.
        """
        if hasattr(self.dynamics, 'initial_expressions'):
            return self.dynamics.initial_expressions(varexpr)
        return varexpr

    def initial_projection_parameters(self, varexpr):
        """PETSc options per state variable for the initial projections of varexpr (as in
        ``initialize``); empty unless the initialization is rebalanced, when h and the rescaled
        densities are solved directly.

        Args:
            varexpr: dict of initial-condition expressions (``get_initial_expressions``).
        """
        if hasattr(self.dynamics, 'initial_projection_parameters'):
            return self.dynamics.initial_projection_parameters(varexpr)
        return {}

    def initialize(self, xn, t, new_params=None):
        """Initialize the model state from the initial condition.

        Args:
            xn: list of Firedrake Functions to initialize (state vector).
            t: Firedrake Constant for the simulation time; set to ``t0``.
            new_params: optional dict of new initial-condition parameters; if given,
                the initial condition is updated before projecting the values.
        """
        if not(new_params is None):
            self.initcond.set_params(new_params)
        t.assign(self.initcond.get_t0())
        varexpr = self.initcond.get_value(self.mesh, t)
        self.dynamics.initialize(xn, varexpr)
        self.apply_essential_bcs(xn)
        if self.has_dynamics_statistics:
            self.diagnostics.initialize(varexpr)
            self.statistics.initialize(varexpr)

    def get_essential_bcs(self):
        """Homogeneous DirichletBCs of the essential faces on the x space (empty list without them).

        The time steppers impose them on the stage solves (TODO-diff-forms step 8): v . n = 0 for CF and H1. On open faces they hold
        for what the stages solve for, to which the time steppers add the data (get_normal_velocity_data).
        Models without essential faces, and LP, whose faces are weak, return an empty list.
        """
        return list(getattr(self, '_essential_bcs', []))

    def get_normal_velocity_data(self):
        """(name of the velocity, NormalVelocityData) if the normal velocity on open essential faces depends on time, else (None, None).

        A steady one needs nothing in the time steps: the initial state has it (apply_essential_bcs) and the stages do not change it.
        """
        data = getattr(self, '_normal_velocity_data', None)
        return (None, None) if data is None or data.steady else (self._essential_variable, data)

    def get_essential_aux_bcs(self):
        """Homogeneous DirichletBCs of the essential faces on the aux space (empty list without them).

        For CF walls these constrain the mass flux F = dH/dv (F . n = 0), on H1 F, F_v and Q_v (the last one on open faces
        too); the time steppers impose them on the aux solves.
        """
        return list(getattr(self, '_essential_aux_bcs', []))

    def get_essential_dependent_bcs(self, space, names):
        """Homogeneous DirichletBCs of the essential faces on the dependent aux space (empty list without them).

        ``momentum_U``, the density-weighted part of the momentum equation of the CF U forms, and ``momentum_viscous`` and ``momentum_hyperviscous``,
        the viscous ones, are velocity-like fields tested with momentum test functions, so their normal traces are 0 on all essential faces, like those of the
        velocity's increments. So are the tendency of the velocity and the anticipated mass flux of ``depthdamping``.

        Args:
            space: the (mixed) space of the dependent aux variables.
            names: their names, in order.
        """
        from .depth_damping import ANTICIPATED_FLUX, VELOCITY_TENDENCY
        from .metric_brackets import VISCOUS_MOMENTUM
        from .poisson_brackets import WEIGHTED_MOMENTUM
        constrained = (WEIGHTED_MOMENTUM, VISCOUS_MOMENTUM, HYPERVISCOUS_MOMENTUM, VELOCITY_TENDENCY, ANTICIPATED_FLUX)
        if not self.get_essential_bcs():
            return []
        return [bc for k, name in enumerate(names) if name in constrained for bc in self._walls.essential_bcs(space, k)]

    def _constrain_walls(self, boundary):
        """Build the conditions of the essential faces on the x and aux spaces (after the dynamics).

        Args:
            boundary: BoundaryData or H1Boundary, or None (a mesh without boundary).
        """
        name = None if boundary is None else boundary.constrained_variable
        if name is None:
            return
        self._walls = boundary
        self._essential_variable = name
        self._essential_components = boundary.essential_components()
        self._essential_bcs = boundary.essential_bcs(self.dynamics.xspace, self.dynamics.xvarlist.index(name))
        self._essential_aux_bcs = [bc for index, aux in enumerate(self.dynamics.auxvarlist)
                                   for bc in boundary.essential_bcs(self.dynamics.auxspace, index, faces=boundary.constrained_aux_faces(aux))]
        self._normal_velocity_data = boundary.normal_velocity_data(self.dynamics.xspacelist[self.dynamics.xvarlist.index(name)])

    def constrain_to_surface(self, variables):
        """Keep the velocities with Cartesian components tangential on a sphere (after the dynamics is built; no-op on flat meshes and for CF).

        Args:
            variables: the variable set (``VariablesBase.cartesian_velocities``). Its ``tangency`` and, for LP, its ``momentum_map`` are set, for the
                initial state.
        """
        if variables.cartesian_velocities is None or not is_surface_mesh(self.mesh):
            return
        from .tangency import MomentumFromVelocity, TangencyConstraint
        name, aux_names = variables.cartesian_velocities
        dynamics = self.dynamics
        index = dynamics.xvarlist.index(name)
        self._x_tangency = TangencyConstraint(dynamics.xspace, (index,))
        variables.tangency = {name: self._x_tangency.field(index)}
        self._tangency_by_name = variables.tangency
        if name == 'm':
            variables.momentum_map = self._momentum_map = MomentumFromVelocity(variables.tangency[name], self.spaces.dx)
        aux_indices = tuple(dynamics.auxvarlist.index(aux) for aux in aux_names if aux in dynamics.auxvarlist)
        if aux_indices:
            self._aux_tangency = TangencyConstraint(dynamics.auxspace, aux_indices)

    def get_x_tangency(self):
        """The TangencyConstraint of the velocity in the x space (H1 and LP on a sphere), or None. The time steppers impose it on the stage solves."""
        return getattr(self, '_x_tangency', None)

    def get_aux_tangency(self):
        """The TangencyConstraint of the velocity-like aux variables in the aux space, or None."""
        return getattr(self, '_aux_tangency', None)

    def get_dependent_tangency(self, space, names):
        """The TangencyConstraint of the velocity-like dependent aux variables on a sphere, or None: the viscous tendencies of the velocity (H1) and its
        Laplacian (LP).

        Args:
            space: the (mixed) space of the dependent aux variables.
            names: their names, in order.
        """
        from .metric_brackets import VISCOUS_MOMENTUM
        from .tangency import TangencyConstraint
        fields = tuple(k for k, name in enumerate(names) if name in (VISCOUS_MOMENTUM, HYPERVISCOUS_MOMENTUM, VELOCITY_LAPLACIAN))
        return None if self.get_x_tangency() is None or not fields else TangencyConstraint(space, fields)

    def get_tangency(self, name):
        """The TangencyConstraint of one state variable on its own space, for projections onto it, or None."""
        return getattr(self, '_tangency_by_name', {}).get(name)

    def get_momentum_map(self):
        """The MomentumFromVelocity that sets the initial momentum of LP on a sphere, or None: the momentum is then the projection of h v."""
        return getattr(self, '_momentum_map', None)

    def apply_essential_bcs(self, xn, data=True):
        """Set the constrained entries of the state xn: to zero on walls, to the data at the start time on open faces (no-op without either).

        xn is a dict of state sub-functions (as passed to initialize) or a list whose first entry
        is the x-space Function. The initial state then satisfies v . n = g . n on the essential faces exactly,
        which the stage increments preserve.

        Args:
            data: False sets the entries to zero on open faces as well, for tangents of the state (the data are frozen).
        """
        bcs = self.get_essential_bcs()
        if not bcs:
            return
        self._zero_essential_entries(xn, bcs)
        normal_data = getattr(self, '_normal_velocity_data', None)
        if data and normal_data is not None:
            target = xn[self._essential_variable] if isinstance(xn, dict) else xn[0].subfunctions[self.dynamics.xvarlist.index(self._essential_variable)]
            target.dat.data[:] += normal_data.value(self.initcond.get_t0()).dat.data_ro

    def _zero_essential_entries(self, xn, bcs):
        """Zero the entries of the state xn (as in apply_essential_bcs) at the nodes of the conditions bcs."""
        if isinstance(xn, dict):
            # the sub-function of the constrained variable shares its values with the mixed
            # Function, and the BC nodes index into it (the BCs are homogeneous, so zeroing the
            # nodes is the same as applying them)
            target = xn[self._essential_variable]
            for bc, component in zip(bcs, self._essential_components):
                target.dat.data_with_halos[bc.nodes if component is None else (bc.nodes, component)] = 0.0
        else:
            zero_bc_rows(xn[0], bcs)

    def norm(self, v):
        """Return the ``L^2`` norm of a Firedrake Function ``v`` using ``spaces.dx``."""
        expr = inner(v,v)*self.spaces.dx
        return assemble(expr)**(1./2.)

    #def restart(self, xn, x0, t, t0):
    #    t.assign(t0)
    #    xn[0].assign(x0[0])
        #if len(xn) > 1:
        #    xn[1].assign(x0[1])
#DIAGNOSTICS AND STATISTICS NEED TO BE RESET ALSO
#ALONG WITH ANY MODEL CONSTANTS/COEFFICIENTS...

    def get_x_size(self):
        """Return the total number of degrees of freedom in the state vector."""
        return self.dynamics.get_x_size()

    def get_coeff_size(self):
        """Return the total number of optimizable coefficient degrees of freedom."""
        return self.dynamics.get_coeff_size()

    def get_coeff_bounds(self):
        """Return lower and upper bounds for the optimizable coefficients as numpy arrays."""
        return self.dynamics.get_coeff_bounds()

    def get_ic_bounds(self):
        """Return lower and upper bounds for the initial-condition parameters as numpy arrays."""
        return self.dynamics.get_ic_bounds()

    def get_coeff_scaling_factors(self):
        """Return characteristic scaling factors for the optimizable coefficients."""
        return self.dynamics.get_coeff_scaling_factors()

    # --- network weights and the parameter vector [scalar coefficients, network weights] ---

    def has_network_weights(self):
        """Return True if any component trains network weights (dimswe.ml)."""
        return self.dynamics.has_network_weights()

    def has_parameters(self):
        """Return True if there are scalar coefficients or network weights to optimize."""
        return self.dynamics.has_parameters()

    def get_network_weights(self):
        """Return the network weights Functions (vector Real spaces), in parameter order."""
        return self.dynamics.get_network_weights()

    def get_network_weight_names(self):
        """Return '<owner>.<name>' labels of the network weights, in parameter order."""
        return self.dynamics.get_network_weight_names()

    def get_networks(self):
        """Return the network of each weights Function (None if unknown), in parameter order."""
        return self.dynamics.get_networks()

    def get_network_weight_directions(self):
        """Return the tangent / Hessian direction Functions of the network weights."""
        return self.dynamics.get_network_weight_directions()

    def set_numpy_weight_directions(self, values):
        """Set the weight directions from one 1-D array (None zeroes them)."""
        self.dynamics.set_numpy_weight_directions(values)

    def get_weights_size(self):
        """Return the total number of network weights."""
        return self.dynamics.get_weights_size()

    def get_numpy_weights(self):
        """Return all network weights as one 1-D numpy array (the same on every rank)."""
        return self.dynamics.get_numpy_weights()

    def set_numpy_weights(self, values):
        """Set all network weights from one 1-D numpy array (layout of get_numpy_weights)."""
        self.dynamics.set_numpy_weights(values)

    def get_parameter_size(self):
        """Return the length of the parameter vector (scalar coefficients, then network weights)."""
        return self.dynamics.get_parameter_size()

    def get_parameter_bounds(self):
        """Return (lb, ub) for the parameter vector; network weights are unbounded."""
        return self.dynamics.get_parameter_bounds()

    def get_parameter_scaling_factors(self):
        """Return scaling factors for the parameter vector; network weights use 1."""
        return self.dynamics.get_parameter_scaling_factors()

class AdvDensModel(Model):
    """Shared base of the thermal shallow-water models (H1, CF and LP; dry and moist).

    Provides the time-step scale of ``timestepping.dt_type: cfl``: the fastest characteristic
    speed ``|v| + sqrt(S)`` of the initial condition (dimswe.wavespeeds) and the node spacing
    ``cell spacing / order`` of the order-r spaces. Subclasses set ``initcond``, ``mesh`` and
    ``spaces``.
    """

    def get_max_wavespeed(self):
        """The maximum of ``|v| + sqrt(S)`` of the initial condition at t0, sampled at DG nodes (all ranks).

        An initial condition that supplies only the entropy density ``Eta`` is completed with the model's
        entropy first (``S = h ϑ(Eta/h, Q_v/h)``), as the initial state is.

        run_model calls this before the model is initialized, so the wave speed is evaluated from
        the initial-condition expressions (as for the advection model), not from the state. The
        time step is fixed for the whole run, so cfl_const should leave room for faster flow later.

        Returns:
            The maximum wave speed (a float).

        Raises:
            ValueError: the initial condition has no thermal shallow-water fields (the
                compressible-Euler Riemann problems), or the speed is not positive.
        """
        from .moist_thermodynamics import complete_thermo_expressions
        from .wavespeeds import max_thermal_shallow_water_wavespeed
        state = self.initcond.get_value(self.mesh, Constant(self.initcond.get_t0()))
        thermodynamics = getattr(self.dynamics, 'thermodynamics', None)
        if 'S' not in state and 'Eta' in state and thermodynamics is not None:
            # an entropy-supplied initial condition: the speed needs the buoyancy density S = h ϑ(Eta/h, Q_v/h)
            state = complete_thermo_expressions(state, thermodynamics.entropy, 'S', thermodynamics.moist)
        return max_thermal_shallow_water_wavespeed(state, self.mesh, self.spaces.dim, self.spaces.order)

    def get_cfl_spacing(self, cell_spacing):
        """The node spacing cell_spacing / spatial-discretization.order (the hyperviscosity's delta).

        Args:
            cell_spacing: the smallest cell spacing (run_model.minimum_cell_spacing).

        Returns:
            The spacing in dt = cfl_const * spacing / max_wavespeed.
        """
        from .wavespeeds import node_spacing
        return node_spacing(cell_spacing, self.spaces.order)

    def _attach_limiter_diagnostics(self, parameters, config, densities, terms, switches=None, boundary_measure=None,
                                    consistent=(), boundary=None):
        """Give the statistics and diagnostics the LimiterDiagnostics of the limited densities, if there are any.

        Args:
            parameters: the cfg dict.
            config: the LimiterConfig.
            densities: the limited densities, as (name, space) pairs.
            terms: the terms that transport them (['model'] or ['dg1limiter']).
            switches: {density: the UpwindSwitch of its flux} (for the boundary fluxes).
            boundary_measure: the facet measure of the natural faces, or None.
            consistent: the densities with positivity_limiter.flux: consistent.
            boundary: the BoundaryData of a CF/LP model, or None.
        """
        if not densities or not self.has_dynamics_statistics:
            return
        from .limiter_diagnostics import LimiterDiagnostics, transport_substep

        def velocity(xn, t):
            """The velocity of the state: v (CF, H1) or m / h (LP)."""
            return xn['v'] if 'v' in xn else xn['m'] / xn['h']
        self.limiter_diagnostics = LimiterDiagnostics(
            self.spaces, config, densities, velocity, shallow_water_upwind_switch(parameters).width,
            transport_substep(parameters, terms), parameters['timestepping'].get('dt'), switches=switches,
            boundary_measure=boundary_measure, consistent=consistent, boundary=boundary)
        self.statistics.set_limiter(self.limiter_diagnostics)
        self.diagnostics.set_limiter(self.limiter_diagnostics)


class AdvDensH1Model(AdvDensModel):
    """H1 curl-form advected-density model (``model.type: advdens-cf-h1``).

    Builds a model with a CG velocity and CG/DG density fields using
    ``AdvDensCF_H1_Dynamics``.  Supports the ``tswe`` and ``mtswe`` Hamiltonians and their learned versions
    ``tswe-nn``, ``mtswe-nn`` (buoyancy energy parts; the learned parts of ``B_h``, ``B_S`` are projected into CG).

    Args:
        parameters: nested config dict.
        logger: Python logger for the dynamics object.
        has_dynamics_statistics: if True, create diagnostics and statistics objects.
        mesh: optional existing Firedrake mesh to reuse instead of building a new one.
    """
    def create_initcond(self, parameters):
        """Advected-density initial conditions (shallow water and moist shallow water)."""
        return get_advdens_initcond(parameters)

    def __init__(self, parameters, logger, has_dynamics_statistics=True, mesh=None):
        """Initialize the H1 curl-form advected-density model from parameters."""
        for key in ('tracer_degrees', 'tracer_complexes'):
            if parameters['model'].get(key):
                raise ValueError("model." + key + " is only supported by the metriplectic (CF/LP) models, "
                                 "not by advdens-cf-h1")
        if (parameters.get('spatial-discretization') or {}).get('well_balanced_init'):
            # the H1 dynamics keeps its own CG topography and continuous densities; the
            # well-balanced initialization is derived for the DG densities of the CF/LP models
            raise ValueError("spatial-discretization.well_balanced_init is only supported by the "
                             "metriplectic (CF/LP) models, not by advdens-cf-h1")
        if thermo_variable_name(parameters) != 'S':
            # the H1 model keeps the water species out of the momentum equation (their own DG1 transport by
            # dg1limiter); in entropy form the energy would depend on Qv, which would couple them back
            raise ValueError("model.thermo_variable: entropy is only supported by the metriplectic (CF/LP) models; "
                             "advdens-cf-h1 is buoyancy form, so its water species keep their own transport")
        self.initcond = self.create_initcond(parameters)
        self.mesh, self.spaces = get_mesh_and_spaces(parameters, self.initcond, mesh=mesh)
        check_surface_support(parameters, self.mesh, self.initcond)

        analytic_name, learned = split_hamiltonian_name(parameters['model']['hamiltonian'])
        if analytic_name not in ('tswe', 'mtswe'):
            raise ValueError("hamiltonian " + parameters['model']['hamiltonian'] + " is unknown")
        moist = analytic_name == 'mtswe'
        thermodynamics = ModelThermodynamics(parameters, self.initcond, self.spaces, moist)
        if moist:
            vars = MoistThermalShallowWaterVariables_CF_H1(self.spaces, parameters['model']['tracer_names'], parameters['model']['dg_tracer_names'])
        else:
            vars = ThermalShallowWaterVariables_CF_H1(self.spaces, parameters['model']['tracer_names'], parameters['model']['dg_tracer_names'])
        if learned:
            # tswe-nn / mtswe-nn on H1 (plan section 8.2): the analytic B's stay pointwise, the learned parts are
            # projected into the CG spaces of h and S (aux dB_h, dB_S of hamiltonian.h1_derivatives)
            hamiltonian = NeuralThermalShallowWater_Hamiltonian_CF(vars, self.spaces, parameters, self.initcond, h1=True)
        else:
            hamiltonian = ThermalShallowWater_Hamiltonian_CF(vars, self.spaces)
        hamiltonian.thermodynamics = thermodynamics

        # walls and open faces on non-periodic meshes (None when there is no boundary)
        self.boundary = build_h1_boundary(parameters, self.mesh, self.initcond, vars,
                                          complete_values=lambda values: complete_model_thermo_expressions(values, thermodynamics, vars),
                                          buoyancy=thermodynamics.buoyancy)
        self.has_dynamics_statistics=has_dynamics_statistics
        if has_dynamics_statistics:
            self.statistics = AdvDensStatistics_CF_H1(self.spaces, hamiltonian, vars, self.initcond, parameters['timestepping']['num_steps'] // parameters['output']['stat_freq'] + 1,
                                                      boundary=self.boundary, alpha_s=shallow_water_upwind_switch(parameters, 'alpha_density'))
            self.diagnostics = AdvDensDiagnostics_CF_H1(self.spaces, hamiltonian, vars, self.initcond, parameters['mesh']['dim'])
        # H1 projects F and B_h only (aux of 'model'): its physics uses the raw B_S = h/2 + b, which
        # lies in the S space (h and the Hamiltonian's b are CG of one degree), so it is exactly the discrete one
        # the positivity limiter acts on the DG tracers (dg1limiter, and positivitylimiter on the state)
        limiter, limited = shallow_water_limiter(parameters, vars.dg_inactive_density_names)
        logger.output(limiter_report(limiter, limited), 1)
        if self.boundary is not None:
            logger.output(self.boundary.report(), 1)
        positivity_densities = [(name, vars.get_spacelist()[vars.get_varlist().index(name)]) for name in limited]
        forcing_terms = get_forcing_terms(parameters, vars, self.spaces, self.initcond, hamiltonian=hamiltonian,
                                          thermodynamics=thermodynamics, derivatives='raw',
                                          positivity_densities=positivity_densities, boundary=self.boundary)
        # the metric brackets on H1 are forcing terms, in cfg order after the listed ones: threewaymetric,
        # thermoviscousmetric and hyperthermoviscousmetric, with the pointwise B_S. They share one entropy, so its derivatives (aux dSdS, dSdQv)
        # exist once
        metric_names = metric_bracket_names(parameters)
        check_wave_speed_formulation(metric_names, 'h1')
        check_depth_damping_formulation(metric_names, 'h1')
        if THREEWAYMETRIC in metric_names and not moist:
            raise ValueError("model.metric_bracket threewaymetric needs the moist model (hamiltonian mtswe)")
        term_classes = {THREEWAYMETRIC: ThreeWayMetricPhysics, THERMOVISCOUSMETRIC: ThermoViscousMetricPhysics,
                        HYPERTHERMOVISCOUSMETRIC: HyperThermoViscousMetricPhysics}
        entropy = MoistEntropy(self.spaces, vars, thermodynamics, depth_derivative=smooths_depth(parameters)) if metric_names else None
        self.dissipative_terms = [term_classes[name](parameters, self.spaces, vars, hamiltonian, thermodynamics, entropy,
                                                     self.initcond, **({} if name == THREEWAYMETRIC else {'boundary': self.boundary}))
                                  for name in metric_names]
        forcing_terms = list(forcing_terms) + self.dissipative_terms
        if has_dynamics_statistics:
            self.statistics.set_dissipative_terms(self.dissipative_terms)
        transport = next((term for term in forcing_terms if term.name == 'dg1limiter'), None)
        self._attach_limiter_diagnostics(parameters, limiter, positivity_densities, ['dg1limiter'],
                                         switches={} if transport is None else {name: transport.limited_switch for name in limited},
                                         boundary_measure=None if self.boundary is None else self.boundary.measure)
        self.dynamics = AdvDensCF_H1_Dynamics(parameters, self.mesh, self.spaces, vars, hamiltonian, forcing_terms, logger,
                                              thermodynamics=thermodynamics, boundary=self.boundary)
        self._constrain_walls(self.boundary)
        self.constrain_to_surface(vars)

class MetriplecticModel(AdvDensModel):
    """Metriplectic advected-density model (``model.type: metriplectic``).

    Builds a model with a Poisson bracket (CF or LP, chosen by ``model.poisson_bracket``)
    and the metric brackets of ``model.metric_bracket`` (none by default) via ``MetriplecticDynamics``.  Supports the ``tswe``
    and ``mtswe`` Hamiltonians with either ``cf`` or ``lp`` Poisson brackets, and their
    learned-energy versions ``tswe-nn`` and ``mtswe-nn`` (``neural_hamiltonian`` block).

    Args:
        parameters: nested config dict.
        logger: Python logger for the dynamics object.
        has_dynamics_statistics: if True, create diagnostics and statistics objects.
        mesh: optional existing Firedrake mesh to reuse instead of building a new one.
    """
    def create_initcond(self, parameters):
        """Advected-density initial conditions for the advected-density Hamiltonians."""
        if split_hamiltonian_name(parameters['model']['hamiltonian'])[0] in ['tswe', 'mtswe', 'ce']:
            return get_advdens_initcond(parameters)
        raise ValueError("no initial conditions for hamiltonian " + parameters['model']['hamiltonian'])

    def __init__(self, parameters, logger, has_dynamics_statistics=True, mesh=None):
        """Initialize the metriplectic advected-density model from parameters."""
        self.initcond = self.create_initcond(parameters)
        self.mesh, self.spaces = get_mesh_and_spaces(parameters, self.initcond, mesh=mesh)
        check_surface_support(parameters, self.mesh, self.initcond)

#EVENTUALLY GENERALIZE THIS TO CF OR LP VARIABLES WITH ARBITRARY ADVECTED QUANTITIES
#THEN ADVS DENS IS JUST A SPECIAL CASE
#BUT FOR NOW THIS WORKS

        # Optional form degrees and 2D complexes of the tracers (TODO-diff-forms §3), and the
        # dimension of the mesh (1D, 2D or 3D; set by get_mesh_and_spaces).
        tracer_forms = {'tracer_degrees': parameters['model'].get('tracer_degrees') or {},
                        'tracer_complexes': parameters['model'].get('tracer_complexes') or {},
                        'dim': parameters['mesh']['dim']}
        # tswe-nn / mtswe-nn: the same variables, with a learned potential or internal energy
        hamiltonian_name, learned = split_hamiltonian_name(parameters['model']['hamiltonian'])
        if hamiltonian_name not in ('tswe', 'mtswe'):
            raise ValueError("hamiltonian " + parameters['model']['hamiltonian'] + " is unknown")
        moist = hamiltonian_name == 'mtswe'
        # buoyancy (S) or entropy (Eta) density as the prognostic thermodynamic variable
        tracer_forms['thermo_variable'] = thermo_variable_name(parameters)
        thermodynamics = ModelThermodynamics(parameters, self.initcond, self.spaces, moist)
        if parameters['model']['poisson_bracket'] == 'cf':
            if moist:
                vars = MoistThermalShallowWaterVariables_CF(self.spaces, parameters['model']['tracer_names'], **tracer_forms)
            else:
                vars = ThermalShallowWaterVariables_CF(self.spaces, parameters['model']['tracer_names'], **tracer_forms)
            hamiltonian = thermal_shallow_water_hamiltonian('cf', vars, self.spaces, parameters, self.initcond, learned,
                                                            thermodynamics)
            bracket_cls = CurlForm_AdvectedQuantities_Bracket
        elif parameters['model']['poisson_bracket'] == 'lp':
            if moist:
                vars = MoistThermalShallowWaterVariables_LP(self.spaces, parameters['model']['tracer_names'], **tracer_forms)
            else:
                vars = ThermalShallowWaterVariables_LP(self.spaces, parameters['model']['tracer_names'], **tracer_forms)
            hamiltonian = thermal_shallow_water_hamiltonian('lp', vars, self.spaces, parameters, self.initcond, learned,
                                                            thermodynamics)
            bracket_cls = LiePoisson_AdvectedQuantities_Bracket
        else:
            raise ValueError("poisson bracket " + parameters['model']['poisson_bracket'] + " is unknown")
        # Boundary conditions on non-periodic meshes (None when fully periodic), with data
        # from the model's initial condition (TODO-diff-forms §1.6).
        # (boundary data from the initial condition get both thermodynamic densities, S and Eta)
        self.boundary = build_boundary_data(
            parameters, self.mesh, self.initcond, vars, hamiltonian,
            complete_values=lambda values: complete_model_thermo_expressions(values, thermodynamics, vars),
            buoyancy=thermodynamics.buoyancy)
        poisson_brackets = [bracket_cls(self.spaces, vars, parameters, boundary=self.boundary), ]

        # the metric brackets in cfg order: the phase change (threewaymetric), viscosity, conduction and diffusion (thermoviscousmetric), their
        # fourth-order counterparts (hyperthermoviscousmetric), the wave-speed penalties of LP (wavespeedmetric), and the damping of gravity waves of
        # CF (depthdamping); they share one entropy, so its projected derivatives exist once
        metric_names = metric_bracket_names(parameters)
        check_wave_speed_formulation(metric_names, parameters['model']['poisson_bracket'])
        check_depth_damping_formulation(metric_names, parameters['model']['poisson_bracket'])
        if THREEWAYMETRIC in metric_names and not moist:
            raise ValueError("model.metric_bracket threewaymetric needs the moist model (hamiltonian mtswe)")
        bracket_classes = {THREEWAYMETRIC: ThreeWayMetricBracket, THERMOVISCOUSMETRIC: ThermoViscousMetricBracket,
                           WAVESPEEDMETRIC: WaveSpeedMetricBracket, HYPERTHERMOVISCOUSMETRIC: HyperThermoViscousMetricBracket,
                           DEPTHDAMPING: DepthDampingBracket}
        entropy = (MoistEntropy(self.spaces, vars, thermodynamics, depth_derivative=WAVESPEEDMETRIC in metric_names or smooths_depth(parameters)) if metric_names
                   else EmptyEntropy())
        extra = {THERMOVISCOUSMETRIC: {'boundary': self.boundary}, HYPERTHERMOVISCOUSMETRIC: {'boundary': self.boundary},
                 WAVESPEEDMETRIC: {'bracket': poisson_brackets[0]}, DEPTHDAMPING: {'bracket': poisson_brackets[0]}}
        metric_brackets = [bracket_classes[name](parameters, self.spaces, vars, hamiltonian, thermodynamics, entropy, self.initcond,
                                                 **extra.get(name, {}))
                           for name in metric_names]

        self.has_dynamics_statistics=has_dynamics_statistics
        if has_dynamics_statistics:
            if parameters['model']['poisson_bracket'] == 'cf':
                self.statistics = AdvDensStatistics_CF(self.spaces, hamiltonian, vars, self.initcond, parameters['timestepping']['num_steps'] // parameters['output']['stat_freq'] + 1,
                                                       boundary=self.boundary, alpha_s=shallow_water_upwind_switch(parameters, 'alpha_density'))
                self.diagnostics = AdvDensDiagnostics_CF(self.spaces, hamiltonian, vars, self.initcond, parameters['mesh']['dim'], boundary=self.boundary)
                if parameters['mesh']['dim'] >= 2 and not poisson_brackets[0].upwind_v:
                    self.statistics.set_vorticity_bracket(poisson_brackets[0])
                if poisson_brackets[0].variance_names:
                    self.statistics.set_variance_bracket(poisson_brackets[0])
            elif parameters['model']['poisson_bracket'] == 'lp':
                self.statistics = AdvDensStatistics_LP(self.spaces, hamiltonian, vars, self.initcond, parameters['timestepping']['num_steps'] // parameters['output']['stat_freq'] + 1,
                                                       boundary=self.boundary, alpha_s=shallow_water_upwind_switch(parameters, 'alpha_density'))
                self.diagnostics = AdvDensDiagnostics_LP(self.spaces, hamiltonian, vars, self.initcond, parameters['mesh']['dim'], boundary=self.boundary)
            # the entropy production of the metric brackets (plan section 3.3)
            self.statistics.set_dissipative_terms([bracket for bracket in metric_brackets if getattr(bracket, 'records_production', True)])
        # positivitylimiter (on the state) limits the limited inactive densities; the bracket limits all of them
        bracket = poisson_brackets[0]
        positivity_densities = [(var.name, var.space(self.spaces)) for var in bracket.inactive
                                if var.name in bracket.limited]
        logger.output(limiter_report(bracket.limiter, bracket.limited, [name for name, _ in positivity_densities]), 1)
        if self.boundary is not None and self.boundary.report() is not None:
            logger.output(self.boundary.report(), 1)
        ratio_variables = None
        if bracket.ratio_limited:
            ratio_variables = {var.name: var for var in bracket.active if var.name in ['h'] + bracket.ratio_limited}
            missing = 'ratiolimiter' not in parameters['model']['forcing_terms']
            logger.output('ratio limiter: ' + ', '.join(name + '/h' for name in bracket.ratio_limited)
                          + ' (' + bracket.limiter.ratio_bounds + ' local bounds)'
                          + ('; the state itself is not limited: add ratiolimiter to model.forcing_terms, as an Euler '
                             'LieSplit entry after the model' if missing else ''), 1)
        limited_variables = [var for var in bracket.active + bracket.inactive if var.name in bracket.limited]
        self._attach_limiter_diagnostics(
            parameters, bracket.limiter, [(var.name, var.space(self.spaces)) for var in limited_variables], ['model'],
            switches={var.name: bracket.limited_flux(var) for var in limited_variables},
            boundary_measure=self.boundary.measure if self.boundary is not None else None, consistent=bracket.consistent,
            boundary=self.boundary)
        if bracket.ratio_limited and has_dynamics_statistics:
            # the activity of the ratio limiter, and the values that the bracket transports for the boundary fluxes
            from .limiter_diagnostics import RatioLimiterDiagnostics
            self.ratio_limiter_diagnostics = RatioLimiterDiagnostics(self.spaces, bracket)
            self.statistics.set_ratio_limiter(self.ratio_limiter_diagnostics)
            self.diagnostics.set_ratio_limiter(self.ratio_limiter_diagnostics)
        forcing_terms = get_forcing_terms(parameters, vars, self.spaces, self.initcond, hamiltonian=hamiltonian,
                                          thermodynamics=thermodynamics, derivatives='projected',
                                          positivity_densities=positivity_densities, ratio_variables=ratio_variables,
                                          depth_space=vars.get_variable('h').space(self.spaces), limiter=bracket.limiter)
        self.dynamics = MetriplecticDynamics(parameters, self.mesh, self.spaces, vars, poisson_brackets, metric_brackets,
                                             hamiltonian, entropy, forcing_terms, logger, thermodynamics=thermodynamics)
        # CF: v . n on the essential faces (x space) and F . n = 0 on the walls (aux space, F = dH/dv), imposed by the time steppers
        self._constrain_walls(self.boundary)
        self.constrain_to_surface(vars)


def get_model(parameters, logger, has_dynamics_statistics=True, mesh=None):
    """Construct a model from parameters.

    If mesh is given it is reused instead of building a new mesh (for example the mesh loaded from a
    truth checkpoint), which makes functions loaded from that checkpoint directly usable by the model.
    model.type 'elliptic' returns a time-invariant dimswe.elliptic.EllipticProblem (see run_model.py).

    A shallow-water cfg that is still in SI units is refused (dimswe.nondimensional.check_model_units).
    """
    check_model_units(parameters)
    # only the plots use the block, but a wrong one should not wait until the run is over
    read_physical_scales(parameters)
    if parameters['model']['type'] == 'advdens-cf-h1':
        return AdvDensH1Model(parameters, logger, has_dynamics_statistics=has_dynamics_statistics, mesh=mesh)
    elif parameters['model']['type'] == 'metriplectic':
        return MetriplecticModel(parameters, logger, has_dynamics_statistics=has_dynamics_statistics, mesh=mesh)
    elif parameters['model']['type'] == 'advection':
        # Linear advection of k-forms with a prescribed velocity (TODO-advection-model.md).
        # Imported here: dimswe.advection imports this module (for Model).
        from .advection import AdvectionModel
        return AdvectionModel(parameters, logger, has_dynamics_statistics=has_dynamics_statistics, mesh=mesh)
    elif parameters['model']['type'] == 'elliptic':
        # Time-invariant Hodge Laplacian problem (TODO-elliptic); has_dynamics_statistics does not
        # apply. Imported here so the time-dependent models do not depend on the elliptic modules.
        from .elliptic import EllipticProblem
        return EllipticProblem(parameters, logger, mesh=mesh)
    elif parameters['model']['type'] == 'elliptic-eigen':
        # Time-invariant Hodge Laplacian eigenproblem (TODO-elliptic §4.11).
        from .elliptic_eigen import HodgeLaplacianEigenproblem
        return HodgeLaplacianEigenproblem(parameters, logger, mesh=mesh)
    else:
        raise ValueError("model type" + parameters['model']['type'] + " is unknown")

#THESE ARE ALL JUST EXAMPLES OF METRIPLECTIC MODEL
#MERGE THEM IN EVENTUALLY


# class MaxwellModel(Model):
#     def __init__(self, parameters, logger):
#         self.initcond = get_maxwell_initcond(parameters)
#         self.mesh, self.spaces = get_mesh_and_spaces(parameters, self.initcond)
#
#         vars = MaxwellVariables(self.spaces)
#         poisson_brackets = [MaxwellBracket(self.spaces),]
#         metric_brackets = []
#         entropy = SimpleEntropy(self.spaces, vars)
#         hamiltonian = Maxwell_Hamiltonian(vars)
#         forcing_terms = get_forcing_terms(parameters, vars, self.spaces, self.initcond)
#
#         self.statistics = MaxwellStatistics(self.spaces, hamiltonian, parameters['num_steps'] // parameters['stat_freq'] + 1)
#         self.diagnostics = MaxwellDiagnostics(self.spaces)
#         self.dynamics =  MetriplecticDynamics(self.mesh, self.spaces, vars, poisson_brackets, metric_brackets, hamiltonian, entropy, forcing_terms, logger)

# class ScalarWaveModel(Model):
#     def __init__(self, parameters, logger):
#         self.initcond = get_maxwell_initcond(parameters)
#         self.mesh, self.spaces = get_mesh_and_spaces(parameters, self.initcond)
#
#         vars = ScalarWaveVariables(self.spaces)
#         poisson_brackets = [ScalarWaveBracket(self.spaces),]
#         metric_brackets = []
#         entropy = SimpleEntropy(self.spaces, vars)
#         hamiltonian = ScalarWave_Hamiltonian(vars)
#         forcing_terms = get_forcing_terms(parameters, vars, self.spaces, self.initcond)
#
#         self.statistics = ScalarWaveStatistics(self.spaces, hamiltonian, parameters['num_steps'] // parameters['stat_freq'] + 1)
#         self.diagnostics = ScalarWaveDiagnostics(self.spaces)
#         self.dynamics =  MetriplecticDynamics(self.mesh, self.spaces, vars, poisson_brackets, metric_brackets, hamiltonian, entropy, forcing_terms, logger)
#
# class EulerMaxwellModel(Model):
#     def __init__(self, parameters, logger):
#         self.initcond = get_maxwell_initcond(parameters)
#         self.mesh, self.spaces = get_mesh_and_spaces(parameters, self.initcond)
#
#         vars = EulerMaxwellVariables(self.spaces)
#         #MORE ARGUMENTS HERE LIKELY!
#         poisson_brackets = [LiePoisson_Bracket(self.spaces), MaxwellBracket(self.spaces),]
#         metric_brackets = []
#         entropy = SimpleEntropy(self.spaces, vars)
#         hamiltonian = EulerMaxwell_Hamiltonian(vars)
#         forcing_terms = get_forcing_terms(parameters, vars, self.spaces, self.initcond)
#
#         self.statistics = EulerMaxwellStatistics(self.spaces, hamiltonian, parameters['num_steps'] // parameters['stat_freq'] + 1)
#         self.diagnostics = EulerMaxwellDiagnostics(self.spaces)
#         self.dynamics =  MetriplecticDynamics(self.mesh, self.spaces, vars, poisson_brackets, metric_brackets, hamiltonian, entropy, forcing_terms, logger)
