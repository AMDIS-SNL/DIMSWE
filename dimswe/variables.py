"""Variable sets (state, auxiliary, and dH/dx variables) for the DIMSWE shallow-water models.

This module defines the class hierarchy that assigns Firedrake function spaces and variable
lists for the three supported formulations:

- **CF** (curl form): ``CFVariablesBase`` / ``AdvDensVariables_CF``;
  state vector ``(v, densities)`` in ``H(div) x DG``.
- **LP** (Lie-Poisson): ``LPVariablesBase`` / ``AdvDensVariables_LP``;
  state vector ``(m, densities)`` in ``DGV x DG``.
- **H1** (curl form with CG velocity): ``AdvDensVariables_CF_H1``;
  state vector ``(v, CG-densities, DG1-densities)`` in ``CGV x CG x DG1``.

The CF and LP variable sets are ``FormVariableSet`` instances: lists of ``FormVariable``, each a
named differential form (``dimswe.differential_forms.FormType``) with a role (momentum, active or
inactive advected quantity) and the names of its functional derivatives. The spaces and all the
name lists the rest of the code reads are derived from them (TODO-diff-forms §4.2). The H1
variables keep their own hand-written lists.

Concrete model variable classes (``ThermalShallowWaterVariables_*``,
``MoistThermalShallowWaterVariables_*``) hard-wire the density names for the
thermal and moist thermal shallow water equations.
"""
import numbers
from dataclasses import dataclass
from typing import Optional

from ufl.constantvalue import Zero

from firedrake import FunctionSpace

# get_diff_form_space lives in dimswe.differential_forms; it is re-exported here because older
# code looks it up in this module.
from .differential_forms import COMPLEXES, FormType, get_diff_form_space


class VariablesBase():
    """Abstract base for all variable-set classes in DIMSWE.

    Subclasses populate ``varlist`` (state variable names), ``spacelist``
    (matching Firedrake function spaces) and ``dhdx_var_list`` (names of the
    Hamiltonian-derivative auxiliary variables such as ``'F'``, ``'B_h'``).

    ``cartesian_velocities`` names the velocity-like fields with one component per Cartesian direction, as (state variable, aux
    variables), or is None (H(div) velocities). On a sphere the model keeps them tangential (``Model.constrain_to_surface``), and
    ``tangency`` then holds their constraints by state variable name. ``momentum_map`` (LP) is then the MomentumFromVelocity that sets the initial
    momentum from the initial velocity.
    """

    cartesian_velocities = None
    tangency = {}
    momentum_map = None

    def get_varlist(self):
        """Return the list of state variable names."""
        return self.varlist

    def get_spacelist(self):
        """Return the list of Firedrake function spaces corresponding to ``varlist``."""
        return self.spacelist

#THIS SHOULD BE DONE VIA A FIXED LINEAR SYSTEM I THINK!
    def initialize(self, varexpr, vars, solver_parameters=None):
        """Project initial-condition expressions into the state functions.

        Args:
            varexpr: dict mapping variable names to UFL expressions (or 0 to skip).
            vars: dict mapping variable names to Firedrake Functions.
            solver_parameters: optional dict mapping variable names to the PETSc options of their
                projection (Firedrake's default projection solver for the others). The
                well-balanced initialization projects h and S with a direct solve
                (WELL_BALANCED_PROJECTION).

        A tangential velocity (``tangency``) is projected among the tangential fields, with a direct solve. The momentum of LP on a sphere is left
        out: it needs the final depth (``initialize_momentum``).
        """
        solver_parameters = solver_parameters or {}
        for var in self.varlist:
            if var == 'm' and self.momentum_map is not None:
                continue
            if not varexpr[var] == 0:
                if self.tangency.get(var) is not None:
                    project_tangentially(varexpr[var], vars[var], self.tangency[var])
                elif var in solver_parameters:
                    vars[var].project(varexpr[var], solver_parameters=solver_parameters[var])
                else:
                    vars[var].project(varexpr[var])

    def initialize_momentum(self, varexpr, vars):
        """Set the momentum of LP on a sphere from the velocity expression and the discrete depth (no-op for other models and meshes).

        Args:
            varexpr: dict of initial-condition expressions, with the velocity ``v``.
            vars: dict of the state functions; ``h`` must have its final value.
        """
        if self.momentum_map is not None and not varexpr['m'] == 0:
            self.momentum_map.solve(vars['m'], varexpr['v'], vars['h'])

    def get_dhdx_var_list(self):
        """Return the list of Hamiltonian-derivative (dH/dx) auxiliary variable names."""
        return self.dhdx_var_list


def project_tangentially(expr, target, tangency):
    """Project an expression onto a velocity Function among the fields that are tangential at the nodes.

    Args:
        expr: a UFL vector expression.
        target: the Function to write.
        tangency: the TangencyConstraint of its space.
    """
    from .assembly import PersistentProjector
    PersistentProjector(target, expr, {}, {'ksp_type': 'preonly', 'pc_type': 'lu'}, tangency=tangency).project()


#: PETSc options of the projections that must be exact to round-off: those of solid-body rotations on spheres
#: (dimswe.surface_viscosity) and the well-balanced ones of h and S, a direct solve, since the lake at rest
#: is discretely steady only if h + P(b) is constant and S = s0 h to round-off (TODO-thermal-sw-
#: initial-conditions.md §11).
DIRECT_PROJECTION = {'ksp_type': 'preonly', 'pc_type': 'lu'}
WELL_BALANCED_PROJECTION = DIRECT_PROJECTION


def _is_plain_zero(expr):
    """True for a Python number equal to 0 or a UFL Zero (no topography)."""
    if isinstance(expr, Zero):
        return True
    return isinstance(expr, numbers.Number) and not isinstance(expr, bool) and expr == 0


#: densities rescaled with h by the well-balanced initialization: the buoyancy density S, the entropy
#: density Eta (entropy form) and the moisture densities of mtswe (h q), so S/h, Eta/h and the mixing
#: ratios keep their analytic values
WELL_BALANCED_DENSITIES = ('S', 'Eta', 'Qv', 'Qc', 'Qr')


def changes_with_balancing(varexpr):
    """True if well_balanced_expressions changes varexpr: it has a depth and a topography that is
    not a plain 0. Without topography the initialization (solvers included) stays as it was."""
    return not (_is_plain_zero(varexpr.get('bottom_topography', 0.0)) or _is_plain_zero(varexpr.get('h', 0)))


def well_balanced_expressions(varexpr, bottom_topography):
    """Initial-condition expressions whose projection keeps a lake at rest discretely steady.

    The CF and LP models interpolate the topography ``b`` into CG, while the depth ``h`` and the
    buoyancy density ``S`` are DG densities whose functional derivatives ``B_h = P(|v|²/2 + S/2)``
    and ``B_S = P(h/2 + b)`` are projected into the same DG space. At rest the two diamond terms of
    the momentum equation combine to ``-(B_h + s0 B_S, L h)`` when ``S = s0 h``, with
    ``B_h + s0 B_S = s0 (h + P(b))``, and the weak Lie derivative tested with a constant vanishes.
    So a lake at rest is steady exactly when ``h + P(b)`` is constant and ``S = s0 h``, which
    projecting the analytic ``h = H - B`` does not give: ``h + P(b) = H + P(b - B)``, off by the
    interpolation error of ``B`` (TODO-thermal-sw-initial-conditions.md §11). This returns instead

    - ``h -> h + B - b``: the analytic free surface minus the discrete topography, so
      ``h + P(b) = H`` for a lake at rest; otherwise h changes by ``P(B - b)``, the interpolation
      error of B;
    - ``S -> (S/h) (h + B - b)``: the analytic buoyancy times the new depth, so ``S = s0 h`` for a
      uniform s0 (projection is linear and h, S share their space). The moisture densities Qv, Qc, Qr of
      mtswe are rescaled the same way, so a uniform mixing ratio stays exactly uniform and a
      saturated lake does not condense from the O(P(B - b)) depth change
      (WELL_BALANCED_DENSITIES).

    Everything else (velocity, momentum, passive tracers) is unchanged, and so is the whole dict when there is no topography (B a
    plain 0), so cases without topography are initialized exactly as before. Pure UFL, so the
    ic-params map can differentiate it (b is fixed model data).

    Args:
        varexpr: dict of initial-condition expressions (Model.get_initial_expressions).
        bottom_topography: the model's discrete topography b (a Function).

    Returns:
        A new dict (or varexpr itself when nothing changes).
    """
    if not changes_with_balancing(varexpr):
        return varexpr
    B, h = varexpr['bottom_topography'], varexpr['h']
    balanced = dict(varexpr)
    free_surface_depth = h + B - bottom_topography
    balanced['h'] = free_surface_depth
    for name in WELL_BALANCED_DENSITIES:
        density = varexpr.get(name, 0)
        if not _is_plain_zero(density):
            balanced[name] = (density / h) * free_surface_depth
    return balanced


# 2D complex of the CF and LP models: 2D 1-forms (the CF velocity) are Hdiv proxies
# (TODO-diff-forms §1.5). It is ignored in 1D and 3D.
METRIPLECTIC_COMPLEX = 'curl-div'

# The CF velocity v and the covector part of the LP momentum m are stored as their Cartesian
# (covector) components, which are the 1-form proxies of the grad-curl complex. Terms that treat
# them as 1-forms (the vorticity d v, the contraction of a 2-form with a velocity: i_u(f) =
# f rot(u) in 2D, omega x u in 3D) use this complex (TODO-diff-forms §1.5, step 4 notes).
COVECTOR_COMPLEX = 'grad-curl'

# Roles of the variables of a FormVariableSet.
ROLES = ('momentum', 'active', 'inactive')


@dataclass(frozen=True)
class FormVariable:
    """One state variable of a metriplectic model, described as a differential form.

    Attributes:
        name: variable name (key in the state dicts, for example 'v', 'm', 'h').
        form: FormType (degree, dimension, bundle, complex); it fixes the conforming space.
        role: 'momentum' (the velocity v of CF or the momentum m of LP), 'active' (an advected
            quantity the Hamiltonian depends on; it enters the bracket through its diamond term)
            or 'inactive' (only transported).
        dfdx_name: name of the functional derivative dH/dx (for example 'F', 'u', 'B_h');
            required for the momentum and the active quantities, None for inactive ones.
        dsdx_name: name of the entropy derivative dS/dx, or None.
    """
    name: str
    form: FormType
    role: str
    dfdx_name: Optional[str] = None
    dsdx_name: Optional[str] = None

    def __post_init__(self):
        """Check the role and that exactly the momentum and the active quantities have a dH/dx."""
        if self.role not in ROLES:
            raise ValueError("variable " + self.name + ": role " + str(self.role) + " is unknown (allowed: "
                             + str(list(ROLES)) + ")")
        if self.role == 'inactive' and self.dfdx_name is not None:
            raise ValueError("inactive variable " + self.name + " cannot have a functional derivative")
        if self.role != 'inactive' and self.dfdx_name is None:
            raise ValueError(self.role + " variable " + self.name + " needs a functional derivative name")

    @property
    def degree(self):
        """Form degree k."""
        return self.form.degree

    @property
    def bundle(self):
        """Bundle: 'S', 'VV' or 'CV'."""
        return self.form.bundle

    @property
    def is_density(self):
        """True for scalar-valued top forms (densities in DG), which are positive mass-like fields."""
        return self.form.bundle == 'S' and self.form.degree == self.form.dim

    @property
    def has_trace(self):
        """True if the conforming space carries a trace (CG, Hcurl, Hdiv: degree < dim), False for DG.

        This decides which variables essential boundary conditions can constrain
        (TODO-diff-forms §1.6).
        """
        return self.form.degree < self.form.dim

    def space(self, spaces):
        """The conforming space of this variable in a DeRhamComplex."""
        return self.form.space(spaces)


class FormVariableSet(VariablesBase):
    """Variables of a metriplectic (CF or LP) model, given as a list of FormVariable.

    The first variable must be the (only) momentum-like variable; the advected quantities follow
    in any order. Every list the brackets, Hamiltonians, statistics and diagnostics read is derived
    from the variables, in their order: varlist, spacelist (only when spaces is given),
    dhdx_var_list (momentum first, then the active quantities), dsdx_var_list, density_names,
    the advected_quantity_* lists (active quantities) and the inactive_advected_quantity_* lists.
    dfdx_spacelist() gives the space of each dH/dx variable explicitly.

    Args:
        spaces: DeRhamComplex (or None during symbolic tracing; then spacelist is not set).
        dim: spatial dimension.
        variables: list of FormVariable.
    """

    def __init__(self, spaces, dim, variables):
        variables = list(variables)
        names = [var.name for var in variables]
        if len(set(names)) != len(names):
            raise ValueError("variable names must be unique, got " + str(names))
        momenta = [var for var in variables if var.role == 'momentum']
        if len(momenta) != 1 or variables[0].role != 'momentum':
            raise ValueError("the first variable must be the only momentum variable, got " + str(names))
        for var in variables:
            if var.form.dim != dim:
                raise ValueError("variable " + var.name + " is a form in " + str(var.form.dim) + "D, not " + str(dim) + "D")
        self.spaces = spaces
        self.dim = dim
        self.variables = variables
        if spaces is not None:
            self.spacelist = [var.space(spaces) for var in variables]

    # --- lookups -------------------------------------------------------------------------------

    def get_variable(self, name):
        """The FormVariable with the given name (KeyError if there is none)."""
        for var in self.variables:
            if var.name == name:
                return var
        raise KeyError(name)

    @property
    def momentum(self):
        """The momentum-like FormVariable (v in CF, m in LP)."""
        return self.variables[0]

    def _with_role(self, role):
        """The variables with the given role, in order."""
        return [var for var in self.variables if var.role == role]

    def dfdx_spacelist(self):
        """Spaces of the functional derivatives dH/dx, in the order of dhdx_var_list.

        dH/dx of each variable lives in that variable's space.
        """
        return [var.space(self.spaces) for var in self.variables if var.dfdx_name is not None]

    # --- derived lists (read-only) -------------------------------------------------------------

    @property
    def varlist(self):
        """State variable names, in order."""
        return [var.name for var in self.variables]

    @property
    def bundlelist(self):
        """Bundle of each state variable."""
        return [var.bundle for var in self.variables]

    @property
    def degreelist(self):
        """Form degree of each state variable."""
        return [var.degree for var in self.variables]

    @property
    def dhdx_var_list(self):
        """Names of the dH/dx variables: the momentum's first, then those of the active quantities."""
        return [var.dfdx_name for var in self.variables if var.dfdx_name is not None]

    @property
    def dsdx_var_list(self):
        """Names of the dS/dx variables, in the same order as dhdx_var_list."""
        return [var.dsdx_name for var in self.variables if var.dsdx_name is not None]

    @property
    def density_names(self):
        """Names of the advected densities (scalar top forms), active first in the default sets."""
        return [var.name for var in self.variables if var.role != 'momentum' and var.is_density]

    @property
    def advected_quantity_names(self):
        """Names of the active advected quantities."""
        return [var.name for var in self._with_role('active')]

    @property
    def advected_quantity_bundles(self):
        """Bundles of the active advected quantities."""
        return [var.bundle for var in self._with_role('active')]

    @property
    def advected_quantity_degrees(self):
        """Form degrees of the active advected quantities."""
        return [var.degree for var in self._with_role('active')]

    @property
    def inactive_advected_quantity_names(self):
        """Names of the inactive (only transported) quantities."""
        return [var.name for var in self._with_role('inactive')]

    @property
    def inactive_advected_quantity_bundles(self):
        """Bundles of the inactive quantities."""
        return [var.bundle for var in self._with_role('inactive')]

    @property
    def inactive_advected_quantity_degrees(self):
        """Form degrees of the inactive quantities."""
        return [var.degree for var in self._with_role('inactive')]


def check_tracer_forms(tracer_names, dim, degrees=None, complexes=None):
    """Validate the tracer form degrees and 2D complexes of a cfg (model.tracer_degrees/_complexes).

    Args:
        tracer_names: names of the tracers the dicts may refer to.
        dim: spatial dimension.
        degrees: optional {name: k}, 0 <= k <= dim.
        complexes: optional {name: 'curl-div' | 'grad-curl'}, only for 2D 1-form tracers.

    Raises:
        ValueError: unknown tracer names, degrees out of range, or a complex for anything but a
            2D 1-form (or an unknown complex name).
    """
    degrees = degrees or {}
    complexes = complexes or {}
    for key, mapping in (('tracer_degrees', degrees), ('tracer_complexes', complexes)):
        unknown = [name for name in mapping if name not in tracer_names]
        if unknown:
            raise ValueError("model." + key + " refers to unknown tracers " + str(unknown)
                             + " (tracers: " + str(list(tracer_names)) + ")")
    for name, k in degrees.items():
        if not isinstance(k, int) or isinstance(k, bool) or not 0 <= k <= dim:
            raise ValueError("model.tracer_degrees: degree of " + name + " must be an integer in 0.." + str(dim)
                             + ", got " + repr(k))
    for name, cx in complexes.items():
        if dim != 2 or degrees.get(name, dim) != 1:
            raise ValueError("model.tracer_complexes: " + name + " is not a 2D 1-form; the complex only applies "
                             "to 2D 1-form tracers")
        if cx not in COMPLEXES:
            raise ValueError("model.tracer_complexes: complex of " + name + " must be one of " + str(list(COMPLEXES))
                             + ", got " + repr(cx))


def advected_densities(dim, active_names, inactive_names, inactive_degrees=None, inactive_complexes=None):
    """FormVariables of the advected quantities: active densities and inactive densities or tracers.

    Active quantities are densities (scalar top forms, DG) with ``B_<name>`` and ``dSd<name>`` derivative names.
    Inactive quantities are densities too, unless inactive_degrees gives them another form degree
    k (0 <= k <= dim); they then live in the conforming space of k-forms (CG, Hcurl/Hdiv), with the
    2D complex from inactive_complexes (default curl-div: Hdiv 1-forms; grad-curl: Hcurl).
    """
    check_tracer_forms(inactive_names, dim, inactive_degrees, inactive_complexes)
    inactive_degrees = inactive_degrees or {}
    inactive_complexes = inactive_complexes or {}
    density = FormType(dim, dim, 'S', METRIPLECTIC_COMPLEX)
    active = [FormVariable(name, density, 'active', 'B_' + name, 'dSd' + name) for name in active_names]
    inactive = [FormVariable(name, FormType(inactive_degrees.get(name, dim), dim, 'S',
                                            inactive_complexes.get(name, METRIPLECTIC_COMPLEX)), 'inactive')
                for name in inactive_names]
    return active + inactive


class LPVariablesBase(FormVariableSet):
    """Variables for the Lie-Poisson (LP) formulation.

    The state is the momentum m, a covector-valued top form (DGV) with dH/dm = u and dS/dm = dSdm,
    followed by the advected quantities.

    Args:
        spaces: DeRhamComplex (may be None).
        dim: spatial dimension.
        advected: list of FormVariable for the advected quantities (see advected_densities).
    """

    # the momentum and the derivatives of the energy and the entropy with respect to it
    cartesian_velocities = ('m', ('u', 'dSdm'))

    def __init__(self, spaces, dim, advected):
        momentum = FormVariable('m', FormType(dim, dim, 'CV', METRIPLECTIC_COMPLEX), 'momentum', 'u', 'dSdm')
        FormVariableSet.__init__(self, spaces, dim, [momentum] + list(advected))


class CFVariablesBase(FormVariableSet):
    """Variables for the curl-form (CF) formulation.

    The state is the velocity v, a scalar-valued (n-1)-form (Hdiv in 2D and 3D, CG in 1D) with
    dH/dv = F (the mass flux) and dS/dv = dSdv, followed by the advected quantities.

    Args:
        spaces: DeRhamComplex (may be None).
        dim: spatial dimension.
        advected: list of FormVariable for the advected quantities (see advected_densities).
    """
    def __init__(self, spaces, dim, advected):
        momentum = FormVariable('v', FormType(dim - 1, dim, 'S', METRIPLECTIC_COMPLEX), 'momentum', 'F', 'dSdv')
        FormVariableSet.__init__(self, spaces, dim, [momentum] + list(advected))


class AdvDensVariables_CF(CFVariablesBase):
    """CF variables for models with advected scalar densities.

    The state is (v, active densities, inactive densities); the densities are DG top forms.
    dH/dx variables are ``['F'] + ['B_' + name for name in active_density_names]``.

    Args:
        spaces: DeRhamComplex (may be None).
        active_density_names: names of the actively transported densities (enter the Poisson bracket).
        inactive_density_names: names of passively transported densities or tracers (not in the bracket).
        dim: spatial dimension.
        inactive_degrees: optional {name: k} form degrees of inactive tracers (default dim, a density).
        inactive_complexes: optional {name: complex} for 2D 1-form tracers (default curl-div).
    """
    def __init__(self, spaces, active_density_names, inactive_density_names, dim,
                 inactive_degrees=None, inactive_complexes=None):
        """Initialize CF advected-density variables."""
        CFVariablesBase.__init__(self, spaces, dim, advected_densities(
            dim, active_density_names, inactive_density_names, inactive_degrees, inactive_complexes))


class AdvDensVariables_LP(LPVariablesBase):
    """LP variables for models with advected scalar densities.

    The state is (m, active densities, inactive densities); the densities are DG top forms.
    dH/dx variables are ``['u'] + ['B_' + name for name in active_density_names]``.

    Args:
        spaces: DeRhamComplex (may be None).
        active_density_names: names of the actively transported densities (enter the Poisson bracket).
        inactive_density_names: names of passively transported densities or tracers (not in the bracket).
        dim: spatial dimension.
        inactive_degrees: optional {name: k} form degrees of inactive tracers (default dim, a density).
        inactive_complexes: optional {name: complex} for 2D 1-form tracers (default curl-div).
    """
    def __init__(self, spaces, active_density_names, inactive_density_names, dim,
                 inactive_degrees=None, inactive_complexes=None):
        """Initialize LP advected-density variables."""
        LPVariablesBase.__init__(self, spaces, dim, advected_densities(
            dim, active_density_names, inactive_density_names, inactive_degrees, inactive_complexes))


class AdvDensVariables_CF_H1(VariablesBase):
    """Variables for the H1 curl-form formulation with CG velocity and mixed CG/DG densities.

    State vector is ``(v, CG-densities, DG1-densities)`` where ``v`` is in ``CGV`` (H^1 vector),
    active and CG-inactive densities are in ``CG``, and DG-inactive densities use a spectral
    ``DG1`` space for the upwind limiter transport.  Hamiltonian derivative variables are
    ``['F'] + ['B_' + name for name in active_density_names]``.

    Args:
        spaces: Firedrake spaces object (may be ``None``).
        active_density_names: names of the actively transported CG densities.
        cg_inactive_density_names: names of passively transported CG densities.
        dg_inactive_density_names: names of passively transported DG1 densities (transported
            by ``DG1LimiterTransport``).
        dim: spatial dimension (must be 2 for the current H1 formulation).
    """

    # v, its mass fluxes, its Laplacian (as constrained by the walls, metriplectic_bcs.H1Boundary) and the weighted one of hyperthermoviscousmetric
    cartesian_velocities = ('v', ('F', 'F_v', 'Q_v', 'lap_v'))

    def __init__(self, spaces, active_density_names, cg_inactive_density_names, dg_inactive_density_names, dim):
        """Initialize H1 curl-form advected-density variables."""
        self.spaces = spaces
        self.density_names = active_density_names + cg_inactive_density_names + dg_inactive_density_names
        self.active_density_names = active_density_names
        self.inactive_density_names = cg_inactive_density_names + dg_inactive_density_names
        self.dg_inactive_density_names = dg_inactive_density_names
        self.cg_inactive_density_names = cg_inactive_density_names

        if not spaces is None:
            self.spacelist = [self.spaces.CGV, ]
            for dens in self.active_density_names + self.cg_inactive_density_names:
                self.spacelist.append(self.spaces.CG)
            for dens in self.dg_inactive_density_names:
#EVENTUALLY MAKE THIS TUNABLE, IFF THE SLOPE LIMITER EVER GETS GENERALIZED...
                self.spacelist.append(FunctionSpace(self.spaces.mesh, 'DG', 1, variant="spectral"))

        self.varlist = ['v',]
        for dens in self.density_names:
            self.varlist.append(dens)

        self.dhdx_var_list = ['F',]
        for dens in self.active_density_names:
            self.dhdx_var_list.append('B_' + dens)


def check_thermo_variable(thermo_variable):
    """Raise unless thermo_variable is 'S' (buoyancy density) or 'Eta' (entropy density)."""
    if thermo_variable not in ('S', 'Eta'):
        raise ValueError("thermo_variable must be 'S' (buoyancy density) or 'Eta' (entropy density), got "
                         + repr(thermo_variable))


def moist_density_roles(thermo_variable):
    """Active and inactive moisture densities of mtswe in buoyancy or entropy form.

    In buoyancy form ``∂H/∂Q_α = L_α`` is constant, so the moisture is inactive (only transported). In
    entropy form the energy depends on the vapour through ``ϑ(η, q_v)``, so ``Qv`` is active (it gets a
    diamond term with ``B_Qv = μ_v``); cloud and rain stay inactive, their ``μ_α = L_α`` being constant.

    Returns:
        (active moisture names, inactive moisture names).
    """
    check_thermo_variable(thermo_variable)
    if thermo_variable == 'Eta':
        return ['Qv'], ['Qc', 'Qr']
    return [], ['Qv', 'Qc', 'Qr']


###################


class ThermalShallowWaterBase():
    """Mixin that provides the total-density expression for thermal shallow water models.

    Returns ``h`` as the total fluid column depth.
    """

    def get_total_density_expr(self, vars):
        """Return ``vars['h']`` as the total density expression."""
        return vars['h']


class ThermalShallowWaterVariables_CF(AdvDensVariables_CF, ThermalShallowWaterBase):
    """CF variables for the thermal shallow water equations.

    Active densities are ``h`` (column depth) and the thermodynamic density: ``S`` (buoyancy density,
    the default) or ``Eta`` (entropy density, ``thermo_variable='Eta'``); any additional CG tracers are
    treated as inactive.

    Args:
        spaces: Firedrake spaces object (may be ``None``).
        tracer_names: list of names of additional passive CG tracer densities.
        tracer_degrees: optional {name: k} form degrees of the tracers (default dim: densities).
        tracer_complexes: optional {name: complex} of 2D 1-form tracers (default curl-div).
        dim: spatial dimension (default 2; the shallow-water energy is written for any dimension).
        thermo_variable: 'S' (buoyancy density) or 'Eta' (entropy density).
    """
    def __init__(self, spaces, tracer_names, tracer_degrees=None, tracer_complexes=None, dim=2, thermo_variable='S'):
        """Initialize thermal shallow water CF variables (tracer forms as in advected_densities)."""
        check_thermo_variable(thermo_variable)
        AdvDensVariables_CF.__init__(self, spaces, ['h', thermo_variable], tracer_names, dim, tracer_degrees,
                                     tracer_complexes)
        self.entropy_name = thermo_variable


class ThermalShallowWaterVariables_CF_H1(AdvDensVariables_CF_H1, ThermalShallowWaterBase):
    """H1 curl-form variables for the thermal shallow water equations.

    Active CG densities are ``h`` and ``S``; additional CG tracers are inactive;
    DG tracers are transported by ``DG1LimiterTransport``.

    Args:
        spaces: Firedrake spaces object (may be ``None``).
        tracer_names: list of names of passive CG tracer densities.
        dg_tracer_names: list of names of DG1 tracer densities (default empty).
    """
    def __init__(self, spaces, tracer_names, dg_tracer_names=[]):
        """Initialize thermal shallow water H1 variables."""
        AdvDensVariables_CF_H1.__init__(self, spaces, ['h', 'S'], tracer_names, dg_tracer_names, 2)
        self.entropy_name = 'S'

class ThermalShallowWaterVariables_LP(AdvDensVariables_LP, ThermalShallowWaterBase):
    """LP variables for the thermal shallow water equations.

    Active densities are ``h`` and ``S`` (or ``Eta`` with ``thermo_variable='Eta'``); additional CG
    tracers are passive.

    Args:
        spaces: Firedrake spaces object (may be ``None``).
        tracer_names: list of names of additional passive tracer densities.
        tracer_degrees: optional {name: k} form degrees of the tracers (default dim: densities).
        tracer_complexes: optional {name: complex} of 2D 1-form tracers (default curl-div).
        dim: spatial dimension (default 2; the shallow-water energy is written for any dimension).
        thermo_variable: 'S' (buoyancy density) or 'Eta' (entropy density).
    """
    def __init__(self, spaces, tracer_names, tracer_degrees=None, tracer_complexes=None, dim=2, thermo_variable='S'):
        """Initialize thermal shallow water LP variables (tracer forms as in advected_densities)."""
        check_thermo_variable(thermo_variable)
        AdvDensVariables_LP.__init__(self, spaces, ['h', thermo_variable], tracer_names, dim, tracer_degrees,
                                     tracer_complexes)
        self.entropy_name = thermo_variable


class MoistThermalShallowWaterVariables_CF(AdvDensVariables_CF, ThermalShallowWaterBase):
    """CF variables for the moist thermal shallow water equations.

    Buoyancy form (``thermo_variable='S'``): active densities ``h`` and ``S``; the moisture ``Qv``,
    ``Qc``, ``Qr`` and any additional tracers are inactive. Entropy form (``'Eta'``): active ``h``,
    ``Eta`` and ``Qv``; ``Qc``, ``Qr`` and the tracers are inactive (moist_density_roles).

    Args:
        spaces: Firedrake spaces object (may be ``None``).
        tracer_names: list of names of additional passive CG tracer densities.
        dg_tracer_names: unused; present for interface compatibility.
        tracer_degrees: optional {name: k} form degrees of the tracers (default dim: densities).
        tracer_complexes: optional {name: complex} of 2D 1-form tracers (default curl-div).
        dim: spatial dimension (default 2; the shallow-water energy is written for any dimension).
        thermo_variable: 'S' (buoyancy density) or 'Eta' (entropy density).
    """
    def __init__(self, spaces, tracer_names, dg_tracer_names=[], tracer_degrees=None, tracer_complexes=None,
                 dim=2, thermo_variable='S'):
        """Initialize moist thermal shallow water CF variables.

        Only the tracers of tracer_names may have other form degrees; the moisture variables are
        always densities. thermo_variable 'Eta' (entropy form) makes Qv active (moist_density_roles).
        """
        check_tracer_forms(tracer_names, dim, tracer_degrees, tracer_complexes)
        active, inactive = moist_density_roles(thermo_variable)
        AdvDensVariables_CF.__init__(self, spaces, ['h', thermo_variable] + active, tracer_names + inactive, dim,
                                     tracer_degrees, tracer_complexes)
        self.entropy_name = thermo_variable


class MoistThermalShallowWaterVariables_CF_H1(AdvDensVariables_CF_H1, ThermalShallowWaterBase):
    """H1 curl-form variables for the moist thermal shallow water equations.

    Active CG densities are ``h`` and ``S``; additional CG tracers are passive;
    moisture variables ``Qv``, ``Qc``, ``Qr`` and any additional DG tracers are
    placed in the DG1 group and transported by ``DG1LimiterTransport``.

    Args:
        spaces: Firedrake spaces object (may be ``None``).
        tracer_names: list of names of passive CG tracer densities.
        dg_tracer_names: list of names of additional DG1 tracer densities (default empty).
    """
    def __init__(self, spaces, tracer_names, dg_tracer_names=[]):
        """Initialize moist thermal shallow water H1 variables."""
        AdvDensVariables_CF_H1.__init__(self, spaces, ['h', 'S'], tracer_names, ['Qv', 'Qc', 'Qr'] + dg_tracer_names, 2)
        self.entropy_name = 'S'

class MoistThermalShallowWaterVariables_LP(AdvDensVariables_LP, ThermalShallowWaterBase):
    """LP variables for the moist thermal shallow water equations.

    Buoyancy form (``thermo_variable='S'``): active densities ``h`` and ``S``; the moisture ``Qv``,
    ``Qc``, ``Qr`` and any additional tracers are inactive. Entropy form (``'Eta'``): active ``h``,
    ``Eta`` and ``Qv``; ``Qc``, ``Qr`` and the tracers are inactive (moist_density_roles).

    Args:
        spaces: Firedrake spaces object (may be ``None``).
        tracer_names: list of names of additional passive tracer densities.
        dg_tracer_names: unused; present for interface compatibility.
        tracer_degrees: optional {name: k} form degrees of the tracers (default dim: densities).
        tracer_complexes: optional {name: complex} of 2D 1-form tracers (default curl-div).
        dim: spatial dimension (default 2; the shallow-water energy is written for any dimension).
        thermo_variable: 'S' (buoyancy density) or 'Eta' (entropy density).
    """
    def __init__(self, spaces, tracer_names, dg_tracer_names=[], tracer_degrees=None, tracer_complexes=None,
                 dim=2, thermo_variable='S'):
        """Initialize moist thermal shallow water LP variables.

        Only the tracers of tracer_names may have other form degrees; the moisture variables are
        always densities. thermo_variable 'Eta' (entropy form) makes Qv active (moist_density_roles).
        """
        check_tracer_forms(tracer_names, dim, tracer_degrees, tracer_complexes)
        active, inactive = moist_density_roles(thermo_variable)
        AdvDensVariables_LP.__init__(self, spaces, ['h', thermo_variable] + active, tracer_names + inactive, dim,
                                     tracer_degrees, tracer_complexes)
        self.entropy_name = thermo_variable
