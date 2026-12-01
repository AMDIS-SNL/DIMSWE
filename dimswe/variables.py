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
from dataclasses import dataclass
from typing import Optional

from firedrake import FunctionSpace

# get_diff_form_space lives in dimswe.differential_forms; it is re-exported here because older
# code looks it up in this module.
from .differential_forms import FormType, get_diff_form_space


class VariablesBase():
    """Abstract base for all variable-set classes in DIMSWE.

    Subclasses populate ``varlist`` (state variable names), ``spacelist``
    (matching Firedrake function spaces) and ``dhdx_var_list`` (names of the
    Hamiltonian-derivative auxiliary variables such as ``'F'``, ``'B_h'``).
    """

    def get_varlist(self):
        """Return the list of state variable names."""
        return self.varlist

    def get_spacelist(self):
        """Return the list of Firedrake function spaces corresponding to ``varlist``."""
        return self.spacelist

#THIS SHOULD BE DONE VIA A FIXED LINEAR SYSTEM I THINK!
    def initialize(self, varexpr, vars):
        """Project initial-condition expressions into the state functions.

        Args:
            varexpr: dict mapping variable names to UFL expressions (or 0 to skip).
            vars: dict mapping variable names to Firedrake Functions.
        """
        for var in self.varlist:
            if not varexpr[var] == 0:
                vars[var].project(varexpr[var])

    def get_dhdx_var_list(self):
        """Return the list of Hamiltonian-derivative (dH/dx) auxiliary variable names."""
        return self.dhdx_var_list


# 2D complex of the CF and LP models: 2D 1-forms (the CF velocity) are Hdiv proxies
# (TODO-diff-forms §1.5). It is ignored in 1D and 3D.
METRIPLECTIC_COMPLEX = 'curl-div'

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


def advected_densities(dim, active_names, inactive_names):
    """FormVariables of advected densities: scalar top forms (DG), active ones with B_ and dSd names."""
    form = FormType(dim, dim, 'S', METRIPLECTIC_COMPLEX)
    active = [FormVariable(name, form, 'active', 'B_' + name, 'dSd' + name) for name in active_names]
    inactive = [FormVariable(name, form, 'inactive') for name in inactive_names]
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
        inactive_density_names: names of passively transported densities (not in the bracket).
        dim: spatial dimension.
    """
    def __init__(self, spaces, active_density_names, inactive_density_names, dim):
        """Initialize CF advected-density variables."""
        CFVariablesBase.__init__(self, spaces, dim, advected_densities(dim, active_density_names, inactive_density_names))


class AdvDensVariables_LP(LPVariablesBase):
    """LP variables for models with advected scalar densities.

    The state is (m, active densities, inactive densities); the densities are DG top forms.
    dH/dx variables are ``['u'] + ['B_' + name for name in active_density_names]``.

    Args:
        spaces: DeRhamComplex (may be None).
        active_density_names: names of the actively transported densities (enter the Poisson bracket).
        inactive_density_names: names of passively transported densities (not in the bracket).
        dim: spatial dimension.
    """
    def __init__(self, spaces, active_density_names, inactive_density_names, dim):
        """Initialize LP advected-density variables."""
        LPVariablesBase.__init__(self, spaces, dim, advected_densities(dim, active_density_names, inactive_density_names))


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

    Active densities are ``h`` (column depth) and ``S`` (potential temperature density);
    any additional CG tracers are treated as inactive.

    Args:
        spaces: Firedrake spaces object (may be ``None``).
        tracer_names: list of names of additional passive CG tracer densities.
    """
    def __init__(self, spaces, tracer_names):
        """Initialize thermal shallow water CF variables."""
        AdvDensVariables_CF.__init__(self, spaces, ['h', 'S'], tracer_names, 2)
        self.entropy_name = 'S'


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

    Active densities are ``h`` and ``S``; additional CG tracers are passive.

    Args:
        spaces: Firedrake spaces object (may be ``None``).
        tracer_names: list of names of additional passive tracer densities.
    """
    def __init__(self, spaces, tracer_names):
        """Initialize thermal shallow water LP variables."""
        AdvDensVariables_LP.__init__(self, spaces, ['h', 'S'], tracer_names, 2)
        self.entropy_name = 'S'


class MoistThermalShallowWaterVariables_CF(AdvDensVariables_CF, ThermalShallowWaterBase):
    """CF variables for the moist thermal shallow water equations.

    Active densities are ``h`` and ``S``; moisture variables ``Qv``, ``Qc``, ``Qr``
    plus any additional tracers are added as inactive densities.

    Args:
        spaces: Firedrake spaces object (may be ``None``).
        tracer_names: list of names of additional passive CG tracer densities.
        dg_tracer_names: unused; present for interface compatibility.
    """
    def __init__(self, spaces, tracer_names, dg_tracer_names=[]):
        """Initialize moist thermal shallow water CF variables."""
        AdvDensVariables_CF.__init__(self, spaces, ['h', 'S'], tracer_names + ['Qv', 'Qc', 'Qr'], 2)
        self.entropy_name = 'S'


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

    Active densities are ``h`` and ``S``; moisture variables ``Qv``, ``Qc``, ``Qr``
    plus any additional tracers are added as inactive densities.

    Args:
        spaces: Firedrake spaces object (may be ``None``).
        tracer_names: list of names of additional passive tracer densities.
        dg_tracer_names: unused; present for interface compatibility.
    """
    def __init__(self, spaces, tracer_names, dg_tracer_names=[]):
        """Initialize moist thermal shallow water LP variables."""
        AdvDensVariables_LP.__init__(self, spaces, ['h', 'S'], tracer_names + ['Qv', 'Qc', 'Qr'], 2)
        self.entropy_name = 'S'
