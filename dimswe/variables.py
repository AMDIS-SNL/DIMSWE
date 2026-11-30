"""Variable sets (state, auxiliary, and dH/dx variables) for the DIMSWE shallow-water models.

This module defines the class hierarchy that assigns Firedrake function spaces and variable
lists for the three supported formulations:

- **CF** (curl form): ``CFVariablesBase`` / ``AdvDensVariables_CF``;
  state vector ``(v, densities)`` in ``H(div) x DG``.
- **LP** (Lie-Poisson): ``LPVariablesBase`` / ``AdvDensVariables_LP``;
  state vector ``(m, densities)`` in ``DGV x DG``.
- **H1** (curl form with CG velocity): ``AdvDensVariables_CF_H1``;
  state vector ``(v, CG-densities, DG1-densities)`` in ``CGV x CG x DG1``.

Concrete model variable classes (``ThermalShallowWaterVariables_*``,
``MoistThermalShallowWaterVariables_*``) hard-wire the density names for the
thermal and moist thermal shallow water equations.
"""
from firedrake import Function, MixedFunctionSpace, TestFunction, TestFunctions, TrialFunction
from firedrake import project, FunctionSpace


def get_diff_form_space(spaces, bundle, degree, dim, nm1):
    """Return the discrete space of degree-forms in dim dimensions from a DeRhamComplex.

    bundle 'S' selects scalar-valued forms, 'VV'/'CV' vector-valued forms. nm1 chooses the 2D
    1-form space: True gives Hdiv (curl-div complex), False gives Hcurl (grad-curl complex); it is
    ignored in 1D and 3D. In 1D, 0-forms are CG and 1-forms DG.
    """
    if bundle == 'S':
        if degree == 0:
            return spaces.CG
        elif degree == dim:
            return spaces.DG
        elif degree == 1 and dim == 2 and nm1:
            return spaces.Hdiv
        elif degree == 1 and dim == 2 and not nm1:
            return spaces.Hcurl
        elif degree == 1 and dim == 3:
            return spaces.Hcurl
        elif degree == 2 and dim == 3:
            return spaces.Hdiv
    elif bundle in ['VV', 'CV']:
        if degree == 0:
            return spaces.CGV
        elif degree == dim:
            return spaces.DGV
        elif degree == 1 and dim == 2 and nm1:
            return spaces.HdivV
        elif degree == 1 and dim == 2 and not nm1:
            return spaces.HcurlV
        elif degree == 1 and dim == 3:
            return spaces.HcurlV
        elif degree == 2 and dim == 3:
            return spaces.HdivV
    else:
        raise NotImplementedError('bundle ' + bundle + ' is not implemented')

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




class DiffFormVariablesBase(VariablesBase):
    """Variables whose spaces are assigned by differential-form degree and bundle type.

    This base resolves each ``(bundle, degree)`` pair to the correct Firedrake
    function space (CG, DG, Hdiv, Hcurl, or their vector equivalents) using
    ``get_diff_form_space``.

    Args:
        spaces: Firedrake spaces object containing the named function spaces (may be ``None``).
        variablelist: list of state variable names.
        bundlelist: list of bundle identifiers (``'S'``, ``'VV'``, or ``'CV'``) for each variable.
        degreelist: list of differential-form degrees for each variable.
        dim: spatial dimension.
    """
    def __init__(self, spaces, variablelist, bundlelist, degreelist, dim):
        self.spaces = spaces
        self.varlist = variablelist
        self.bundlelist = bundlelist
        self.degreelist = degreelist
        self.dim = dim

        if not spaces is None:
            self.spacelist = []
            for bundle, degree in zip(self.bundlelist, self.degreelist):
#NEED TO HANDLE 1-FORMS VS N-1 FORMS in 2D PROPERLY!
#RIGHT NOW IT DEFAULTS TO HDIV IE N-1 FORMS
                self.spacelist.append(get_diff_form_space(spaces, bundle, degree, dim, True))


class LPVariablesBase(DiffFormVariablesBase):
    """Variables for the Lie-Poisson (LP) formulation.

    State vector is ``(m, active_quantities, inactive_quantities)`` where ``m``
    is the DG covector momentum (a ``dim``-form with bundle ``'CV'``) and each
    advected density is a DG scalar ``dim``-form.  Hamiltonian derivative
    variables are ``['u'] + advected_quantity_dhdx_var_list``.

    Args:
        spaces: Firedrake spaces object (may be ``None``).
        dim: spatial dimension.
        advected_quantity_names: names of the actively transported densities.
        advected_quantity_bundles: bundle type for each active density (typically ``'S'``).
        advected_quantity_degrees: form degree for each active density (typically ``dim``).
        advected_quantity_dhdx_var_list: dH/dx variable names for the active densities.
        advected_quantity_dsdx_var_list: dS/dx variable names for the active densities.
        inactive_advected_quantity_names: names of passively transported densities.
        inactive_advected_quantity_bundles: bundle type for each inactive density.
        inactive_advected_quantity_degrees: form degree for each inactive density.
    """
    def __init__(self, spaces, dim,
        advected_quantity_names, advected_quantity_bundles, advected_quantity_degrees,
        advected_quantity_dhdx_var_list, advected_quantity_dsdx_var_list,
        inactive_advected_quantity_names, inactive_advected_quantity_bundles, inactive_advected_quantity_degrees):
        variablelist = ['m',] + advected_quantity_names + inactive_advected_quantity_names
        bundlelist = ['CV',] + advected_quantity_bundles + inactive_advected_quantity_bundles
        degreelist = [dim,] + advected_quantity_degrees + inactive_advected_quantity_degrees
        self.advected_quantity_names = advected_quantity_names
        self.advected_quantity_bundles = advected_quantity_bundles
        self.advected_quantity_degrees = advected_quantity_degrees
        self.dhdx_var_list = ['u'] + advected_quantity_dhdx_var_list
        self.dsdx_var_list = ['dSdm'] + advected_quantity_dsdx_var_list
        self.inactive_advected_quantity_names = inactive_advected_quantity_names
        self.inactive_advected_quantity_bundles = inactive_advected_quantity_bundles
        self.inactive_advected_quantity_degrees = inactive_advected_quantity_degrees
        DiffFormVariablesBase.__init__(self, spaces, variablelist, bundlelist, degreelist, dim)

class CFVariablesBase(DiffFormVariablesBase):
    """Variables for the curl-form (CF) Hamiltonian formulation.

    State vector is ``(v, active_quantities, inactive_quantities)`` where ``v``
    is the ``H(div)`` velocity (a scalar ``(dim-1)``-form with bundle ``'S'``) and
    each advected density is a DG scalar ``dim``-form.  Hamiltonian derivative
    variables are ``['F'] + advected_quantity_dhdx_var_list``.

    Args:
        spaces: Firedrake spaces object (may be ``None``).
        dim: spatial dimension.
        advected_quantity_names: names of the actively transported densities.
        advected_quantity_bundles: bundle type for each active density (typically ``'S'``).
        advected_quantity_degrees: form degree for each active density (typically ``dim``).
        advected_quantity_dhdx_var_list: dH/dx variable names for the active densities.
        advected_quantity_dsdx_var_list: dS/dx variable names for the active densities.
        inactive_advected_quantity_names: names of passively transported densities.
        inactive_advected_quantity_bundles: bundle type for each inactive density.
        inactive_advected_quantity_degrees: form degree for each inactive density.
    """
    def __init__(self, spaces, dim,
        advected_quantity_names, advected_quantity_bundles, advected_quantity_degrees,
        advected_quantity_dhdx_var_list, advected_quantity_dsdx_var_list,
        inactive_advected_quantity_names, inactive_advected_quantity_bundles, inactive_advected_quantity_degrees):
        variablelist = ['v',] + advected_quantity_names + inactive_advected_quantity_names
        bundlelist = ['S',] + advected_quantity_bundles + inactive_advected_quantity_bundles
#NEED TO HANDLE PROPERLY 1-FORMS VS N-1 FORMS in 2D!
#THE DEFAULT WORKS HERE, BUT IT SHOULD BE DONE PROPERLY
        degreelist = [dim-1,] + advected_quantity_degrees + inactive_advected_quantity_degrees
        self.advected_quantity_names = advected_quantity_names
        self.advected_quantity_bundles = advected_quantity_bundles
        self.advected_quantity_degrees = advected_quantity_degrees
        self.dhdx_var_list = ['F'] + advected_quantity_dhdx_var_list
        self.dsdx_var_list = ['dSdv'] + advected_quantity_dsdx_var_list
        self.inactive_advected_quantity_names = inactive_advected_quantity_names
        self.inactive_advected_quantity_bundles = inactive_advected_quantity_bundles
        self.inactive_advected_quantity_degrees = inactive_advected_quantity_degrees
        DiffFormVariablesBase.__init__(self, spaces, variablelist, bundlelist, degreelist, dim)



class AdvDensVariables_CF(CFVariablesBase):
     """CF variables for models with advected scalar densities.

     Active densities live in ``DG`` (``dim``-form, bundle ``'S'``).  Hamiltonian
     derivative variables are ``['F'] + ['B_' + name for name in active_density_names]``.

     Args:
         spaces: Firedrake spaces object (may be ``None``).
         active_density_names: names of the actively transported densities (enter the Poisson bracket).
         inactive_density_names: names of passively transported densities (not in the bracket).
         dim: spatial dimension.
     """
     def __init__(self, spaces, active_density_names, inactive_density_names, dim):
         """Initialize CF advected-density variables."""
         self.density_names = active_density_names + inactive_density_names

         advected_quantity_bundles = ['S',] * len(active_density_names)
         advected_quantity_degrees = [dim, ] * len(active_density_names)
         inactive_advected_quantity_bundles = ['S',] * len(inactive_density_names)
         inactive_advected_quantity_degrees = [dim, ] * len(inactive_density_names)
         advected_quantity_dhdx_var_list = ['B_' + dens for dens in active_density_names]
         advected_quantity_dsdx_var_list = ['dSd' + dens for dens in active_density_names]

         CFVariablesBase.__init__(self, spaces, dim,
         active_density_names, advected_quantity_bundles, advected_quantity_degrees, advected_quantity_dhdx_var_list, advected_quantity_dsdx_var_list,
         inactive_density_names, inactive_advected_quantity_bundles, inactive_advected_quantity_degrees)

class AdvDensVariables_LP(LPVariablesBase):
     """LP variables for models with advected scalar densities.

     Active densities live in ``DG`` (``dim``-form, bundle ``'S'``).  Hamiltonian
     derivative variables are ``['u'] + ['B_' + name for name in active_density_names]``.

     Args:
         spaces: Firedrake spaces object (may be ``None``).
         active_density_names: names of the actively transported densities (enter the Poisson bracket).
         inactive_density_names: names of passively transported densities (not in the bracket).
         dim: spatial dimension.
     """
     def __init__(self, spaces, active_density_names, inactive_density_names, dim):
         """Initialize LP advected-density variables."""
         self.density_names = active_density_names + inactive_density_names

         advected_quantity_bundles = ['S',] * len(active_density_names)
         advected_quantity_degrees = [dim, ] * len(active_density_names)
         inactive_advected_quantity_bundles = ['S',] * len(inactive_density_names)
         inactive_advected_quantity_degrees = [dim, ] * len(inactive_density_names)
         advected_quantity_dhdx_var_list = ['B_' + dens for dens in active_density_names]
         advected_quantity_dsdx_var_list = ['dSd' + dens for dens in active_density_names]

         LPVariablesBase.__init__(self, spaces, dim,
         active_density_names, advected_quantity_bundles, advected_quantity_degrees, advected_quantity_dhdx_var_list, advected_quantity_dsdx_var_list,
         inactive_density_names, inactive_advected_quantity_bundles, inactive_advected_quantity_degrees)


#THIS IS WHAT WE NEED TO DO SOON-ISH

#DO LOTS OF MERGING HERE
#basically we have CF, LP and CF-H1 models, each with some set of advected quantities
#with a base differential forms variables class that assigns correct spaces to forms of a given bundle and degree, based on dimension
#for CF-H1 we can "ignore" the form degree and just treat "everything" (maybe modulo some DG advection stuff?) as a 0-form!

#ie variables are just a set of differential forms
#then add some specialized logic for various examples ie TSWE, mTSWE, CE, MCE, MHD, Euler-Maxwell, Maxwell!
#YES THIS IS THE WAY..





# class AdvectionVariables(VariablesBase):
#     def __init__(self, spaces, SOMETHING):
#
#         if not spaces is None:
#             self.spacelist = []
#             self.spacelist.append(SOMETHING)
#
# #CF/CF-H1: v, dens
# #LP: m, dens
# #lots of upwinding choices, also split form
# #for v, have q-form, centered and upwinded
# #eventually add in positive-definite filters, etc.
#
#     def initialize(self, varexpr, vars):
#         SOMETHING
#         #if not varexpr['v']==0:
#         #    vars.sub(0).project(varexpr['v'])
#         #for i,dens in enumerate(self.density_names):
#         #    vars.sub(i+1).interpolate(varexpr[dens])
#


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




# class AdvDensVariables_CF_Base(VariablesBase):
#     def __init__(self, spaces, active_density_names, inactive_density_names, dim):
#         self.spaces = spaces
#         self.density_names = active_density_names + inactive_density_names
#         self.active_density_names = active_density_names
#         self.inactive_density_names = inactive_density_names
#
#         self.advected_quantity_names = self.active_density_names
#         self.advected_quantity_bundle = ['S',] * len(self.active_density_names)
#         self.advected_quantity_degree = [dim, ] * len(self.active_density_names)
#         self.inactive_advected_quantity_names = self.inactive_density_names
#         self.inactive_advected_quantity_bundle = ['S',] * len(self.inactive_density_names)
#         self.inactive_advected_quantity_degree = [dim, ] * len(self.inactive_density_names)
#
#         self.varlist = ['v',]
#         for dens in self.density_names:
#             self.varlist.append(dens)
#
#         self.dhdx_var_list = ['F',]
#         for dens in self.active_density_names:
#             self.dhdx_var_list.append('B_' + dens)




# class AdvDensVariables_CF(AdvDensVariables_CF_Base):
#     def __init__(self, spaces, active_density_names, inactive_density_names, dg_inactive_density_names, dim):
#         AdvDensVariables_CF_Base.__init__(self, spaces, active_density_names, inactive_density_names + dg_inactive_density_names, dim)
#
#         self.dg_inactive_density_names = dg_inactive_density_names
#
#         if not spaces is None:
#             self.spacelist = [self.spaces.Hdiv, ]
#             for dens in self.active_density_names + self.inactive_density_names:
#                 self.spacelist.append(self.spaces.DG)
#             for dens in self.dg_inactive_density_names:
# #EVENTUALLY MAKE THIS TUNABLE, IFF THE SLOPE LIMITER EVER GETS GENERALIZED...
#                 self.spacelist.append(FunctionSpace(self.spaces.mesh, 'DG', 1, variant="spectral"))
#
#
# class AdvDensVariables_LP(VariablesBase):
#     def __init__(self, spaces, active_density_names, inactive_density_names, dg_inactive_density_names, dim):
#         self.spaces = spaces
#
#         self.density_names = active_density_names + inactive_density_names + dg_inactive_density_names
#         self.active_density_names = active_density_names
#         self.inactive_density_names = inactive_density_names
#         self.dg_inactive_density_names = dg_inactive_density_names
#         self.dim = dim
#
#         self.advected_quantity_names = self.active_density_names
#         self.advected_quantity_bundle = ['S',] * len(self.active_density_names)
#         self.advected_quantity_degree = [dim, ] * len(self.active_density_names)
#         self.inactive_advected_quantity_names = self.inactive_density_names
#         self.inactive_advected_quantity_bundle = ['S',] * len(self.inactive_density_names)
#         self.inactive_advected_quantity_degree = [dim, ] * len(self.inactive_density_names)
#
#         self.varlist = ['m',]
#         for dens in self.density_names:
#             self.varlist.append(dens)
#
#         self.dhdx_var_list = ['u',]
#         for dens in self.active_density_names:
#             self.dhdx_var_list.append('B_' + dens)
#
#         if not spaces is None:
#
#             self.spacelist = [self.spaces.DGV, ]
#             for dens in self.active_density_names + self.inactive_density_names:
#                 self.spacelist.append(self.spaces.DG)
#             for dens in self.dg_inactive_density_names:
# #EVENTUALLY MAKE THIS TUNABLE, IFF THE SLOPE LIMITER EVER GETS GENERALIZED...
#                 self.spacelist.append(FunctionSpace(self.spaces.mesh, 'DG', 1, variant="spectral"))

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


#
#
# class CompressibleEulerBase():
#
#     def get_total_density_expr(self, vars):
#         return vars['rho']
#
# class CompressibleEulerVariables_CF(AdvDensVariables_CF, CompressibleEulerBase):
#     def __init__(self, spaces, tracer_names):
#         AdvDensVariables_CF.__init__(self, spaces, ['rho', 'S'], tracer_names)
#         self.entropy_name = 'S'
#
# class CompressibleEulerVariables_LP(AdvDensVariables_LP, CompressibleEulerBase):
#     def __init__(self, spaces, tracer_names):
#         AdvDensVariables_LP.__init__(self, spaces, ['rho', 'S'], tracer_names)
#         self.entropy_name = 'S'
#
#
#
#
# class MHDVariables_LP(VariablesBase):
#     def __init__(self, spaces):
#         self.spaces = spaces
#         self.varlist = ['m', 'rho', 'S', 'B']
#         self.dhdx_var_list = ['u', 'B_rho', 'B_S', 'H']
#
#         if not spaces is None:
#             self.spacelist = [self.spaces.DGV, self.spaces.DG, self.spaces.DG, self.spaces.Hdiv]
#             self.mixedspace = MixedFunctionSpace(self.spacelist)
#
# class MaxwellVariables(VariablesBase):
#     def __init__(self, spaces):
#         self.spaces = spaces
#         self.varlist = ['B', 'D']
#         self.dhdx_var_list = ['H', 'E']
#         self.entropy_name = None
#         if not spaces is None:
#             self.spacelist = [self.spaces.Hdiv, self.spaces.Hcurl]
#             self.mixedspace = MixedFunctionSpace(self.spacelist)
#
#     def initialize(self, varexpr, vars):
#         for i,var in enumerate(self.varlist):
#             if not varexpr[var]==0:
#                 vars.sub(i).project(varexpr[var])
#
# class EulerMaxwellVariables_LP(VariablesBase):
#     def __init__(self, spaces):
#         self.spaces = spaces
#         self.varlist = ['m', 'rho', 'S', 'B', 'D']
#         self.dhdx_var_list = ['u', 'B_rho', 'B_S', 'H', 'E']
#
#         if not spaces is None:
#             self.spacelist = [self.spaces.DGV, self.spaces.DG, self.spaces.DG, self.spaces.Hdiv, self.spaces.Hcurl]
#             self.mixedspace = MixedFunctionSpace(self.spacelist)
#
# class ScalarWaveVariables(VariablesBase):
#     def __init__(self, spaces):
#         self.spaces = spaces
#         self.varlist = ['h', 'v']
#         self.dhdx_var_list = ['B', 'F']
#
#         if not spaces is None:
#             self.spacelist = [self.spaces.DG, self.spaces.Hdiv]
#             self.mixedspace = MixedFunctionSpace(self.spacelist)
