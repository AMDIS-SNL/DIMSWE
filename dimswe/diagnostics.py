"""Diagnostic fields for advected-density models.

This module computes spatially resolved diagnostic fields—potential vorticity ``q``,
absolute vorticity ``eta``, relative vorticity ``zeta``, per-density specific fields
``<dens>_l``, cell-positivity fields, and (for moist models) relative humidity ``rh``
and saturation specific humidity ``qsat``—for output at each diagnostic step.

The main class is ``AdvDensDiagnostics``.  Three subclasses override
``create_diagnostics`` to build the PV solvers appropriate for each formulation:

- ``AdvDensDiagnostics_CF_H1``: H1 curl-form formulation (uses ``curl2D(v)``).
- ``AdvDensDiagnostics_CF``: CF formulation (uses an integration-by-parts form
  with ``skewgrad``/``curl``).
- ``AdvDensDiagnostics_LP``: Lie-Poisson formulation (derives ``v`` from ``m`` and
  the total density, then uses the same form as CF).
"""
from firedrake import Function, LinearVariationalProblem, LinearVariationalSolver
from firedrake import FunctionSpace, TestFunction, TrialFunction, inner, curl, grad, div
from .ufl_helpers import skewgrad, curl2D
from .parameters import overall_solver_parameters
from .physics import qsat
from .positivity import CellPositivity

#Advected density diagnostics

#nD
#specific densities ie density / total

#2D/3D: pv, eta, zeta, v = m / total_dens, m, u
#note that u in terms of m or v is Hamiltonian dependent, and also depends on LP vs CF

#hamiltonian and variableset specific: temperature, pressure, specific entropy, probably some magnetic ones

class AdvDensDiagnostics():
    """Base class for advected-density diagnostic fields.

    Allocates Firedrake ``Function`` objects for all diagnostic quantities and
    sets up the linear problems needed to compute them.  Call ``initialize`` once
    with the initial variable expressions, then ``create_diagnostics`` before each
    output window to build the linear solvers, and ``compute_diagnostics`` at each
    output step to solve them and update the diagnostic functions.

    Subclasses override ``create_diagnostics`` to build PV, eta, and zeta solvers
    appropriate for their formulation.

    Args:
        spaces: the ``Spaces`` object providing function spaces, mesh measures, etc.
        hamiltonian: the ``Hamiltonian`` instance used by subclasses to get the total
            density expression.
        variableset: the ``VariableSet`` instance providing ``density_names`` and
            ``varlist``.
        initcond: the initial-condition object; used for moist physics parameters
            ``q0``, ``H0``, and ``g``.
        dim: spatial dimension (2 or 3), controls which function spaces and vorticity
            operators are used.

    Attributes:
        var_list: list of string names of all diagnostic fields.
        vars: dict mapping each name to its Firedrake ``Function``.
    """
    def __init__(self, spaces, hamiltonian, variableset, initcond, dim):
        """Allocate diagnostic Functions and configure the field list.

        Args:
            spaces: the ``Spaces`` object.
            hamiltonian: the ``Hamiltonian`` instance.
            variableset: the ``VariableSet`` instance.
            initcond: the initial-condition object.
            dim: spatial dimension (2 or 3).
        """
        self.spaces = spaces
        self.hamiltonian = hamiltonian
        self.variableset = variableset
        self.density_names = variableset.density_names
        self.dim = dim
        self.initcond = initcond

        if not spaces is None:
            self.bottom_topography = Function(spaces.CG, name='topo')
            if self.dim == 2:
                self.coriolis = Function(spaces.CG, name='coriolis')
            elif self.dim == 3:
                self.coriolis = Function(spaces.CGV, name='coriolis') #PRETTY UNCLEAR ACTUALLY- MAYBE H(curl) or even H(div)?

        self.testvars = {}
        self.trialvars = {}
        self.var_list = []
        if self.dim >= 2:
            self.var_list.append('q')
            self.var_list.append('eta')
            self.var_list.append('zeta')
        for dens in self.density_names:
            self.var_list.append(dens + '_l')
        # positivity diagnostics: the cell mean of every density and, where the cells are
        # axis-aligned boxes, a lower bound of the density over the whole cell (its smallest
        # Bernstein coefficient; exact for degree <= 1), see positivity.py
        self.positivity = CellPositivity(spaces, variableset, self.density_names, spaces.dx if spaces is not None else None)
        self.var_list += self.positivity.field_names()
        self.var_list.append('coriolis')
        self.var_list.append('bottom_topography')

        if 'Qv' in variableset.varlist:
            self.var_list.append('rh')
            self.var_list.append('qsat')

        if not self.spaces is None:
            self.dx = spaces.dx
            self.ds = spaces.ds

            self.vars = {}
            if self.dim ==2:
                self.vars['q'] = Function(self.spaces.CG, name='q')
                self.vars['eta'] = Function(self.spaces.CG, name='eta')
                self.vars['zeta'] = Function(self.spaces.CG, name='zeta')
                self.testvars['q'] = TestFunction(self.spaces.CG)
                self.trialvars['q'] = TrialFunction(self.spaces.CG)
#THIS MIGHT BE bracket-specific, unclear...
            if self.dim ==3:
                self.vars['q'] = Function(self.spaces.Hcurl, name='q')
                self.vars['eta'] = Function(self.spaces.Hcurl, name='eta')
                self.vars['zeta'] = Function(self.spaces.Hcurl, name='zeta')
                self.testvars['q'] = TestFunction(self.spaces.Hcurl)
                self.trialvars['q'] = TrialFunction(self.spaces.Hcurl)
            for dens in self.density_names:
                varspace = self.variableset.spacelist[self.variableset.varlist.index(dens)]
                self.vars[dens + '_l'] = Function(varspace, name=dens + '_l')
            self.vars.update(self.positivity.fields)
            self.vars['coriolis'] = self.coriolis
            self.vars['bottom_topography'] = self.bottom_topography
            if 'Qv' in variableset.varlist:
                self.vars['rh'] = Function(self.spaces.CG, name='rh')
                self.testvars['rh'] = TestFunction(self.spaces.CG)
                self.trialvars['rh'] = TrialFunction(self.spaces.CG)
                self.vars['qsat'] = Function(self.spaces.CG, name='qsat')
                self.testvars['qsat'] = TestFunction(self.spaces.CG)
                self.trialvars['qsat'] = TrialFunction(self.spaces.CG)

    def initialize(self, varexpr):
        """Interpolate static fields (Coriolis, bottom topography) from initial expressions.

        Args:
            varexpr: dict of initial UFL expressions keyed by variable name; must include
                ``'coriolis'`` and ``'bottom_topography'``.
        """
        self.coriolis.interpolate(varexpr['coriolis'])
        self.bottom_topography.interpolate(varexpr['bottom_topography'])

#FOR PERFORMANCE SHOULD PROBABLY CREATE AN INTERPOLATOR AND CALL IT?
#ALSO UNCLEAR IF INTERPOLATE IS BEST, OR IF SOME SORT OF LINEAR SYSTEM SHOULD BE USED?

    def compute_diagnostics(self):
        """Compute all diagnostic fields using the solvers assembled by ``create_diagnostics``.

        Updates ``vars[dens + '_l']`` for every density, solves the PV/eta/zeta linear
        systems (dim >= 2), and (for moist models) solves for relative humidity and
        saturation specific humidity.  Also updates the positivity diagnostic fields.
        """
        for dens in self.density_names:
            self.vars[dens + '_l'].interpolate(self.xn[dens] / self.total_dens)
        if self.dim >=2:
            self.pv_solver.solve()
            self.eta_solver.solve()
            self.zeta_solver.solve()
        if 'Qv' in self.variableset.varlist:
            self.rh_solver.solve()
            self.qsat_solver.solve()
        self.positivity.compute()

    def create_diagnostics(self, xn, t, coeff):
        """Build UFL expressions and linear solvers for diagnostics.

        Stores ``xn`` and ``t`` for later use in ``compute_diagnostics``.  For moist
        models, assembles the mass-matrix linear problems for relative humidity ``rh``
        and saturation specific humidity ``qsat``.  Subclasses call this via ``super``
        and then add the PV/eta/zeta solvers.

        Args:
            xn: dict of current state ``Function`` objects keyed by variable name.
            t: current time (a Firedrake ``Constant``).
            coeff: dict of model coefficient ``Function`` objects.
        """
        self.xn = xn
        self.t = t
        self.positivity.create(xn)
        if 'Qv' in self.variableset.varlist:
            h = xn['h']
            S = xn['S']
            Qv = xn['Qv']
            qv = Qv / h
            sl = S / h
            rhhat = self.testvars['rh']
            rhtrial = self.trialvars['rh']
            qsathat = self.testvars['qsat']
            qsattrial = self.trialvars['qsat']
            q_sat = qsat(h, sl, self.bottom_topography, self.initcond.q0, self.initcond.H0, self.initcond.g)
            rh_expr = [inner(rhhat, rhtrial)*self.dx, inner(rhhat, qv/q_sat*100.)*self.dx]
            rh_problem = LinearVariationalProblem(rh_expr[0], rh_expr[1], self.vars['rh'])
            self.rh_solver = LinearVariationalSolver(rh_problem, solver_parameters=overall_solver_parameters['rhdiag'], options_prefix='rhdiag')
            qsat_expr = [inner(qsathat, qsattrial)*self.dx, inner(qsathat, q_sat)*self.dx]
            qsat_problem = LinearVariationalProblem(qsat_expr[0], qsat_expr[1], self.vars['qsat'])
            self.qsat_solver = LinearVariationalSolver(qsat_problem, solver_parameters=overall_solver_parameters['qsatdiag'], options_prefix='qsatdiag')


    def get_diagnostics_list(self):
        """Return the list of diagnostic field names.

        Returns:
            List of string keys identifying each diagnostic field in ``vars``.
        """
        return self.var_list

    def get_diagnostics(self):
        """Return the diagnostic fields dict.

        Returns:
            Dict mapping each diagnostic name to its Firedrake ``Function``.
        """
        return self.vars

class AdvDensDiagnostics_CF_H1(AdvDensDiagnostics):
    """Diagnostics for the H1 curl-form formulation.

    Overrides ``create_diagnostics`` to build PV, absolute vorticity, and relative
    vorticity solvers using ``curl2D(v)`` directly (since ``v`` lives in an H1 space).
    """

    def create_diagnostics(self, xn, t, coeff):
        """Build PV, eta, and zeta solvers using the H1 velocity ``v``.

        Calls the base ``create_diagnostics``, then sets up three ``LinearVariationalSolver``
        instances: ``pv_solver`` for ``q = (curl2D(v) + f) / h``,
        ``eta_solver`` for ``eta = curl2D(v) + f``, and
        ``zeta_solver`` for ``zeta = curl2D(v)``.

        Args:
            xn: dict of state ``Function`` objects; must include ``'v'``.
            t: current time.
            coeff: dict of model coefficient ``Function`` objects.
        """
        AdvDensDiagnostics.create_diagnostics(self, xn, t, coeff)
        self.total_dens = self.hamiltonian.vars.get_total_density_expr(self.xn)

        v = xn['v']
        qhat = self.testvars['q']
        qtrial = self.trialvars['q']

        if self.dim == 2:
            pv_expr = [inner(qhat, self.total_dens * qtrial)*self.dx, inner(qhat, curl2D(v))*self.dx + inner(qhat, self.coriolis)*self.dx]
            eta_expr = [inner(qhat, qtrial)*self.dx, inner(qhat, curl2D(v))*self.dx + inner(qhat, self.coriolis)*self.dx]
            zeta_expr = [inner(qhat, qtrial)*self.dx, inner(qhat, curl2D(v))*self.dx]
        if self.dim == 3:
            pass
        if self.dim >=2:
            pv_problem = LinearVariationalProblem(pv_expr[0], pv_expr[1], self.vars['q'])
            eta_problem = LinearVariationalProblem(eta_expr[0], eta_expr[1], self.vars['eta'])
            zeta_problem = LinearVariationalProblem(zeta_expr[0], zeta_expr[1], self.vars['zeta'])
            self.pv_solver = LinearVariationalSolver(pv_problem, solver_parameters=overall_solver_parameters['qdiag'], options_prefix='qdiag')
            self.eta_solver = LinearVariationalSolver(eta_problem, solver_parameters=overall_solver_parameters['etadiag'], options_prefix='etadiag')
            self.zeta_solver = LinearVariationalSolver(zeta_problem, solver_parameters=overall_solver_parameters['zetadiag'], options_prefix='zetadiag')


class AdvDensDiagnostics_CF(AdvDensDiagnostics):
    """Diagnostics for the curl-form (CF, H(div)) formulation.

    Overrides ``create_diagnostics`` to build PV, absolute vorticity, and relative
    vorticity solvers using an integration-by-parts form with ``skewgrad`` (2D) or
    ``curl`` (3D) applied to the test function, matching the weak form used by the CF
    Poisson bracket.
    """

    def create_diagnostics(self, xn, t, coeff):
        """Build PV, eta, and zeta solvers using the CF velocity ``v``.

        Calls the base ``create_diagnostics``, then sets up ``pv_solver``, ``eta_solver``,
        and ``zeta_solver`` using the integration-by-parts vorticity form
        ``inner(-skewgrad(qhat), v)`` (2D) or ``inner(-curl(qhat), v)`` (3D).

        Args:
            xn: dict of state ``Function`` objects; must include ``'v'``.
            t: current time.
            coeff: dict of model coefficient ``Function`` objects.
        """
        AdvDensDiagnostics.create_diagnostics(self, xn, t, coeff)
        self.total_dens = self.hamiltonian.vars.get_total_density_expr(self.xn)

        v = xn['v']
        qhat = self.testvars['q']
        qtrial = self.trialvars['q']

#MISSING BOUNDARY TERMS...
        if self.dim == 2:
            pv_expr = [inner(qhat, self.total_dens * qtrial)*self.dx, inner(-skewgrad(qhat), v)*self.dx + inner(qhat, self.coriolis)*self.dx]
            eta_expr = [inner(qhat, qtrial)*self.dx, inner(-skewgrad(qhat), v)*self.dx + inner(qhat, self.coriolis)*self.dx]
            zeta_expr = [inner(qhat, qtrial)*self.dx, inner(-skewgrad(qhat), v)*self.dx]
        if self.dim == 3:
            pv_expr = [inner(qhat, self.total_dens * qtrial)*self.dx, inner(-curl(qhat), v)*self.dx + inner(qhat, self.coriolis)*self.dx]
            eta_expr = [inner(qhat, qtrial)*self.dx, inner(-curl(qhat), v)*self.dx + inner(qhat, self.coriolis)*self.dx]
            zeta_expr = [inner(qhat, qtrial)*self.dx, inner(-curl(qhat), v)*self.dx]
        if self.dim >=2:
            pv_problem = LinearVariationalProblem(pv_expr[0], pv_expr[1], self.vars['q'])
            eta_problem = LinearVariationalProblem(eta_expr[0], eta_expr[1], self.vars['eta'])
            zeta_problem = LinearVariationalProblem(zeta_expr[0], zeta_expr[1], self.vars['zeta'])
            self.pv_solver = LinearVariationalSolver(pv_problem, solver_parameters=overall_solver_parameters['qdiag'], options_prefix='qdiag')
            self.eta_solver = LinearVariationalSolver(eta_problem, solver_parameters=overall_solver_parameters['etadiag'], options_prefix='etadiag')
            self.zeta_solver = LinearVariationalSolver(zeta_problem, solver_parameters=overall_solver_parameters['zetadiag'], options_prefix='zetadiag')


#
# #ADD M, U, V
class AdvDensDiagnostics_LP(AdvDensDiagnostics):
    """Diagnostics for the Lie-Poisson (LP, DG momentum) formulation.

    Overrides ``create_diagnostics`` to derive the velocity ``v = m / total_dens``
    from the DG momentum ``m`` before building the same integration-by-parts vorticity
    form used by ``AdvDensDiagnostics_CF``.
    """
    def create_diagnostics(self, xn, t, coeff):
        """Build PV, eta, and zeta solvers from momentum ``m`` and total density.

        Derives the velocity as ``v = m / total_dens``, then sets up the same
        ``pv_solver``, ``eta_solver``, and ``zeta_solver`` as ``AdvDensDiagnostics_CF``.

        Args:
            xn: dict of state ``Function`` objects; must include ``'m'``.
            t: current time.
            coeff: dict of model coefficient ``Function`` objects.
        """
        AdvDensDiagnostics.create_diagnostics(self, xn, t, coeff)
        self.total_dens = self.hamiltonian.vars.get_total_density_expr(self.xn)

        m = xn['m']
        v = m / self.total_dens
        qhat = self.testvars['q']
        qtrial = self.trialvars['q']

        if self.dim == 2:
            pv_expr = [inner(qhat, self.total_dens * qtrial)*self.dx, inner(-skewgrad(qhat), v)*self.dx + inner(qhat, self.coriolis)*self.dx]
            eta_expr = [inner(qhat, qtrial)*self.dx, inner(-skewgrad(qhat), v)*self.dx + inner(qhat, self.coriolis)*self.dx]
            zeta_expr = [inner(qhat, qtrial)*self.dx, inner(-skewgrad(qhat), v)*self.dx]
        if self.dim == 3:
            pv_expr = [inner(qhat, self.total_dens * qtrial)*self.dx, inner(-curl(qhat), v)*self.dx + inner(qhat, self.coriolis)*self.dx]
            eta_expr = [inner(qhat, qtrial)*self.dx, inner(-curl(qhat), v)*self.dx + inner(qhat, self.coriolis)*self.dx]
            zeta_expr = [inner(qhat, qtrial)*self.dx, inner(-curl(qhat), v)*self.dx]
        if self.dim >=2:
            pv_problem = LinearVariationalProblem(pv_expr[0], pv_expr[1], self.vars['q'])
            eta_problem = LinearVariationalProblem(eta_expr[0], eta_expr[1], self.vars['eta'])
            zeta_problem = LinearVariationalProblem(zeta_expr[0], zeta_expr[1], self.vars['zeta'])
            self.pv_solver = LinearVariationalSolver(pv_problem, solver_parameters=overall_solver_parameters['qdiag'], options_prefix='qdiag')
            self.eta_solver = LinearVariationalSolver(eta_problem, solver_parameters=overall_solver_parameters['etadiag'], options_prefix='etadiag')
            self.zeta_solver = LinearVariationalSolver(zeta_problem, solver_parameters=overall_solver_parameters['zetadiag'], options_prefix='zetadiag')

# #add involution constraints
# class MaxwellDiagnostics():
#     def __init__(self, spaces):
#         self.spaces = spaces
#         self.var_list = ['dB', 'dD']
#
#         if not self.spaces is None:
#             self.dx = spaces.dx
#             self.ds = spaces.ds
#
#             self.vars = {}
#             self.vars['dB'] = Function(self.spaces.DG)
#             self.vars['dD'] = Function(self.spaces.CG)
#
#     def initialize(self, varexpr):
#         pass
#
#     def create(self, xn, t, coeff):
#         self.xn = xn
#         self.t = t
#
#         D, B = xn['D'], xn['B']
#         dD, dB = self.vars['dD'], self.vars['dB']
#         Qhat = TestFunction(self.spaces.CG)
#         Qtrial = TrialFunction(self.spaces.CG)
# #MISSING BOUNDARY TERMS
#         dD_expression = -inner(grad(Qhat), D)*self.dx
#         a = inner(Qhat, Qtrial)*self.dx
#         dD_problem = LinearVariationalProblem(a, dD_expression, dD)
#         self.dD_solver = LinearVariationalSolver(dD_problem, solver_parameters=overall_solver_parameters['dD'], options_prefix='dD')
#
#         dBhat = TestFunction(self.spaces.DG)
#         dBtrial = TrialFunction(self.spaces.DG)
#         dB_expression = inner(dBhat, div(B))*self.dx
#         a = inner(dBhat, dBtrial)*self.dx
#         dB_problem = LinearVariationalProblem(a, dB_expression, dB)
#         self.dB_solver = LinearVariationalSolver(dB_problem, solver_parameters=overall_solver_parameters['dB'], options_prefix='dB')
#
#     def compute(self):
#         self.dD_solver.solve()
#         self.dB_solver.solve()
#
# class EulerMaxwellDiagnostics():
#     def __init__(self, spaces):
#         self.spaces = spaces
#         self.var_list = []
#     def initialize(self, varexpr):
#         pass
#     def create(self, xn, t):
#         pass
#
#     def compute(self):
#         pass
#
#
# class ScalarWaveDiagnostics():
#     def __init__(self, spaces):
#         self.spaces = spaces
#         self.var_list = []
#     def initialize(self, varexpr):
#         pass
#     def create(self, xn, t, coeff):
#         pass
#
#     def compute(self):
#         pass
#
# class MHDDiagnostics():
#     def __init__(self, spaces):
#         self.spaces = spaces
#         self.var_list = []
#     def initialize(self, varexpr):
#         pass
#     def create(self, xn, t, coeff):
#         pass
#
#     def compute(self):
#         pass
