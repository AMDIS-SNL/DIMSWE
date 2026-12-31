"""Diagnostic fields for advected-density models.

This module computes spatially resolved diagnostic fields—potential vorticity ``q``,
absolute vorticity ``eta``, relative vorticity ``zeta``, per-density specific fields
``<dens>_l``, cell-positivity fields, and (for moist models) relative humidity ``rh``
and saturation specific humidity ``qsat``—for output at each diagnostic step.

The main class is ``AdvDensDiagnostics``.  Three subclasses override
``create_diagnostics`` to build the PV solvers appropriate for each formulation:

- ``AdvDensDiagnostics_CF_H1``: H1 curl-form formulation (uses ``curl2D(v)``).
- ``AdvDensDiagnostics_CF``: CF formulation (weak vorticity (v, delta qhat) of the velocity
  1-form, through ``FormVorticityDiagnostics``).
- ``AdvDensDiagnostics_LP``: Lie-Poisson formulation (derives ``v`` from ``m`` and
  the total density, then uses the same form as CF).
"""
from firedrake import Function, LinearVariationalProblem, LinearVariationalSolver
from firedrake import FunctionSpace, TestFunction, TrialFunction, inner, curl, grad, div
from .differential_forms import boundary_pairing, codifferential
from ufl import as_ufl
from ufl.classes import Zero
from .variables import COVECTOR_COMPLEX
from .parameters import overall_solver_parameters
from .statistics import positive_density_names, total_entropy_density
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
    def __init__(self, spaces, hamiltonian, variableset, initcond, dim, boundary=None):
        """Allocate diagnostic Functions and configure the field list.

        Args:
            spaces: the ``Spaces`` object.
            hamiltonian: the ``Hamiltonian`` instance.
            variableset: the ``VariableSet`` instance.
            initcond: the initial-condition object.
            dim: spatial dimension (2 or 3).
            boundary: optional ``dimswe.metriplectic_bcs.BoundaryData`` of the natural boundary
                faces (CF/LP); adds the boundary term of the weak vorticity.
        """
        self.spaces = spaces
        self.boundary = boundary
        self.hamiltonian = hamiltonian
        self.variableset = variableset
        self.density_names = variableset.density_names
        self.dim = dim
        self.initcond = initcond

        # The Coriolis parameter exists only in 2D (TODO-diff-forms §1.5).
        self.has_coriolis = self.dim == 2
        if not spaces is None:
            self.bottom_topography = Function(spaces.CG, name='topo')
            if self.has_coriolis:
                self.coriolis = Function(spaces.CG, name='coriolis')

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
        self.positivity = CellPositivity(spaces, variableset, positive_density_names(self.density_names),
                                         spaces.dx if spaces is not None else None)
        self.var_list += self.positivity.field_names()
        # the LimiterDiagnostics of the limited densities (set_limiter), or None
        self.limiter = None
        # the RatioLimiterDiagnostics of Eta and Qv in entropy form (set_ratio_limiter), or None
        self.ratio_limiter = None
        if self.has_coriolis:
            self.var_list.append('coriolis')
        self.var_list.append('bottom_topography')

        # thermodynamic diagnostics (plan section 3.3): the non-prognostic thermodynamic density, the
        # temperature T = ϖ/η_θ and, for moist models, rh and q_sat from the model's entropy and the
        # condensation affinity A_cv (positive: evaporating)
        self.thermodynamics = getattr(hamiltonian, 'thermodynamics', None)
        self.thermo_name = getattr(variableset, 'entropy_name', None)
        self.thermo_fields = []
        # (moist models and the entropy form; the dry buoyancy-form outputs are unchanged)
        if (self.thermodynamics is not None and self.thermo_name in ('S', 'Eta')
                and (self.thermodynamics.moist or self.thermo_name == 'Eta')):
            self.thermo_fields.append('entropy_density' if self.thermo_name == 'S' else 'buoyancy_density')
            self.thermo_fields.append('temperature')
            if self.thermodynamics.moist:
                self.thermo_fields.append('affinity_cv')
        self.var_list += self.thermo_fields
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
            if self.has_coriolis:
                self.vars['coriolis'] = self.coriolis
            self.vars['bottom_topography'] = self.bottom_topography
            for name in self.thermo_fields:
                self.vars[name] = Function(self.spaces.CG, name=name)
            if 'Qv' in variableset.varlist:
                self.vars['rh'] = Function(self.spaces.CG, name='rh')
                self.testvars['rh'] = TestFunction(self.spaces.CG)
                self.trialvars['rh'] = TrialFunction(self.spaces.CG)
                self.vars['qsat'] = Function(self.spaces.CG, name='qsat')
                self.testvars['qsat'] = TestFunction(self.spaces.CG)
                self.trialvars['qsat'] = TrialFunction(self.spaces.CG)

    def set_limiter(self, limiter):
        """Add the scaling factors ``<dens>_theta`` of the positivity limiter (dimswe.limiter_diagnostics).

        Args:
            limiter: the LimiterDiagnostics, or None (no limited density).
        """
        self.limiter = limiter
        if limiter is not None:
            self.var_list += limiter.field_names()
            self.vars.update(limiter.fields)

    def set_ratio_limiter(self, limiter):
        """Add the scaling factors ``Eta_theta`` and ``Qv_theta`` of the ratio limiter (dimswe.limiter_diagnostics).

        Args:
            limiter: the RatioLimiterDiagnostics.
        """
        self.ratio_limiter = limiter
        self.var_list += limiter.field_names()
        self.vars.update(limiter.fields)

    def initialize(self, varexpr):
        """Interpolate static fields (Coriolis, bottom topography) from initial expressions.

        Args:
            varexpr: dict of initial UFL expressions keyed by variable name; reads ``'coriolis'``
                (2D only) and ``'bottom_topography'`` (0 if absent, as for the 1D ICs).
        """
        if self.has_coriolis:
            self.coriolis.interpolate(varexpr['coriolis'])
        self.bottom_topography.interpolate(varexpr.get('bottom_topography', 0.0))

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
        for solver in self.thermo_solvers:
            solver.solve()
        self.positivity.compute()
        if self.limiter is not None:
            self.limiter.compute()
        if self.ratio_limiter is not None:
            self.ratio_limiter.compute()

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
        if self.limiter is not None:
            self.limiter.create(xn, t)
        if self.ratio_limiter is not None:
            self.ratio_limiter.create(xn, t)
        self.thermo_solvers = []
        if not self.thermo_fields and 'Qv' not in self.variableset.varlist:
            return
        h = xn['h']
        entropy = self.thermodynamics.entropy_for(coeff)
        qv = xn['Qv'] / h if 'Qv' in xn else None
        moist_qv = qv if entropy.moist else None
        theta = xn['S'] / h if self.thermo_name == 'S' else entropy.vartheta(xn['Eta'] / h, moist_qv)
        varpi = h / 2. + self.bottom_topography
        expressions = {'entropy_density': lambda: total_entropy_density(self.thermodynamics, xn, coeff),
                       'buoyancy_density': lambda: h * theta,
                       'temperature': lambda: entropy.temperature(varpi, theta),
                       'affinity_cv': lambda: entropy.affinity('cv', varpi, theta, qv)}
        for name in self.thermo_fields:
            test, trial = TestFunction(self.spaces.CG), TrialFunction(self.spaces.CG)
            problem = LinearVariationalProblem(inner(test, trial)*self.dx, inner(test, expressions[name]())*self.dx,
                                               self.vars[name])
            self.thermo_solvers.append(LinearVariationalSolver(problem, solver_parameters=overall_solver_parameters['rhdiag'],
                                                               options_prefix=name + 'diag'))
        if 'Qv' in self.variableset.varlist:
            rhhat = self.testvars['rh']
            rhtrial = self.trialvars['rh']
            qsathat = self.testvars['qsat']
            qsattrial = self.trialvars['qsat']
            q_sat = entropy.qsat(theta, varpi)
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
    vorticity solvers using ``curl2D(v)`` directly (since ``v`` lives in an H1 space); on a sphere the scalar curl of its
    tangential part (dimswe.tangency).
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

        from .tangency import surface_curl, tangential
        qhat = self.testvars['q']
        qtrial = self.trialvars['q']

        if self.dim == 2:
            curl = surface_curl(tangential(xn['v']))
            pv_expr = [inner(qhat, self.total_dens * qtrial)*self.dx, inner(qhat, curl)*self.dx + inner(qhat, self.coriolis)*self.dx]
            eta_expr = [inner(qhat, qtrial)*self.dx, inner(qhat, curl)*self.dx + inner(qhat, self.coriolis)*self.dx]
            zeta_expr = [inner(qhat, qtrial)*self.dx, inner(qhat, curl)*self.dx]
        if self.dim == 3:
            pass
        if self.dim >=2:
            pv_problem = LinearVariationalProblem(pv_expr[0], pv_expr[1], self.vars['q'])
            eta_problem = LinearVariationalProblem(eta_expr[0], eta_expr[1], self.vars['eta'])
            zeta_problem = LinearVariationalProblem(zeta_expr[0], zeta_expr[1], self.vars['zeta'])
            self.pv_solver = LinearVariationalSolver(pv_problem, solver_parameters=overall_solver_parameters['qdiag'], options_prefix='qdiag')
            self.eta_solver = LinearVariationalSolver(eta_problem, solver_parameters=overall_solver_parameters['etadiag'], options_prefix='etadiag')
            self.zeta_solver = LinearVariationalSolver(zeta_problem, solver_parameters=overall_solver_parameters['zetadiag'], options_prefix='zetadiag')


class FormVorticityDiagnostics(AdvDensDiagnostics):
    """Vorticity diagnostics of the CF and LP formulations, from the differential-forms operators.

    The velocity v is the (n-1)-form proxy in H(div) (CF), or m / rho (LP), with its Cartesian
    components, i.e. a 1-form of the grad-curl complex. Its vorticity is the 2-form d v (curl2D v in
    2D, curl v in 3D), computed weakly in the (n-2)-form spaces (CG in 2D, Hcurl in 3D) as
    (qhat, zeta) = (v, delta qhat) with the codifferential of the 2-forms (-skewgrad in 2D, curl in
    3D). The absolute vorticity adds the Coriolis parameter, which exists only in 2D
    (TODO-diff-forms §1.5): in 3D eta = zeta. 1D has no vorticity diagnostics. (The previous 3D
    form -(curl qhat, v) had the wrong sign.)
    """

    def build_vorticity_solvers(self, v, t=None):
        """Build pv_solver, eta_solver and zeta_solver for the velocity v (dim >= 2).

        q = (zeta + f) / rho, eta = zeta + f and zeta, each from its weak (mass-matrix) form. With
        natural boundary faces the weak curl (d v, qhat) = (v, delta qhat) + int B_1(v_b, qhat) gets
        its boundary term, with the exterior velocity v_b of the boundary data at time t (the
        interior v in the 'homogeneous' mode), and so do open essential faces; characteristic faces and walls use the interior v.
        """
        if self.dim < 2:
            return
        qhat = self.testvars['q']
        qtrial = self.trialvars['q']
        zeta_rhs = inner(v, codifferential(qhat, 2, self.dim, COVECTOR_COMPLEX)) * self.dx
        if self.boundary is not None and self.boundary.has_data_faces:
            state = self.boundary.evaluate(self.xn, t)
            v_boundary = v if state.homogeneous else state.velocity
            if self.boundary.characteristic_faces:
                # waves leave there, so the velocity is not that of the data
                v_boundary = v_boundary + self.boundary.is_characteristic * (v - v_boundary)
            boundary_term = as_ufl(boundary_pairing(v_boundary, qhat, 1, self.dim, COVECTOR_COMPLEX, self.spaces.n))
            if not isinstance(boundary_term, Zero):  # data without velocity
                zeta_rhs = zeta_rhs + boundary_term * state.measure
        if self.boundary is not None and self.boundary.has_walls:
            # walls: the boundary trace is the interior velocity (free slip)
            zeta_rhs = zeta_rhs + boundary_pairing(v, qhat, 1, self.dim, COVECTOR_COMPLEX, self.spaces.n) * self.boundary.wall_measure
        eta_rhs = zeta_rhs
        if self.has_coriolis:
            eta_rhs = eta_rhs + inner(qhat, self.coriolis) * self.dx
        pv_expr = [inner(qhat, self.total_dens * qtrial) * self.dx, eta_rhs]
        eta_expr = [inner(qhat, qtrial) * self.dx, eta_rhs]
        zeta_expr = [inner(qhat, qtrial) * self.dx, zeta_rhs]
        pv_problem = LinearVariationalProblem(pv_expr[0], pv_expr[1], self.vars['q'])
        eta_problem = LinearVariationalProblem(eta_expr[0], eta_expr[1], self.vars['eta'])
        zeta_problem = LinearVariationalProblem(zeta_expr[0], zeta_expr[1], self.vars['zeta'])
        self.pv_solver = LinearVariationalSolver(pv_problem, solver_parameters=overall_solver_parameters['qdiag'], options_prefix='qdiag')
        self.eta_solver = LinearVariationalSolver(eta_problem, solver_parameters=overall_solver_parameters['etadiag'], options_prefix='etadiag')
        self.zeta_solver = LinearVariationalSolver(zeta_problem, solver_parameters=overall_solver_parameters['zetadiag'], options_prefix='zetadiag')


class AdvDensDiagnostics_CF(FormVorticityDiagnostics):
    """Diagnostics for the curl-form (CF, H(div)) formulation.

    Overrides ``create_diagnostics`` to build the PV, absolute vorticity and relative vorticity
    solvers from the H(div) velocity ``v`` (see ``FormVorticityDiagnostics``), matching the weak
    form used by the CF Poisson bracket.
    """

    def create_diagnostics(self, xn, t, coeff):
        """Build PV, eta, and zeta solvers using the CF velocity ``v``.

        Args:
            xn: dict of state ``Function`` objects; must include ``'v'``.
            t: current time.
            coeff: dict of model coefficient ``Function`` objects.
        """
        AdvDensDiagnostics.create_diagnostics(self, xn, t, coeff)
        self.total_dens = self.hamiltonian.vars.get_total_density_expr(self.xn)
        self.build_vorticity_solvers(xn['v'], t)


#
# #ADD M, U, V
class AdvDensDiagnostics_LP(FormVorticityDiagnostics):
    """Diagnostics for the Lie-Poisson (LP, DG momentum) formulation.

    Overrides ``create_diagnostics`` to derive the velocity ``v = m / total_dens`` from the DG
    momentum ``m`` before building the same vorticity solvers as ``AdvDensDiagnostics_CF``.
    """
    def create_diagnostics(self, xn, t, coeff):
        """Build PV, eta, and zeta solvers from momentum ``m`` and total density.

        Args:
            xn: dict of state ``Function`` objects; must include ``'m'``.
            t: current time.
            coeff: dict of model coefficient ``Function`` objects.
        """
        AdvDensDiagnostics.create_diagnostics(self, xn, t, coeff)
        self.total_dens = self.hamiltonian.vars.get_total_density_expr(self.xn)
        self.build_vorticity_solvers(xn['m'] / self.total_dens, t)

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
