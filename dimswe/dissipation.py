"""Hyperviscosity forcing term for the H1 (CG velocity) shallow-water model.

This module provides ``Hyperviscosity``, a ``ForcingBase`` subclass that implements
biharmonic (fourth-order) hyperviscosity for the ``AdvDensCF_H1_Dynamics`` model.  It introduces
one auxiliary variable ``Q_<varname>`` per prognostic variable (velocity ``v`` and
each active density), which satisfies a Laplacian projection, and uses those
projected Laplacians to construct a viscous forcing term.

The viscosity coefficient is either fixed (read from configuration) or treated as
an optimizable coefficient (``treat_as_coeffs = True``), in which case ``c0`` and
``s`` are Firedrake ``Function`` objects in the ``R`` (real) space that can be
updated by the optimizer.
"""

from math import pow
from .nondimensional import is_nondimensional
from .operators import ForcingBase
from firedrake import inner, grad, TestFunction, TrialFunction, FunctionSpace, Constant, VectorFunctionSpace, as_vector
import numpy as np

#THIS IS PRETTY SPECIFIC TO CG METHODS IE ADV DENS H1 MODEl
#ALSO 2ND ORDER HYPERVISCOSITY ONLY
class Hyperviscosity(ForcingBase):
    """Biharmonic (fourth-order) hyperviscosity forcing term for CG velocity shallow-water models.

    For each prognostic variable ``q`` (velocity ``v`` and each active density),
    an auxiliary Laplacian ``Q_q`` is introduced via the weak projection::

        (Q_q_hat, Q_q) dx = -(grad(Q_q_hat), grad(q)) dx

    The hyperviscous forcing is then::

        rhs += -(c0 * factor^s * grad(q_hat), grad(Q_q)) dx

    where ``factor`` is the mesh cell size divided by the polynomial order.

    When ``treat_as_coeffs`` is ``True`` the parameters ``c0`` and ``s`` are
    exposed as optimizable coefficients in the global coefficient space (both living
    in the real ``R`` space); otherwise they are fixed floats read from the
    configuration dict at construction time.

    ``linear_rhs`` is not implemented and raises ``NotImplementedError``.

    In a nondimensional run (``dimswe.nondimensional``) lengths are in units of the domain length and ``c0`` is
    dimensionless. Its optimizer scale and bounds are then those of the dimensional ``c0`` on the double vortex's
    5000 km box at ``s = 3.2`` (0.07 becomes 0.018).

    Args:
        parameters: configuration dict; reads ``hyperviscosity.treat_as_coeffs``,
            and (when ``treat_as_coeffs`` is ``False``) ``hyperviscosity.c0`` and
            ``hyperviscosity.s``.
        vars: variable-set object; reads ``active_density_names`` and ``get_spacelist``
            to determine which variables to apply hyperviscosity to.
        spaces: Firedrake spaces object; reads ``spaces.mesh``, ``spaces.dx``,
            ``spaces.order``, ``spaces.mesh.dx``, and ``spaces.mesh.dy`` to compute
            the mesh-size factor.
    """

    def __init__(self, parameters, vars, spaces):
        self.varlist = ['v',] + vars.active_density_names

        self.spaces = spaces

        self.name = 'hyperviscosity'
        #self.mu_space = None
        self.c0_space = None
        self.s_space = None
        self.treat_as_coeffs = parameters['hyperviscosity']['treat_as_coeffs']
        # optimizer scale and (lower, upper) bounds of c0, in the units of the run
        if is_nondimensional(parameters):
            self.c0_scale, self.c0_bounds = 0.018, (0.0025, 0.5)
        else:
            self.c0_scale, self.c0_bounds = 0.07, (0.01, 2.)
        if not self.treat_as_coeffs:
            self.c0 = parameters['hyperviscosity']['c0']
            self.s = parameters['hyperviscosity']['s']

        if not spaces is None:
#IDEALLY HERE WE USE TENSOR HV- THEN WE CAN AVOID THE VERY HACKY SPACES.DX STUFF
#CAN PROBABLY TIE TO CFL CONDITION STUFF ALSO
            self.dx = spaces.dx
            #self.param_space = VectorFunctionSpace(self.spaces.mesh, 'R', 0, dim=2)
            if self.treat_as_coeffs:
                self.c0_space = FunctionSpace(self.spaces.mesh, 'R', 0)
                self.s_space = FunctionSpace(self.spaces.mesh, 'R', 0)
            #self.mu_space = FunctionSpace(self.spaces.mesh, 'CG', self.spaces.order, variant="spectral")
            self.spacelist = vars.get_spacelist()[:len(self.varlist)]
            self.factor = float(max(self.spaces.mesh.dx/self.spaces.order, self.spaces.mesh.dy/self.spaces.order))

    def has_coeff(self):
        """Return whether the hyperviscosity parameters are optimizable coefficients.

        Returns:
            ``True`` when ``treat_as_coeffs`` is ``True``, ``False`` otherwise.
        """
        return self.treat_as_coeffs

    def get_coeff_scaling_factors(self):
        """Return scaling factors for the ``s`` and ``c0`` coefficients (in this order).

        Returns:
            A numpy array ``[3.2, 0.07]``, or ``[3.2, 0.018]`` in a nondimensional run.
        """
        return np.array([3.2, self.c0_scale])

    def set_coeffs(self, parameters, coeff):
        """Assign ``c0`` and ``s`` values from the parameter dict into the coefficient Functions.

        Args:
            parameters: dict with keys ``'c0'`` and ``'s'`` holding the values to
                assign to the corresponding Firedrake real-space Functions.
            coeff: dict of Firedrake Functions; updates ``coeff['c0']`` and
                ``coeff['s']`` in-place.
        """
        c0 = parameters['c0']
        s = parameters['s']
        #coeff['mu'].assign(c0 * pow(max(self.spaces.mesh.dx/self.spaces.order, self.spaces.mesh.dy/self.spaces.order), s))
        coeff['c0'].assign(c0)
        coeff['s'].assign(s)
        #coeff['param'].assign(as_vector([c0,s]))

    def get_coeff(self):
        """Return the name–space pairs for the ``s`` and ``c0`` coefficients.

        Returns:
            ``[['s', s_space], ['c0', c0_space]]``, where both spaces are
            Firedrake ``R``-space ``FunctionSpace`` objects.
        """
        #return [['mu', self.mu_space],]
        return [['s', self.s_space], ['c0', self.c0_space]]
        #return [['param', self.param_space],]

    def get_coeff_bounds(self):
        """Return lower and upper bounds for the ``s`` and ``c0`` coefficients.

        Returns:
            A tuple ``(lbs, ubs)`` of 1-D numpy arrays.  Lower bounds are
            ``[2.0, 0.01]`` and upper bounds are ``[4.0, 2.0]`` for ``[s, c0]``; in a nondimensional
            run the bounds of ``c0`` are 0.0025 and 0.5.
        """
        return np.array([2., self.c0_bounds[0]]), np.array([4., self.c0_bounds[1]])
        #return np.array([1e-6, 1e-6]), np.array([np.inf, np.inf])

        #return sp.optimize.Bounds(lb=,rb=,keep_feasible=True)

    def get_spacelist(self):
        """Return the function spaces for the auxiliary Laplacian variables.

        Returns:
            The first ``len(varlist)`` spaces from the variable-set space list,
            matching the spaces of ``v`` and each active density.
        """
        return self.spacelist

    def get_aux_vars_list(self):
        """Return the auxiliary variable names introduced by this term.

        Returns:
            A list of strings ``['Q_v', 'Q_<dens1>', ...]``, one per prognostic
            variable in ``varlist``.
        """
        auxlist = []
        for varname in self.varlist:
            auxlist.append('Q_' + varname)
        return auxlist

    def compute_aux_expressions(self, xvars, t, coeff, xhats, expressions):
        """Populate ``expressions`` with weak-form pairs for each Laplacian auxiliary variable.

        For each prognostic variable ``q`` builds::

            lhs = (Q_q_hat, Q_q) dx
            rhs = -(grad(Q_q_hat), grad(q)) dx

        Args:
            xvars: dict of state UFL functions; reads each ``varname`` and ``'Q_<varname>'``.
            t: current time; not used.
            coeff: coefficient dict; not used.
            xhats: dict of test functions; reads ``xhats['Q_<varname>']``.
            expressions: dict updated in-place with ``'Q_<varname>'`` keys.
        """
        for varname, varspace in zip(self.varlist, self.spacelist):
            varhat = xhats['Q_' + varname]
            var = xvars[varname]
            expressions['Q_' + varname] = [inner(varhat, xvars['Q_' + varname])*self.dx, -inner(grad(varhat), grad(var))*self.dx]

    def rhs(self, xvars, t, coeff, xhats):
        """Assemble the hyperviscous forcing term.

        For each prognostic variable reads the pre-computed Laplacian ``Q_q`` from
        ``xvars`` and accumulates::

            rhs += -(visc * grad(q_hat), grad(Q_q)) dx

        where ``visc = c0 * factor^s`` (using either coefficient Functions or the
        fixed floats stored at construction time).

        Args:
            xvars: dict of UFL functions; reads each ``'Q_<varname>'`` auxiliary
                field and uses ``coeff['c0']`` / ``coeff['s']`` when
                ``treat_as_coeffs`` is ``True``.
            t: current time; not used.
            coeff: dict of coefficient functions; reads ``'c0'`` and ``'s'`` when
                they are optimizable.
            xhats: dict of test functions; reads each ``varname`` test function.

        Returns:
            A UFL form: the sum of hyperviscous contributions over all prognostic
            variables.
        """
        expr = 0
        for varname in self.varlist:
            qvar = xvars['Q_' + varname]
            varhat = xhats[varname]
            #expr = expr + inner(-coeff['mu'] * grad(varhat), grad(qvar))*self.dx
            #print(coeff['param'])
            if self.treat_as_coeffs:
                expr = expr + inner(-coeff['c0'] * self.factor**coeff['s'] * grad(varhat), grad(qvar))*self.dx
            else:
                expr = expr + inner(-self.c0 * self.factor**self.s * grad(varhat), grad(qvar))*self.dx
            #expr = expr + inner(-coeff['param'][0] * self.factor**coeff['param'][1] * grad(varhat), grad(qvar))*self.dx
        return expr

#THIS IS BROKEN!
    def linear_rhs(self, const_state, xvars, xhats):
        """Not implemented: raises NotImplementedError.

        Args:
            const_state: linearization-point state dict.
            xvars: perturbation state dict.
            xhats: dict of test functions.
        """
        raise NotImplementedError
