"""Hyperviscosity forcing term for the H1 (CG velocity) shallow-water model.

This module provides ``Hyperviscosity``, a ``ForcingBase`` subclass that implements
biharmonic (fourth-order) hyperviscosity for the ``AdvDensCF_H1_Dynamics`` model.  It introduces
one auxiliary variable ``Q_<varname>`` per prognostic variable (velocity ``v`` and
each active density), which satisfies a Laplacian projection, and uses those
projected Laplacians to construct a viscous forcing term. ``hyperviscosity.fields`` can leave variables out.

On a sphere the Laplacian of the velocity is written with the trace-free strain rate instead of the gradient of each
component, so that solid-body rotation is not damped (``Hyperviscosity._velocity_product``).

The viscosity coefficient is either fixed (read from configuration) or treated as
an optimizable coefficient (``treat_as_coeffs = True``), in which case ``c0`` and
``s`` are Firedrake ``Function`` objects in the ``R`` (real) space that can be
updated by the optimizer.
"""

import warnings
from math import pow
from .operators import ForcingBase
from firedrake import inner, grad, tr, TestFunction, TrialFunction, FunctionSpace, Constant, VectorFunctionSpace, as_vector
import numpy as np

from .meshes import is_surface_mesh, largest_cell_size
from .tangency import surface_strain


def hyperviscosity_fields(parameters, names, on_surface=False):
    """The variables that ``hyperviscosity`` acts on, from ``hyperviscosity.fields``, in the order of names.

    The default is all of names, and only the velocity on a sphere: smoothing the densities slows a balanced rotation down.

    Args:
        parameters: the cfg dict.
        names: the velocity and the active densities of the model.
        on_surface: whether the mesh is a sphere. A buoyancy density that is neither smoothed nor transported in split form warns there.

    Raises:
        ValueError: an empty entry, or names that are not among these variables.
    """
    fields = parameters['hyperviscosity'].get('fields')
    if fields is None:
        fields = names[:1] if on_surface else names
    fields = [fields] if isinstance(fields, str) else list(fields)
    unknown = [name for name in fields if name not in names]
    if unknown or not fields:
        raise ValueError("hyperviscosity.fields must name one or more of " + str(list(names)) + ", got " + repr(fields))
    split = (parameters.get('spatial-discretization') or {}).get('use_split_form') or False
    if on_surface and 'S' in names and 'S' not in fields and not (split if isinstance(split, bool) else split.get('S', False)):
        warnings.warn("hyperviscosity does not smooth S (hyperviscosity.fields), and S is transported in plain form: a buoyancy S/h that varies "
                      "becomes noisy; set spatial-discretization.use_split_form: true, or add S and h to hyperviscosity.fields", stacklevel=2)
    return [name for name in names if name in fields]

#THIS IS PRETTY SPECIFIC TO CG METHODS IE ADV DENS H1 MODEl
#ALSO 2ND ORDER HYPERVISCOSITY ONLY
class Hyperviscosity(ForcingBase):
    """Biharmonic (fourth-order) hyperviscosity forcing term for CG velocity shallow-water models.

    For each prognostic variable ``q`` (velocity ``v`` and each active density),
    an auxiliary Laplacian ``Q_q`` is introduced via the weak projection::

        (Q_q_hat, Q_q) dx = -(grad(Q_q_hat), grad(q)) dx

    The hyperviscous forcing is then::

        rhs += -(c0 * factor^s * grad(q_hat), grad(Q_q)) dx

    where ``factor`` is the mesh cell size divided by the polynomial order (on a sphere: of the largest cell, from its area).

    ``hyperviscosity.fields`` lists the variables it acts on (default: all, on a sphere ``v`` only). On a sphere a balanced rotation has a depth
    that varies with latitude, so smoothing ``h`` and ``S`` slows it down, although the velocity term does not.

    On a sphere the velocity uses, in both steps, instead of ``(grad(v_hat), grad(v))``::

        a(v, v_hat) = (2 D'(v), D'(v_hat)) + divergence (div v, div v_hat),    D' = D - (tr D / 2) K

    with the strain rate ``D`` of the tangential part of ``v`` in the plane of the cell (projection ``K``). ``D`` is zero for a solid-body
    rotation. In the plane ``a`` is the same operator as ``(grad, grad)`` for ``divergence: 0``; on the sphere it adds twice the curvature
    to the vector Laplacian. ``hyperviscosity.divergence`` (default 0) damps divergent flow more strongly.

    When ``treat_as_coeffs`` is ``True`` the parameters ``c0`` and ``s`` are
    exposed as optimizable coefficients in the global coefficient space (both living
    in the real ``R`` space); otherwise they are fixed floats read from the
    configuration dict at construction time.

    ``linear_rhs`` is not implemented and raises ``NotImplementedError``.

    Lengths are in units of the domain length (``dimswe.nondimensional``) and ``c0`` is a pure number. Its optimizer
    scale is the value of the double-vortex cfgs.

    Args:
        parameters: configuration dict; reads ``hyperviscosity.treat_as_coeffs``, ``fields``, ``divergence``,
            and (when ``treat_as_coeffs`` is ``False``) ``hyperviscosity.c0`` and
            ``hyperviscosity.s``.
        vars: variable-set object; reads ``active_density_names`` and ``get_spacelist``
            to determine which variables to apply hyperviscosity to.
        spaces: Firedrake spaces object; reads ``spaces.mesh``, ``spaces.dx``,
            ``spaces.order``, ``spaces.mesh.dx``, and ``spaces.mesh.dy`` to compute
            the mesh-size factor (the cell areas on a sphere).

    Raises:
        ValueError: invalid ``fields``, or ``divergence`` on a flat mesh.
    """

    def __init__(self, parameters, vars, spaces):
        self.on_surface = spaces is not None and is_surface_mesh(spaces.mesh)
        self.varlist = hyperviscosity_fields(parameters, ['v'] + vars.active_density_names, self.on_surface)
        self.divergence = float(parameters['hyperviscosity'].get('divergence') or 0.0)

        self.spaces = spaces

        self.name = 'hyperviscosity'
        #self.mu_space = None
        self.c0_space = None
        self.s_space = None
        self.treat_as_coeffs = parameters['hyperviscosity']['treat_as_coeffs']
        # optimizer scale and (lower, upper) bounds of c0
        self.c0_scale, self.c0_bounds = 0.018, (0.0025, 0.5)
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
            all_spaces = dict(zip(vars.get_varlist(), vars.get_spacelist()))
            self.spacelist = [all_spaces[name] for name in self.varlist]
            if self.divergence < 0 or (self.divergence and not self.on_surface):
                raise ValueError("hyperviscosity.divergence must not be negative, and it is only available on spheres; got " + str(self.divergence))
            if self.on_surface:
                self.factor = largest_cell_size(spaces.mesh) / self.spaces.order
            else:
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
            A numpy array ``[3.2, 0.018]``.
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
            ``[2.0, 0.0025]`` and upper bounds are ``[4.0, 0.5]`` for ``[s, c0]``.
        """
        return np.array([2., self.c0_bounds[0]]), np.array([4., self.c0_bounds[1]])
        #return np.array([1e-6, 1e-6]), np.array([np.inf, np.inf])

        #return sp.optimize.Bounds(lb=,rb=,keep_feasible=True)

    def get_spacelist(self):
        """Return the function spaces for the auxiliary Laplacian variables.

        Returns:
            The spaces of the variables in ``varlist``.
        """
        return self.spacelist

    def get_aux_vars_list(self):
        """Return the auxiliary variable names introduced by this term.

        Returns:
            A list of strings ``['Q_v', 'Q_<dens1>', ...]``, one per variable in ``varlist``.
        """
        auxlist = []
        for varname in self.varlist:
            auxlist.append('Q_' + varname)
        return auxlist

    def _velocity_product(self, v, vhat):
        """The integrand ``a(v, vhat)`` of the class docstring on a sphere: symmetric, not negative for ``v = vhat``, zero for a rotation."""
        D, Dhat = surface_strain(v), surface_strain(vhat)
        # 2 D' : D'hat = 2 D : Dhat - tr D tr Dhat in two dimensions, and tr D is the divergence
        return 2. * inner(D, Dhat) + (self.divergence - 1.) * tr(D) * tr(Dhat)

    def _product(self, name, a, b):
        """The integrand of the weak Laplacian of the variable name: ``grad a : grad b``, or ``_velocity_product`` for the velocity on a sphere."""
        if name == 'v' and self.on_surface:
            return self._velocity_product(a, b)
        return inner(grad(a), grad(b))

    def compute_aux_expressions(self, xvars, t, coeff, xhats, expressions):
        """Populate ``expressions`` with weak-form pairs for each Laplacian auxiliary variable.

        For each prognostic variable ``q`` builds::

            lhs = (Q_q_hat, Q_q) dx
            rhs = -(grad(Q_q_hat), grad(q)) dx

        (``_product`` in place of ``(grad, grad)`` for the velocity on a sphere).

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
            expressions['Q_' + varname] = [inner(varhat, xvars['Q_' + varname])*self.dx, -self._product(varname, varhat, var)*self.dx]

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
                visc = coeff['c0'] * self.factor**coeff['s']
            else:
                visc = self.c0 * self.factor**self.s
            if varname == 'v' and self.on_surface:
                expr = expr - visc * self._product(varname, varhat, qvar)*self.dx
            else:
                expr = expr + inner(-visc * grad(varhat), grad(qvar))*self.dx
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
