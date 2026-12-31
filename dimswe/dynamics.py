"""Dynamics classes that assemble brackets, Hamiltonians, and forcings into evolution equations.

This module provides the top-level objects consumed by the time-stepping layer.  A
dynamics object owns the full mixed function space (state variables plus auxiliary
variables), handles coefficient management, and exposes ``rhs`` / ``linear_rhs``
methods that the time stepper calls at each stage.

``Dynamics`` – abstract base class providing space and variable bookkeeping:
mixed-space construction, test/trial function factories, coefficient accessors, and
helpers consumed by the time stepper (``get_x_var``, ``get_full_var``, etc.).

``AdvDensCF_H1_Dynamics`` – the H1 (CG velocity) curl-form formulation for advected
densities.  Assembles the vorticity/rotation flux term directly (without a Poisson
bracket object) and delegates to a list of forcing terms.  ``linear_rhs`` raises
``NotImplementedError``.

``MetriplecticDynamics`` – the metriplectic (CF or LP) formulation.  Holds lists of
Poisson brackets, metric brackets, a Hamiltonian, and an entropy functional, plus
forcing terms.  Auxiliary variables from all components are merged into a single mixed
auxiliary space.  ``linear_rhs`` raises ``NotImplementedError``.
"""
from .hamiltonians import ThermalShallowWater_Hamiltonian_CF
from firedrake import Function, as_vector, inner, div, grad, dot, Constant, split, TrialFunction, TrialFunctions, TestFunction, TestFunctions, MixedFunctionSpace
from .dg_forms import exterior_facet_pairing, exterior_upwind_trace, shallow_water_upwind_switch
from .differential_forms import FormType, _rot, immersed_domain, interior_product_adjoint
from .meshes import is_surface_mesh
from .poisson_brackets import check_no_u_form
from .positivity_limiter import warn_small_densities
from .split_form import cell_mean_expressions, cell_mean_fields, defect_name, potential_mean_name, ratio_expressions, ratio_name, split_cell_terms
from .tangency import surface_curl, surface_divergence, tangential
from .transport_operators import boundary_transport_terms
from .ufl_helpers import skewgrad
from .variables import (COVECTOR_COMPLEX, DIRECT_PROJECTION, WELL_BALANCED_DENSITIES, WELL_BALANCED_PROJECTION, changes_with_balancing,
                        well_balanced_expressions)

import numpy as np
import scipy as sp

def _owner_has_coeff(owner):
    """Return True if a parameter owner has scalar coefficients (False for non-operators)."""
    has_coeff = getattr(owner, 'has_coeff', None)
    return bool(has_coeff()) if callable(has_coeff) else False


def _owner_network_weights(owner):
    """Return the (name, Function) network weights of a parameter owner ([] for non-operators)."""
    get_network_weights = getattr(owner, 'get_network_weights', None)
    return list(get_network_weights()) if callable(get_network_weights) else []


def _owner_networks(owner):
    """Return {weights name: network} of a parameter owner ({} if it does not say).

    An owner can list them with get_networks(); an owner with a single weights Function and a
    ``network`` attribute (the learned components) is understood without it.
    """
    get_networks = getattr(owner, 'get_networks', None)
    if callable(get_networks):
        return dict(get_networks())
    weights = _owner_network_weights(owner)
    network = getattr(owner, 'network', None)
    if len(weights) == 1 and network is not None:
        return {weights[0][0]: network}
    return {}


def _owner_label(owner):
    """A label for a parameter owner: its parameter-block name, or its class name."""
    return getattr(owner, 'name', None) or type(owner).__name__


def _real_size(weights):
    """Number of entries of a (vector) Real-space weights Function."""
    return int(np.prod(weights.ufl_shape, dtype=int))


def complete_model_thermo_expressions(varexpr, thermodynamics, variables):
    """Complete an initial condition's thermodynamic densities for a model (dimswe.moist_thermodynamics).

    Thermal shallow-water models (a thermodynamics and an ``entropy_name`` of ``'S'`` or ``'Eta'``) get both
    ``S`` and ``Eta`` (the prognostic one computed if missing); other models get varexpr unchanged.
    """
    prognostic = getattr(variables, 'entropy_name', None)
    if thermodynamics is None or prognostic not in ('S', 'Eta'):
        return varexpr
    if varexpr.get('S') is None and varexpr.get('Eta') is None:
        return varexpr
    from .moist_thermodynamics import complete_thermo_expressions
    return complete_thermo_expressions(varexpr, thermodynamics.entropy, prognostic, thermodynamics.moist)


class Dynamics():
    """Abstract base providing function-space and variable bookkeeping for dynamics objects.

    Concrete subclasses must populate the following attributes before any accessor is
    called (typically in ``__init__``):

    Attributes:
        xspacelist: list of Firedrake ``FunctionSpace`` objects for the state variables.
        xvarlist: list of state variable name strings.
        auxspacelist: list of Firedrake ``FunctionSpace`` objects for auxiliary variables.
        auxvarlist: list of auxiliary variable name strings.
        fullspacelist: ``xspacelist + auxspacelist``.
        fullvarlist: ``xvarlist + auxvarlist``.
        coeffspacelist: list of Firedrake ``FunctionSpace`` objects for optimizable
            coefficients.
        coefflist: list of coefficient name strings.
        has_aux: ``True`` if ``auxspacelist`` is non-empty.
        has_coeff: ``True`` if ``coeffspacelist`` is non-empty.
        xspace: ``MixedFunctionSpace`` over ``xspacelist`` (or ``None``).
        auxspace: ``MixedFunctionSpace`` over ``auxspacelist`` (or ``None``).
        fullspace: ``MixedFunctionSpace`` over ``fullspacelist`` (or ``None``).
        coeffspace: ``MixedFunctionSpace`` over ``coeffspacelist`` (or ``None``).
        x_size: dimension of ``xspace``.
        forcing_terms: list of ``ForcingBase`` objects used by ``set_coeffs`` and
            ``get_coeff_bounds`` / ``get_coeff_scaling_factors``.
    """

    def get_x_var(self, varname):
        """Allocate a new state Function and return split sub-functions.

        Args:
            varname: string label passed to the Firedrake ``Function`` constructor.

        Returns:
            A tuple ``(x, x_sub, x_split)`` where ``x`` is the monolithic
            ``MixedFunctionSpace`` Function, ``x_sub`` maps variable names to
            ``x.sub(i)`` (for assignment), and ``x_split`` maps variable names to
            UFL ``split(x)[i]`` (for form assembly).  Returns ``(None, {}, {})``
            when ``xspace`` is ``None``.
        """

        if not (self.xspace is None):
            x = Function(self.xspace, name=varname)
            x_sub = {}
            x_split = {}
            splitx = split(x)
            for i,var in enumerate(self.xvarlist):
                x_sub[var] = x.sub(i)
                x_split[var] = splitx[i]

            return x, x_sub, x_split

        else:
            return None, {}, {}



    def get_full_var(self, varname, split_x_and_aux=False):
        """Allocate a new full (state + aux) Function and return split sub-functions.

        Args:
            varname: string label for the Firedrake Function.
            split_x_and_aux: if ``True``, allocate separate Functions for the state
                and auxiliary blocks and return them as a two-element list; if
                ``False`` (default), allocate a single monolithic Function over the
                full space.

        Returns:
            A tuple ``(funcs, sub, split_vars)`` where ``funcs`` is a list of one
            or two Firedrake Functions, ``sub`` maps all variable names to
            ``.sub(i)`` views, and ``split_vars`` maps all variable names to UFL
            split components.  Returns ``(None, {}, {})`` when ``fullspace`` is
            ``None``.
        """

        if not (self.fullspace is None):
            if split_x_and_aux:
                x = Function(self.xspace, name=varname)
                x_sub = {}
                x_split = {}
                splitx = split(x)
                for i,var in enumerate(self.xvarlist):
                    x_sub[var] = x.sub(i)
                    x_split[var] = splitx[i]
                if self.has_aux:
                    aux = Function(self.auxspace, name=varname)
                    aux_sub = {}
                    aux_split = {}
                    splitaux = split(aux)
                    for i,var in enumerate(self.auxvarlist):
                        aux_sub[var] = aux.sub(i)
                        aux_split[var] = splitaux[i]
                else:
                    aux = None
                    aux_sub = {}
                    aux_split = {}
                return [x,aux], x_sub | aux_sub, x_split | aux_split
            else:
                full = Function(self.fullspace, name=varname)
                full_sub = {}
                full_split = {}
                splitfull = split(full)
                for i,var in enumerate(self.fullvarlist):
                    full_sub[var] = full.sub(i)
                    full_split[var] = splitfull[i]
                return [full,], full_sub, full_split

        else:
            return None, {}, {}

    def get_aux_var(self, varname):
        """Allocate a new auxiliary-variable Function and return split sub-functions.

        Args:
            varname: string label for the Firedrake Function.

        Returns:
            A tuple ``(aux, aux_sub, aux_split)`` analogous to ``get_x_var``.
            Returns ``(None, {}, {})`` when ``auxspace`` is ``None``.
        """
        if not (self.auxspace is None):
            aux = Function(self.auxspace, name=varname)
            aux_sub = {}
            aux_split = {}
            splitaux = split(aux)
            for i,var in enumerate(self.auxvarlist):
                aux_sub[var] = aux.sub(i)
                aux_split[var] = splitaux[i]

            return aux, aux_sub, aux_split

        else:
            return None, {}, {}


    def _collect_parameters(self, owners):
        """Collect the scalar coefficients and network weights of the parameter owners, in order.

        owners is the ordered list of components that may own trainable parameters (the
        Hamiltonian first, then for metriplectic models the entropy, then the forcing terms in
        config order). That order is the order of the coefficient space and of the parameter
        vector. Components that are not OperatorBase subclasses (some thermodynamic
        Hamiltonians) own no parameters. Sets parameter_owners, coeffspacelist, coefflist,
        network_weights and network_weight_names.

        Raises:
            ValueError: if two owners use the same coefficient name (coefficients are keyed by
                name in one shared dict).
        """
        self.parameter_owners = [owner for owner in owners if owner is not None]
        self.coeffspacelist = []
        self.coefflist = []
        self.network_weights = []
        self.network_weight_names = []
        self.networks = []
        for owner in self.parameter_owners:
            if _owner_has_coeff(owner):
                for name, space in owner.get_coeff():
                    if name in self.coefflist:
                        raise ValueError("coefficient name " + repr(name) + " of " + _owner_label(owner)
                                         + " is already used by another component; coefficient names must be unique")
                    self.coeffspacelist.append(space)
                    self.coefflist.append(name)
        for owner in self.parameter_owners:
            networks = _owner_networks(owner)
            for name, weights in _owner_network_weights(owner):
                self.network_weights.append(weights)
                self.network_weight_names.append(_owner_label(owner) + '.' + name)
                self.networks.append(networks.get(name))
        self.weights_size = sum(_real_size(weights) for weights in self.network_weights)
        # tangent / Hessian directions of the weights, created on first use
        self._weight_directions = None

    def get_coefficient_owners(self):
        """Return the parameter owners that own scalar coefficients, in coefficient order."""
        return [owner for owner in self.parameter_owners if _owner_has_coeff(owner)]

    def get_coeff_var(self, varname):
        """Allocate a new coefficient Function and return split sub-functions.

        Args:
            varname: string label for the Firedrake Function.

        Returns:
            A tuple ``(coeff, coeff_sub, coeff_split)`` analogous to ``get_x_var``.
            Returns ``(None, {}, {})`` when ``coeffspace`` is ``None``.
        """

        if not (self.coeffspace is None):
            coeff = Function(self.coeffspace, name=varname)
            coeff_sub = {}
            coeff_split = {}
            splitcoeff = split(coeff)
            for i,var in enumerate(self.coefflist):
                coeff_sub[var] = coeff.sub(i)
                coeff_split[var] = splitcoeff[i]

            return coeff, coeff_sub, coeff_split

        else:
            return None, {}, {}

    def get_coeff_test_trial_vars(self):
        """Return test and trial functions for the coefficient space.

        Returns:
            A tuple ``(coeff_test, coeff_test_subs, coeff_trial, coeff_trial_subs)``
            where ``coeff_test_subs`` and ``coeff_trial_subs`` map coefficient names
            to individual ``TestFunctions`` / ``TrialFunctions`` components.
            Returns ``(None, {}, None, {})`` when ``coeffspace`` is ``None``.

        A single scalar coefficient has functions of its own space, as vectors with one entry: Firedrake 2026.10 cannot compile facet integrals
        with an argument from a mixed space whose only component is a Real one.
        """
        if self.coeffspace is not None and len(self.coeffspacelist) == 1 and TestFunction(self.coeffspacelist[0]).ufl_shape == ():
            space, name = self.coeffspacelist[0], self.coefflist[0]
            test, trial = TestFunction(space), TrialFunction(space)
            return as_vector([test]), {name: test}, as_vector([trial]), {name: trial}
        if not (self.coeffspace is None):
            coeff_trial = TrialFunction(self.coeffspace)
            coeff_trials = TrialFunctions(self.coeffspace)
            coeff_test = TestFunction(self.coeffspace)
            coeff_tests = TestFunctions(self.coeffspace)
            coeff_trial_subs = {}
            coeff_test_subs = {}
            for i,var in enumerate(self.coefflist):
                coeff_trial_subs[var] = coeff_trials[i]
                coeff_test_subs[var] = coeff_tests[i]
            return coeff_test, coeff_test_subs, coeff_trial, coeff_trial_subs
        else:
            return None, {}, None, {}

    def _dependent_aux_owners(self, terms):
        """The brackets selected by terms that have dependent aux variables (none by default)."""
        return []

    def get_dependent_aux(self, terms='all'):
        """[(name, space)] of the aux variables that depend on other aux variables (dimswe.timestepping.DependentAux)."""
        return [field for owner in self._dependent_aux_owners(terms) for field in owner.get_dependent_aux()]

    def compute_dependent_aux_expressions(self, x, t, coeff, hats, terms='all'):
        """{name: [lhs_form, rhs_form]} of get_dependent_aux.

        Args:
            x: dict of the state, the aux variables and the dependent aux variables.
            t: current time (a Firedrake ``Constant``).
            coeff: dict of coefficient functions.
            hats: {name: test function} of the dependent aux variables.
            terms: ``'all'`` or a list of term name strings.
        """
        expressions = {}
        for owner in self._dependent_aux_owners(terms):
            owner.compute_dependent_aux_expressions(x, t, coeff, hats, expressions)
        return expressions

    def get_aux_initial_guess(self, state, t, coeff, terms='all'):
        """The initial guesses of Newton's method for the auxiliary variables of a stage, ordinary or dependent, whose left-hand side is nonlinear in them.

        No model of the package has such variables, so the default is none. A guess is needed when the derivative of the left-hand side is
        singular at zero, where the iteration starts otherwise.

        Args:
            state: dict of the state variables (as in ``rhs``); the auxiliary ones must not be used.
            t, coeff, terms: as in ``rhs``.

        Returns:
            ``{name: UFL expression}``. The space of a variable with a guess must support interpolation.
        """
        return {}

    def get_x_spaces(self,):
        """Return the list of state-variable function spaces."""
        return self.xspacelist

    def get_full_spaces(self,):
        """Return the list of full (state + aux) function spaces."""
        return self.fullspacelist

    def get_aux_spaces(self):
        """Return the list of auxiliary-variable function spaces."""
        return self.auxspacelist

    def get_coeff_spaces(self):
        """Return the list of optimizable coefficient function spaces."""
        return self.coeffspacelist

    def get_x_var_list(self):
        """Return the ordered list of state variable name strings."""
        return self.xvarlist

    def get_full_var_list(self):
        """Return the ordered list of full (state + aux) variable name strings."""
        return self.fullvarlist

    def get_coeff_list(self):
        """Return the ordered list of optimizable coefficient name strings."""
        return self.coefflist

    def get_x_test_vars(self):
        """Return a ``TestFunction`` and a dict of per-component test functions for the state space.

        Returns:
            A tuple ``(xhat, xhat_subs)`` where ``xhat`` is a single ``TestFunction``
            over the full mixed state space and ``xhat_subs`` maps variable names to
            the corresponding ``TestFunctions`` components.
        """
        xhat = TestFunction(self.xspace)
        xhats = TestFunctions(self.xspace)
        xhat_subs = {}
        for i,var in enumerate(self.xvarlist):
            xhat_subs[var] = xhats[i]
        return xhat, xhat_subs

    def get_x_trial_vars(self):
        """Return a ``TrialFunction`` and a dict of per-component trial functions for the state space.

        Returns:
            A tuple ``(xtrial, xtrial_subs)`` where ``xtrial`` is a single
            ``TrialFunction`` and ``xtrial_subs`` maps variable names to
            ``TrialFunctions`` components.
        """
        xtrial = TrialFunction(self.xspace)
        xtrials = TrialFunctions(self.xspace)
        xtrial_subs = {}
        for i,var in enumerate(self.xvarlist):
            xtrial_subs[var] = xtrials[i]
        return xtrial, xtrial_subs

    def get_full_test_vars(self, split_x_and_aux=False):
        """Return test functions for the full (state + aux) space.

        Args:
            split_x_and_aux: if ``True``, return separate ``TestFunction`` objects
                for the state and auxiliary blocks; if ``False`` (default), return a
                single ``TestFunction`` over the full mixed space.

        Returns:
            A tuple ``(hats, hat_subs)`` where ``hats`` is a list of one or two
            Firedrake ``TestFunction`` objects and ``hat_subs`` maps all variable
            names to their individual test-function components.
        """
        if split_x_and_aux:
            xhat = TestFunction(self.xspace)
            xhats = TestFunctions(self.xspace)
            xhat_subs = {}
            for i,var in enumerate(self.xvarlist):
                xhat_subs[var] = xhats[i]
            if self.has_aux:
                auxhat = TestFunction(self.auxspace)
                auxhats = TestFunctions(self.auxspace)
                auxhat_subs = {}
                for i,var in enumerate(self.auxvarlist):
                    auxhat_subs[var] = auxhats[i]
            else:
                auxhat = None
                auxhat_subs = {}
            return [xhat, auxhat], xhat_subs | auxhat_subs
        else:
            xhat = TestFunction(self.fullspace)
            xhats = TestFunctions(self.fullspace)
            xhat_subs = {}
            for i,var in enumerate(self.fullvarlist):
                xhat_subs[var] = xhats[i]
            return [xhat,], xhat_subs

    def get_full_trial_vars(self, split_x_and_aux=False):
        """Return trial functions for the full (state + aux) space.

        Args:
            split_x_and_aux: if ``True``, return separate ``TrialFunction`` objects
                for the state and auxiliary blocks; if ``False`` (default), return a
                single ``TrialFunction`` over the full mixed space.

        Returns:
            A tuple ``(trials, trial_subs)`` analogous to ``get_full_test_vars``.
        """
        if split_x_and_aux:
            xtrial = TrialFunction(self.xspace)
            xtrials = TrialFunctions(self.xspace)
            xtrial_subs = {}
            for i,var in enumerate(self.xvarlist):
                xtrial_subs[var] = xtrials[i]
            if self.has_aux:
                auxtrial = TrialFunction(self.auxspace)
                auxtrials = TrialFunctions(self.auxspace)
                auxtrial_subs = {}
                for i,var in enumerate(self.auxvarlist):
                    auxtrial_subs[var] = auxtrials[i]
            else:
                auxtrial = None
                auxtrial_subs = {}
            return [xtrial,auxtrial], xtrial_subs | auxtrial_subs
        else:
            xtrial = TrialFunction(self.fullspace)
            xtrials = TrialFunctions(self.fullspace)
            xtrial_subs = {}
            for i,var in enumerate(self.fullvarlist):
                xtrial_subs[var] = xtrials[i]
            return [xtrial,], xtrial_subs

    def get_aux_test_vars(self):
        """Return a ``TestFunction`` and per-component dict for the auxiliary space.

        Returns:
            A tuple ``(auxhat, auxhat_subs)``; returns ``(None, {})`` when there
            are no auxiliary variables.
        """
        if self.has_aux:
            auxhat = TestFunction(self.auxspace)
            auxhats = TestFunctions(self.auxspace)
            auxhat_subs = {}
            for i,var in enumerate(self.auxvarlist):
                auxhat_subs[var] = auxhats[i]
            return auxhat, auxhat_subs
        else:
            return None, {}

    def get_aux_trial_vars(self):
        """Return a ``TrialFunction`` and per-component dict for the auxiliary space.

        Returns:
            A tuple ``(auxtrial, auxtrial_subs)``; returns ``(None, {})`` when there
            are no auxiliary variables.
        """
        if self.has_aux:
            auxtrial = TrialFunction(self.auxspace)
            auxtrials = TrialFunctions(self.auxspace)
            auxtrial_subs = {}
            for i,var in enumerate(self.auxvarlist):
                auxtrial_subs[var] = auxtrials[i]
            return auxtrial, auxtrial_subs
        else:
            return None, {}

    def set_coeffs(self, parameters, coeff):
        """Distribute parameter values to every component that owns scalar coefficients.

        Each owner reads its own parameter block, parameters[owner.name] (for example
        parameters['hyperviscosity'] or parameters['neural_hamiltonian']).

        Args:
            parameters: dict of parameter dicts, keyed by the owners' names.
            coeff: dict of Firedrake coefficient Functions updated in-place.
        """
        if self.has_coeff:
            for owner in self.get_coefficient_owners():
                name = getattr(owner, 'name', None)
                if name is None:
                    raise ValueError(type(owner).__name__ + " owns coefficients but has no name for its parameter block")
                owner.set_coeffs(parameters[name], coeff)

    def get_x_size(self):
        """Return the total number of degrees of freedom in the state space."""
        return self.x_size

    def get_coeff_size(self):
        """Return the total number of degrees of freedom in the (scalar) coefficient space."""
        return self.coeff_size

    def get_coeff_bounds(self):
        """Return concatenated lower and upper bounds for all scalar coefficients.

        Collects bounds from every owner of scalar coefficients, in coefficient order.

        Returns:
            A tuple ``(lbs, ubs)`` of 1-D numpy arrays (empty without coefficients).
        """
        lbs = []
        ubs = []
        for owner in self.get_coefficient_owners():
            lb, ub = owner.get_coeff_bounds()
            lbs.append(np.ravel(lb))
            ubs.append(np.ravel(ub))
        if not lbs:
            return np.zeros(0), np.zeros(0)
        return np.hstack(lbs), np.hstack(ubs)

    def get_coeff_scaling_factors(self):
        """Return concatenated scaling factors for all scalar coefficients.

        Returns:
            A 1-D numpy array of scaling factors, one per coefficient degree of freedom,
            collected from all owners of scalar coefficients (empty without coefficients).
        """
        scales = [np.ravel(owner.get_coeff_scaling_factors()) for owner in self.get_coefficient_owners()]
        return np.hstack(scales) if scales else np.zeros(0)

    # --- network weights and the parameter vector -----------------------------------------
    #
    # The optimizer's parameter vector is [scalar coefficients, network weights]: the global
    # values of the coefficient Function (numpy_helpers.create_global_numpy_arr_from_mixed_function;
    # on Firedrake main each coefficient lives on one rank) followed by every weights Function in
    # parameter-owner order. The whole vector is the same on every rank. Scalar coefficients get UFL gradients; the weights
    # get JAX vector-Jacobian products (plans/jax-nn-plan.md section 3).

    def has_network_weights(self):
        """Return True if any component trains network weights."""
        return bool(self.network_weights)

    def has_parameters(self):
        """Return True if there are scalar coefficients or network weights to optimize."""
        return self.has_coeff or self.has_network_weights()

    def get_network_weights(self):
        """Return the network weights Functions (vector Real spaces), in parameter order."""
        return list(self.network_weights)

    def get_network_weight_names(self):
        """Return '<owner>.<name>' labels of the network weights, in parameter order."""
        return list(self.network_weight_names)

    def get_networks(self):
        """Return the network of each weights Function (None if unknown), in parameter order.

        Aligned with get_network_weights(); a network's unravel maps its flat weights to layer
        arrays (TODO-optimization-backends.md section 7.6).
        """
        return list(self.networks)

    def get_weights_size(self):
        """Return the total number of network weights."""
        return self.weights_size

    def get_numpy_weights(self):
        """Return all network weights as one 1-D numpy array (the same on every rank)."""
        if not self.network_weights:
            return np.zeros(0)
        from .ml.weights import get_weights
        return np.hstack([get_weights(weights) for weights in self.network_weights])

    def set_numpy_weights(self, values):
        """Set all network weights from one 1-D numpy array (layout of get_numpy_weights)."""
        values = np.asarray(values, dtype=float).reshape(-1)
        if values.size != self.weights_size:
            raise ValueError("got " + str(values.size) + " weight values, the model has " + str(self.weights_size))
        if not self.network_weights:
            return
        from .ml.weights import set_weights
        offset = 0
        for weights in self.network_weights:
            size = _real_size(weights)
            set_weights(weights, values[offset:offset + size])
            offset += size

    def get_network_weight_directions(self):
        """Return one direction Function per network weights Function (created on first use).

        The directions live in the weights' vector Real spaces and are shared by every time
        integrator, like the weights. They hold the weight part of a tangent / Hessian-vector
        product direction (TimeStepper.set_numpy_parameters_direction).
        """
        if self._weight_directions is None:
            from firedrake import Function
            self._weight_directions = [Function(weights.function_space(), name=weights.name() + '_direction')
                                       for weights in self.network_weights]
        return list(self._weight_directions)

    def set_numpy_weight_directions(self, values):
        """Set the weight directions from one 1-D array (layout of get_numpy_weights); None zeroes them."""
        if not self.network_weights:
            return
        directions = self.get_network_weight_directions()
        if values is None:
            for direction in directions:
                direction.assign(0)
            return
        values = np.asarray(values, dtype=float).reshape(-1)
        if values.size != self.weights_size:
            raise ValueError("got " + str(values.size) + " weight direction values, the model has " + str(self.weights_size))
        from .ml.weights import set_weights
        offset = 0
        for direction in directions:
            size = _real_size(direction)
            set_weights(direction, values[offset:offset + size])
            offset += size

    def get_parameter_size(self):
        """Return the length of the parameter vector: scalar coefficients plus network weights."""
        return self.coeff_size + self.weights_size

    def get_parameter_bounds(self):
        """Return (lb, ub) for the parameter vector; network weights are unbounded."""
        lb, ub = self.get_coeff_bounds()
        return (np.concatenate([lb, np.full(self.weights_size, -np.inf)]),
                np.concatenate([ub, np.full(self.weights_size, np.inf)]))

    def get_parameter_scaling_factors(self):
        """Return scaling factors for the parameter vector; network weights use 1."""
        return np.concatenate([self.get_coeff_scaling_factors(), np.ones(self.weights_size)])

#FIGURE OUT SOMETHING BETTER HERE...
    def get_ic_bounds(self):
        """Return initial-condition bounds for PDE-constrained optimization.

        Returns:
            ``None`` (not yet implemented; a future version will return
            ``scipy.optimize.Bounds`` objects).
        """
        return None
        #SOMETHING LIKE THIS, WITH LB/RB AS DENSE ARRAYS!
        #sp.optimize.Bounds(lb=-inf,rb=inf,keep_feasible=True)

#This is basically going to be LP brackets (or CF, etc.) with prescribed u or F
#instead of diagnostic
#can basically do it as a modified Hamiltonian, actually!!!
#although maybe interaction with q for CF is a little tricky?
# class AdvectionDynamics(Dynamics):
#     def __init__(self, mesh, spaces, initcond, vars, statistics, diagnostics, logger):
#         self.mesh = mesh
#         self.spaces = spaces
#         self.variableset = vars
#         self.diagnostics = diagnostics
#         self.statistics = statistics
#         self.logger = logger
#         self.initcond = initcond
#
#         self.advected_quantities = parameters['advected_quantities']
#         self.form_degrees = parameters['form_degrees'] #0,1,2,3 in 3D, 0,1,2 in 2D (MAYBE NEED TO DISTINGUISH 1-FORMS AND N-1 FORMS HERE?)
#         self.form_bundle = parameters['form_bundles'] #S, VV, CV
#         self.advection_type = parameters['advection_type'] #'CF' 'LP' 'CF-H1'
# #ALSO ADD IN VARIOUS CHOICES OF SPLIT FORM, UPWINDING, ETC.
# #basically here we want to be able to test a large variety of advection choices for different types of initial conditions, ex. gaussian and square, probably the slotted cylinder, etc.
#
# #WITH THESE WE CAN BASICALLY BUILD ALL THE POISSON BRACKETS
# #For Euler-Maxwell there are coupling terms that also need to be added, they are just various interior products though!
#         self.total_dens_func = self.variableset.get_total_density_expr()
#
#     def get_dfdx_aux_var_list(self, terms='all'):
#         if self.advection_type in ['CF', 'CF-H1']:
#             return ['F',]
#         elif self.advection_type == 'LP':
#             return ['u', ]
#
#
#     def get_dfdx_aux_vars(self, terms='all'):
#         if self.advection_type == 'CF':
#             return {'F' : Function(self.spaces.Hdiv, name='F')}
#         elif self.advection_type == 'CF-H1':
#             return {'F' : Function(self.spaces.CGV, name='F')}
#         elif self.advection_type == 'LP':
#             return {'u' : Function(self.spaces.DGV, name='u')}
#
#     def initialize(self, vars, t):
#         varexpr = SOMETHING
#         t.assign(SOMETHING)
#         self.variableset.initialize(varexpr, vars)
#
# #FIX THIS
# #THIS IS A GREAT WAY TO TEST t dependence!
#     def compute_dfdx_expressions(self, x, t, terms='all'):
#         if self.advection_type in ['CF', 'CF-H1']:
#             Fexpr = SOMETHING
#             return {'F' : Fexpr}
#         elif self.advection_type == 'LP':
#             uexrp = SOMETHING
#             return {'u' : uexrp}
#
#     def rhs(self, qvars, dfdx_vars, xhats, t, terms='all'):
#         rhs = 0.0
#         if self.advection_type == 'CF':
#             total_dens = self.total_dens_func(qvars)
#             for quantity, bundle, degree in zip(self.advected_quantities, self.form_bundles, self.form_degrees):
#                 if bundle == 'S':
#                     rhs = rhs + SVLieDerivative(degree, dim, dfdx_vars['F'] / total_dens, qvars[quantity], xhats[quantity])
#                 elif bundle == 'VV':
#                     rhs = rhs + VVLieDerivative(degree, dim, dfdx_vars['F'] / total_dens, qvars[quantity], xhats[quantity])
#                 elif bundle == 'LP':
#                     rhs = rhs + VVLieDerivative(degree, dim, dfdx_vars['F'] / total_dens, qvars[quantity], xhats[quantity])
#         elif self.advection_type == 'CF-H1':
# #FIX THIS- ALL THESE LIE DERIVATIVES ARE GOING TO BE DIFFERENT...
# #ALSO HERE WE HAVE SPLIT FORM VS NON SPLIT FORM CHOICE
#             pass
#         elif self.advection_type == 'LP':
#             for quantity, bundle, degree in zip(self.advected_quantities, self.form_bundles, self.form_degrees):
#                 if bundle == 'S':
#                     rhs = rhs + SVLieDerivative(degree, dim, dfdx_vars['u'], qvars[quantity], xhats[quantity])
#                 elif bundle == 'VV':
#                     rhs = rhs + VVLieDerivative(degree, dim, dfdx_vars['u'], qvars[quantity], xhats[quantity])
#                 elif bundle == 'LP':
#                     rhs = rhs + VVLieDerivative(degree, dim, dfdx_vars['u'], qvars[quantity], xhats[quantity])
#         return rhs
#
#
# #FIX THISTHESE ARE ALL GOING TO BE DIFFERENT...
# #Might actually just be rhs? UNCLEAR!
#     def linear_rhs(self, const_state, xstar, xhats, t, terms='all'):
#         if self.advection_type == 'CF':
#             return 0.0
#         elif self.advection_type == 'LP':
#             return 0.0




class AdvDensCF_H1_Dynamics(Dynamics):
    """H1 (CG velocity) curl-form dynamics for advected densities.

    Implements the curl-form formulation for advected-density shallow-water models
    using continuous-Galerkin velocity ``v`` (the H1 formulation).  The momentum
    equation uses a vorticity-flux term assembled directly from the Hamiltonian
    functional derivatives (no Poisson bracket object), and each density is
    advected in weak divergence form, plain or split.
    The active densities (``h``, ``S``) and the passive CG tracers
    (``model.tracer_names``) are all transported by the mass flux ``F``; only the
    active densities enter the momentum equation. DG tracers are transported by
    the ``dg1limiter`` forcing term.

    Structure: the density and momentum equations use one form T(u, a, b), linear in u and b, with (F, test function) and
    (velocity test function, B_a) (``_density_form``), and F and the B_a are the discrete energy derivatives: ``F = P(h v)``
    and ``B_h = P(|v|^2/2 + S/2)`` are aux variables of ``'model'`` (diagonal solves with ``lump_mass``), and ``B_S = h/2 + b``
    lies in the S space. So the semi-discrete energy is conserved for any quadrature, and so is the total of every density.

    Auxiliary variables are collected from the ``forcing_terms`` list (the metric terms
    share the entropy derivatives, which then exist once); the
    projected derivatives ``F`` and ``B_h`` come first. A learned Hamiltonian adds the CG
    projections of its learned parts, ``dB_h`` and ``dB_S`` (``hamiltonian.h1_derivatives``,
    plan ``metriplectic-moist-tswe-plan.md`` section 8.2), as aux variables of ``'model'``;
    the moist physics terms read ``dB_S`` too.

    On a sphere immersed in 3D ``v`` has three Cartesian components. The mass solves keep it tangential at the nodes (dimswe.tangency), and in
    the forms ``v``, ``F`` and the velocity test function enter as their tangential parts at every point. Both arguments of T are replaced
    alike, so the energy argument is unchanged.

    ``linear_rhs`` raises ``NotImplementedError``.

    Args:
        parameters: configuration dict; reads ``mesh.dim`` and
            ``spatial-discretization.use_split_form`` (one bool per active density and
            CG tracer; a missing entry raises ``ValueError``).
        mesh: Firedrake ``Mesh`` object.
        spaces: Firedrake spaces object.
        vars: variable-set object providing the active density names, variable
            list, and ``get_total_density_expr``.
        hamiltonian: a ``ThermalShallowWater_Hamiltonian_CF`` instance used to
            compute ``F``, ``B_h``, and ``B_S`` via ``compute_raw_dfdx_expressions``.
        forcing_terms: list of ``ForcingBase`` instances (e.g. ``Hyperviscosity``).
        logger: logging object with an ``output(message, level)`` method.
        boundary: the dimswe.metriplectic_bcs.H1Boundary of a non-periodic box, or None. Walls need no terms here; open faces add
            the terms of ``_boundary_terms``.
    """

    def __init__(self, parameters, mesh, spaces, vars, hamiltonian, forcing_terms, logger, thermodynamics=None, boundary=None):
        self.mesh = mesh
        self.spaces = spaces
        self.variableset = vars
        self.hamiltonian = hamiltonian
        self.logger = logger
        self.forcing_terms = forcing_terms
        # the thermodynamics of the thermal shallow-water model (dimswe.moist_thermodynamics), or None
        self.thermodynamics = thermodynamics


        self.density_names = self.variableset.active_density_names
        # Passive CG tracers (model.tracer_names), transported by the model's own rhs; the DG
        # tracers are transported by the dg1limiter forcing term instead.
        self.cg_tracer_names = list(getattr(self.variableset, 'cg_inactive_density_names', []))
        self.dim = parameters['mesh']['dim']
        self.total_density_func = self.variableset.get_total_density_expr
        self.use_split_form = parameters['spatial-discretization']['use_split_form']
        if isinstance(self.use_split_form, bool):
            # one value for every density
            self.use_split_form = dict.fromkeys(self.density_names + self.cg_tracer_names, self.use_split_form)
        check_no_u_form(parameters)
        missing = [name for name in self.density_names + self.cg_tracer_names
                   if name not in (self.use_split_form or {})]
        if missing:
            raise ValueError("spatial-discretization.use_split_form needs an entry (true or false) for "
                             "every CG density of advdens-cf-h1; missing: " + str(missing))

        # open faces: the data and the upwinding of the boundary terms, as in the brackets of CF and LP
        self.boundary = boundary if boundary is not None and boundary.has_data_faces else None
        if self.boundary is not None:
            self.density_switch = shallow_water_upwind_switch(parameters, 'alpha_density')
            self.velocity_switch = shallow_water_upwind_switch(parameters, 'alpha_velocity')
            if self.velocity_switch.kind == 'llf':
                raise ValueError("spatial-discretization.upwind_switch: llf is a flux for densities, but open faces upwind the velocity too")

        # trainable parameters: Hamiltonian, thermodynamics, then the forcing terms in config order
        self._collect_parameters([self.hamiltonian, self.thermodynamics] + list(self.forcing_terms))

        self.on_surface = spaces is not None and is_surface_mesh(spaces.mesh)
        self.xspacelist = []
        self.xvarlist = []
        self.auxspacelist = []
        self.auxvarlist = []

        self.xvarlist += self.variableset.get_varlist()
        self.xspacelist += self.variableset.get_spacelist()
        # the discrete energy derivatives of the model's own terms (B_S needs no projection)
        self.derivative_names = ['F', 'B_h']
        if spaces is not None:
            self.auxvarlist += self.derivative_names
            self.auxspacelist += [spaces.CGV, spaces.CG]
            self.auxvarlist += self.ratio_aux_names()
            self.auxspacelist += [spaces.CG for name in self.ratio_aux_names()]
        # the learned Hamiltonian's projected learned parts dB_h, dB_S (None for the analytic one)
        self.hamiltonian_derivatives = getattr(self.hamiltonian, 'h1_derivatives', None)
        if self.hamiltonian_derivatives is not None:
            self.auxvarlist += self.hamiltonian_derivatives.get_aux_vars_list()
            self.auxspacelist += self.hamiltonian_derivatives.get_spacelist()
        for term in self.forcing_terms:
            shared = getattr(term, 'shared_aux_names', list)()
            for name, space in zip(term.get_aux_vars_list(), term.get_spacelist(), strict=True):
                if name not in self.auxvarlist:
                    self.auxvarlist.append(name)
                    self.auxspacelist.append(space)
                elif name not in shared:
                    # only the metric terms share aux (the entropy derivatives, with one equation in each of them)
                    raise ValueError("the forcing terms define the aux variable " + name + " twice")

        self.fullspacelist = self.xspacelist + self.auxspacelist
        self.fullvarlist = self.xvarlist + self.auxvarlist

        self.has_aux = not (len(self.auxspacelist) == 0)
        self.has_coeff = not (len(self.coeffspacelist) == 0)

        # the positivity limiter applied once to the projected DG tracers (initialize, and the ic-params map)
        self.initial_state_limiter = None
        if not spaces is None:
            from .positivity_limiter import InitialStateLimiter, density_degree, make_bound, shallow_water_limiter
            config, limited = shallow_water_limiter(parameters, self.variableset.dg_inactive_density_names)
            self.limiter_config, self.limited = config, limited
            if limited and config.initial_condition:
                varlist, spacelist = self.variableset.get_varlist(), self.variableset.get_spacelist()
                limited_spaces = {name: spacelist[varlist.index(name)] for name in limited}
                bounds = {name: make_bound(spaces, density_degree(limited_spaces[name]), name, config, suffix='_ic')
                          for name in limited}
                self.initial_state_limiter = InitialStateLimiter(bounds, limited_spaces, spaces.dx)

        if not spaces is None:
            self.coriolis = Function(spaces.CG, name='coriolis')
            self.bottom_topography = Function(spaces.CG, name='topo')
            #dimension = self.spaces.CG.V.mesh().geometric_dimension()

            self.dx = spaces.dx

            self.xspace = MixedFunctionSpace(self.xspacelist)
            self.x_size = self.xspace.dim()
            if self.has_coeff:
                self.coeffspace = MixedFunctionSpace(self.coeffspacelist)
                self.coeff_size = self.coeffspace.dim()
            else:
                self.coeffspace = None
                self.coeff_size = 0
            if self.has_aux:
                self.auxspace = MixedFunctionSpace(self.auxspacelist)
                self.aux_size = self.auxspace.dim()
            else:
                self.auxspace = None
                self.aux_size = 0
            self.fullspace = MixedFunctionSpace(self.fullspacelist)
            self.fullsize = self.fullspace.dim()

    def initialize(self, x, varexpr):
        """Initialize all state variables, forcing terms, coriolis, and bottom topography.

        Args:
            x: dict of Firedrake Functions for the state variables, passed to
                ``variableset.initialize``.
            varexpr: dict of UFL expressions; reads ``'coriolis'`` and
                ``'bottom_topography'`` directly, and passes everything to
                ``variableset.initialize`` and each forcing term's ``initialize``.

        With limited DG tracers and ``positivity_limiter.initial_condition`` (the default) the limiter is
        applied to them once after the projection (InitialStateLimiter).
        """
        # an initial condition may supply S or the entropy density Eta (H1 is buoyancy form: S is prognostic)
        varexpr = complete_model_thermo_expressions(varexpr, self.thermodynamics, self.variableset)
        self.variableset.initialize(varexpr, x)
        warn_small_densities(self.limiter_config, self.limited, x)
        if self.initial_state_limiter is not None:
            self.initial_state_limiter.apply(x)
        # the Hamiltonian's bottom topography (in H and B_S); it used to be left at zero
        self.hamiltonian.initialize(varexpr)
        for term in self.forcing_terms:
            term.initialize(varexpr)
        self.coriolis.interpolate(varexpr['coriolis'])
        self.bottom_topography.interpolate(varexpr['bottom_topography'])



    def get_aux_var_list(self, terms='all'):
        """Return the auxiliary variable names of the selected terms.

        ``'model'`` selects ``F``, ``B_h`` and the learned Hamiltonian's ``dB_h``, ``dB_S``; a forcing term its own aux and the
        Hamiltonian aux it reads (``hamiltonian_aux_names``: ``dB_S`` for the moist physics with a learned energy).
        Names are listed once.

        Args:
            terms: ``'all'`` to collect from every term, or a list of term
                name strings to restrict the query.

        Returns:
            A flat list of auxiliary variable name strings.
        """
        names = []

        def add(new_names):
            for name in new_names:
                if name not in names:
                    names.append(name)

        if terms == 'all' or 'model' in terms:
            add(self.derivative_names)
            add(self.ratio_aux_names())
        provided = self.hamiltonian_derivatives.get_aux_vars_list() if self.hamiltonian_derivatives else []
        if self.hamiltonian_derivatives is not None and (terms == 'all' or 'model' in terms):
            add(provided)
        for term in self.forcing_terms:
            if terms == 'all' or term.name in terms:
                add(term.get_aux_vars_list())
                read = list(getattr(term, 'hamiltonian_aux_names', list)())
                missing = [name for name in read if name not in provided]
                if missing:
                    raise ValueError(term.name + " reads " + str(missing) + ", which the H1 Hamiltonian does not provide")
                add(read)
        return names


    def split_densities(self):
        """The CG densities whose transport uses the split form."""
        return [name for name in self.density_names + self.cg_tracer_names if self.use_split_form[name]]

    def ratio_aux_names(self):
        """The discrete ratios s_a = P(a/h) of the split densities on a sphere, where the cell means of the split form are made from them (dimswe.split_form).

        They depend on the state only, so they can be ordinary aux variables, the level below those means. On flat meshes they are dependent ones.
        """
        return [ratio_name(name) for name in self.split_densities()] if self.on_surface else []

    def corrected_densities(self, terms='all'):
        """The CG densities whose split terms lose their cell means: on a sphere, with the term ``'model'`` (dimswe.split_form)."""
        return self.split_densities() if self.on_surface and (terms == 'all' or 'model' in terms) else []

    def _dependent_aux_owners(self, terms):
        """The selected forcing terms with dependent aux variables (``dg1limiter`` with split DG tracers on a sphere)."""
        return [term for term in self.forcing_terms
                if (terms == 'all' or term.name in terms) and getattr(term, 'get_dependent_aux', list)()]

    def get_dependent_aux(self, terms='all'):
        """[(name, space)] of the discrete ratios of the split densities (flat meshes) or of the cellwise constant fields that keep the mass exact
        in split form (spheres), and those of the terms."""
        flat_split = [] if self.on_surface or not (terms == 'all' or 'model' in terms) else self.split_densities()
        fields = [(ratio_name(name), self.spaces.CG) for name in flat_split]
        for name in self.corrected_densities(terms):
            fields += cell_mean_fields(self.spaces, name, 'B_' + name if name in self.density_names else None)
        return fields + super().get_dependent_aux(terms)

    def compute_dependent_aux_expressions(self, x, t, coeff, hats, terms='all'):
        """The equations of get_dependent_aux."""
        expressions = super().compute_dependent_aux_expressions(x, t, coeff, hats, terms)
        if not self.on_surface and (terms == 'all' or 'model' in terms):
            for name in self.split_densities():
                expressions[ratio_name(name)] = ratio_expressions(name, x[name], self.total_density_func(x), x, hats, self.dx)
        names = self.corrected_densities(terms)
        if names:
            potentials, F = self._potentials(x, t, coeff), tangential(x['F'])
            for name in names:
                active = name in self.density_names
                expressions.update(cell_mean_expressions(name, lambda phi, name=name: self._density_form(name, F, phi, x), x, hats, self.dx,
                                                         'B_' + name if active else None, potentials[name] if active else None))
        return expressions

    def _potentials(self, xvars, t, coeff):
        """{density: B_a} of the active densities: the projected B_h (and dB_h of a learned Hamiltonian), and the pointwise B_S."""
        # the raw derivatives without the projected B_h: only B_S is read
        raw = {}
        self.hamiltonian.compute_raw_dfdx_expressions(xvars, t, coeff, raw)
        return {'h': xvars['B_h'] if self.hamiltonian_derivatives is None else xvars['B_h'] + xvars['dB_h'], 'S': raw['B_S']}

    def compute_aux_expressions(self, x, t, coeff, xhats, terms='all'):
        """Collect the auxiliary-variable weak-form pairs of the selected terms: F and B_h (``'model'``), the learned
        projections, and those of the forcing terms.

        Args:
            x: dict of current state variables.
            t: current time (a Firedrake ``Constant``).
            coeff: dict of coefficient functions.
            xhats: dict of test functions.
            terms: ``'all'`` or a list of forcing term name strings.

        Returns:
            A dict mapping auxiliary variable names to ``[lhs_form, rhs_form]`` pairs.
        """
        expressions = {}
        if terms == 'all' or 'model' in terms:
            # the pointwise parts are projected; the learned parts of B_h and B_S are projections already (dB_h, dB_S)
            pointwise = {**x, 'dB_h': 0., 'dB_S': 0.}
            raw = {}
            self.hamiltonian.compute_raw_dfdx_expressions(pointwise, t, coeff, raw)
            for name in self.derivative_names:
                expressions[name] = [inner(xhats[name], x[name]) * self.dx, inner(xhats[name], raw[name]) * self.dx]
            for name in self.split_densities() if self.on_surface else []:
                expressions[ratio_name(name)] = ratio_expressions(name, x[name], self.total_density_func(x), x, xhats, self.dx)
        for term in self.forcing_terms:
            if terms == 'all' or term.name in terms:
                term.compute_aux_expressions(x, t, coeff, xhats, expressions)
        # the learned Hamiltonian's projections that the selection needs (get_aux_var_list)
        missing = [name for name in self.get_aux_var_list(terms) if name not in expressions]
        if missing and self.hamiltonian_derivatives is None:
            raise ValueError("no equation for the aux variables " + str(missing))
        if missing:
            projections = {}
            self.hamiltonian_derivatives.compute_dfdx_expressions(x, t, coeff, xhats, projections)
            for name in missing:
                expressions[name] = projections[name]
        return expressions




    def _rhs(self, xvars, t, coeff, xhats):
        """Assemble the core H1 curl-form model RHS (without forcing terms).

        Computes the vorticity/rotation flux term for the velocity equation and the
        advection terms of the active densities and of the passive CG tracers (the
        latter without a momentum term).  For 1-D and 3-D meshes this raises
        ``NotImplementedError``.  Uses the aux variables ``F`` and ``B_h`` (the projected energy
        derivatives, and ``dB_h`` of a learned Hamiltonian) and the pointwise ``B_S``, which lies in the S space.

        Args:
            xvars: dict of state UFL functions; reads ``'v'``, the density fields,
                and quantities needed by ``total_density_func``.
            t: current time (a Firedrake ``Constant``).
            coeff: dict of coefficient functions.
            xhats: dict of test functions keyed like ``xvars``.

        Returns:
            A UFL form for the H1 model contribution to the evolution equations.
        """

        # tangential parts on a sphere, the fields themselves on a flat mesh
        v, vtest, F = tangential(xvars['v']), tangential(xhats['v']), tangential(xvars['F'])
        total_dens = self.total_density_func(xvars)
        B = self._potentials(xvars, t, coeff)
        corrected = self.corrected_densities()

        if self.dim == 1:
            raise NotImplementedError
        elif self.dim == 2:
            rhs_expr = inner(vtest, self.coriolis / total_dens * _rot(F))*self.dx
            rhs_expr = rhs_expr + inner(vtest, surface_curl(v) / total_dens * _rot(F))*self.dx
        elif self.dim == 3:
            raise NotImplementedError

        # Active densities (h, S): transported by the mass flux F, and coupled back into the momentum equation by the same
        # form with their Bernoulli potentials B_a as the test function (the diamond terms), so the energy cancels
        for name in self.density_names:
            potential = B[name] - xvars[potential_mean_name('B_' + name)] if name in corrected else B[name]
            rhs_expr = rhs_expr + self._density_form(name, F, xhats[name], xvars) - self._density_form(name, vtest, potential, xvars)

        # Passive CG tracers (model.tracer_names): transported by the same mass flux F as the
        # active densities, but with no momentum term (they do not enter the Hamiltonian).
        # Using F (not v) makes the tracer equation the discrete continuity equation times the
        # mixing ratio a/h, so a tracer with a/h constant stays constant (consistency).
        for name in self.cg_tracer_names:
            rhs_expr = rhs_expr + self._density_form(name, F, xhats[name], xvars)

        # the cell means taken out of the split terms on a sphere, so that the totals are exact (dimswe.split_form)
        for name in corrected:
            rhs_expr = rhs_expr - inner(xhats[name], xvars[defect_name(name)]) * self.dx

        return rhs_expr if self.boundary is None else rhs_expr + self._boundary_terms(xvars, t, xhats)

    def _boundary_terms(self, xvars, t, xhats):
        """The terms of the open and the characteristic faces, with the data of the initial condition at time t.

        - Densities and CG tracers: the flux a_b g . n, with a_b upwinded between the interior value and the data
          (dimswe.transport_operators.boundary_transport_terms, as for the DG densities of CF and LP). On characteristic faces it is the
          velocity of the two waves that meet there. The momentum equation has no such term: on open faces its test functions have no normal component, and on
          characteristic faces the pressure term takes its place.
        - Velocity: the vorticity is that of the cells plus the jump from the upwinded boundary value v_b to v on the faces, so that
          the tangential velocity of the data enters where the flow does.
        """
        state = self.boundary.evaluate(xvars, t)
        v, n = xvars['v'], self.spaces.n
        form = FormType(self.dim, self.dim, 'S', 'curl-div')
        phi = interior_product_adjoint(xvars['F'], xhats['v'] / self.total_density_func(xvars), 2, self.dim, COVECTOR_COMPLEX)
        jump = exterior_upwind_trace(v, state.velocity, state.transport_velocity, n, self.velocity_switch) - v
        terms = exterior_facet_pairing(jump, phi, 1, self.dim, COVECTOR_COMPLEX, n) * state.measure
        for name in self.density_names + self.cg_tracer_names:
            terms = terms + boundary_transport_terms(form, state.trace(name), xvars[name], xhats[name], self.density_switch, n)
        pressure = state.pressure_term(xhats['v'], n)
        return terms if pressure is None else terms + pressure

    def _density_form(self, name, flux, b, xvars):
        """The weak form T(flux, a, b) of (b, div((a/h) flux)) for one CG density (docs/sphinx/theory/advdens_h1.md).

        It is linear in flux and in b: with (F, test function) it is the transport of the density, and with (velocity test
        function, B_a) minus its momentum term. All fields are continuous and flux . n = 0 on walls, so there are no facet
        terms. With b = 1 it vanishes: the total of a is conserved. With open faces the split form has the facet terms of the
        boundary, so that both forms leave the whole flux through them to _boundary_terms.

        - plain: -((a/h) flux, grad b), which gives the momentum term (vhat, (a/h) grad B_a);
        - split (``use_split_form[name]``): [(b, div(s flux)) - (s flux, grad b)] / 2 with the discrete ratio s = P(a/h)
          (dimswe.split_form). On a sphere the facet terms do not cancel, because the normals of two cells are not opposite, and are
          included. The quadrature of the divergence theorem is not exact in the curved cells, so b = 1 gives a small value; the callers
          take the cell means out (corrected_densities).

        Args:
            name: the density's name.
            flux: the mass flux F or the velocity test function (their tangential parts on a sphere).
            b: the density's test function or B_a.
            xvars: dict of the state and aux variables.
        """
        if self.use_split_form[name]:
            form = FormType(self.dim, self.dim, 'S', 'curl-div')
            facets = {} if immersed_domain(flux) is None else {'dS': self.spaces.dS, 'divergence': surface_divergence}
            if self.boundary is not None:
                facets['ds'] = self.spaces.ds
            return split_cell_terms(form, flux, xvars[ratio_name(name)], b, self.spaces.n, self.dx, **facets)
        return -inner(xvars[name] / self.total_density_func(xvars) * flux, grad(b)) * self.dx

    def rhs(self, xvars, t, coeff, xhats, terms='all'):
        """Assemble the full H1 dynamics RHS, including all selected forcing terms.

        Calls ``_rhs`` for the core model contribution, then accumulates ``term.rhs``
        for each selected forcing term.

        Args:
            xvars: dict of state UFL functions.
            t: current time (a Firedrake ``Constant``).
            coeff: dict of coefficient functions.
            xhats: dict of test functions.
            terms: ``'all'`` or a list of term name strings to include.

        Returns:
            A UFL form: the sum of the model and selected forcing contributions.
        """
        self.logger.output('computing rhs', 1)
        rhs = 0
        if terms == 'all' or 'model' in terms:
            rhs = rhs + self._rhs(xvars, t, coeff, xhats)
        for term in self.forcing_terms:
            if terms == 'all' or term.name in terms:
                rhs = rhs + term.rhs(xvars, t, coeff, xhats)
        return rhs

    def linear_rhs(self, const_state, xstar, xhats, terms='all'):
        """Not implemented: raises NotImplementedError.

        Args:
            const_state: linearization-point state dict.
            xstar: perturbation state dict.
            xhats: dict of test functions.
            terms: term filter (not used).
        """
        raise NotImplementedError


class MetriplecticDynamics(Dynamics):
    """Metriplectic dynamics assembling Poisson brackets, metric brackets, Hamiltonian, entropy, and forcings.

    This is the main dynamics class for the CF and LP formulations.  It holds:

    - ``poisson_brackets`` – list of ``PoissonBracket`` instances contributing the
      Hamiltonian (conservative) part of the RHS.
    - ``metric_brackets`` – list of ``BracketBase`` instances contributing the
      dissipative (entropy-producing) part.
    - ``hamiltonian`` – a ``FunctionalBase`` instance whose functional derivatives
      are computed as auxiliary variables before each RHS assembly.
    - ``entropy`` – a ``FunctionalBase`` instance (typically ``EmptyEntropy``);
      its derivatives are also auxiliary variables.
    - ``forcing_terms`` – list of ``ForcingBase`` instances for physics outside the
      geometric-mechanics framework.

    Auxiliary variables from all components are merged into a single mixed space.
    ``linear_rhs`` raises ``NotImplementedError``.

    Args:
        parameters: configuration dict; not used directly in ``__init__`` beyond
            coefficient/space setup.
        mesh: Firedrake ``Mesh`` object.
        spaces: Firedrake spaces object (or ``None`` during symbolic tracing).
        vars: variable-set object.
        poisson_brackets: list of ``PoissonBracket`` instances.
        metric_brackets: list of metric ``BracketBase`` instances.
        hamiltonian: Hamiltonian ``FunctionalBase`` instance.
        entropy: entropy ``FunctionalBase`` instance.
        forcing_terms: list of ``ForcingBase`` instances.
        logger: logging object with an ``output(message, level)`` method.
    """

    def __init__(self, parameters, mesh, spaces, vars, poisson_brackets, metric_brackets, hamiltonian, entropy, forcing_terms, logger,
                 thermodynamics=None):

        self.mesh = mesh
        self.spaces = spaces
        self.vars = vars
        self.poisson_brackets = poisson_brackets
        self.metric_brackets = metric_brackets
        self.hamiltonian = hamiltonian
        self.entropy = entropy
        self.logger = logger
        self.forcing_terms = forcing_terms
        self.well_balanced_init = well_balanced_init_enabled(parameters, default=True)
        # the thermodynamics of thermal shallow-water models (dimswe.moist_thermodynamics), or None
        self.thermodynamics = thermodynamics
        # the positivity limiter applied once to the projected limited densities (initialize, ic-params map),
        # with the bounds of the Poisson bracket that limits them
        self.initial_state_limiter = None
        bounds = {name: bound for bracket in poisson_brackets
                  for name, bound in getattr(bracket, 'initial_bounds', dict)().items()}
        if bounds and spaces is not None and poisson_brackets[0].limiter.initial_condition:
            from .positivity_limiter import InitialStateLimiter
            limited_spaces = {var.name: var.space(spaces) for var in vars.variables if var.name in bounds}
            self.initial_state_limiter = InitialStateLimiter(bounds, limited_spaces, spaces.dx)

        # trainable parameters: Hamiltonian, thermodynamics, entropy, the metric brackets (threewaymetric), then
        # the forcing terms in config order (the Poisson brackets own none)
        self._collect_parameters([self.hamiltonian, self.thermodynamics, self.entropy] + list(self.metric_brackets)
                                 + list(self.forcing_terms))

        self.xspacelist = []
        self.xvarlist = []
        self.auxspacelist = []
        self.auxvarlist = []

        self.xvarlist += self.vars.get_varlist()
        self.xspacelist += self.vars.get_spacelist()
        for term in self.forcing_terms:
            self.auxvarlist += term.get_aux_vars_list()
            self.auxspacelist += term.get_spacelist()
        for bracket in self.poisson_brackets:
            self.auxvarlist += bracket.get_aux_vars_list()
            self.auxspacelist += bracket.get_spacelist()
        for metric_bracket in self.metric_brackets:
            self.auxvarlist += metric_bracket.get_aux_vars_list()
            self.auxspacelist += metric_bracket.get_spacelist()
        self.auxvarlist += self.hamiltonian.get_aux_vars_list()
        self.auxspacelist += self.hamiltonian.get_spacelist()
        self.auxvarlist += self.entropy.get_aux_vars_list()
        self.auxspacelist += self.entropy.get_spacelist()

        self.fullspacelist = self.xspacelist + self.auxspacelist
        self.fullvarlist = self.xvarlist + self.auxvarlist

        self.has_aux = not (len(self.auxspacelist) == 0)
        self.has_coeff = not (len(self.coeffspacelist) == 0)

        if not spaces is None:

            self.xspace = MixedFunctionSpace(self.xspacelist)
            self.x_size = self.xspace.dim()
            if self.has_coeff:
                self.coeffspace = MixedFunctionSpace(self.coeffspacelist)
                self.coeff_size = self.coeffspace.dim()
            else:
                self.coeffspace = None
                self.coeff_size = 0
            if self.has_aux:
                self.auxspace = MixedFunctionSpace(self.auxspacelist)
                self.aux_size = self.auxspace.dim()
            else:
                self.auxspace = None
                self.aux_size = 0
            self.fullspace = MixedFunctionSpace(self.fullspacelist)
            self.fullsize = self.fullspace.dim()

    # The maximum wave speed of dt_type: cfl is model specific and is provided by the model
    # (dimswe.models.AdvDensModel for the shallow-water Hamiltonians), not by these generic
    # dynamics; the former placeholder here returned the speed of light.

    def uses_well_balanced_init(self):
        """True if the state is initialized well balanced (``spatial-discretization.well_balanced_init``).

        It applies to Hamiltonians with a bottom topography (``tswe``, ``mtswe``) whose variable set
        has the densities ``h`` and ``S``; other models are initialized as before.
        """
        varlist = self.vars.get_varlist()
        thermo = getattr(self.vars, 'entropy_name', 'S')
        return (self.well_balanced_init and hasattr(self.hamiltonian, 'bottom_topography')
                and 'h' in varlist and thermo in varlist)

    def initial_expressions(self, varexpr):
        """The expressions the state is projected from.

        First the thermodynamic densities are completed (``complete_thermo_expressions``: an initial
        condition may supply ``S``, ``Eta`` or both, and the prognostic one is computed when missing),
        then ``well_balanced_expressions`` is applied when enabled.

        The Hamiltonian's topography must be initialized first (``initialize`` does that), since
        the balanced depth refers to it. ``ParametricInitialCondition`` and the workflows'
        initial-state projections use the same expressions, so they match ``Model.initialize``.

        Args:
            varexpr: dict of initial-condition expressions.

        Returns:
            dict of expressions.
        """
        varexpr = complete_model_thermo_expressions(varexpr, self.thermodynamics, self.vars)
        if not self.uses_well_balanced_init():
            return varexpr
        if not getattr(self.hamiltonian, 'topography_initialized', False):
            raise RuntimeError("the well-balanced initial state refers to the model's discrete "
                               "topography: call Model.initialize first")
        return well_balanced_expressions(varexpr, self.hamiltonian.bottom_topography)

    def initial_projection_parameters(self, varexpr):
        """PETSc options per state variable for its initial projection: direct for h and the
        rescaled densities (S, Qv, Qc, Qr) when the initialization of varexpr is rebalanced (their
        balance must hold to round-off), and for the velocity when solid-body rotation has no friction (thermoviscousmetric on
        a sphere), which holds for the exact projection. Else none (the default solvers, as before).

        Args:
            varexpr: dict of initial-condition expressions (before ``initial_expressions``).
        """
        velocity = {self.vars.momentum.name: DIRECT_PROJECTION} if any(getattr(bracket, 'rotation_free', False) for bracket in self.metric_brackets) else {}
        if not (self.uses_well_balanced_init() and changes_with_balancing(varexpr)):
            return velocity
        varlist = self.vars.get_varlist()
        return velocity | {name: WELL_BALANCED_PROJECTION for name in ('h',) + WELL_BALANCED_DENSITIES if name in varlist}

    def initialize(self, x, varexpr):
        """Initialize the Hamiltonian, the variable set, all brackets, and all forcing terms.

        The Hamiltonian goes first: its bottom topography b is fixed model data, and the
        well-balanced initialization of h and S refers to the discrete b (``initial_expressions``,
        TODO-thermal-sw-initial-conditions.md §11).

        Args:
            x: dict of Firedrake Functions for the state variables.
            varexpr: dict of UFL initialization expressions passed to the Hamiltonian's
                ``initialize`` (bottom topography), ``vars.initialize`` (through
                ``initial_expressions``), each bracket's ``initialize``, and each forcing term's
                ``initialize``.

        With limited densities and ``positivity_limiter.initial_condition`` (the default) the limiter is
        applied to them once after the projection (InitialStateLimiter). The momentum of LP on a sphere follows from the velocity
        and the depth that results.
        """
        # the Hamiltonian's bottom topography (in H and B_S); it used to be left at zero
        self.hamiltonian.initialize(varexpr)
        self.vars.initialize(self.initial_expressions(varexpr), x,
                             solver_parameters=self.initial_projection_parameters(varexpr))
        for bracket in self.poisson_brackets:
            if getattr(bracket, 'limited', []):
                warn_small_densities(bracket.limiter, bracket.limited, x)
        if self.initial_state_limiter is not None:
            self.initial_state_limiter.apply(x)
        self.vars.initialize_momentum(varexpr, x)
        for bracket in self.poisson_brackets:
            bracket.initialize(varexpr)
        for metric_bracket in self.metric_brackets:
            metric_bracket.initialize(varexpr)
        for term in self.forcing_terms:
            term.initialize(varexpr)

    @staticmethod
    def _selected(term_name, terms):
        """True when a named term (a metric bracket or a forcing term) is selected by terms."""
        return terms == 'all' or term_name in terms

    def get_aux_var_list(self, terms='all'):
        """Return all auxiliary variable names for the selected terms.

        Terms are selected by name (plan section 6.3):

        - ``'model'``: the Poisson brackets' q aux and the Hamiltonian's derivatives;
        - a metric bracket (``threewaymetric``): its own aux, the Hamiltonian and entropy derivatives it reads
          (``hamiltonian_aux_names``, ``entropy_aux_names``); metric brackets are not part of ``'model'``;
        - a forcing term: its own aux and the Hamiltonian derivatives it reads (``B_S`` for threewayphysics).

        ``'all'`` selects everything. Names are listed once.

        Args:
            terms: ``'all'`` or a list of term name strings.

        Returns:
            A flat list of auxiliary variable name strings.
        """
        names = []

        def add(new_names):
            for name in new_names:
                if name not in names:
                    names.append(name)

        if terms == 'all' or 'model' in terms:
            for bracket in self.poisson_brackets:
                add(bracket.get_aux_vars_list())
            add(self.hamiltonian.get_aux_vars_list())
        for bracket in self.metric_brackets:
            if self._selected(bracket.name, terms):
                add(bracket.get_aux_vars_list())
                add(self._read_aux(bracket, 'hamiltonian_aux_names', self.hamiltonian))
                add(self._read_aux(bracket, 'entropy_aux_names', self.entropy))
        for term in self.forcing_terms:
            if self._selected(term.name, terms):
                add(term.get_aux_vars_list())
                add(self._read_aux(term, 'hamiltonian_aux_names', self.hamiltonian))
        if terms == 'all':
            # every aux variable of the model (an entropy whose aux no selected term reads included)
            add(self.entropy.get_aux_vars_list())
        return names

    def _dependent_aux_owners(self, terms):
        """The selected brackets with dependent aux variables: Poisson brackets with 'model' (split form, U forms of CF), metric brackets by
        their name (viscosity with ``velocity: U``), and forcing terms."""
        brackets = list(self.poisson_brackets) if terms == 'all' or 'model' in terms else []
        brackets += [bracket for bracket in list(self.metric_brackets) + list(self.forcing_terms)
                     if self._selected(getattr(bracket, 'name', None), terms)]
        return [bracket for bracket in brackets if getattr(bracket, 'get_dependent_aux', list)()]

    def _step_field_terms(self, terms):
        """The selected brackets and terms that have step fields (dimswe.timestepping.StepFields)."""
        selected = list(self.poisson_brackets) if terms == 'all' or 'model' in terms else []
        selected += [term for term in list(self.metric_brackets) + list(self.forcing_terms)
                     if self._selected(getattr(term, 'name', None), terms)]
        return [term for term in selected if getattr(term, 'step_field_levels', list)()]

    def get_step_field_levels(self, terms='all'):
        """The step fields of the selected terms, level by level (a list of lists of names)."""
        levels = []
        for term in self._step_field_terms(terms):
            for k, names in enumerate(term.step_field_levels()):
                if k == len(levels):
                    levels.append([])
                levels[k] += names
        return levels

    def compute_step_field_expressions(self, level, x, t, coeff, hats, terms='all'):
        """{name: right-hand side form} of one level of the selected terms' step fields.

        Args:
            level: the level's index.
            x: the state at the start of the step, with the step fields of the lower levels.
            t: current time.
            coeff: dict of coefficient functions.
            hats: {name: test function} of this level.
            terms: 'all' or a list of term names.
        """
        expressions = {}
        for term in self._step_field_terms(terms):
            if level < len(term.step_field_levels()):
                expressions.update(term.step_field_expressions(level, x, t, coeff, hats))
        return expressions

    @staticmethod
    def _read_aux(term, method, functional):
        """The aux names a term reads from a functional (checked against the functional's aux)."""
        names = list(getattr(term, method, list)())
        provided = functional.get_aux_vars_list()
        for name in names:
            if name not in provided:
                raise ValueError(term.name + " reads " + name + ", which " + type(functional).__name__
                                 + " does not provide")
        return names

    def compute_aux_expressions(self, x, t, coeff, xhats, terms='all'):
        """Collect the auxiliary-variable weak-form pairs of the selected terms (see get_aux_var_list).

        The Poisson brackets' and the selected metric brackets' q expressions, the selected forcing terms'
        own expressions, and the Hamiltonian and entropy projections of every derivative the selected terms
        read.

        Args:
            x: dict of current state variables.
            t: current time (a Firedrake ``Constant``).
            coeff: dict of coefficient functions.
            xhats: dict of test functions.
            terms: ``'all'`` or a list of term name strings.

        Returns:
            A dict mapping auxiliary variable names to ``[lhs_form, rhs_form]`` pairs.
        """
        expressions = {}
        if terms == 'all' or 'model' in terms:
            for bracket in self.poisson_brackets:
                bracket.compute_q_expressions(x, t, coeff, xhats, expressions)
        for bracket in self.metric_brackets:
            if self._selected(bracket.name, terms):
                bracket.compute_q_expressions(x, t, coeff, xhats, expressions)
        for term in self.forcing_terms:
            if self._selected(term.name, terms):
                term.compute_aux_expressions(x, t, coeff, xhats, expressions)
        missing = [name for name in self.get_aux_var_list(terms) if name not in expressions]
        functionals = {}
        for name in missing:
            for functional in (self.hamiltonian, self.entropy):
                if name in functional.get_aux_vars_list():
                    if id(functional) not in functionals:
                        functionals[id(functional)] = {}
                        functional.compute_dfdx_expressions(x, t, coeff, xhats, functionals[id(functional)])
                    expressions[name] = functionals[id(functional)][name]
                    break
            else:
                raise ValueError("no equation for the aux variable " + name)
        return expressions

    def get_q_aux_var_list(self):
        """Return auxiliary variable names owned by the Poisson and metric brackets.

        Returns:
            A flat list of name strings from all Poisson and metric bracket
            ``get_aux_vars_list()`` calls (e.g. ``['q']`` for the CF bracket).
        """
        q_aux_var_list = []
        for bracket in self.poisson_brackets:
            q_aux_var_list = q_aux_var_list + bracket.get_aux_vars_list()
        for metric_bracket in self.metric_brackets:
            q_aux_var_list = q_aux_var_list + metric_bracket.get_aux_vars_list()
        return q_aux_var_list

    def get_dfdx_aux_var_list(self):
        """Return auxiliary variable names owned by the Hamiltonian and entropy.

        Returns:
            A flat list of name strings from the Hamiltonian's and entropy's
            ``get_aux_vars_list()`` calls (e.g. ``['u', 'B_h', 'B_S']`` for the
            LP Hamiltonian).
        """
        dfdx_aux_var_list = []
        dfdx_aux_var_list = dfdx_aux_var_list + self.hamiltonian.get_aux_vars_list()
        dfdx_aux_var_list = dfdx_aux_var_list + self.entropy.get_aux_vars_list()
        return dfdx_aux_var_list

    def compute_dfdx_expressions(self, x, t, coeff, xhats, expressions):
        """Compute functional-derivative auxiliary expressions for the Hamiltonian and entropy.

        Args:
            x: dict of current state variables.
            t: current time (a Firedrake ``Constant``).
            coeff: dict of coefficient functions.
            xhats: dict of test functions.
            expressions: dict updated in-place with ``[lhs_form, rhs_form]`` pairs.
        """
        self.hamiltonian.compute_dfdx_expressions(x, t, coeff, xhats, expressions)
        self.entropy.compute_dfdx_expressions(x, t, coeff, xhats, expressions)

    def compute_q_expressions(self, x, t, coeff, xhats, expressions):
        """Compute auxiliary expressions for all Poisson and metric bracket auxiliary variables.

        Delegates to ``bracket.compute_q_expressions`` for each bracket in
        ``poisson_brackets`` and ``metric_brackets``.

        Args:
            x: dict of current state variables.
            t: current time (a Firedrake ``Constant``).
            coeff: dict of coefficient functions.
            xhats: dict of test functions.
            expressions: dict updated in-place with ``[lhs_form, rhs_form]`` pairs.
        """
        for bracket in self.poisson_brackets:
            bracket.compute_q_expressions(x, t, coeff, xhats, expressions)
        for metric_bracket in self.metric_brackets:
            metric_bracket.compute_q_expressions(x, t, coeff, xhats, expressions)

#MIGHT NEED SOME GENERALIZATION FOR HIGHER ORDER EC INTEGRATORS?

    def rhs(self, xvars, t, coeff, xhats, terms='all'):
        """Assemble the full metriplectic RHS, including brackets and forcing terms.

        Sums contributions from all selected Poisson brackets, metric brackets, and
        forcing terms.  The functional-derivative auxiliary variables (``u``, ``B_h``,
        etc.) must already have been solved for before this method is called.

        Args:
            xvars: dict of state and auxiliary UFL functions.
            t: current time (a Firedrake ``Constant``).
            coeff: dict of coefficient functions.
            xhats: dict of test functions.
            terms: ``'all'`` or a list of term name strings.

        Returns:
            A UFL form: the sum of all selected bracket and forcing contributions.
        """
        self.logger.output('computing rhs', 1)
        rhs = 0
        if terms == 'all' or 'model' in terms:
            for bracket in self.poisson_brackets:
                rhs = rhs + bracket.rhs(xvars, t, coeff, xhats)
        # metric brackets are selected by their name (threewaymetric), not by 'model'
        for metric_bracket in self.metric_brackets:
            if self._selected(getattr(metric_bracket, 'name', None), terms):
                rhs = rhs + metric_bracket.rhs(xvars, t, coeff, xhats)
        for term in self.forcing_terms:
            if terms == 'all' or term.name in terms:
                rhs = rhs + term.rhs(xvars, t, coeff, xhats)
        return rhs

#FIX THIS
    def linear_rhs(self, const_state, xstar, xhats, terms='all'):
        """Not implemented: raises NotImplementedError.

        Args:
            const_state: linearization-point state dict.
            xstar: perturbation state dict.
            xhats: dict of test functions.
            terms: term filter (not used).
        """
        raise NotImplementedError
#         self.logger.output('computing linear rhs', 1)
#         linear_rhs = 0
#         if terms == 'all' or 'model' in terms:
#             dfdx_linear_vars = {}
#             self.hamiltonian.compute_dfdx_linear(const_state, xstar, dfdx_linear_vars)
#             self.entropy.compute_dfdx_linear(const_state, xstar, dfdx_linear_vars)
#             for bracket in self.poisson_brackets:
#                 linear_rhs = linear_rhs + bracket.linear_rhs(const_state, dfdx_linear_vars, xhats)
#             for metric_bracket in self.metric_brackets:
#                 linear_rhs = linear_rhs + metric_bracket.linear_rhs(const_state, dfdx_linear_vars, xhats)
# #NOT SURE EXACTLY HOW TO HANDLE THIS YET
#         for term in self.forcing_terms:
#             if terms == 'all' or term.name in terms:
#                 linear_rhs = linear_rhs + term.linear_rhs(const_state, xstar, xhats)
#         self.logger.output('computed linear rhs', 1)
#         return linear_rhs


def well_balanced_init_enabled(parameters, default):
    """Read ``spatial-discretization.well_balanced_init`` (a bool; ``null`` or absent = default).

    Args:
        parameters: the cfg dict.
        default: the model's default (true for the CF and LP models).

    Returns:
        bool.

    Raises:
        ValueError: the value is not a bool or null.
    """
    value = ((parameters or {}).get("spatial-discretization") or {}).get("well_balanced_init")
    if value is None:
        return default
    if not isinstance(value, bool):
        raise ValueError("spatial-discretization.well_balanced_init must be true, false or null, got " + repr(value))
    return value

