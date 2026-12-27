"""Running costs: loss terms evaluated in every step at the state that one LieSplit stage receives.

The losses of dimswe.optimize_common compare states with data at a few steps. A ``RunningCost`` adds::

    1/N sum_k ½ sum_i strength_i ∫ density_i(y_k, theta) dx / |Omega|

over the N times that the stage of one forcing term starts, where ``y_k`` is the state it starts from and ``theta`` the network
weights. The penalties of black-box moist physics along the model's own trajectory are of this kind
(workflows/penalties.py).

Adjoint. ``y_k`` is a state between the substeps of a time step, so ``LieSplittingIntegrator`` evaluates the cost. In the
reverse sweep, once the stage's own adjoint step has given lambda at ``y_k``, the cost adds ``M^{-1} ∂c/∂y`` to lambda and
``∂c/∂theta`` to the gradient. The densities are UFL expressions that may contain the learned pointwise operators
(dimswe.ml.pointwise_operator), so the state derivative is a UFL derivative, and the weight derivative a JAX
vector-Jacobian product. There are no second derivatives: Hessian-vector products are refused with an active cost.
"""

import numpy as np
from firedrake import Constant, Function, FunctionSpace, MixedFunctionSpace, TestFunctions, assemble, derivative, inner

from .assembly import PersistentAssembler, shared_mass_solver
from .numpy_helpers import set_mixed_function_from_flattened_array
from .profiling import region

#: the direct mass solve that the observation sources of the adjoint use as well (dimswe.optimize_common)
MASS_SOLVER_PARAMETERS = {'ksp_type': 'preonly', 'pc_type': 'lu'}


class RunningCost:
    """A cost of the state before one forcing term's stage and of the network weights.

    Args:
        model: the model that is integrated.
        term: name of the forcing term whose LieSplit stage the cost belongs to.
        densities: function of ``{variable: UFL expression}`` returning ``{name: scalar UFL density}``. The densities may
            depend on the network weights through the learned operators only, and must not depend on coefficients that are
            optimized: there is no gradient for these.
        strengths: ``{name: factor}``; densities without one are only measured.
        measure: UFL measure of the integrals.

    Attributes:
        names: the names of the densities.
        active: False if all strengths are 0. The cost then only measures.
        accumulating: True between start() and stop(), when the forward steps add to the means.
    """

    def __init__(self, model, term, densities, strengths, measure):
        """Build the forms; solvers and kernels are made on first use."""
        self.model = model
        self.term = term
        self.comm = model.mesh.comm
        self.state, _, xvars = model.get_x_var('running_cost_state')
        expressions = densities(xvars)
        self.names = tuple(expressions)
        unknown = sorted(set(strengths) - set(self.names))
        if unknown:
            raise ValueError('strengths for unknown densities ' + str(unknown) + '; the densities are ' + str(list(self.names)))
        self.strengths = np.array([float(strengths.get(name, 0.0)) for name in self.names])
        self.active = bool(np.any(self.strengths))
        self.volume = float(assemble(Constant(1.0) * measure(domain=model.mesh)))
        # the integrals of all densities in one assembly: one cellwise constant test function each
        cellwise = FunctionSpace(model.mesh, 'DG', 0)
        tests = TestFunctions(MixedFunctionSpace([cellwise] * len(self.names)))
        self._integrals = PersistentAssembler(sum(test * expressions[name] * measure for test, name in zip(tests, self.names)))
        self._share = Constant(1.0)
        self._form = sum(self._share * Constant(0.5 * strength / self.volume) * expressions[name] * measure
                         for name, strength in zip(self.names, self.strengths) if strength)
        self._source = None
        self._weights_gradient = None
        self._rhs = None
        self.accumulating = False
        self._sums, self._count = np.zeros(len(self.names)), 0

    # --- value -------------------------------------------------------------------------------------

    def start(self):
        """Forget the sums and add up the densities in the following forward steps, until stop()."""
        self.accumulating = True
        self._sums, self._count = np.zeros(len(self.names)), 0

    def stop(self):
        """End the summation started by start()."""
        self.accumulating = False

    def add(self, state):
        """Add the densities at a state (a Function) to the sums; collective."""
        with region('running cost'):
            self.state.assign(state)
            values = self._integrals.assemble_flat().reshape(len(self.names), -1)
            self._sums += self.comm.allreduce(values.sum(axis=1))
            self._count += 1

    def means(self):
        """{name: mean of the density over the domain and over the evaluations since start()}."""
        if self._count == 0:
            raise RuntimeError('no evaluation of the running cost since start()')
        return {name: float(value) for name, value in zip(self.names, self._sums / (self.volume * self._count))}

    def value(self):
        """The cost ½ sum_i strength_i mean_i of the evaluations since start()."""
        return 0.5 * sum(float(strength) * mean for strength, mean in zip(self.strengths, self.means().values()))

    # --- derivatives ---------------------------------------------------------------------------------

    def set_evaluations(self, count):
        """Set the number N of evaluations in one run of the loss, by which the derivatives are divided."""
        self._share.assign(1.0 / count)

    def _build_derivatives(self):
        """Set up the assembly of the state derivative, the mass solve and the weight gradient."""
        from .ml.pointwise_operator import ParameterGradient

        test, _ = self.model.get_x_test_vars()
        trial, _ = self.model.get_x_trial_vars()
        self._source = PersistentAssembler(derivative(self._form, self.state, test))
        self._mass_solver = shared_mass_solver(self.model.__dict__.setdefault('_shared_mass_solvers', {}),
                                               inner(test, trial) * self.model.spaces.dx, MASS_SOLVER_PARAMETERS,
                                               options_prefix='running-cost-mass')
        self._weights_gradient = ParameterGradient(self._form, self.model.get_network_weights())
        self._primal = Function(self.state.function_space())

    def gradient(self, state):
        """The derivatives of the cost of one evaluation at a state (a Function); collective.

        Returns:
            (primal, dual, parameters): ``M^{-1} ∂c/∂y`` (a Function that the next call overwrites), ``∂c/∂y`` as this
            rank's flattened array, and ``∂c/∂(coefficients, weights)`` in the order of the model's parameter vector, the same
            on every rank.
        """
        with region('running cost adjoint'):
            if self._source is None:
                self._build_derivatives()
            self.state.assign(state)
            dual = self._source.assemble_flat()
            if self._rhs is None:
                self._rhs = self._source.tensor.copy(deepcopy=True)
            set_mixed_function_from_flattened_array(self._rhs, dual)
            self._mass_solver.solve(self._primal, self._rhs)
            weights = np.concatenate(self._weights_gradient.compute())
            coefficients = np.zeros(self.model.get_parameter_size() - weights.size)
            return self._primal, dual, np.concatenate([coefficients, weights])
