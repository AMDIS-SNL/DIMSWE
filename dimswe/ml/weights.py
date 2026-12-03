"""Network weights as Firedrake Functions on a vector Real space.

The flat parameter vector of a network (``dimswe.ml.networks``) lives in a Function on
``VectorFunctionSpace(mesh, 'R', 0, dim=n_params)``, which is an operand of the network's
``PointwiseJaxOperator``. Such a Function can take ``Function`` tangent directions in UFL, but
Firedrake has no ``Argument`` on a vector Real space, so the weights are not DIMSWE ``coeff``
components and their gradient is a JAX vector-Jacobian product (``parameter_gradient`` in
``dimswe.ml.pointwise_operator``, TODO-jax-nn.md section 3).

A Real space holds one global value, owned by one rank on Firedrake main: values are read with
``dat.global_data`` (as Firedrake's own ``float()`` of a Real Function does) and written only
where they are owned.
"""

import numpy as np
from firedrake import Function, VectorFunctionSpace


def is_real_function(expr):
    """Return True if expr is a Firedrake Function on a (vector) Real space."""
    if not isinstance(expr, Function):
        return False
    return expr.function_space().ufl_element().family() == "Real"


def weights_function(mesh, n_params, name="weights"):
    """Return a new zero Function on VectorFunctionSpace(mesh, 'R', 0, dim=n_params)."""
    return Function(VectorFunctionSpace(mesh, "R", 0, dim=int(n_params)), name=name)


def _size(func):
    """Number of scalar entries of a (vector) Real Function."""
    return int(np.prod(func.ufl_shape, dtype=int))


def get_weights(func):
    """Return the values of a vector Real Function as a 1-D numpy array, on every rank.

    Uses dat.global_data (all owned values gathered on every rank). If the values turn out to be
    replicated on every rank instead of owned by one, the first copy is returned.
    """
    n = _size(func)
    values = np.asarray(func.dat.global_data, dtype=np.float64).reshape(-1)
    if values.size == n:
        return values.copy()
    size = func.function_space().mesh().comm.size
    if values.size == n * size:
        return values[:n].copy()
    raise RuntimeError("unexpected layout of Real-space data: " + str(values.size) + " values for "
                       + str(n) + " entries on " + str(size) + " ranks")


def set_weights(func, values):
    """Write values (1-D, length value_size) into a vector Real Function, where they are owned."""
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    n = _size(func)
    if values.size != n:
        raise ValueError("got " + str(values.size) + " values for a Real space of dimension " + str(n))
    owned = func.dat.data_ro
    if owned.size == 0:
        return
    if owned.size != n:
        raise RuntimeError("unexpected owned size " + str(owned.size) + " of a Real space of dimension " + str(n))
    func.dat.data_wo[...] = values.reshape(owned.shape)
