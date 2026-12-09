"""Network weights as Firedrake Functions on a vector Real space.

The flat parameter vector of a network (``dimswe.ml.networks``) lives in a Function on
``VectorFunctionSpace(mesh, 'R', 0, dim=n_params)``, which is an operand of the network's
``PointwiseJaxOperator``. Such a Function can take ``Function`` tangent directions in UFL, but
Firedrake has no ``Argument`` on a vector Real space, so the weights are not DIMSWE ``coeff``
components and their gradient is a JAX vector-Jacobian product (``parameter_gradient`` in
``dimswe.ml.pointwise_operator``, TODO-jax-nn.md section 3).

A Real space holds one global value, owned by one rank on Firedrake main, with ghost copies on
the other ranks (pyop3's single-star SF). Values are read with ``dat.global_data`` (as Firedrake's
own ``float()`` of a Real Function does) and written only where they are owned, but the write
access itself (``data_wo``) is taken on every rank, see set_weights.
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
    """Write values (1-D, length value_size) into a vector Real Function, where they are owned.

    Collective: call it on every rank, with the same values. The values are written on the rank
    that owns them, but ``data_wo`` is taken on every rank, also where nothing is owned. pyop3
    tracks halo validity per rank: taking ``data_wo`` marks this rank's ghost copies out of date,
    so the next read updates them. If only the owning rank took it, only that rank would update
    its halo on the next read (a PETSc SF broadcast, whose first use sets the SF up collectively),
    while the others kept stale ghost values: a hang in parallel, or wrong values in any kernel
    that reads the weights.
    """
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    n = _size(func)
    if values.size != n:
        raise ValueError("got " + str(values.size) + " values for a Real space of dimension " + str(n))
    owned = func.dat.data_ro
    if owned.size not in (0, n):
        raise RuntimeError("unexpected owned size " + str(owned.size) + " of a Real space of dimension " + str(n))
    # take the write access on every rank (see the docstring), write only where owned
    target = func.dat.data_wo
    if owned.size:
        target[...] = values.reshape(owned.shape)
