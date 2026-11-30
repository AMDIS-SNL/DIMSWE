"""NumPy helper utilities for Firedrake mixed Functions.

This module provides low-level helpers for converting between Firedrake mixed
``Function`` objects and flat NumPy arrays.  The two main functions are used by
the PDE-constrained optimization routines (``optimize.py``) to pack/unpack state
and coefficient vectors for scipy optimizers.
"""
import numpy as np

def create_flattened_numpy_arr_from_mixed_function(func):
    """Return a 1-D NumPy array containing all owned DoF values of a mixed Function.

    Each component of the mixed function's ``.dat`` is ravelled in C order and
    the results are concatenated with ``np.hstack``.

    Args:
        func: a Firedrake ``Function`` on a mixed function space.

    Returns:
        A 1-D ``numpy.ndarray`` of all owned DoF values, in component order.
    """
    datablocks = func.dat.data
    dataarr_list = []
    for data in datablocks:
        dataarr_list.append(np.ravel(data))
    return np.hstack(dataarr_list)

def set_mixed_function_from_flattened_array(func, arr):
    """Write values from a flat NumPy array back into a mixed Firedrake Function.

    The array must have been produced by ``create_flattened_numpy_arr_from_mixed_function``
    (or be otherwise laid out in the same component order and shape).

    Args:
        func: a Firedrake ``Function`` on a mixed function space; modified in place.
        arr: a 1-D ``numpy.ndarray`` whose length equals the total number of owned DoFs
            in ``func``.
    """
    off = 0
    for data in func.dat.data:
        #print(off, data, data.size, arr.shape)
        data[:] = np.reshape(arr[off:off+data.size], data.shape)
        off = off + data.size


def copy_function_values(source, target):
    """Copy the owned dof values of source into target, a Function of the same function space.

    This is the stage store/restore copy of the HVP checkpoints. Function.assign goes through Firedrake's expression
    assignment machinery, which cost about 0.3 ms per Function there; a numpy copy of each
    component's owned values does the same work in microseconds. Writing through data_wo marks
    the halos as out of date, so Firedrake updates them before the next kernel that reads them,
    exactly as after an assign. Works for mixed and plain Functions (Dat.split is (dat,) for a
    plain Dat).
    """
    for source_dat, target_dat in zip(source.dat.split, target.dat.split):
        target_dat.data_wo[...] = source_dat.data_ro
