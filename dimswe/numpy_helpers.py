"""NumPy helper utilities for Firedrake mixed Functions.

This module provides low-level helpers for converting between Firedrake mixed
``Function`` objects and flat NumPy arrays.  The two main functions are used by
the PDE-constrained optimization routines (``optimize.py``) to pack/unpack state
and coefficient vectors for scipy optimizers.
"""
import numpy as np


def component_dats(func):
    """Return the Dat of every block of a (mixed) Function or Cofunction, in block order.

    Works on both data layers of Firedrake. PyOP2 Firedrake splits a MixedDat with ``dat.split``,
    and a mixed ``dat.data`` is a tuple of per-block arrays. pyop3 Firedrake (``main`` from
    December 2026) has neither: ``dat.data`` is one array over all blocks. ``func.subfunctions``
    exists in both and gives ``(func,)`` for a non-mixed space, so the Dats of the
    sub-functions are used. In PyOP2 these are the same objects as ``dat.split``; in pyop3 they
    are indexed views that write back into the parent Dat.

    Args:
        func: a Firedrake ``Function`` or ``Cofunction``, on a mixed or a plain function space.

    Returns:
        A tuple of the block Dats. Their ``data_ro``/``data_wo`` hold the owned values, with
        shape ``(owned nodes,)`` or ``(owned nodes, *value shape)``.
    """
    return tuple(sub.dat for sub in func.subfunctions)


def create_flattened_numpy_arr_from_mixed_function(func):
    """Return a 1-D NumPy array containing all owned DoF values of a mixed Function.

    The owned values of each block Dat (see ``component_dats``) are ravelled in C order
    and the results are concatenated with ``np.hstack``.

    Args:
        func: a Firedrake ``Function`` on a mixed function space.

    Returns:
        A 1-D ``numpy.ndarray`` of all owned DoF values, in component order.
    """
    return np.hstack([np.ravel(dat.data_ro) for dat in component_dats(func)])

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
    for dat in component_dats(func):
        # data_wo: every owned value is overwritten, and the halos are marked out of date
        data = dat.data_wo
        data[...] = np.reshape(arr[off:off + data.size], data.shape)
        off = off + data.size


def copy_function_values(source, target):
    """Copy the owned dof values of source into target, a Function of the same function space.

    This is the stage store/restore copy of the HVP checkpoints. Function.assign goes through Firedrake's expression
    assignment machinery, which cost about 0.3 ms per Function there; a numpy copy of each
    component's owned values does the same work in microseconds. Writing through data_wo marks
    the halos as out of date, so Firedrake updates them before the next kernel that reads them,
    exactly as after an assign. Works for mixed and plain Functions, on PyOP2 and pyop3
    Firedrake (see ``component_dats``).
    """
    for source_dat, target_dat in zip(component_dats(source), component_dats(target)):
        target_dat.data_wo[...] = source_dat.data_ro
