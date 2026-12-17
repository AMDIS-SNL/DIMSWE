"""NumPy helper utilities for Firedrake mixed Functions.

This module provides low-level helpers for converting between Firedrake mixed
``Function`` objects and flat NumPy arrays.  The two main functions are used by
the PDE-constrained optimization routines (``optimize.py``) to pack/unpack state
and coefficient vectors for scipy optimizers.
"""
import numpy as np


def component_dats(func):
    """Return the Dat of each component of a (mixed) Function or Cofunction, in component order.

    Portable across Firedrake's PyOP2 data layer (releases up to 2026.10.0, where a mixed
    ``Dat`` has ``.split`` and ``.data`` is a tuple of component arrays) and its pyop3 data layer
    (Firedrake main, where a mixed ``Dat`` is one flat buffer and has no ``.split``). Both have
    ``subfunctions``: a tuple of component (Co)Functions whose Dats are views into the parent, or
    ``(func,)`` for a non-mixed space.
    """
    return [sub.dat for sub in func.subfunctions]


def write_owned_values(dat, values):
    """Write values into the owned entries of a component Dat (reshaped to its owned shape).

    ``data_wo`` is written by item assignment only: on pyop3 a non-contiguous view returns an
    ``ArrayReference`` that writes back on ``[...] =`` but has no ``shape``, so the shape is read
    from ``data_ro``. Writing through ``data_wo`` marks the halos as out of date, so Firedrake
    updates them before the next kernel that reads them, exactly as after an assign.
    """
    shape = dat.data_ro.shape
    dat.data_wo[...] = np.reshape(values, shape)


def create_flattened_numpy_arr_from_mixed_function(func):
    """Return a 1-D NumPy array containing all owned DoF values of a (mixed) Function.

    Each component's owned values are ravelled in C order and the results are concatenated in
    component order.

    Args:
        func: a Firedrake ``Function`` or ``Cofunction``, mixed or not.

    Returns:
        A 1-D ``numpy.ndarray`` of all owned DoF values, in component order.
    """
    return np.hstack([np.ravel(dat.data_ro) for dat in component_dats(func)])


def set_mixed_function_from_flattened_array(func, arr):
    """Write values from a flat NumPy array back into a (mixed) Firedrake Function.

    The array must have been produced by ``create_flattened_numpy_arr_from_mixed_function``
    (or be otherwise laid out in the same component order and shape).

    Args:
        func: a Firedrake ``Function`` or ``Cofunction``, mixed or not; modified in place.
        arr: a 1-D ``numpy.ndarray`` whose length equals the total number of owned DoFs
            in ``func``.
    """
    offset = 0
    for dat in component_dats(func):
        size = dat.data_ro.size
        write_owned_values(dat, arr[offset:offset + size])
        offset += size


def copy_function_values(source, target):
    """Copy the owned dof values of source into target, a Function of the same function space.

    This is the stage store/restore copy of the HVP checkpoints. Function.assign goes through Firedrake's expression
    assignment machinery, which cost about 0.3 ms per Function there; a numpy copy of each
    component's owned values does the same work in microseconds. Works for mixed and plain
    Functions, on both Firedrake data layers (see component_dats).
    """
    for source_dat, target_dat in zip(component_dats(source), component_dats(target)):
        write_owned_values(target_dat, source_dat.data_ro)
