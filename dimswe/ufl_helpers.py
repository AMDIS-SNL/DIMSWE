"""Small 2-D vector-calculus helpers built on UFL/Firedrake.

This module contains planar (Cartesian) differential-geometry utilities:
``skewgrad``, ``curl2D`` and ``rot2D`` for the curl-form shallow-water
formulations, and ``ufl_attribute`` for compatibility between UFL versions.
"""
from firedrake import as_vector

#CHECK THESE SIGNS!
#THESE ARE REALLY PLANAR SPECIFIC- IDEALLY THEY DEPEND ON KHAT VECTOR!!!
def skewgrad(f):
    """Return the 2-D skew gradient ``(-df/dy, df/dx)`` of scalar field f."""
    return as_vector([-f.dx(1), f.dx(0)])

def curl2D(v):
    """Return the 2-D scalar curl ``dv1/dx - dv0/dy`` of a 2-D vector field v."""
    return v[1].dx(0) - v[0].dx(1)

def rot2D(v):
    """Return the 90-degree counter-clockwise rotation ``(-v1, v0)`` of a 2-D vector v."""
    return as_vector([-v[1], v[0]])


def ufl_attribute(obj, name):
    """Value of an accessor that is a method in some UFL/Firedrake versions and a property in others.

    For example cell.cellname is a method in older UFL and a property in newer ones; the same
    pattern applies to topological_dimension, geometric_dimension and cell_dimension.
    """
    value = getattr(obj, name)
    return value() if callable(value) else value
