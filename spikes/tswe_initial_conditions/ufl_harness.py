"""Shared setup for the no-Firedrake checks: a ``firedrake`` stand-in built on pure UFL.

``load()`` registers the stand-in, stubs the two modules whose imports need more than UFL
(``operators``, ``differential_forms``), and imports this branch's ``dimswe`` IC modules without
running ``dimswe/__init__.py``. Expressions are then built on ``MESH2`` (a ``ufl.Mesh``) and can be
compared structurally or evaluated at points with ``at``.
"""
import importlib
import math
import os
import sys
import types

import ufl
from ufl.algorithms.apply_algebra_lowering import apply_algebra_lowering
from ufl.algorithms.apply_derivatives import apply_derivatives
from ufl.finiteelement import AbstractFiniteElement
from ufl.pullback import identity_pullback
from ufl.sobolevspace import H1, L2

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))


class Element(AbstractFiniteElement):
    """Minimal concrete UFL element (scalar or vector Lagrange, or R)."""

    def __init__(self, cell, degree, shape=(), real=False):
        self._cell, self._degree, self._shape, self._real = cell, degree, shape, real

    def __repr__(self):
        return 'Element(%r, %r, %r, %r)' % (self._cell, self._degree, self._shape, self._real)

    __str__ = __repr__

    def __eq__(self, other):
        return repr(self) == repr(other)

    def __hash__(self):
        return hash(repr(self))

    sobolev_space = property(lambda self: L2 if self._real else H1)
    pullback = property(lambda self: identity_pullback)
    embedded_superdegree = property(lambda self: self._degree)
    embedded_subdegree = property(lambda self: self._degree)
    cell = property(lambda self: self._cell)
    reference_value_shape = property(lambda self: self._shape)
    sub_elements = property(lambda self: [])


def make_fake_firedrake():
    """A ``firedrake`` stand-in: UFL operators plus inert placeholders for everything else."""
    fd = types.ModuleType('firedrake')
    for name in ('as_vector', 'exp', 'sin', 'cos', 'sqrt', 'SpatialCoordinate', 'CellNormal', 'cross', 'curl',
                 'div', 'dot', 'grad', 'inv', 'inner', 'conditional', 'ln', 'tanh', 'cosh', 'atan2', 'perp'):
        setattr(fd, name, getattr(ufl, name))
    fd.pi = math.pi
    fd.Constant = lambda v, *a, **k: ufl.as_ufl(v)

    class _Placeholder:
        def __init__(self, *a, **k):
            pass

    def __getattr__(name):
        return _Placeholder
    fd.__getattr__ = __getattr__
    return fd


def load_package(pkg_name, pkg_dir):
    """Import ``pkg_name`` from ``pkg_dir`` without running its __init__ (which imports Firedrake)."""
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [pkg_dir]
    sys.modules[pkg_name] = pkg
    return pkg


def import_module(pkg_name, module):
    """Import ``pkg_name.module`` from the package registered by ``load_package``."""
    return importlib.import_module(pkg_name + '.' + module)



def stub_package_modules(pkg_name):
    """Stub ``operators`` (imported by physics.py; it pulls in much of the package) and
    ``differential_forms`` (its meshes import needs FInAT; only used for tracers, which the check
    cfgs don't set)."""
    stub = types.ModuleType(pkg_name + '.operators')
    stub.ForcingBase = object
    sys.modules[pkg_name + '.operators'] = stub
    stub = types.ModuleType(pkg_name + '.differential_forms')
    stub.constant_form_proxy = None
    sys.modules[pkg_name + '.differential_forms'] = stub


def load():
    """Install the stand-in and import this branch's IC modules.

    Returns:
        (initial_conditions, tswe_ic_helpers, tswe_initial_conditions) modules.
    """
    sys.modules['firedrake'] = make_fake_firedrake()
    stub_package_modules('dimswe')
    load_package('dimswe', os.path.join(ROOT, 'dimswe'))
    return (import_module('dimswe', 'initial_conditions'), import_module('dimswe', 'tswe_ic_helpers'),
            import_module('dimswe', 'tswe_initial_conditions'))


MESH2 = ufl.Mesh(Element(ufl.quadrilateral, 1, (2,)))
MESH1 = ufl.Mesh(Element(ufl.interval, 1, (1,)))
R_SPACE = ufl.FunctionSpace(MESH2, Element(ufl.quadrilateral, 0, (), real=True))


class AnnotatedMesh:
    """Stand-in for ``meshes.annotate_mesh``'s attributes, wrapping ``MESH2``."""

    def __init__(self, bounds, periodic):
        self.domain_bounds = bounds
        self.periodic_directions = periodic


def cfg(name, **ic):
    """A minimal cfg dict for an IC (with the double vortex offsets, as the test cfgs have)."""
    section = {'name': name, 'ox': 0.1, 'oy': 0.1}
    section.update(ic)
    return {'initial-conditions': section, 'model': {'tracer_names': [], 'dg_tracer_names': []}}


def lower(expr):
    """Algebra lowering and derivative expansion, so grad of expressions can be evaluated."""
    return apply_derivatives(apply_algebra_lowering(expr))


def at(expr, point):
    """Evaluate a (lowered) scalar UFL expression at a point."""
    return float(lower(ufl.as_ufl(expr))(point)) if not isinstance(expr, (int, float)) else float(expr)


def at_vec(expr, point):
    """Evaluate a 2-vector UFL expression at a point."""
    e = lower(expr)
    return (float(e[0](point)), float(e[1](point)))
