"""Which space, and which mass matrix, for the auxiliary Laplacian of ``hyperthermoviscousmetric``? (Firedrake, serial)

    python3 spikes/hyperthermoviscous/spaces.py               # everything below
    python3 spikes/hyperthermoviscous/spaces.py --constants   # only the largest eigenvalues on triangles, for the time-step rule

For each velocity (or scalar) space V, each space Y of the auxiliary variable and each mass matrix of Y, on uniform squares or triangles:

- the error of ``(M + τ Bᵀ M_Y⁻¹ B) u = f`` against an exact solution with a rotational and a divergent wave, on three meshes, and the last rate;
- the number of undamped modes (2 for a velocity and 1 for a scalar: the uniform fields);
- the largest eigenvalue times Δx⁴, for divergence weights 0 and 1.
"""
import os
import sys

import numpy as np
import scipy.linalg
from finat.ufl import BrokenElement
from firedrake import (Function, FacetNormal, FunctionSpace, MixedFunctionSpace, PeriodicRectangleMesh, SpatialCoordinate, TestFunction, TestFunctions,
                       TrialFunction, TrialFunctions, VectorFunctionSpace, as_vector, assemble, cos, dx, grad, inner, jump, pi, sin, solve)

sys.path.insert(0, os.getcwd())
from dimswe.dissipative_forms import (Channel, FunctionalDerivatives, ThermoviscousForces, bracket_measures, dissipative_form)  # noqa: E402
from dimswe.metric_brackets import smallest_cell_size  # noqa: E402

TAU = 1e-3


def forms(mesh, degree, scalar, continuous, divergence, penalty):
    """(the weak Laplacian as a function of two arguments, the measure of the rule)."""
    measures, normal = bracket_measures(mesh, degree), FacetNormal(mesh)
    if scalar:
        jumps = (lambda v, side: None) if continuous else (lambda v, side: jump(v) * normal('+'))
        return (lambda a, b: dissipative_form([Channel('heat', 1.0, grad, jumps)], a, b, measures, penalty)), measures.dx
    channels = ThermoviscousForces(FunctionalDerivatives(), normal).viscous_channels(2.0, None if divergence == 1 else divergence - 1.0)
    names = frozenset(('velocity',)) if continuous else frozenset()
    return (lambda a, b: dissipative_form(channels, *(FunctionalDerivatives(velocity=v, continuous=names) for v in (a, b)), measures, penalty)), measures.dx


def dense(form):
    """The dense matrix of a bilinear form."""
    return np.array(assemble(form, mat_type='aij').petscmat.convert('dense').getDenseArray())


def spaces(kind, mesh, order):
    """{name of Y: Y} and V of a kind, and the degree of the rule."""
    if kind == 'h1':
        V = VectorFunctionSpace(mesh, 'CG', order)
        return V, {'same': V}, order
    if kind.startswith('scalar'):
        V = FunctionSpace(mesh, 'CG' if 'cg' in kind else 'DG', order if 'cg' in kind else order - 1)
        return V, {'same': V}, order
    if kind == 'lp':
        V = VectorFunctionSpace(mesh, 'DG', order - 1)
        return V, {'same': V}, order
    V = FunctionSpace(mesh, kind, order)
    return V, {'same': V, 'broken': FunctionSpace(mesh, BrokenElement(V.ufl_element())), 'dg-low': VectorFunctionSpace(mesh, 'DG', order - 1)}, order


def constants():
    """The largest eigenvalues times Δx⁴ on triangles, with Y = V, the rule's mass matrix in Y and penalty 1: the entries of the time-step rule."""
    for kind, order in (('RT', 2), ('RT', 3), ('BDM', 2), ('BDM', 3), ('lp', 2), ('lp', 3), ('scalar-dg', 2), ('scalar-dg', 3), ('h1', 2), ('h1', 3), ('scalar-cg', 2), ('scalar-cg', 3)):
        for diagonal in ('left', 'crossed'):
            mesh = PeriodicRectangleMesh(4 if diagonal == 'left' else 3, 4 if diagonal == 'left' else 3, 1.0, 1.0, diagonal=diagonal)
            (V, _, degree), scalar, found = spaces(kind, mesh, order), kind.startswith('scalar'), []
            for divergence in (0.0,) if scalar else (0.0, 1.0, 2.0):
                a, rule_dx = forms(mesh, degree, scalar, kind in ('h1', 'scalar-cg'), divergence, 1.0)
                B = dense(a(TestFunction(V), TrialFunction(V)))
                A = B.T @ np.linalg.solve(dense(inner(TestFunction(V), TrialFunction(V)) * rule_dx), B)
                found.append(scipy.linalg.eigh((A + A.T) / 2, dense(inner(TestFunction(V), TrialFunction(V)) * dx), eigvals_only=True)[-1])
            print('CONSTANTS', diagonal, kind, order, 'square roots', ' '.join('%.1f' % (value ** 0.5 * smallest_cell_size(mesh) ** 2) for value in found), flush=True)


def main():
    """All combinations."""
    if '--constants' in sys.argv:
        return constants()
    for cell, diagonal, kind, order in (('q', None, 'RTCF', 2), ('t', 'left', 'RT', 2), ('t', 'crossed', 'RT', 2), ('t', 'left', 'BDM', 2), ('t', 'left', 'RT', 3), ('t', 'left', 'lp', 2),
                                        ('t', 'crossed', 'lp', 2), ('t', 'left', 'scalar-dg', 2), ('t', 'left', 'lp', 3), ('t', 'left', 'h1', 2), ('t', 'left', 'h1', 3), ('t', 'crossed', 'h1', 2)):
        make = lambda n: PeriodicRectangleMesh(n, n, 1.0, 1.0, quadrilateral=True) if cell == 'q' else PeriodicRectangleMesh(n, n, 1.0, 1.0, diagonal=diagonal)
        scalar, continuous = kind.startswith('scalar'), kind == 'h1'
        for name in spaces(kind, make(3), order)[1]:
            for rule in ('rule', 'exact'):
                for penalty in (1.0, 2.0):
                    errors = []
                    for n in ((6, 12, 24) if order == 2 and diagonal != 'crossed' else (4, 8, 16)):
                        mesh = make(n)
                        V, Ys, degree = spaces(kind, mesh, order)
                        a, rule_dx = forms(mesh, degree, scalar, continuous, 0.5, penalty)
                        measure = rule_dx if rule == 'rule' else dx
                        x, y = SpatialCoordinate(mesh)
                        k4, potential = (8 * pi ** 2) ** 2, sin(2 * pi * x) * cos(2 * pi * y)
                        rot = as_vector([-potential.dx(1), potential.dx(0)]) / (2 * pi)
                        dvg = grad(cos(2 * pi * (x - y))) / (2 * pi)
                        exact = potential if scalar else rot + dvg
                        source = (1 + TAU * k4) * potential if scalar else (1 + TAU * k4) * rot + (1 + TAU * 2.25 * k4) * dvg
                        W = MixedFunctionSpace([V, Ys[name]])
                        (u, Y), (z, Z), solution = TrialFunctions(W), TestFunctions(W), Function(W)
                        solve(inner(z, u) * dx - TAU * a(Y, z) + inner(Z, Y) * measure + a(Z, u) == inner(z, source) * dx(degree=10), solution,
                              solver_parameters={'ksp_type': 'preonly', 'pc_type': 'lu', 'mat_type': 'aij'})
                        d = solution.subfunctions[0] - exact
                        errors.append(float(assemble(inner(d, d) * dx(degree=10))) ** 0.5)
                    mesh, found = make(3 if diagonal == 'crossed' else 4), []
                    size = smallest_cell_size(mesh)
                    V, Ys, degree = spaces(kind, mesh, order)
                    for divergence in (0.0, 1.0):
                        a, rule_dx = forms(mesh, degree, scalar, continuous, divergence, penalty)
                        measure = rule_dx if rule == 'rule' else dx
                        B = dense(a(TestFunction(Ys[name]), TrialFunction(V)))
                        A = B.T @ np.linalg.solve(dense(inner(TestFunction(Ys[name]), TrialFunction(Ys[name])) * measure), B)
                        values = scipy.linalg.eigh((A + A.T) / 2, dense(inner(TestFunction(V), TrialFunction(V)) * dx), eigvals_only=True)
                        found.append((int(np.sum(values < 1e-9 * values[-1])), float(values[-1] * size ** 4)))
                        if scalar:
                            break
                    rates = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
                    print('SPACES %s %s %s order %d Y=%s mass=%s C=%g errors %s rates %s (undamped, lambda dx^4) %s' % (
                        cell, diagonal, kind, order, name, rule, penalty, ' '.join('%.2e' % e for e in errors), ' '.join('%.2f' % r for r in rates),
                        ' '.join('(%d, %.0f)' % f for f in found)), flush=True)


if __name__ == '__main__':
    main()
