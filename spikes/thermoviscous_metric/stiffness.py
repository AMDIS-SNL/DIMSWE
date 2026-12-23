"""The constants of the explicit time-step rule (Firedrake): largest eigenvalues of the bracket's channels on uniform meshes.

Prints the entries of `dimswe.thermoviscous.STIFFNESS_CONSTANTS`: for each formulation and polynomial degree the largest eigenvalue
times (cell size)² of shear, bulk, heat and water with unit coefficients. The triangles are those of a square mesh cut
along one diagonal, with the spacing of the squares as cell size (the legs of the triangles). The eigenvalues are those of
4 × 4 and 6 × 6 meshes, which contain the fastest modes; `crossed` is the square cut along both diagonals, whose
triangles have legs of 1/√2 of the spacing.

Run from the repository root:  python spikes/thermoviscous_metric/stiffness.py
"""
import os
import sys

sys.path.insert(0, os.getcwd())

from firedrake import PeriodicRectangleMesh  # noqa: E402

from tests.dissipative_helpers import stiffness_constants  # noqa: E402


def main():
    """Print the constants of the triangles, and those of the quadrilaterals for comparison."""
    for kind in ('lp', 'cf', 'cf-bdm', 'h1'):
        for order in (2, 3):
            for label, n, factor, options in (('left', 4, 1.0, {}), ('left', 6, 1.0, {}), ('crossed', 4, 0.5 ** 0.5, {'diagonal': 'crossed'})):
                if order == 3 and label == 'left' and n == 6 and kind != 'lp':
                    continue
                mesh = PeriodicRectangleMesh(n, n, 1.0, 1.0, **options)
                constants = stiffness_constants(kind, order, mesh, factor / n)
                print(kind, order, label, n, ' '.join(format(value, '.2f') for value in constants), flush=True)
    mesh = PeriodicRectangleMesh(4, 4, 1.0, 1.0, quadrilateral=True)
    print('lp 2 quadrilaterals', stiffness_constants('lp', 2, mesh, 0.25))


if __name__ == '__main__':
    main()
