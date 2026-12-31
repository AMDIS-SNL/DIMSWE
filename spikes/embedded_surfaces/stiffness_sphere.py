"""The constants of the explicit time-step rule on spheres (Firedrake): largest eigenvalues of the bracket's channels, relative to flat meshes.

For both spheres, coordinate degrees 1 and 2 and the spaces of CF, and for H1 and LP with the coordinate degree of their velocity: the largest eigenvalue times (smallest cell size)² of shear, bulk, heat and water
with unit coefficients, and its ratio to the entry of `dimswe.thermoviscous.STIFFNESS_CONSTANTS` for uniform flat meshes.

Run from the repository root:  python spikes/embedded_surfaces/stiffness_sphere.py
"""
import os
import sys

sys.path.insert(0, os.getcwd())

from firedrake import CubedSphereMesh, FacetNormal, IcosahedralSphereMesh, SpatialCoordinate  # noqa: E402

from dimswe.metric_brackets import smallest_cell_size  # noqa: E402
from dimswe.surface_viscosity import CartesianStrain, SurfaceStrain, rotation_fields  # noqa: E402
from dimswe.thermoviscous import STIFFNESS_CONSTANTS  # noqa: E402
from tests.dissipative_helpers import stiffness_constants  # noqa: E402


def main():
    """Print one line per mesh and space: those of CF, then those of H1 and LP."""
    hdiv_velocities()
    cartesian_velocities()


def hdiv_velocities():
    """The spaces of CF, with the strain measured relative to the local rotation."""
    for build, kinds in ((CubedSphereMesh, (('cf', 'cf'),)), (IcosahedralSphereMesh, (('cf', 'cf-triangle'), ('cf-bdm', 'cf-bdm')))):
        for kind, key in kinds:
            for order in (2, 3):
                for degree in (1, 2):
                    for refinement in (0, 1, 2, 3, 4) if kind == 'cf' and build is CubedSphereMesh else (0, 1, 2):
                        mesh = build(1.0, refinement_level=refinement, degree=degree)
                        mesh.init_cell_orientations(SpatialCoordinate(mesh))
                        values = stiffness_constants(kind, order, mesh, smallest_cell_size(mesh), iterative=refinement > 1,
                                                     surface=lambda space: SurfaceStrain(mesh, FacetNormal(mesh), rotation_fields(space, order)))  # noqa: B023
                        ratios = [value / flat for value, flat in zip(values, STIFFNESS_CONSTANTS[key, order])]
                        print('stiffness', key, 'order', order, 'degree', degree, 'cells', mesh.num_cells(), ' '.join(format(value, '.1f') for value in values),
                              '| ratio', ' '.join(format(value, '.2f') for value in ratios), flush=True)


def cartesian_velocities():
    """The spaces of H1 and LP: velocities with Cartesian components, tangential at the nodes. The entries are (kind, key, order, lumped mass)."""
    for build, kinds in ((CubedSphereMesh, (('h1', 'h1-lumped', 2, True), ('h1', 'h1-lumped', 3, True), ('h1', 'h1', 2, False), ('h1', 'h1', 3, False),
                                            ('lp', 'lp', 2, False), ('lp', 'lp', 3, False))),
                         (IcosahedralSphereMesh, (('h1', 'h1-triangle', 2, False), ('h1', 'h1-triangle', 3, False), ('lp', 'lp-triangle', 2, False),
                                                  ('lp', 'lp-triangle', 3, False)))):
        for kind, key, order, lumped in kinds:
            for refinement in (0, 1, 2, 3, 4) if build is CubedSphereMesh else (0, 1, 2, 3):
                degree = order if kind == 'h1' else order - 1
                mesh = build(1.0, refinement_level=refinement, degree=degree)
                mesh.init_cell_orientations(SpatialCoordinate(mesh))
                values = stiffness_constants(kind, order, mesh, smallest_cell_size(mesh), lumped=lumped, tangential=True, iterative=refinement > 1,
                                             surface=lambda space: CartesianStrain(mesh, FacetNormal(mesh)))  # noqa: B023
                ratios = [value / flat for value, flat in zip(values, STIFFNESS_CONSTANTS[key, order])]
                print('stiffness', key, 'order', order, 'degree', degree, 'cells', mesh.num_cells(), 'dx', format(smallest_cell_size(mesh), '.3f'),
                      ' '.join(format(value, '.1f') for value in values), '| ratio', ' '.join(format(value, '.2f') for value in ratios), flush=True)


if __name__ == '__main__':
    main()
