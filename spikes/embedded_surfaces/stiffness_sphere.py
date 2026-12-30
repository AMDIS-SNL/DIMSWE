"""The constants of the explicit time-step rule on spheres (Firedrake): largest eigenvalues of the bracket's channels, relative to flat meshes.

For both spheres, coordinate degrees 1 and 2 and the spaces of CF: the largest eigenvalue times (smallest cell size)² of shear, bulk, heat and water
with unit coefficients, and its ratio to the entry of `dimswe.thermoviscous.STIFFNESS_CONSTANTS` for uniform flat meshes.

Run from the repository root:  python spikes/embedded_surfaces/stiffness_sphere.py
"""
import os
import sys

sys.path.insert(0, os.getcwd())

from firedrake import CubedSphereMesh, FacetNormal, IcosahedralSphereMesh, SpatialCoordinate  # noqa: E402

from dimswe.metric_brackets import smallest_cell_size  # noqa: E402
from dimswe.surface_viscosity import SurfaceStrain, rotation_fields  # noqa: E402
from dimswe.thermoviscous import STIFFNESS_CONSTANTS  # noqa: E402
from tests.dissipative_helpers import stiffness_constants  # noqa: E402


def main():
    """Print one line per mesh and space."""
    for build, kinds in ((CubedSphereMesh, (('cf', 'cf'),)), (IcosahedralSphereMesh, (('cf', 'cf-triangle'), ('cf-bdm', 'cf-bdm')))):
        for kind, key in kinds:
            for order, refinements in ((2, (0, 1, 2)), (3, (0, 1))):
                for degree in (1, 2):
                    for refinement in refinements:
                        mesh = build(1.0, refinement_level=refinement, degree=degree)
                        mesh.init_cell_orientations(SpatialCoordinate(mesh))
                        values = stiffness_constants(kind, order, mesh, smallest_cell_size(mesh),
                                                     surface=lambda space: SurfaceStrain(mesh, FacetNormal(mesh), rotation_fields(space, order)))  # noqa: B023
                        ratios = [value / flat for value, flat in zip(values, STIFFNESS_CONSTANTS[key, order])]
                        print('stiffness', key, 'order', order, 'degree', degree, 'cells', mesh.num_cells(), ' '.join(format(value, '.1f') for value in values),
                              '| ratio', ' '.join(format(value, '.2f') for value in ratios), flush=True)


if __name__ == '__main__':
    main()
