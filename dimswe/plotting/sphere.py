"""Longitude-latitude maps of fields on spheres.

A field is evaluated at a lattice of points in every cell, which splits the cell into small triangles, and from there linearly on a regular grid of
longitudes and latitudes (LonLatSampler). A grid point belongs to the triangle that its ray from the centre meets, so there is no seam at 180 degrees, nothing special
at the poles, and the jumps of discontinuous fields between cells stay sharp. The same grid compares runs on different meshes.

Longitudes and latitudes are those of the mesh, whose axis is z: a ``tilt`` of the initial condition is seen in the maps.

``draw_scalar`` draws a Function: on spheres as a map, on other 2D meshes with Firedrake's ``tripcolor``.
"""
import numpy as np

#: longitudes and latitudes of a map (points per degree are enough for the meshes of the test cases)
DEFAULT_SHAPE = (180, 360)
#: intervals per cell edge at which a field is evaluated
DEFAULT_SUBDIVISIONS = 4
#: longitude and latitude range of a map in degrees, for imshow
EXTENT = (-180.0, 180.0, -90.0, 90.0)
#: arrows of a vector map: every so many degrees
ARROW_SPACING = 12


# ------------------------------------------------------------------------------------------------ geometry (numpy)
def lonlat_grid(shape=DEFAULT_SHAPE):
    """(longitudes, latitudes, unit vectors) of the midpoints of a regular grid.

    Args:
        shape: (number of latitudes, number of longitudes).

    Returns:
        The two axes in degrees and an array of shape ``shape + (3,)``.
    """
    nlat, nlon = shape
    longitudes = -180.0 + (np.arange(nlon) + 0.5) * 360.0 / nlon
    latitudes = -90.0 + (np.arange(nlat) + 0.5) * 180.0 / nlat
    lon, lat = np.meshgrid(np.radians(longitudes), np.radians(latitudes))
    return longitudes, latitudes, np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


def lattice_triangles(points, degree, quadrilateral):
    """The small triangles of a cell between its equispaced nodes.

    Args:
        points: the nodes in the unit triangle or unit square, in the order of the element, shape (n, 2).
        degree: the number of intervals per edge.
        quadrilateral: True for the square.

    Returns:
        Integer array (m, 3) of node numbers.
    """
    index = {tuple(key): k for k, key in enumerate(np.rint(np.asarray(points) * degree).astype(int))}
    if len(index) != len(points):
        raise ValueError('the nodes are not equispaced')
    triangles = []
    for i in range(degree):
        for j in range(degree if quadrilateral else degree - i):
            triangles.append((index[i, j], index[i + 1, j], index[i, j + 1]))
            if quadrilateral or i + j < degree - 1:
                triangles.append((index[i + 1, j + 1], index[i, j + 1], index[i + 1, j]))
    return np.array(triangles)


def barycentric_weights(corners, directions, candidates=16):
    """For every direction, the triangle that its ray from the origin meets and the weights of its corners.

    Args:
        corners: the triangles' corners, shape (m, 3, 3). They cover the sphere; their distances from the origin do not matter.
        directions: unit vectors, shape (n, 3).
        candidates: how many of the triangles nearest to a direction are tried.

    Returns:
        (triangle numbers, weights): shapes (n,) and (n, 3). The weights are non-negative and sum to 1.

    Raises:
        ValueError: a ray meets none of its candidates.
    """
    from scipy.spatial import cKDTree
    centres = corners.mean(axis=1)
    centres = centres / np.linalg.norm(centres, axis=1, keepdims=True)
    count = min(candidates, len(centres))
    nearest = cKDTree(centres).query(directions, k=count)[1].reshape(len(directions), count)
    # the direction as a combination of the three corners: all coefficients are non-negative inside the triangle
    inverse = np.linalg.inv(np.swapaxes(corners, 1, 2))
    weights = np.einsum('ncij,nj->nci', inverse[nearest], directions)
    weights = weights / np.abs(weights).sum(axis=2, keepdims=True)
    best = np.argmax(weights.min(axis=2), axis=1)
    rows = np.arange(len(directions))
    weights = weights[rows, best]
    if weights.min() < -1e-2:
        raise ValueError('some points of the map are in no cell: is the mesh a sphere about the origin?')
    weights = np.maximum(weights, 0.0)
    return nearest[rows, best], weights / weights.sum(axis=1, keepdims=True)


def east_north(vectors, directions):
    """The eastward and northward components of 3D vectors at positions on the unit sphere, shape (..., 2)."""
    horizontal = np.maximum(np.hypot(directions[..., 0], directions[..., 1]), 1e-300)
    east = np.stack([-directions[..., 1] / horizontal, directions[..., 0] / horizontal, np.zeros_like(horizontal)], axis=-1)
    north = np.cross(directions, east)
    return np.stack([(vectors * east).sum(axis=-1), (vectors * north).sum(axis=-1)], axis=-1)


# ------------------------------------------------------------------------------------------------ Firedrake fields
def _lattice_space(mesh, degree, shape=()):
    """The discontinuous space with equispaced nodes, for scalars or with the shape of a vector."""
    from firedrake import FiniteElement, FunctionSpace, VectorFunctionSpace
    cell = mesh.ufl_cell()
    element = FiniteElement('DQ' if _is_quadrilateral(mesh) else 'DG', cell, degree, variant='equispaced')
    return VectorFunctionSpace(mesh, element, dim=shape[0]) if shape else FunctionSpace(mesh, element)


def _is_quadrilateral(mesh):
    """True for a mesh of quadrilaterals."""
    from ..ufl_helpers import ufl_attribute
    return ufl_attribute(mesh.ufl_cell(), 'cellname') == 'quadrilateral'


def _cell_values(function):
    """The nodal values of a discontinuous Function on the process's own cells, shape (cells, nodes) + value shape."""
    from ..firedrake_compat import cell_node_array
    nodes, values = cell_node_array(function.function_space()), function.dat.data_ro
    # nodes are not shared in a discontinuous space: a cell is the process's own if its nodes are
    return values[nodes[nodes.max(axis=1) < len(values)]]


class LonLatSampler:
    """Evaluates fields of one sphere on a regular longitude-latitude grid (collective; the results are on rank 0).

    Args:
        mesh: a sphere about the origin.
        shape: (number of latitudes, number of longitudes).
        subdivisions: intervals per cell edge at which fields are evaluated. Between these points they are linear.

    Raises:
        ValueError: the mesh is not such a sphere.
    """

    def __init__(self, mesh, shape=DEFAULT_SHAPE, subdivisions=DEFAULT_SUBDIVISIONS):
        """Find the cell and the weights of every grid point."""
        from firedrake import COMM_SELF, Function, SpatialCoordinate, UnitSquareMesh, UnitTriangleMesh
        if not is_sphere_mesh(mesh):
            raise ValueError('longitude-latitude maps need a sphere about the origin')
        self.shape, self.subdivisions = shape, subdivisions
        self.longitudes, self.latitudes, self.directions = lonlat_grid(shape)
        self.coordinates = mesh.coordinates.dat.data_ro.copy()
        positions = _cell_values(Function(_lattice_space(mesh, subdivisions, (3,))).interpolate(SpatialCoordinate(mesh)))
        quadrilateral = _is_quadrilateral(mesh)
        # the nodes of the element in a cell of known shape. A map of the cell onto itself that Firedrake's numbering may contain does not matter:
        # it takes the lattice to itself
        cell = UnitSquareMesh(1, 1, quadrilateral=True, comm=COMM_SELF) if quadrilateral else UnitTriangleMesh(comm=COMM_SELF)
        reference = _cell_values(Function(_lattice_space(cell, subdivisions, (2,))).interpolate(SpatialCoordinate(cell)))[0]
        self.comm = mesh.comm
        gathered = self.comm.gather(positions)
        self.nodes = self.weights = None
        if gathered is not None:
            triangles = lattice_triangles(reference, subdivisions, quadrilateral)
            positions = np.concatenate(gathered)
            ncells, nnodes = positions.shape[:2]
            all_triangles = (triangles[None] + nnodes * np.arange(ncells)[:, None, None]).reshape(-1, 3)
            corners = positions.reshape(-1, 3)[all_triangles]
            found, self.weights = barycentric_weights(corners, self.directions.reshape(-1, 3))
            self.nodes = all_triangles[found]

    def matches(self, mesh):
        """True if the sampler can be used for this mesh too: the same coordinates in the same order on every process (collective)."""
        coordinates = mesh.coordinates.dat.data_ro
        same = coordinates.shape == self.coordinates.shape and np.array_equal(coordinates, self.coordinates)
        return all(mesh.comm.allgather(bool(same)))

    def sample(self, field):
        """A scalar field on the grid, or the eastward and northward components of a vector field.

        Args:
            field: a Function on the sampler's mesh or on an equal one.

        Returns:
            Array of shape ``shape`` or ``shape + (2,)`` on rank 0, None on the others.
        """
        from firedrake import Function
        mesh = field.function_space().mesh()
        if field.ufl_shape:
            orient_sphere(mesh)
        values = _cell_values(Function(_lattice_space(mesh, self.subdivisions, field.ufl_shape)).interpolate(field))
        gathered = self.comm.gather(values)
        if gathered is None:
            return None
        values = np.concatenate(gathered)
        values = values.reshape((-1,) + values.shape[2:])[self.nodes]
        result = np.einsum('nk...,nk->n...', values, self.weights).reshape(self.shape + field.ufl_shape)
        return east_north(result, self.directions) if field.ufl_shape else result


_SAMPLERS = []


def lonlat_sampler(mesh, shape=DEFAULT_SHAPE, subdivisions=DEFAULT_SUBDIVISIONS):
    """The LonLatSampler of a mesh, kept for the next field on the same mesh or on an equal one loaded again (the last four)."""
    for sampler in _SAMPLERS:
        if sampler.shape == shape and sampler.subdivisions == subdivisions and sampler.matches(mesh):
            return sampler
    sampler = LonLatSampler(mesh, shape, subdivisions)
    _SAMPLERS.insert(0, sampler)
    del _SAMPLERS[4:]
    return sampler


def is_sphere_mesh(mesh):
    """True for a surface mesh whose nodes lie on a sphere about the origin."""
    from ..meshes import is_surface_mesh
    from ..surface_viscosity import is_sphere
    return is_surface_mesh(mesh) and is_sphere(mesh)


def orient_sphere(mesh):
    """Give a sphere loaded from a checkpoint its cell orientations, which H(div) fields need; nothing on other meshes or if it has them."""
    from ..meshes import has_cell_orientations, orient_outward
    if is_sphere_mesh(mesh) and not has_cell_orientations(mesh):
        orient_outward(mesh, 'sphere', {})


# ------------------------------------------------------------------------------------------------ drawing
def label_map(axes):
    """Degrees on the axes of a map."""
    axes.set_xlabel('longitude (°)')
    axes.set_ylabel('latitude (°)')
    axes.set_xticks(range(-180, 181, 60))
    axes.set_yticks(range(-90, 91, 30))
    axes.set_aspect('equal')


def draw_map(values, axes, **color_kwargs):
    """Draw sampled values of a scalar as an image and return it. color_kwargs: cmap, vmin, vmax."""
    image = axes.imshow(values, origin='lower', extent=EXTENT, interpolation='nearest', **color_kwargs)
    label_map(axes)
    return image


def draw_vector_map(values, axes, **color_kwargs):
    """Draw sampled eastward and northward components: the magnitude as an image, and the directions as arrows of one length.

    Returns:
        (image, arrows).
    """
    speed = np.linalg.norm(values, axis=-1)
    image = draw_map(speed, axes, **color_kwargs)
    nlat, nlon = speed.shape
    rows, columns = (np.arange(max(step // 2, 0), n, max(step, 1)) for n, step in ((nlat, nlat * ARROW_SPACING // 180), (nlon, nlon * ARROW_SPACING // 360)))
    grid = np.ix_(rows, columns)
    # no arrow where the field is 0 up to noise
    length = np.where(speed[grid] > 1e-3 * max(speed.max(), 1e-300), speed[grid], np.nan)
    lon = EXTENT[0] + (columns + 0.5) * 360.0 / nlon
    lat = EXTENT[2] + (rows + 0.5) * 180.0 / nlat
    arrows = axes.quiver(lon, lat, values[grid][..., 0] / length, values[grid][..., 1] / length, color='w', scale=40, width=0.0015, headwidth=4)
    return image, arrows


def draw_scalar(function, axes, **color_kwargs):
    """Draw a scalar Function: a map on a sphere, else Firedrake's ``tripcolor``. Returns the artist."""
    from firedrake.pyplot import tripcolor
    mesh = function.function_space().mesh()
    if is_sphere_mesh(mesh):
        return draw_map(lonlat_sampler(mesh).sample(function), axes, **color_kwargs)
    return tripcolor(function, axes=axes, **color_kwargs)
