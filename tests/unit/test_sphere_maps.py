"""Longitude-latitude maps of fields on spheres (dimswe.plotting.sphere).

- the grid, the triangles of a cell and the weights are checked in numpy;
- polynomials of the position, vectors, cell-wise constants and H(div) fields of a reloaded mesh are sampled on both spheres;
- a short run is drawn by ``plot_model`` and compared with a run on another sphere by ``compare_runs``.
"""
import numpy as np
import pytest

pytest.importorskip('firedrake')

from firedrake import (CheckpointFile, CubedSphereMesh, Function, FunctionSpace, IcosahedralSphereMesh, SpatialCoordinate, UnitSquareMesh,  # noqa: E402
                       as_vector)

from dimswe.plotting.sphere import LonLatSampler, barycentric_weights, east_north, lattice_triangles, lonlat_grid, lonlat_sampler, orient_sphere  # noqa: E402

SHAPE = (45, 90)
SPHERES = {'cubed': lambda level: CubedSphereMesh(1.0, level, degree=2), 'icosahedral': lambda level: IcosahedralSphereMesh(1.0, level, degree=2)}


# ------------------------------------------------------------------------------------------------ numpy
@pytest.mark.parametrize('quadrilateral', [False, True])
def test_lattice_triangles_fill_the_cell(quadrilateral):
    """Their areas add up to that of the cell, all have the same orientation, and the order of the nodes does not matter."""
    n = 3
    points = np.array([(i / n, j / n) for i in range(n + 1) for j in range(n + 1) if quadrilateral or i + j <= n])
    points = np.random.default_rng(0).permutation(points)
    a, b, c = np.moveaxis(points[lattice_triangles(points, n, quadrilateral)], 1, 0)
    areas = 0.5 * ((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0])
    assert areas == pytest.approx(np.full(n * n * (2 if quadrilateral else 1), 0.5 / n ** 2))


def test_weights_and_components_on_an_octahedron():
    """Every ray meets one of the eight faces, also through corners and edges, and the weights give the point; a gap raises."""
    axes = np.concatenate([np.eye(3), -np.eye(3)])
    faces = np.array([[axes[a], axes[b], axes[c]] for a in (0, 3) for b in (1, 4) for c in (2, 5)])
    directions = np.concatenate([lonlat_grid((6, 12))[2].reshape(-1, 3), axes, [[0.6, 0.8, 0.0]]])
    faces_hit, weights = barycentric_weights(faces, directions)
    points = np.einsum('nkj,nk->nj', faces[faces_hit], weights)
    assert points / np.linalg.norm(points, axis=1, keepdims=True) == pytest.approx(directions)
    with pytest.raises(ValueError, match='in no cell'):
        barycentric_weights(faces[:5], directions)
    d = lonlat_grid((6, 12))[2]
    rotation = np.cross([0.0, 0.0, 1.0], d)
    components = east_north(rotation, d)
    assert components[..., 0] == pytest.approx(np.hypot(d[..., 0], d[..., 1])) and np.abs(components[..., 1]).max() < 1e-15


# ------------------------------------------------------------------------------------------------ fields
@pytest.mark.parametrize('sphere', SPHERES)
def test_fields_are_sampled(sphere):
    """A smooth scalar and a vector are met to second order in the distance of the points, and cell numbers exactly."""
    mesh = SPHERES[sphere](3)
    sampler = LonLatSampler(mesh, SHAPE)
    d = sampler.directions
    X = SpatialCoordinate(mesh)
    scalar = Function(FunctionSpace(mesh, 'CG', 3)).interpolate(X[0] * X[1] + X[2])
    assert np.abs(sampler.sample(scalar) - (d[..., 0] * d[..., 1] + d[..., 2])).max() < 2e-3
    orient_sphere(mesh)
    space = FunctionSpace(mesh, *(('RTCF', 2) if sphere == 'cubed' else ('BDM', 2)))
    velocity = Function(space).project(as_vector([-X[1], X[0], 0.0]))
    components = sampler.sample(velocity)
    assert np.abs(components[..., 0] - np.hypot(d[..., 0], d[..., 1])).max() < 5e-3 and np.abs(components[..., 1]).max() < 5e-3
    cells = Function(FunctionSpace(mesh, 'DG', 0))
    cells.dat.data[:] = np.arange(cells.dat.data_ro.size)
    values = sampler.sample(cells)
    assert np.abs(values - np.rint(values)).max() < 1e-9  # no mixture of cells
    assert len(np.unique(np.rint(values))) > 0.5 * mesh.num_cells()  # a map this coarse need not meet every cell


def test_samplers_are_reused_and_planes_are_refused(tmp_path):
    """The mesh loaded again uses the same sampler, H(div) fields included (it has no cell orientations of its own); another one does not."""
    mesh = SPHERES['cubed'](2)
    orient_sphere(mesh)
    X = SpatialCoordinate(mesh)
    velocity = Function(FunctionSpace(mesh, 'RTCF', 2), name='v').project(as_vector([-X[1], X[0], 0.0]))
    with CheckpointFile(str(tmp_path / 'field.h5'), 'w') as checkpoint:
        checkpoint.save_mesh(mesh)
        checkpoint.save_function(velocity)
    loaded = []
    for _ in range(2):
        with CheckpointFile(str(tmp_path / 'field.h5'), 'r') as checkpoint:
            other = checkpoint.load_mesh()
            loaded.append(checkpoint.load_function(other, 'v'))
    samplers = [lonlat_sampler(field.function_space().mesh(), SHAPE) for field in loaded]
    assert samplers[0] is samplers[1] and lonlat_sampler(SPHERES['cubed'](1), SHAPE) is not samplers[0]
    expected = LonLatSampler(mesh, SHAPE).sample(velocity)
    for sampler, field in zip(samplers, loaded):
        # the reloaded cells are numbered otherwise, so the quadrilaterals are split along other diagonals
        assert np.abs(sampler.sample(field) - expected).max() < 1e-3
    with pytest.raises(ValueError, match='need a sphere'):
        LonLatSampler(UnitSquareMesh(2, 2))


# ------------------------------------------------------------------------------------------------ plots of runs
def run_on_sphere(directory, sphere):
    """A run of two steps over the mountain, with its cfg and checkpoint in a directory. Returns its parameters."""
    from run_model import run_model
    from tests.surface_helpers import sphere_parameters
    from workflows.common import dump_yaml
    directory.mkdir()
    parameters = sphere_parameters(sphere, refinement=1, ic={'name': 'sphere-tc5'})
    parameters['timestepping'].update(method='SSPRK33', dt_type='direct', dt=1e-3, num_steps=2)
    parameters['output'].update(output_freq=1, stat_freq=1, output_aux_vars=False, outfile_name=str(directory / 'sim'))
    parameters['plot'] = {'static_plots': True}
    dump_yaml(parameters, directory / 'run.cfg')
    run_model(parameters)
    return parameters


def test_runs_on_spheres_are_drawn_and_compared(tmp_path, monkeypatch):
    """Movies and static maps of every field; comparisons on one mesh and between two; a plane is refused."""
    from dimswe.plotting.plot_adv_dens import plot_adv_dens
    from tests.workflow_runs import run_workflow_main
    from workflows import compare_runs
    from workflows.common import dump_yaml
    parameters = run_on_sphere(tmp_path / 'cubed', 'cubed')
    run_on_sphere(tmp_path / 'icosahedral', 'icosahedral')
    monkeypatch.chdir(tmp_path)
    plot_adv_dens(parameters)
    for figure in ('h-mov.webp', 'v-mov.webp', 'q-mov.webp', 'v.1.png', 'zeta.2.png', 'bottom_topography.0.png'):
        assert (tmp_path / figure).stat().st_size > 0
    runs = [{'label': label, 'run_dir': str(tmp_path / directory)} for label, directory in (('a', 'cubed'), ('b', 'cubed'), ('c', 'icosahedral'))]
    dump_yaml({'runs': runs, 'quantities': {'fields': ['h', 'v'], 'statistics': []}, 'time_selection': {'frames': [1]},
               'output': {'outdir': str(tmp_path / 'compared'), 'movies': False}}, tmp_path / 'compare.cfg')
    run_workflow_main(monkeypatch, compare_runs, tmp_path / 'compare.cfg')
    for figure in ('h__frame-001.png', 'v__frame-001.png'):
        assert (tmp_path / 'compared' / figure).stat().st_size > 0
    contexts = [compare_runs.load_run_context(compare_runs.resolve_run_entry(entry, tmp_path)) for entry in runs]
    compare_runs.resolve_units({}, contexts)
    panels = compare_runs.load_field_panels(contexts, 'h', 1, {'reference': 'a', 'differences': True, 'samples_per_cell': 4})
    assert np.abs(panels[3]['function'].dat.data_ro).max() == 0  # a against itself, exactly
    difference = panels[4]['grid']
    assert difference.shape == (180, 360) and 0 < np.abs(difference).max() < 0.3  # a mountain of 0.34 on two very coarse meshes
    contexts[2]['sphere'] = False
    with pytest.raises(ValueError, match='sphere cannot be compared'):
        compare_runs.resolve_units({}, contexts)
