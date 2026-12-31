"""MPI tests of DIMSWE features beyond the learned components (run with ``mpiexec -n 2 pytest -m mpi``).

Each test checks something that only goes wrong in parallel:

- the global coefficient arrays (dimswe.numpy_helpers): on Firedrake main a Real space's value is
  owned by one rank, so rank-local arrays differ in size between ranks, while the optimizer's
  parameter vector must be the same on every rank;
- adjoint gradients and Hessian-vector products in the scalar coefficients, and in coefficients
  together with network weights: Taylor convergence, and the same values on every rank;
- Output leaves no checkpoint file open on any rank, since closing an HDF5 file is collective;
- truth runs written by one batch (dimswe.meshes.reuse_meshes) can be loaded together, as a joint
  optimization and workflows/profile_hvp.py do;
- the normal velocity on open faces, whose small linear system is spread over the ranks (some may have no such face).

Every test is skipped in serial. The learned-component test also needs Firedrake main and JAX.
"""

import sys

import numpy as np
import pytest

pytest.importorskip("firedrake")

from firedrake import COMM_WORLD  # noqa: E402

from tests.gradient_helpers import (  # noqa: E402
    assert_repeatable,
    assert_taylor_convergence,
    global_coeffs,
    perturbed_coeffs,
    reduced_hessian_taylor_test,
    reduced_taylor_test,
    setup_problem,
)
from tests.mpi_helpers import assert_same_on_every_rank, shared_tmp, write_cfg  # noqa: E402
from tests.open_face_helpers import open_parameters, turning_flow, use_flow  # noqa: E402, F401

pytestmark = pytest.mark.mpi

# hyperviscosity coefficients away from the truth (c0=0.0178, s=3.2 in tests/tswe_small.cfg), as in
# the serial coefficient gradient tests
PERTURBED_COEFFS = {'hyperviscosity': {'c0': 0.0127, 's': 2.8}}


@pytest.fixture(autouse=True)
def parallel_only():
    """Skip in serial."""
    if COMM_WORLD.size < 2:
        pytest.skip("run with mpiexec -n 2 pytest -m mpi")


@pytest.fixture(autouse=True)
def check_replicated_values(monkeypatch):
    """Make every ReducedProblem check that its replicated entries agree on all ranks.

    The coefficients and network weights are replicated, so a difference between ranks in a
    point or gradient means a missed reduction (TODO-optimization-backends.md section 3.2).
    """
    monkeypatch.setenv("DIMSWE_CHECK_REPLICATED", "1")


def learned_components_problems():
    """The reasons the learned components are unsupported here ([] if they are supported)."""
    from dimswe.ml.compat import learned_components_problems as problems
    return problems()


def test_global_arrays_round_trip():
    """Global arrays of a mixed (Real, vector Real, CG) Function are whole and equal on every rank."""
    from firedrake import (Function, FunctionSpace, UnitSquareMesh, VectorFunctionSpace, assemble, dx)

    from dimswe.numpy_helpers import (create_flattened_numpy_arr_from_mixed_function,
                                      create_global_numpy_arr_from_mixed_function, global_array_from_flattened,
                                      set_mixed_function_from_global_array)

    mesh = UnitSquareMesh(4, 4)
    space = FunctionSpace(mesh, 'R', 0) * VectorFunctionSpace(mesh, 'R', 0, dim=3) * FunctionSpace(mesh, 'CG', 1)
    function = Function(space)
    values = 1.0 + 0.5 * np.arange(space.dim(), dtype=float)
    for scale in (1.0, -2.0):
        set_mixed_function_from_global_array(function, scale * values)
        got = create_global_numpy_arr_from_mixed_function(function)
        assert np.array_equal(got, scale * values)
        assert_same_on_every_rank(got, "the global array")
        local = create_flattened_numpy_arr_from_mixed_function(function)
        assert np.array_equal(global_array_from_flattened(function, local), scale * values)
        # kernels read the Real values through their ghost copies on the ranks that do not own them
        real, vector, _ = function.subfunctions
        assert np.isclose(assemble(real * dx(domain=mesh)), scale * values[0])
        assert np.isclose(assemble(vector[2] * dx(domain=mesh)), scale * values[3])
    with pytest.raises(ValueError, match="global values"):
        set_mixed_function_from_global_array(function, values[:-1])


def test_coefficient_gradient_in_parallel():
    """Taylor test of the coefficient gradient on 2 ranks; the gradient is the same on every rank."""
    setup = setup_problem(3)
    coeffs = perturbed_coeffs(setup, PERTURBED_COEFFS)
    assert coeffs.size == setup.model.get_coeff_size() == setup.model.get_parameter_size()
    assert_same_on_every_rank(coeffs, "the coefficient vector")
    assert np.allclose(global_coeffs(setup.coeff), [3.2, 0.0178]) or np.allclose(global_coeffs(setup.coeff), [0.0178, 3.2])
    problem = setup.optimizer.reduced_problem(coeffs, opt_type='coeffs')
    assert_same_on_every_rank(problem.jac(problem.z0), "the coefficient gradient")
    eps_list = list(1e-1 * 0.5 ** np.arange(0, 8))

    def run_test():
        make_problem = lambda: setup.optimizer.reduced_problem(coeffs, opt_type='coeffs')
        return reduced_taylor_test(make_problem, 0.1 * coeffs, eps_list=eps_list)

    _, remainders, rates = assert_repeatable(run_test)
    print(remainders, rates)
    assert_taylor_convergence(rates)


def test_coefficient_hessp_in_parallel():
    """Taylor test of the coefficient HVP on 2 ranks; the HVP is the same on every rank."""
    setup = setup_problem(3)
    coeffs = perturbed_coeffs(setup, PERTURBED_COEFFS)
    direction = 0.1 * np.random.default_rng(20).standard_normal(coeffs.size)
    make_problem = lambda: setup.optimizer.reduced_problem(coeffs, opt_type='coeffs', scaling_factors=np.abs(coeffs))
    problem = make_problem()
    assert_same_on_every_rank(problem.hessp(problem.z0, direction), "the coefficient HVP")
    _, remainders, rates, change = assert_repeatable(lambda: reduced_hessian_taylor_test(make_problem, direction))
    print(remainders, rates)
    assert_taylor_convergence(rates, remainders=remainders, change=change)


@pytest.mark.jax
def test_coefficients_and_weights_in_parallel(tmp_path):
    """Gradient and HVP in [coefficient, network weights] on 2 ranks (a learned Hamiltonian).

    The residual scale of the learned energy is a coefficient (treat_as_coeffs), so the parameter
    vector is [residual_scale, weights...]: its coefficient part comes from a Real space owned by
    one rank on Firedrake main. Regression test for a gradient buffer and increments of different
    lengths on the other ranks.
    """
    problems = learned_components_problems()
    if problems:
        pytest.skip("learned components unsupported here: " + "; ".join(problems))
    directory = shared_tmp(tmp_path)

    def learned(parameters):
        """tswe-nn, residual, with the residual scale optimized."""
        parameters['model']['hamiltonian'] = 'tswe-nn'
        parameters['neural_hamiltonian'] = {'hidden': [8], 'seed': 3, 'residual_scale': 0.05,
                                            'treat_as_coeffs': True}

    setup = setup_problem(3, obs_steps=[1, 3], cfg=write_cfg(directory, 'tests/mtswe-cf.cfg', 'both.cfg', learned))
    model = setup.model
    assert 'residual_scale' in model.get_coeff_list()
    coeffs = global_coeffs(setup.coeff)
    assert coeffs.size == model.get_coeff_size()
    rng = np.random.default_rng(11)  # the same on every rank
    x = np.concatenate([coeffs * 1.1, model.get_numpy_weights() + 0.05 * rng.standard_normal(model.get_weights_size())])
    assert x.size == model.get_parameter_size()
    assert_same_on_every_rank(x, "the parameter vector")
    scale = np.abs(x) + 1.0e-2
    direction = rng.standard_normal(x.size)
    make_problem = lambda: setup.optimizer.reduced_problem(x, opt_type='coeffs', scaling_factors=scale)
    problem = make_problem()
    assert_same_on_every_rank(problem.jac(problem.z0), "the parameter gradient")
    assert_same_on_every_rank(problem.hessp(problem.z0, 0.1 * direction), "the parameter HVP")
    eps_list = list(2.5e-3 * 0.5 ** np.arange(6))
    _, remainders, rates = assert_repeatable(lambda: reduced_taylor_test(make_problem, direction, eps_list=eps_list))
    print('gradient', remainders, rates)
    assert_taylor_convergence(rates)
    _, remainders, rates, change = assert_repeatable(
        lambda: reduced_hessian_taylor_test(make_problem, 0.1 * direction, eps_list=eps_list))
    print('hessp', remainders, rates)
    assert_taylor_convergence(rates, remainders=remainders, change=change)


class OneFieldModel:
    """The part of a model that Output reads, for a steady model with the single variable h."""

    is_time_invariant = True

    def __init__(self, mesh):
        """Keep the mesh, which Output.output_mesh saves."""
        self.mesh = mesh

    def get_x_var_list(self):
        """The one variable."""
        return ['h']

    def _nothing(self):
        """An empty list, for everything else that Output asks for."""
        return []

    get_aux_var_list = get_coeff_list = get_diagnostics_list = get_diagnostics = _nothing
    get_statistics_list = get_statistics = _nothing


class FrameKeepingLogger:
    """A logger that keeps the frame of its caller alive, with all its variables.

    An exception that Firedrake catches while Output.output is running does the same, until
    Python's garbage collection finds its traceback.
    """

    def __init__(self):
        """No frames yet."""
        self.frames = []

    def output(self, message, level):
        """Keep the frame that logs the message."""
        self.frames.append(sys._getframe(1))


def assert_closed(filename):
    """Assert that no rank has the HDF5 file open."""
    import h5py

    open_files = [h5py.h5f.get_name(file_id).decode()
                  for file_id in h5py.h5f.get_obj_ids(h5py.h5f.OBJ_ALL, h5py.h5f.OBJ_FILE)]
    assert not COMM_WORLD.allreduce(filename in open_files), f"{filename} is still open"


def test_output_leaves_no_checkpoint_file_open(tmp_path):
    """The checkpoint file is closed on every rank when Output's methods return.

    Closing an HDF5 file is collective. A file left to a garbage collection (PETSc's or Python's)
    is closed at different times on different ranks: runs on two ranks deadlocked now and then in
    the first time step, or after the run.
    """
    from firedrake import Constant, Function, FunctionSpace, UnitSquareMesh

    from dimswe.output import Output

    outfile = str(shared_tmp(tmp_path) / "sim")
    mesh = UnitSquareMesh(3, 3)
    h = Function(FunctionSpace(mesh, 'CG', 1), name='h').assign(1.0)
    logger = FrameKeepingLogger()
    output = Output([h], {'h': h}, {}, {'output': {'outfile_name': outfile, 'output_aux_vars': False}},
                    OneFieldModel(mesh), logger)
    assert_closed(outfile + ".h5")
    output.output_mesh()
    assert_closed(outfile + ".h5")
    for step in range(2):
        output.output(Constant(float(step)), step, step, step)
        assert_closed(outfile + ".h5")
    assert len(logger.frames) == 2


def test_truth_runs_of_one_batch_load_together(tmp_path):
    """Runs written inside reuse_meshes() share a mesh layout, so their checkpoints load onto one model.

    This is what run_batch.py does for a truth sweep, and what a joint optimization and
    workflows/profile_hvp.py need: several truth checkpoints read onto the mesh of the first.
    """
    from dimswe.meshes import reuse_meshes
    from dimswe.numpy_helpers import create_flattened_numpy_arr_from_mixed_function
    from dimswe.parameters import get_parameters
    from run_model import run_model
    from workflows.opt_helpers import TRUTH_STATE_NAME, build_model, load_truth_run, truth_states_on_model

    directory = shared_tmp(tmp_path)
    cfgs = []
    for name, ox in (('a', 0.1), ('b', 0.12)):
        def change(parameters, name=name, ox=ox):
            """Two short runs that differ in the initial condition, saving every step."""
            parameters['initial-conditions']['ox'] = ox
            parameters['timestepping']['num_steps'] = 2
            parameters['output'].update({'output_freq': 1, 'stat_freq': 1, 'outfile_name': str(directory / name)})
        cfgs.append(write_cfg(directory, 'tests/mtswe-cf.cfg', name + '.cfg', change))
    with reuse_meshes():
        meshes = [run_model(get_parameters(cfg)).mesh for cfg in cfgs]
    assert meshes[0] is meshes[1]
    loaded = [load_truth_run(directory / (name + '.h5'), [0, 2]) for name in ('a', 'b')]
    model = build_model(get_parameters(cfgs[0]), loaded[0][0])
    states = [truth_states_on_model(model, mesh, functions[TRUTH_STATE_NAME], prefix=f"truth{r}")
              for r, (mesh, functions) in enumerate(loaded)]
    # the runs differ (different initial conditions), so the copy is not of one run twice
    first, second = (create_flattened_numpy_arr_from_mixed_function(run[0][0]) for run in states)
    difference = COMM_WORLD.allreduce(float(np.max(np.abs(first - second), initial=0.0)))
    assert difference > 0


@pytest.mark.parametrize('sphere', ['cubed', 'icosahedral'])
def test_viscosity_on_a_distributed_sphere(sphere):
    """Solid-body rotation has no friction on two ranks, and viscosity conserves energy: the sphere is recognized by its nodes on all ranks, and the
    rotations and the velocity's tendency are solved in parallel."""
    from firedrake import norm

    from tests.gradient_helpers import build_model
    from tests.surface_helpers import energy_rate, euler_tendency, randomize_state, sphere_parameters

    setup = build_model(parameters=sphere_parameters(sphere, viscosity={'nu': 2e-3, 'C_s': 0.2}, ic={'name': 'sphere-tc2', 'tilt': 0.7}))
    velocity = setup.x0[0].subfunctions[0].copy(deepcopy=True)
    randomize_state(setup.x0[0], seed=COMM_WORLD.rank)
    tendency = euler_tendency(setup)
    noisy = norm(tendency.subfunctions[0])
    rate, scale = energy_rate(setup, tendency)
    assert abs(rate) <= 1e-10 * scale
    setup.x0[0].subfunctions[0].assign(velocity)
    assert norm(euler_tendency(setup).subfunctions[0]) < 1e-10 * noisy


def test_maps_of_a_distributed_sphere():
    """The longitude-latitude map of a field and of a vector is put together on rank 0 from the cells of all ranks."""
    import numpy as np
    from firedrake import CubedSphereMesh, Function, FunctionSpace, SpatialCoordinate, VectorFunctionSpace, as_vector

    from dimswe.plotting.sphere import lonlat_sampler

    mesh = CubedSphereMesh(1.0, 3, degree=2)
    X = SpatialCoordinate(mesh)
    sampler = lonlat_sampler(mesh, (30, 60))
    scalar = sampler.sample(Function(FunctionSpace(mesh, 'CG', 3)).interpolate(X[0] * X[1] + X[2]))
    vector = sampler.sample(Function(VectorFunctionSpace(mesh, 'CG', 2)).interpolate(as_vector([-X[1], X[0], 0.0])))
    if COMM_WORLD.rank == 0:
        d = sampler.directions
        assert np.abs(scalar - (d[..., 0] * d[..., 1] + d[..., 2])).max() < 2e-3
        assert np.abs(vector[..., 0] - np.hypot(d[..., 0], d[..., 1])).max() < 2e-3
    else:
        assert scalar is None and vector is None


@pytest.mark.parametrize('kind', ['cf', 'h1'])
def test_open_faces_in_parallel(use_flow, kind):  # noqa: F811
    """Two steps with a time-dependent normal velocity through all faces: v . n is that of the data at the end."""
    from firedrake import Constant, FacetNormal, assemble, inner
    from tests.gradient_helpers import build_model
    use_flow()
    setup = build_model(parameters=open_parameters(kind))
    model, state = setup.model, setup.x0
    for step in range(2):
        new, new_sub, _ = model.get_full_var('new' + str(step), split_x_and_aux=True)
        setup.timestepper.take_forward_step(new, new_sub, state, step * setup.dt, setup.dt)
        state = new
    exact = turning_flow(model.mesh, Constant(2 * setup.dt))
    normal = inner(new_sub['v'] - exact['v'], FacetNormal(model.mesh))
    assert assemble(inner(exact['v'], FacetNormal(model.mesh)) ** 2 * model.boundary.essential_measure) > 0.1
    assert assemble(normal ** 2 * model.boundary.essential_measure) ** 0.5 < 1e-13
