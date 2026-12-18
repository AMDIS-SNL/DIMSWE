"""TAO through the time-dependent driver (Lagrangian_ODEConstrainedOptimization.optimize, backend='tao').

Small adjoint problems from tests.gradient_helpers.setup_problem (truth = the unperturbed
trajectory), started away from the truth and run for a few TAO iterations:

- initial states ('ics') with lmvm: the loss drops, and the problem's segment is a distributed
  'ic:0' block on the mesh communicator;
- coefficients ('coeffs') with the Newton type nls: Hessian-vector products are used;
- initial-condition parameters ('ic-params') with lmvm;
- under mpiexec -n 2 (marker mpi), initial states on two ranks, which SciPy cannot run: every
  rank ends with the same loss and iteration count.
"""
import numpy as np
import pytest

pytest.importorskip("firedrake")

from dimswe.optimize_common import ParametricInitialCondition  # noqa: E402
from tests.gradient_helpers import flat, setup_problem  # noqa: E402

NSTEPS = 2


@pytest.fixture(scope="module")
def setup():
    """One small problem for all tests (the optimizer's memo is reset per reduced problem)."""
    return setup_problem(NSTEPS)


def run(setup, problem, method, maxiter=8):
    """Run TAO on problem for at most maxiter iterations; return (initial loss, OptimizeResult)."""
    f0 = problem.fun(problem.z0)
    _, res = setup.optimizer.optimize(None, method=method, gtol=1e-12, maxiter=maxiter, return_result=True,
                                      problem=problem, backend="tao")
    return f0, res


def test_tao_initial_states(setup):
    x = flat(setup.x0[0]) * 1.01
    problem = setup.optimizer.reduced_problem(x, opt_type="ics", coeffs0=setup.coeff)
    assert [(seg.name, seg.distributed) for seg in problem.segments] == [("ic:0", True)]
    assert problem.comm is setup.model.mesh.comm
    f0, res = run(setup, problem, "lmvm")
    assert res.backend == "tao" and res.tao_type == "lmvm"
    assert res.fun < 0.5 * f0


def test_tao_coefficients_with_hessian_vector_products(setup):
    problem = setup.optimizer.reduced_problem(flat(setup.coeff) * 1.1, opt_type="coeffs")
    assert all(not seg.distributed for seg in problem.segments)
    f0, res = run(setup, problem, "nls", maxiter=4)
    assert res.hessp_used and res.problem_nhvp > 0
    assert res.fun < f0


def test_tao_initial_condition_parameters(setup):
    ic_map = ParametricInitialCondition(setup.model, setup.parameters, ["ox", "oy"])
    x = ic_map.get_initial_values(setup.parameters) + np.array([0.01, -0.005])
    problem = setup.optimizer.reduced_problem(x, opt_type="ic-params", coeffs0=setup.coeff, ic_map=ic_map)
    assert [seg.name for seg in problem.segments] == ["ic-params"]
    f0, res = run(setup, problem, "lmvm")
    assert res.fun < f0


@pytest.mark.mpi
def test_tao_initial_states_on_two_ranks(setup):
    """Under mpiexec -n 2: the initial-state field is distributed, and TAO runs it in parallel."""
    comm = setup.model.mesh.comm
    if comm.size < 2:
        pytest.skip("run with mpiexec -n 2 pytest -m mpi")
    x = flat(setup.x0[0]) * 1.01
    problem = setup.optimizer.reduced_problem(x, opt_type="ics", coeffs0=setup.coeff)
    assert problem.is_distributed
    f0, res = run(setup, problem, "lmvm")
    assert res.fun < 0.5 * f0
    assert len(set(comm.allgather(res.fun))) == 1 and len(set(comm.allgather(res.nit))) == 1
    # the serial backends refuse the distributed layout
    with pytest.raises(ValueError, match="distributed over 2 MPI ranks"):
        setup.optimizer.optimize(None, problem=problem, backend="scipy")
