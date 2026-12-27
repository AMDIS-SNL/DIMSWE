"""The combined problem of a joint-models job (workflows/joint_models.py), with quadratic losses in place of models."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("firedrake")

from dimswe.optimize_common import ReducedProblem  # noqa: E402
from workflows.joint_models import JointModelsJob, run_labels  # noqa: E402

NAMES = ["physics.a", "physics.b"]
START = np.array([1.0, 2.0, 0.1, -0.1])  # two coefficients and two weights


def part(centre, weight, names=NAMES, start=START, b=2.0, hessian=True):
    """A stand-in for a Job with the loss weight/2 |x - centre|^2 + x0^4; b is the resolved start of physics.b."""
    centre = np.asarray(centre, dtype=float)

    def second(x, v):
        """Hessian-vector product."""
        return weight * v + np.array([12.0 * x[0] ** 2 * v[0], 0.0, 0.0, 0.0])

    problem = ReducedProblem(lambda x: 0.5 * weight * float((x - centre) @ (x - centre)) + x[0] ** 4,
                             lambda x: weight * (x - centre) + np.array([4.0 * x[0] ** 3, 0.0, 0.0, 0.0]), start,
                             free_mask=[True, False, True, True], scaling_factors=[2.0, 1.0, 1.0, 0.5],
                             full_hessp=second if hessian else None)
    resolved = {names[0]: {"initial": 1.0, "free": True}, names[1]: {"initial": b, "free": False}}
    return SimpleNamespace(build_problem=lambda: (problem, names, resolved), layout=["layout"], history_networks=[],
                           initial_weights=start[2:], penalties=None, loss_weighting=lambda: {"weights": weight},
                           penalty_summary=lambda vectors: ({"sizes": weight}, weight))


def joint(*parts):
    """A JointModelsJob of the given parts, without building models."""
    job = JointModelsJob.__new__(JointModelsJob)
    job.spec, job.parts, job.labels = {"penalties": {"water": 1.0}}, list(parts), [f"run-{k}" for k in range(len(parts))]
    return job


def test_mean_of_the_runs():
    """Loss, gradient and Hessian-vector product are the means over the runs, in the scaled free variables."""
    parts = [part([0.0, 0.0, 1.0, 2.0], 1.0), part([1.0, -1.0, 0.0, 0.5], 4.0), part([3.0, 0.0, 0.0, 0.0], 0.5)]
    job = joint(*parts)
    problem, names, resolved = job.build_problem()
    assert names == NAMES and resolved["physics.a"]["free"] and list(problem.free_mask) == [True, False, True, True]
    z, p = np.array([0.3, -0.2, 0.7]), np.array([1.0, 2.0, -1.0])
    singles = [entry.build_problem()[0] for entry in parts]
    assert problem.fun(z) == pytest.approx(np.mean([single.fun(z) for single in singles]))
    np.testing.assert_allclose(problem.jac(z), np.mean([single.jac(z) for single in singles], axis=0), rtol=1e-14)
    np.testing.assert_allclose(problem.hessp(z, p), np.mean([single.hessp(z, p) for single in singles], axis=0), rtol=1e-14)
    # what is added to one run's problem later is part of the mean
    before = singles[0].full_fun
    singles[0].full_fun = lambda x: before(x) + 3.0
    assert problem.full_fun(START) == pytest.approx(1.0 + np.mean([before(START)] + [s.full_fun(START) for s in singles[1:]]))
    losses = job.run_losses({"initial": problem.x0_full})
    assert np.mean([entry["initial"] for entry in losses.values()]) == pytest.approx(problem.full_fun(problem.x0_full))
    assert job.loss_weighting()["run-1"] == {"weights": 4.0}
    section, value = job.penalty_summary({})
    assert section == {"water": 1.0, "runs": {f"run-{k}": {"sizes": w} for k, w in enumerate((1.0, 4.0, 0.5))}}
    assert value == pytest.approx(5.5 / 3)


def test_one_run_is_that_run_alone():
    """With a single run nothing changes."""
    single = part([0.0, 0.0, 1.0, 2.0], 3.0)
    problem, _, _ = joint(single).build_problem()
    alone = single.build_problem()[0]
    assert problem.fun(problem.z0) == alone.fun(alone.z0)
    np.testing.assert_array_equal(problem.jac(problem.z0), alone.jac(alone.z0))


def test_no_hessian_if_one_run_has_none():
    """Penalties along the trajectory have no Hessian-vector products."""
    assert joint(part(START, 1.0), part(START, 1.0)).build_problem()[0].has_hessp()
    assert not joint(part(START, 1.0), part(START, 1.0, hessian=False)).build_problem()[0].has_hessp()


@pytest.mark.parametrize("other, message", [
    ({"names": ["physics.a", "physics.c"]}, "have different coefficients"),
    ({"b": 3.0}, "have different values of physics.b"),
    ({"start": START + [0.0, 0.0, 0.0, 1.0]}, "start from different weights"),
])
def test_what_the_runs_must_share(other, message):
    """Coefficients, their values, and the initial weights are the same in all models."""
    with pytest.raises(ValueError, match=f"'run-0' and 'run-1' {message}|'run-0' and 'run-1'.*{message}"):
        joint(part(START, 1.0), part(START, 1.0, **other)).build_problem()


def test_labels_are_distinct():
    """Runs of the same name are numbered."""
    assert run_labels([{"run_name": "a"}, {"run_name": "b"}]) == ["a", "b"]
    assert run_labels([{"run_name": "a"}, {"run_name": "a"}]) == ["1-a", "2-a"]
