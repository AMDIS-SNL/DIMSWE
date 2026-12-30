"""One optimization over several truth runs that need different models (``truth.mode: joint-models``).

``truth.mode: joint`` puts all truth runs through one model, so they must share the topography, the Coriolis parameter
and every other setting the model uses. Here every truth run has a model of its own, built from its own cfg like that of a
``per-run`` job, and only what is optimized is shared: the coefficients and the network weights. This is how learned
physics is trained on several flows at once.

``JointModelsJob`` holds one ``optimize_params.Job`` per truth run. Its loss is the **mean** of theirs::

    J(x) = 1/R sum_r J_r(x)

and so are the gradient and the Hessian-vector products. Each J_r is the loss of a job on run r alone: it is normalized
by the size of that run's own fields, so that every flow counts the same, also one with little water. Weight decay is the same in
all of them, and therefore in the mean. Penalties are averaged like the losses.

One evaluation runs the model once per truth run, so it costs R times as much as with one run; ``result.yaml`` has R as
``models``. The models are kept in memory together.
"""

from __future__ import annotations

from typing import Any


def run_labels(truth_runs: list[dict[str, Any]]) -> list[str]:
    """Return a distinct label for each truth run: its name, with its number in front if names repeat."""
    names = [str(run["run_name"]) for run in truth_runs]
    return names if len(set(names)) == len(names) else [f"{k}-{name}" for k, name in enumerate(names, start=1)]


class JointModelsJob:
    """Several truth runs with one model each, and one set of coefficients and network weights.

    Has what ``optimize_params.run_job`` uses of a ``Job``. Attributes that describe the model being trained (parameters,
    networks, layout, optimizer, ...) are those of the first run's job; ``build_problem`` checks that the
    jobs agree in what they share.

    Args:
        spec: the loaded optimization spec.
        job: the planned job, with all truth runs.

    Attributes:
        parts: one Job per truth run.
        labels: their names (run_labels).
    """

    def __init__(self, spec: dict[str, Any], job: dict[str, Any]):
        """Build every run's model, data and optimizer."""
        from workflows.optimize_params import Job

        self.spec = spec
        self.job = job
        self.labels = run_labels(job["truth_runs"])
        self.parts = [Job(spec, {**job, "truth_runs": [run]}) for run in job["truth_runs"]]
        first = self.parts[0]
        self.parameters = first.parameters
        self.networks = first.networks
        self.optimizer = first.optimizer

    def build_problem(self) -> tuple[Any, list[str], dict[str, Any]]:
        """Build the ReducedProblem of the mean loss, the parameter names, and the resolved parameter values.

        Raises:
            ValueError: the models have different coefficients, or start from different values. A coefficient that the spec
                does not list keeps the value of its truth cfg, which must then be the same in all runs.
        """
        import numpy as np

        from dimswe.optimize_common import ReducedProblem

        built = [part.build_problem() for part in self.parts]
        problem, names, resolved = built[0]
        for label, (other, other_names, other_resolved) in zip(self.labels[1:], built[1:], strict=True):
            if other_names != names:
                raise ValueError(f"The models of '{self.labels[0]}' and '{label}' have different coefficients: "
                                 f"{names} and {other_names}")
            different = [name for name in names if other_resolved[name] != resolved[name]]
            if different:
                raise ValueError(f"'{self.labels[0]}' and '{label}' have different values of {', '.join(different)}, which "
                                 "all models of a joint-models job share; give the values in the spec's parameters")
            if not np.array_equal(other.x0_full, problem.x0_full):
                raise ValueError(f"The networks of '{self.labels[0]}' and '{label}' start from different weights")
        self.problems = [entry[0] for entry in built]
        first = self.parts[0]
        self.layout, self.history_networks, self.initial_weights = first.layout, first.history_networks, first.initial_weights
        self.penalties = first.penalties

        # the parts' functions are looked up in every call, so that they include what was added to them
        def mean(values):
            """Mean over the runs."""
            return sum(values) / len(self.problems)

        def full_fun(x):
            """Mean loss."""
            return mean([float(part.full_fun(x)) for part in self.problems])

        def full_jac(x):
            """Mean gradient."""
            return mean([np.array(part.full_jac(x), dtype=float) for part in self.problems])

        def full_hessp(x, v):
            """Mean Hessian-vector product."""
            return mean([np.array(part.full_hessp(x, v), dtype=float) for part in self.problems])

        combined = ReducedProblem(full_fun, full_jac, problem.x0_full, free_mask=problem.free_mask,
                                  scaling_factors=problem.scale, bounds=problem.bounds,
                                  full_hessp=full_hessp if all(part.has_hessp() for part in self.problems) else None,
                                  comm=problem.comm, segments=problem.segments, project=problem.project)
        return combined, names, resolved

    def loss_weighting(self) -> dict[str, Any]:
        """{run: loss weighting}: every run's loss is normalized by its own fields."""
        return {label: part.loss_weighting() for label, part in zip(self.labels, self.parts, strict=True)}

    def penalty_summary(self, vectors: dict[str, Any]) -> tuple[dict[str, Any], float]:
        """Return (the penalties section of result.yaml, the mean penalty at vectors['optimal']).

        The defects are per run, under ``runs``: they are relative to each truth's own physics.
        """
        summaries = {label: part.penalty_summary(vectors) for label, part in zip(self.labels, self.parts, strict=True)}
        return ({**self.spec["penalties"], "runs": {label: summary for label, (summary, _) in summaries.items()}},
                sum(value for _, value in summaries.values()) / len(summaries))

    def run_losses(self, vectors: dict[str, Any]) -> dict[str, dict[str, float]]:
        """Return {run: {name: its loss}} at the given full parameter vectors, with weight decay and penalties.

        Runs every model once per vector. The models keep the values of the last one.
        """
        return {label: {name: float(problem.full_fun(vector)) for name, vector in vectors.items()}
                for label, problem in zip(self.labels, self.problems, strict=True)}
