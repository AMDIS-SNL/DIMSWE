"""Campaigns with the real programs (workflows/run_campaign.py), and the models of the report's campaign.

- A small campaign runs a truth, a training sequence, and an evaluation and a measurement of what it trained, each in processes of
  its own; then its results are collected.
- A trial of it measures memory and speed (workflows/trial_campaign.py).
- Every model of workflows/campaigns/learned-microphysics is built on a small mesh (Firedrake main): the dry run checks the
  specs, but reads the blocks of the models' own settings only as far as the workflows use them.
"""

import json

import pytest

pytest.importorskip("firedrake")

from dimswe.ml.compat import incompatibility_message, learned_components_problems  # noqa: E402
from workflows.common import PROJECT_ROOT, dump_yaml, load_yaml  # noqa: E402

_PROBLEMS = learned_components_problems()
pytestmark = pytest.mark.integration

REPORT = PROJECT_ROOT / "workflows" / "campaigns" / "learned-microphysics" / "campaign.cfg"


def write_small_campaign(directory):
    """A campaign that recovers the hyperviscosity of a dry run, and evaluates the result on another flow."""
    dump_yaml({"campaign": "small", "output_root": str(directory / "runs"), "seeds": [0], "ranks": 1,
               "resources": {"cores": 2, "memory_gb": 8}, "truth": "truth.cfg", "experiments": ["e.cfg"]}, directory / "campaign.cfg")
    small = {"mesh.nx": 6, "mesh.ny": 6, "output.output_freq": 1, "output.stat_freq": 1}
    # the small cfg of the in-process tests has no output and plot sections, which run_model needs
    full = load_yaml(PROJECT_ROOT / "tests" / "mtswe-cf.cfg")
    sections = {section: full[section] for section in ("output", "plot")}
    template = PROJECT_ROOT / "tests" / "tswe.cfg"
    sections["timestepping"] = {**load_yaml(template)["timestepping"], "num_steps": 4}
    dump_yaml({"defaults": {"memory_gb": 1}, "runs": {
        "t": {"template": str(template), "changes": [{"overrides": small, "blocks": sections}]},
        "t-other": {"like": "t", "changes": [{"overrides": {"initial-conditions.ox": 0.15}}]}}}, directory / "truth.cfg")
    base = {"target": "coeffs", "truth": {"runs": ["t"]}, "window": {"num_steps": 2}, "losses": [{"type": "trajectory", "obs_every": 1}],
            "parameters": {"hyperviscosity.c0": {"initial": 0.02}}, "optimizer": {"maxiter": 3}}
    dump_yaml({"experiment": "e", "jobs": [
        {"name": "fit", "base": base, "steps": [{"name": "short"}, {"name": "long", "window": {"num_steps": 4}}]},
        {"name": "loss", "starts_from": "e/fit", "base": base,
         "measure": {"of": "all", "losses": {"long": {"type": "trajectory", "obs_every": 1}}}, "changes": {"window": {"num_steps": 4}}},
        {"name": "other-flow", "evaluate": True, "starts_from": "e/fit", "base": base, "changes": {"truth": {"runs": ["t-other"]}}}]},
              directory / "e.cfg")
    return directory / "campaign.cfg"


def test_small_campaign(tmp_path):
    """All tasks finish, the evaluation uses the trained value, and running again does nothing."""
    from workflows.run_campaign import run_campaign

    path = write_small_campaign(tmp_path)
    states = run_campaign(path)
    root = tmp_path / "runs" / "small"
    print(states, *(log.read_text()[-1500:] for log in sorted((root / "logs").rglob("*.log")) if "finished" not in set(states.values())))
    assert states == {
        "truth/t": "finished",
        "truth/t-other": "finished",
        "e/fit": "finished",
        "e/loss": "finished",
        "e/other-flow": "finished",
    }
    trained = load_yaml(root / "e" / "fit" / "sequence.yaml")["parameters"]["hyperviscosity.c0"]
    assert trained != 0.02
    (validation,) = (root / "e" / "fit" / "02-long").rglob("errors-summary.yaml")
    assert load_yaml(validation)["errors"]
    evaluated = root / "e" / "other-flow" / "validation" / "optimal"
    assert load_yaml(evaluated / "run.cfg")["hyperviscosity"]["c0"] == pytest.approx(trained)
    assert load_yaml(evaluated / "errors-summary.yaml")["truth_run"] == "t-other"
    assert run_campaign(path) == {}

    # the loss measured afterwards is that of the training, and everything can be collected
    from workflows.report.collect import collect

    tables = collect(path, tmp_path / "data")
    long, short = ({row["step"]: row["value"] for row in tables["losses"]}[name] for name in ("long", "short"))
    final = next(row["final_loss"] for row in tables["jobs"] if row["job"] == "fit")
    print(long, short, final)
    # trained on the longer window, the second step has the lower loss there
    assert long == pytest.approx(final, rel=1e-8) and short > long
    assert {row["truth"] for row in tables["errors"]} == {"t", "t-other"}
    assert max(row["evaluations"] for row in tables["history"]) > 0


def test_small_trial(tmp_path):
    """A trial measures the memory and speed of a training, alone and twice at once, and a second call keeps the results."""
    from workflows.trial_campaign import run_trial

    write_small_campaign(tmp_path)
    dump_yaml({"campaign": "campaign.cfg", "evaluations": 3, "reserve_gb": 0.2, "tests": [{"task": "e/fit", "at_once": [2, 3]}]},
              tmp_path / "trial.cfg")
    (row,) = run_trial(tmp_path / "trial.cfg")
    root = tmp_path / "runs" / "small-trial"
    print(row, *(log.read_text()[-1500:] for log in sorted((root / "logs").rglob("*.log")) if row["state"] != "finished"))
    assert row["state"] == "finished" and row["planned_evaluations"] == 6
    # a Python process with Firedrake; two cores and one rank per job
    assert 0.05 < row["peak_memory_gb"] < 4.0 and row["seconds_per_evaluation"] > 0.0
    two, three = row["at_once"]
    assert two["state"] == "finished" and two["slowdown"] > 0.0 and three == {"copies": 3, "state": "does not fit"}
    assert load_yaml(root / "trial.yaml")["tests"] == [row]
    times = {path: path.stat().st_mtime_ns for path in root.rglob("history.csv")}
    assert len(times) == 2 * 3 and run_trial(tmp_path / "trial.cfg") == [row]
    assert times == {path: path.stat().st_mtime_ns for path in root.rglob("history.csv")}


def campaign_models():
    """{description: cfg on a 4 x 4 mesh} of all different models of the report's campaign."""
    from workflows.campaign import load_campaign
    from workflows.convert_state import converted_parameters
    from workflows.learned import apply_model_changes

    tasks, models = load_campaign(REPORT, seeds=[0]).tasks, {}
    truths = {name.split("/")[1]: task.spec for name, task in tasks.items() if task.kind == "run"}
    truths.update({name.split("/")[1]: converted_parameters(truths[task.spec["convert"]], truths[task.spec["target"]])
                   for name, task in tasks.items() if task.kind == "convert"})

    def add(name, cfg, *changes):
        """Add a model unless it is there; names of truth runs and trainings that share it are not repeated."""
        for change in changes:
            cfg = apply_model_changes(cfg, change)
        cfg["mesh"].update(nx=4, ny=4)
        key = json.dumps(cfg, sort_keys=True)
        if key not in models:
            models[key] = (name, cfg)

    for name, cfg in truths.items():
        add(name, cfg, {})
    for name, task in tasks.items():
        if task.kind not in ("train", "evaluate"):
            continue
        for run in task.spec["base"]["truth"]["runs"][:1]:
            add(name, truths[run], task.spec["base"].get("model_changes"))
            for step in task.spec.get("steps", []):
                if "pretrain" in step:
                    add(f"{name}, formula", truths[run], step["pretrain"].get("target_changes"))
    return dict(models.values())


@pytest.mark.jax
@pytest.mark.skipif(bool(_PROBLEMS), reason="learned components unsupported here: "
                    + (incompatibility_message(_PROBLEMS) if _PROBLEMS else ""))
def test_every_model_of_the_report_can_be_built():
    """The model and its time stepper are set up for every truth, trained model and formula."""
    from dimswe.logger import EmptyLogger
    from dimswe.timestepping import get_timestepper
    from workflows.opt_helpers import build_model, optimization_solver_parameters

    models = campaign_models()
    failures, meshes = {}, {}
    for name, cfg in models.items():
        try:
            model = build_model(cfg, meshes.get("mesh"))
            meshes.setdefault("mesh", model.mesh)
            get_timestepper(cfg, model, EmptyLogger(), optimization_solver_parameters())
        except Exception as error:
            failures[name] = f"{type(error).__name__}: {error}"
    print(len(models), "models", failures)
    assert not failures
