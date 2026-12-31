"""Tests for training sequences (workflows/train_sequence.py) with a fake job runner: pure Python.

- Reading a sequence: merging, paths, names, and which keys a step may change.
- What is passed on: weights in blocks, overrides and metric networks, parameter values, and what may not change.
- Running: order, skipping, repeating, changed specs, failures, and that everything is checked before the first job.

Real jobs: tests/integration/test_train_sequence_workflow.py.
"""

import copy

import pytest

from workflows import train_sequence
from workflows.common import PROJECT_ROOT, dump_yaml, load_yaml
from workflows.train_sequence import Carried, load_sequence, merge, run_sequence, with_carried

EXAMPLES = PROJECT_ROOT / "workflows" / "examples"
NETWORK = {"mode": "rates", "hidden": [4], "features": "scaled", "rate_scale": 0.1, "k_r": 0.1, "q_p": 0.05, "weights_file": None}


def make_truth(directory, **blocks):
    """A truth run of cfg/mtswe-h1-physics.cfg as far as the checks need it (no states)."""
    parameters = {**load_yaml(PROJECT_ROOT / "cfg" / "mtswe-h1-physics.cfg"), **blocks}
    parameters["timestepping"].update(num_steps=20)
    parameters["output"]["output_freq"] = 1
    dump_yaml(parameters, directory / "run.cfg")
    (directory / "sim.h5").touch()
    return parameters


@pytest.fixture
def truth(tmp_path):
    """The cfg of a truth run in tmp_path/truth."""
    return make_truth(tmp_path / "truth")


def learned(names, block="neuralthreewayphysics"):
    """names with a learned block in the place of threewayphysics."""
    return [block if name == "threewayphysics" else name for name in names]


def base_spec(truth, network=NETWORK, **changes):
    """An optimization spec that trains learned rates on the truth run, with paths relative to the spec's directory."""
    return {
        "truth": {"runs": ["truth"]}, "target": "coeffs",
        "model_changes": {
            "overrides": {"model.forcing_terms": learned(truth["model"]["forcing_terms"]),
                          "timestepping.termlist": [learned(terms) for terms in truth["timestepping"]["termlist"]]},
            "blocks": {"neuralthreewayphysics": copy.deepcopy(network)}},
        "window": {"start_index": 0, "num_steps": 20}, "losses": [{"type": "trajectory", "obs_every": 5}],
        "optimizer": {"method": "L-BFGS-B", "maxiter": 100}, **changes}


PRETRAIN = {"block": "neuralthreewayphysics", "target": "truth", "outputs": [0, 5, 10], "optimizer": {"maxiter": 7}}


def write_sequence(tmp_path, base, steps, **entries):
    """Write a sequence spec and return its path."""
    path = tmp_path / "sequence.cfg"
    dump_yaml({"sequence_name": "seq", "base": base, "steps": steps, "output_root": str(tmp_path / "out"), **entries}, path)
    return path


class FakeJobs:
    """Stands in for run_command: records the specs that ran and writes the results that the jobs would write."""

    def __init__(self, fail_at=None):
        """fail_at: the name of a step directory whose job fails."""
        self.specs, self.fail_at, self.factor = {}, fail_at, 2.0

    def __call__(self, command):
        """Read the spec as the real job does, and write its result."""
        cfg = train_sequence.Path(command[-1])
        spec, name = load_yaml(cfg), cfg.parent.name
        self.specs[name] = spec
        if name == self.fail_at:
            return 1
        if command[-2] == "workflows.pretrain_nn":
            dump_yaml({"initial_loss": 2.0, "final_loss": 0.1, "nit": 5}, cfg.parent / "pretrain.yaml")
            return 0
        from workflows.common import resolve_truth_runs
        from workflows.optimize_params import load_spec, plan_jobs

        loaded = load_spec(cfg)
        (job,) = plan_jobs(loaded, resolve_truth_runs(loaded["truth"], cfg.parent), cfg.parent)
        # a free parameter is multiplied by self.factor
        parameters = {path: {"initial": entry["initial"], "optimal": entry["initial"] * (1.0 if entry["fixed"] else self.factor)}
                      for path, entry in loaded["parameters"].items()}
        dump_yaml({"initial_loss": 1.0, "final_loss": 0.5, "loss_label": job["loss_label"], "optimize_seconds": 3.0,
                   "parameters": parameters, "optimizer": {"nit": 4, "nfev": 6, "njev": 5, "nhvp": 0, "message": "done"}},
                  job["job_dir"] / "result.yaml")
        return 0


@pytest.fixture
def jobs(monkeypatch):
    """The fake runner, in the place of run_command."""
    fake = FakeJobs()
    monkeypatch.setattr(train_sequence, "run_command", fake)
    return fake


# ---------------------------------------------------------------------------------------------
# Reading a sequence
# ---------------------------------------------------------------------------------------------

def test_merge():
    """Mappings are merged, lists and values replace, None removes; the inputs do not change."""
    base = {"a": {"x": 1, "y": [1, 2]}, "b": 3, "c": {"z": 1}}
    changes = {"a": {"y": [3], "w": {"v": 1}}, "b": None, "c": 5, "missing": None}
    kept = copy.deepcopy((base, changes))
    assert merge(base, changes) == {"a": {"x": 1, "y": [3], "w": {"v": 1}}, "c": 5}
    assert (base, changes) == kept


def test_paths_belong_to_the_file_they_are_in(tmp_path):
    """The base's and the offline fit's paths are relative to their own files, a step's to the sequence spec."""
    dump_yaml({"truth": {"runs": ["../truth", {"run_dir": "other"}]}, "optimizer": {
        "backend": "pyrol", "pyrol": {"parameter_file": "rol.yaml"}}}, tmp_path / "specs" / "base.cfg")
    dump_yaml({"block": "neuralthreewayphysics", "truth": {"manifest": "manifest.yaml"}}, tmp_path / "fits" / "fit.cfg")
    _, steps = load_sequence(write_sequence(tmp_path, "specs/base.cfg", [
        {"name": "fit", "pretrain": "fits/fit.cfg"}, {"name": "one"}, {"name": "two", "truth": {"runs": ["near"]}}]))
    fit, one, two = (step.spec for step in steps)
    assert fit["truth"] == {"manifest": str(tmp_path / "fits" / "manifest.yaml")}
    assert one["truth"]["runs"] == [str(tmp_path / "truth"), {"run_dir": str(tmp_path / "specs" / "other")}]
    assert one["optimizer"]["pyrol"]["parameter_file"] == str(tmp_path / "specs" / "rol.yaml")
    assert two["truth"]["runs"] == [str(tmp_path / "near")]


@pytest.mark.parametrize("steps, entries, match", [
    ([], {}, "non-empty list"),
    ([{"losses": []}], {}, "needs a name"),
    ([{"name": "a/b"}], {}, "needs a name"),
    ([{"name": "a"}, {"name": "a"}], {}, "two steps are called"),
    ([{"name": "a", "loses": []}], {}, "unknown keys"),
    ([{"name": "a", "optimization_name": "b"}], {}, "unknown keys"),
    ([{"name": "a", "pretrain": {}, "losses": []}], {}, "unknown keys"),
    ([{"name": "a", "pretrain": "missing.cfg"}], {}, "does not exist"),
    ([{"name": "a", "pretrain": 3}], {}, "spec file or a mapping"),
    ([{"name": "a"}], {"stages": []}, "unknown sequence keys"),
])
def test_sequence_errors(tmp_path, steps, entries, match):
    """Mistakes in the sequence spec itself."""
    with pytest.raises(ValueError, match=match):
        load_sequence(write_sequence(tmp_path, {}, steps, **entries))


# ---------------------------------------------------------------------------------------------
# What is passed on
# ---------------------------------------------------------------------------------------------

def test_weights_and_changes_are_passed_on(tmp_path, truth, jobs):
    """An offline fit and three steps: each gets the weights of the one before, and only its own changes."""
    path = write_sequence(tmp_path, base_spec(truth), [
        {"name": "fit", "pretrain": PRETRAIN},
        {"name": "h5", "losses": [{"type": "windowed", "window_steps": 5}], "optimizer": {"maxiter": 10}},
        {"name": "h10", "losses": [{"type": "windowed", "window_steps": 10}]},
        {"name": "h20", "window": {"num_steps": 10}}])
    run_sequence(path)
    root = tmp_path / "out" / "seq"
    assert list(jobs.specs) == ["01-fit", "02-h5", "03-h10", "04-h20"]
    specs = list(jobs.specs.values())
    given = [spec["model_changes"]["blocks"]["neuralthreewayphysics"]["weights_file"] for spec in specs]
    assert given == [None, str(root / "01-fit" / "weights.npz"),
                     str(root / "02-h5" / "truth__windowed-5" / "weights" / "optimal__neuralthreewayphysics.npz"),
                     str(root / "03-h10" / "truth__windowed-10" / "weights" / "optimal__neuralthreewayphysics.npz")]
    # the fit has the base's truth and model
    assert specs[0]["truth"] == specs[1]["truth"] and specs[0]["optimizer"] == {"maxiter": 7}
    assert [spec["optimizer"]["maxiter"] for spec in specs[1:]] == [10, 100, 100]
    assert specs[3]["window"] == {"start_index": 0, "num_steps": 10} and specs[2]["window"]["num_steps"] == 20

    summary = load_yaml(root / "sequence.yaml")
    assert summary["finished"] and [row["name"] for row in summary["steps"]] == ["fit", "h5", "h10", "h20"]
    assert summary["total"] == {"nfev": 18, "njev": 15, "nhvp": 0}
    assert summary["weights_files"]["neuralthreewayphysics"].startswith(str(root / "04-h20"))


def test_parameters_are_passed_on(tmp_path, truth, jobs):
    """Coefficients first, then the network, then both: values move on, also when a step no longer lists them."""
    names = ("neuralthreewayphysics.k_r", "neuralthreewayphysics.q_p")
    network = {**NETWORK, "mode": "residual", "treat_as_coeffs": True}
    base = base_spec(truth, network, parameters={names[0]: {"initial": 0.2, "bounds": [0.0, 1.0]}, names[1]: 0.03})
    fixed_network = {"networks": {"neuralthreewayphysics": {"fixed": True}}}
    run_sequence(write_sequence(tmp_path, base, [
        {"name": "scalars", **fixed_network},
        {"name": "network", "parameters": {name: {"fixed": True} for name in names}},
        {"name": "unlisted", "parameters": None},
        {"name": "both"}]))
    scalars, network, unlisted, both = (spec["parameters"] for spec in jobs.specs.values())
    assert scalars == base["parameters"]
    assert network[names[0]] == {"initial": 0.4, "bounds": [0.0, 1.0], "fixed": True}
    assert network[names[1]] == {"initial": 0.06, "fixed": True}
    assert unlisted == {names[0]: {"fixed": True, "initial": 0.4}, names[1]: {"fixed": True, "initial": 0.06}}
    assert both == {names[0]: {"initial": 0.4, "bounds": [0.0, 1.0], "fixed": False}, names[1]: {"fixed": False, "initial": 0.06}}
    assert load_yaml(tmp_path / "out" / "seq" / "sequence.yaml")["parameters"] == {names[0]: 0.8, names[1]: 0.12}


def test_where_the_weights_file_goes(tmp_path):
    """An override of the weights file is replaced; a network of the truth cfg gets one; a metric network keeps its place."""
    truth = make_truth(tmp_path / "truth", neuralthreewayphysics=copy.deepcopy(NETWORK))
    base = base_spec(truth)
    key = "neuralthreewayphysics.weights_file"
    carried = Carried({"neuralthreewayphysics": ("new.npz", NETWORK)})

    def changes(spec):
        """The model changes of a one-step sequence that starts from carried."""
        (step,) = load_sequence(write_sequence(tmp_path, spec, [{"name": "a"}]))[1]
        return with_carried(step, carried)["model_changes"]

    overridden = merge(base, {"model_changes": {"overrides": {key: "old.npz"}}})
    assert changes(overridden)["overrides"][key] == "new.npz"
    from_truth = merge(base, {"model_changes": {"blocks": None}})
    assert changes(from_truth)["overrides"][key] == "new.npz" and not changes(from_truth)["blocks"]

    mobility = {"hidden": [4], "weights_file": None}
    metric = {"model_changes": {"overrides": {"model.metric_bracket": "threewaymetric"},
                                "blocks": {"threewaymetric": {"networks": {"mobility": mobility}}}}}
    carried = Carried({"threewaymetric": ("mobility.npz", mobility)})
    spec = {**base, **metric}
    assert changes(spec)["blocks"]["threewaymetric"]["networks"]["mobility"]["weights_file"] == "mobility.npz"


@pytest.mark.parametrize("step, match", [
    ({"model_changes": {"blocks": {"neuralthreewayphysics": {"rate_scale": 0.2}}}}, r"changes \['rate_scale'\]"),
    ({"model_changes": {"blocks": {"neuralthreewayphysics": {"hidden": [8]}}}}, r"changes \['hidden'\]"),
    ({"model_changes": {"blocks": {"neuralthreewayphysics": {"weights_file": "my.npz"}}}}, "gives a weights_file"),
    ({"model_changes": {"overrides": None}}, "does not use neuralthreewayphysics"),
    ({"parameters": {"thermodynamics.L": {"initial": 0.02}}}, "gives a value for thermodynamics.L"),
    ({"parameters": {"thermodynamics.L": {"fixed": 0.02}}}, "gives a value for thermodynamics.L"),
    ({"losses": [{"type": "final"}, {"type": "trajectory", "obs_every": 5}]}, "is 2 jobs"),
    ({"losses": [{"type": "windowed", "window_steps": 7}]}, "step 'second'"),
    ({"target": "ic-field"}, "an optimized state is not passed on"),
])
def test_everything_is_checked_before_the_first_job(tmp_path, truth, jobs, step, match):
    """A mistake in a later step is found at once, and no job starts."""
    base = base_spec(truth, parameters={"thermodynamics.L": {"initial": 0.01}})
    with pytest.raises(ValueError, match=match):
        run_sequence(write_sequence(tmp_path, base, [{"name": "first"}, {"name": "second", **step}]))
    assert not jobs.specs and not (tmp_path / "out").exists()


# ---------------------------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------------------------

def test_a_failed_sequence_continues(tmp_path, truth, jobs):
    """After a failure the finished steps are skipped, and the failed one may be changed."""
    steps = [{"name": "one"}, {"name": "two", "optimizer": {"maxiter": 10}}, {"name": "three"}]
    jobs.fail_at = "02-two"
    with pytest.raises(RuntimeError, match="step 'two' failed"):
        run_sequence(write_sequence(tmp_path, base_spec(truth), steps))
    summary = tmp_path / "out" / "seq" / "sequence.yaml"
    assert [row["name"] for row in load_yaml(summary)["steps"]] == ["one"] and not load_yaml(summary)["finished"]

    jobs.fail_at = None
    jobs.specs.clear()
    steps[1]["optimizer"]["maxiter"] = 20
    path = write_sequence(tmp_path, base_spec(truth), steps)
    run_sequence(path)
    assert list(jobs.specs) == ["02-two", "03-three"] and jobs.specs["02-two"]["optimizer"]["maxiter"] == 20
    assert load_yaml(summary)["finished"] and len(load_yaml(summary)["steps"]) == 3

    jobs.specs.clear()
    run_sequence(path)
    assert not jobs.specs


def test_repeating_steps(tmp_path, truth, jobs):
    """A finished step with a new spec needs --from, which repeats it and what depends on it."""
    base = base_spec(truth, parameters={"thermodynamics.L": {"initial": 0.01}})
    steps = [{"name": "one"}, {"name": "two"}, {"name": "three"}]
    run_sequence(write_sequence(tmp_path, base, steps))
    steps[1]["optimizer"] = {"maxiter": 3}
    path = write_sequence(tmp_path, base, steps)
    jobs.specs.clear()
    with pytest.raises(ValueError, match="use --from two"):
        run_sequence(path)
    assert not jobs.specs
    jobs.factor = 3.0
    run_sequence(path, start_from="two")
    assert list(jobs.specs) == ["02-two", "03-three"]
    # step one's 0.02, then the new factor
    assert jobs.specs["03-three"]["parameters"]["thermodynamics.L"]["initial"] == pytest.approx(0.06)
    with pytest.raises(ValueError, match="the steps are"):
        run_sequence(path, start_from="four")


def test_a_repeated_step_that_fails_is_not_finished(tmp_path, truth, jobs):
    """The old result is gone once a step is repeated, so a failure cannot pass for a finished step."""
    path = write_sequence(tmp_path, base_spec(truth), [{"name": "one"}])
    run_sequence(path)
    jobs.fail_at = "01-one"
    with pytest.raises(RuntimeError):
        run_sequence(path, start_from="one")
    jobs.fail_at = None
    jobs.specs.clear()
    run_sequence(path)
    assert list(jobs.specs) == ["01-one"]


def test_commands_and_dry_run(tmp_path, truth, jobs):
    """One rank runs without a launcher; options of the launcher are kept; a dry run starts and writes nothing."""
    cfg = tmp_path / "step.cfg"
    assert train_sequence.job_command("optimize", cfg, 1, "mpiexec")[1:] == ["-m", "workflows.optimize_params", str(cfg)]
    command = train_sequence.job_command("pretrain", cfg, 4, "mpiexec --bind-to core")
    assert command[:5] == ["mpiexec", "--bind-to", "core", "-n", "4"] and command[-2] == "workflows.pretrain_nn"
    run_sequence(write_sequence(tmp_path, base_spec(truth), [{"name": "one"}]), dry_run=True)
    assert not jobs.specs and not (tmp_path / "out").exists()


def test_example(tmp_path, truth, jobs):
    """The example passes all checks once its truth run exists."""
    example = load_yaml(EXAMPLES / "sequence_black_box.cfg")
    base = {**load_yaml(EXAMPLES / example["base"]), "truth": {"runs": ["truth"]}}
    fit = {**load_yaml(EXAMPLES / example["steps"][0]["pretrain"]), "truth": {"runs": ["truth"]}}
    run_sequence(write_sequence(tmp_path, base, [{"name": "offline", "pretrain": fit}, *example["steps"][1:]]))
    assert list(jobs.specs) == ["01-offline", "02-h5", "03-h10", "04-h20"]
    _, steps = load_sequence(EXAMPLES / "sequence_black_box.cfg")
    assert steps[1].spec["truth"]["runs"] == [str(PROJECT_ROOT / "runs" / "truth" / "L-0p009")]
