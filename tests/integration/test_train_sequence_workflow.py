"""Training sequences with real jobs (workflows/train_sequence.py), each in its own process.

- Two steps with a coefficient and different losses (any Firedrake): the second starts from the first one's value.
- An offline fit and training of a black box (Firedrake main): the training starts from the fitted weights.

The logic, with fake jobs: tests/unit/test_train_sequence.py.
"""

import numpy as np
import pytest
import yaml

pytest.importorskip("firedrake")

from dimswe.ml.compat import incompatibility_message, learned_components_problems  # noqa: E402
from tests.workflow_runs import make_tswe_truth_run, run_workflow_main  # noqa: E402
from workflows import train_sequence  # noqa: E402
from workflows.common import dump_yaml, load_yaml  # noqa: E402

pytestmark = pytest.mark.integration
_PROBLEMS = learned_components_problems()


def result_of(root, step):
    """The result.yaml of an optimization step's only job."""
    (path,) = (root / step).glob("*/result.yaml")
    return load_yaml(path)


def test_coefficient_in_two_steps(tmp_path, monkeypatch):
    """A short window, then the whole run; running the sequence again starts nothing."""
    truth = tmp_path / "truth"
    true_value = make_tswe_truth_run(truth, 4)["hyperviscosity"]["c0"]
    dump_yaml({
        "sequence_name": "seq", "output_root": str(tmp_path),
        "base": {"truth": {"runs": ["truth"]}, "target": "coeffs", "window": {"start_index": 0, "num_steps": 4},
                 "parameters": {"hyperviscosity.c0": {"initial": 0.5 * true_value}},
                 "optimizer": {"method": "L-BFGS-B", "gtol": 1.0e-14, "ftol": 1.0e-16}},
        "steps": [{"name": "short", "losses": [{"type": "windowed", "window_steps": 2}], "optimizer": {"maxiter": 2}},
                  {"name": "long", "losses": [{"type": "trajectory", "obs_every": 1}], "optimizer": {"maxiter": 20}}],
    }, tmp_path / "sequence.cfg")
    run_workflow_main(monkeypatch, train_sequence, tmp_path / "sequence.cfg")
    root = tmp_path / "seq"
    short, final = (result_of(root, step)["parameters"]["hyperviscosity.c0"] for step in ("01-short", "02-long"))
    print(short, final)
    assert short["initial"] == 0.5 * true_value and final["initial"] == short["optimal"] != short["initial"]
    assert final["optimal"] == pytest.approx(true_value, rel=1.0e-3)
    summary = load_yaml(root / "sequence.yaml")
    assert summary["finished"] and summary["parameters"] == {"hyperviscosity.c0": final["optimal"]}
    assert summary["total"]["njev"] == sum(result_of(root, step)["optimizer"]["njev"] for step in ("01-short", "02-long"))

    monkeypatch.setattr(train_sequence, "run_command", lambda command: pytest.fail("a finished step ran again"))
    run_workflow_main(monkeypatch, train_sequence, tmp_path / "sequence.cfg")


@pytest.mark.jax
@pytest.mark.skipif(bool(_PROBLEMS), reason="learned components unsupported here: "
                    + (incompatibility_message(_PROBLEMS) if _PROBLEMS else ""))
def test_offline_fit_then_training(tmp_path, monkeypatch):
    """The weights of the offline fit are the start of the training, bit for bit, and those of the training its result."""
    base = load_yaml("cfg/mtswe-h1-physics.cfg")
    base["mesh"].update({"nx": 6, "ny": 6})
    base["timestepping"].update({"dt": 1.37e-2})
    dump_yaml(base, tmp_path / "base.cfg")
    make_tswe_truth_run(tmp_path / "truth", 4, base=str(tmp_path / "base.cfg"))

    def black_box(names):
        """names with blackboxphysics in the place of threewayphysics."""
        return ["blackboxphysics" if name == "threewayphysics" else name for name in names]

    dump_yaml({
        "sequence_name": "seq", "output_root": str(tmp_path),
        "base": {"truth": {"runs": ["truth"]}, "target": "coeffs", "window": {"start_index": 0, "num_steps": 4},
                 "model_changes": {
                     "overrides": {"model.forcing_terms": black_box(base["model"]["forcing_terms"]),
                                   "timestepping.termlist": [black_box(terms) for terms in base["timestepping"]["termlist"]]},
                     "blocks": {"blackboxphysics": {"hidden": [6]}}}},
        "steps": [{"name": "fit", "pretrain": {"block": "blackboxphysics", "target": "truth", "optimizer": {"maxiter": 50}}},
                  {"name": "train", "losses": [{"type": "windowed", "window_steps": 2}], "optimizer": {"maxiter": 2}}],
    }, tmp_path / "sequence.cfg")
    run_workflow_main(monkeypatch, train_sequence, tmp_path / "sequence.cfg")
    root = tmp_path / "seq"
    network = result_of(root, "02-train")["networks"]["blackboxphysics"]
    fitted, start, trained = (np.load(path) for path in (
        root / "01-fit" / "weights.npz", network["initial_weights_file"], network["optimal_weights_file"]))
    arrays = [name for name in fitted.files if np.issubdtype(fitted[name].dtype, np.floating)]
    assert arrays and all(np.array_equal(fitted[name], start[name]) for name in arrays)
    assert not all(np.array_equal(trained[name], start[name]) for name in arrays)
    summary = yaml.safe_load((root / "sequence.yaml").read_text())
    assert summary["weights_files"] == {"blackboxphysics": network["optimal_weights_file"]}
    assert summary["steps"][0]["njev"] == 0 and summary["steps"][1]["final_loss"] < summary["steps"][1]["initial_loss"]
