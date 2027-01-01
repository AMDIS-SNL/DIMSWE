"""The example cfgs of ``thermoviscousmetric`` (plans/thermoviscous-metric-plan.md, phases 5 and 7).

- The example cfgs ``cfg/mtswe-{lp,cf,h1}-thermoviscous.cfg`` and ``cfg/mtswe-h1-hyperthermoviscous.cfg`` run one step on a small mesh: finite, water conserved.
- The optimization examples run end to end on small truth runs made from those cfgs: the scalar coefficients with the
  cross effects, and (Firedrake main) the network of the H1 model, whose weights the validation run loads.

The meshes are 6 × 6 (H1: 4 × 4) with two steps: form compilation dominates. So the optimizations advance only the stage of
the bracket: compiling the adjoints of the transport, the limiter and the phase change, which have their own tests, takes
over 20 minutes and much memory. The full examples were run at their own size (spikes/thermoviscous_metric/README.md).
"""
import numpy as np
import pytest
import yaml

pytest.importorskip("firedrake")

from firedrake import assemble  # noqa: E402

from dimswe.ml.compat import incompatibility_message, learned_components_problems  # noqa: E402
from dimswe.optimize_common import compute_states, create_states  # noqa: E402
from dimswe.parameters import get_parameters  # noqa: E402
from tests.gradient_helpers import build_model, flat  # noqa: E402

pytestmark = pytest.mark.integration

_PROBLEMS = learned_components_problems()
needs_learned_components = pytest.mark.skipif(
    bool(_PROBLEMS), reason="learned components unsupported here: "
    + (incompatibility_message(_PROBLEMS) if _PROBLEMS else ""))
NUM_STEPS = 2


@pytest.mark.parametrize("cfg", ["cfg/mtswe-lp-thermoviscous.cfg", "cfg/mtswe-cf-thermoviscous.cfg", "cfg/mtswe-h1-thermoviscous.cfg",
                                 "cfg/mtswe-h1-hyperthermoviscous.cfg"])
def test_example_cfg_runs(cfg):
    """One step on 4 x 4 cells."""
    parameters = get_parameters(cfg)
    parameters["mesh"].update({"nx": 4, "ny": 4})
    parameters["timestepping"]["num_steps"] = 1
    setup = build_model(parameters=parameters)
    model = setup.model
    xns, xn_subs, tns = create_states(model, 1)
    compute_states(xns, xn_subs, tns, model, setup.timestepper, 1, setup.dt, setup.x0, setup.t0)
    assert np.all(np.isfinite(flat(xns[1][0])))
    water = [float(assemble((sub["Qv"] + sub["Qc"] + sub["Qr"]) * model.spaces.dx)) for sub in xn_subs]
    assert water[1] == pytest.approx(water[0], rel=1e-10)


def truth_run(root, sweep, cells):
    """The first run of an example truth sweep with the bracket's stage alone, on a small mesh for two steps."""
    from tests.workflow_runs import make_tswe_truth_run
    from workflows.common import PROJECT_ROOT, WORKFLOWS_DIR, dump_yaml, load_yaml, set_by_dotted_path

    spec = load_yaml(WORKFLOWS_DIR / "examples" / sweep)
    parameters = load_yaml(PROJECT_ROOT / spec["template_cfg"].replace("../", ""))
    values = {path: entry["values"][0] for path, entry in spec["parameters"].items()}
    for path, value in {**spec["fixed"], **values}.items():
        set_by_dotted_path(parameters, path, value)
    parameters["model"].update(metric_bracket="thermoviscousmetric", forcing_terms=[])
    parameters["spatial-discretization"]["positivity_limiter"] = {"densities": []}
    parameters["timestepping"].update(termlist=[["thermoviscousmetric"]], timestepper_list=["SSPRK33"], subcycle_list=[1])
    base = root / "base.cfg"
    dump_yaml(parameters, base)
    make_tswe_truth_run(root / "truth", NUM_STEPS, base=str(base), mesh_cells=cells)
    return root / "truth"


def example_spec(name, run_dir, iterations):
    """The example spec with the small truth run, a short window and few iterations."""
    from workflows.common import WORKFLOWS_DIR

    spec = yaml.safe_load((WORKFLOWS_DIR / "examples" / name).read_text(encoding="utf-8"))
    spec["truth"] = {"runs": [str(run_dir)]}
    spec["window"] = {"start_index": 0, "num_steps": NUM_STEPS}
    spec["losses"] = [{"type": "trajectory", "obs_every": 1}]
    spec["optimizer"].update({"maxiter": iterations})
    spec.pop("output_root", None)
    return spec


@pytest.mark.slow
def test_cross_effect_example_reduces_the_loss_and_validates(tmp_path, monkeypatch):
    """The trained coefficients move, the loss falls a lot, and the optimal cfg runs."""
    from tests.workflow_runs import run_optimization, run_workflow_main
    from workflows import validate

    name, parameters = "optimize_thermoviscous_cross.cfg", ("s_v_theta", "a_cv")
    results = run_optimization(monkeypatch, tmp_path, example_spec(name, truth_run(tmp_path, "truth_thermoviscous_cross.cfg", 6), 8))
    job, result = next(iter(results.items()))
    print(result["initial_loss"], result["final_loss"], result["parameters"])
    assert 0 <= result["final_loss"] < 0.1 * result["initial_loss"]
    for parameter in parameters:
        assert result["parameters"]["thermoviscousmetric." + parameter]["free"]
    job_dir = tmp_path / "opt" / example_spec(name, tmp_path, 1)["optimization_name"] / job
    run_workflow_main(monkeypatch, validate, job_dir, "--no-initial-guess")
    run_cfg = yaml.safe_load((job_dir / "validation" / "optimal" / "run.cfg").read_text())
    for parameter in parameters:
        optimal = result["parameters"]["thermoviscousmetric." + parameter]["optimal"]
        assert run_cfg["thermoviscousmetric"][parameter] == pytest.approx(optimal)


@pytest.mark.slow
@pytest.mark.jax
@needs_learned_components
def test_network_example_trains_and_validates(tmp_path, monkeypatch):
    """optimize_nn_transport.cfg: the network trains, and validation loads its optimal weights."""
    from tests.workflow_runs import run_optimization, run_workflow_main
    from workflows import validate

    spec = example_spec("optimize_nn_transport.cfg", truth_run(tmp_path, "truth_thermoviscous_h1.cfg", 4), 3)
    results = run_optimization(monkeypatch, tmp_path, spec)
    job, result = next(iter(results.items()))
    assert 0 < result["final_loss"] < result["initial_loss"]
    network = result["networks"]["thermoviscousmetric"]
    assert network["free"] and network["change_norm"] > 0
    job_dir = tmp_path / "opt" / "nn-transport" / job
    optimal = yaml.safe_load((job_dir / "optimal.cfg").read_text())
    assert optimal["thermoviscousmetric"]["networks"]["transport"]["weights_file"] == network["optimal_weights_file"]
    run_workflow_main(monkeypatch, validate, job_dir, "--no-initial-guess")
