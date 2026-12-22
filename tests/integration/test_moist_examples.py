"""The moist examples of the metriplectic moist TSWE plan (phase 7): root cfgs and optimization specs.

- Each new moist root cfg (LP in entropy form; and the learned ones on Firedrake main) builds on a small mesh and
  runs one step: the state stays finite and total water is conserved. (``mtswe-cf-threewaymetric.cfg`` and
  ``mtswe-h1-threewaymetric.cfg`` have test copies, ``tests/mtswe-{cf,h1}-threewaymetric.cfg``, run by the unit tests.)
  The test meshes are 4 x 4 and the windows short: form compilation dominates these tests.
- ``workflows/examples/optimize_threewaymetric.cfg`` (and, on Firedrake main, ``optimize_nn_mobility.cfg``) run end
  to end on a small H1 ``threewayphysics`` truth run: the fast-limit truth is fitted by the finite-rate bracket (and
  its learned mobility), the loss decreases, and validation reruns the trained model (the mobility weights file is
  set inside ``threewaymetric.networks.mobility``).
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
learned = [needs_learned_components, pytest.mark.jax]

ROOT_CFGS = [
    pytest.param('mtswe-lp-entropy-threewaymetric.cfg', id='lp-entropy'),
    pytest.param('mtswe-cf-entropy-nn.cfg', id='cf-entropy-nn', marks=learned),
    pytest.param('mtswe-h1-nn.cfg', id='h1-nn', marks=learned),
]


@pytest.mark.parametrize('cfg', ROOT_CFGS)
def test_root_cfg_runs(cfg):
    """The root cfg on a 4 x 4 mesh: one step, finite state, total water conserved."""
    parameters = get_parameters(cfg)
    parameters['mesh'].update({'nx': 4, 'ny': 4})
    parameters['timestepping']['num_steps'] = 1
    setup = build_model(parameters=parameters)
    model = setup.model
    xns, xn_subs, tns = create_states(model, 1)
    compute_states(xns, xn_subs, tns, model, setup.timestepper, 1, setup.dt, setup.x0, setup.t0)
    assert np.all(np.isfinite(flat(xns[1][0])))
    dx = model.spaces.dx
    water = [float(assemble((sub['Qv'] + sub['Qc'] + sub['Qr']) * dx)) for sub in (xn_subs[0], xn_subs[1])]
    assert water[1] == pytest.approx(water[0], rel=1e-10)


# ---------------------------------------------------------------------------------------------
# the optimization examples on a small H1 threewayphysics truth run
# ---------------------------------------------------------------------------------------------

NUM_STEPS = 2


@pytest.fixture(scope="module")
def physics_truth(tmp_path_factory):
    """A 2-step H1 truth run with threewayphysics (tests/mtswe-h1.cfg on 4 x 4, plus the physics stage)."""
    from tests.workflow_runs import make_tswe_truth_run
    from workflows.common import dump_yaml

    root = tmp_path_factory.mktemp("moist-examples")
    parameters = get_parameters('tests/mtswe-h1.cfg')
    parameters['mesh'].update({'nx': 4, 'ny': 4})
    parameters['model']['forcing_terms'] = ['hyperviscosity', 'dg1limiter', 'threewayphysics']
    stepping = parameters['timestepping']
    stepping['termlist'] = [['model'], ['hyperviscosity'], ['dg1limiter'], ['threewayphysics']]
    stepping['timestepper_list'] = ['RK4', 'Euler', 'SSPRK43', 'Euler']
    stepping['subcycle_list'] = [2, 1, 2, 1]
    base = root / 'base.cfg'
    dump_yaml(parameters, base)
    run_dir = root / 'truth'
    make_tswe_truth_run(run_dir, NUM_STEPS, base=str(base))
    return run_dir


def example_spec(name, run_dir):
    """The example spec with the small truth run, a short window and few iterations."""
    from workflows.common import WORKFLOWS_DIR

    spec = yaml.safe_load((WORKFLOWS_DIR / "examples" / name).read_text(encoding="utf-8"))
    spec["truth"] = {"runs": [str(run_dir)]}
    spec["window"] = {"start_index": 0, "num_steps": NUM_STEPS}
    spec["losses"] = [{"type": "trajectory", "obs_every": 1}]
    spec["optimizer"].update({"maxiter": 2})
    spec.pop("output_root", None)
    return spec


def test_threewaymetric_example_fits_the_fast_limit(physics_truth, tmp_path, monkeypatch):
    """optimize_threewaymetric.cfg: thermodynamics.L and threewaymetric.k_cv, the loss decreases."""
    from tests.workflow_runs import run_optimization

    results = run_optimization(monkeypatch, tmp_path, example_spec("optimize_threewaymetric.cfg", physics_truth))
    assert len(results) == 1
    result = next(iter(results.values()))
    assert 0 < result["final_loss"] < result["initial_loss"]
    assert set(result["parameters"]) >= {"thermodynamics.L", "threewaymetric.k_cv"}
    assert result["parameters"]["threewaymetric.k_cv"]["free"]


@pytest.mark.jax
@needs_learned_components
def test_mobility_example_trains_and_validates(physics_truth, tmp_path, monkeypatch):
    """optimize_nn_mobility.cfg: the mobility network trains, and validation loads its optimal weights."""
    from tests.workflow_runs import run_optimization, run_workflow_main
    from workflows import validate

    results = run_optimization(monkeypatch, tmp_path, example_spec("optimize_nn_mobility.cfg", physics_truth))
    job_name, result = next(iter(results.items()))
    assert 0 < result["final_loss"] < result["initial_loss"]
    network = result["networks"]["threewaymetric"]
    assert network["free"] and network["change_norm"] > 0
    job_dir = tmp_path / "opt" / "nn-mobility" / job_name
    optimal = yaml.safe_load((job_dir / "optimal.cfg").read_text())
    assert optimal["threewaymetric"]["networks"]["mobility"]["weights_file"] == network["optimal_weights_file"]
    assert "weights_file" not in optimal["threewaymetric"]

    run_workflow_main(monkeypatch, validate, job_dir, "--no-initial-guess")
    run_cfg = yaml.safe_load((job_dir / "validation" / "optimal" / "run.cfg").read_text())
    assert run_cfg["threewaymetric"]["networks"]["mobility"]["weights_file"] == network["optimal_weights_file"]
