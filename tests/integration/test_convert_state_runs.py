"""Converting runs between the H1, curl-form and Lie-Poisson models, in buoyancy and entropy form (convert_state.py)."""

import pytest
import yaml

pytest.importorskip("firedrake")

import numpy as np
from firedrake import CheckpointFile, assemble, dx, inner

from tests.workflow_runs import run_optimization, run_workflow_main
from workflows.common import dump_yaml, load_run_directory, load_yaml, read_csv
from workflows.convert_state import StateConverter, convert_run, converted_parameters

pytestmark = pytest.mark.integration

NUM_STEPS = 2


def cfg(name, entropy=False):
    """A small cfg from tests/, with a coarse mesh of its own and, if entropy, the entropy density as a variable."""
    with open(f"tests/{name}.cfg") as handle:
        parameters = yaml.safe_load(handle)
    if entropy:
        parameters["model"]["thermo_variable"] = "entropy"
    return parameters


@pytest.fixture(scope="module")
def h1_run(tmp_path_factory):
    """A short moist H1 run with phase change, from a slightly supersaturated state after the first step."""
    from run_model import run_model

    parameters = cfg("mtswe-h1")
    parameters["model"]["forcing_terms"] = ["hyperviscosity", "dg1limiter", "threewayphysics"]
    parameters["threewayphysics"].update(k_r=5.0, q_p=1.0e-4)
    parameters["timestepping"].update(num_steps=NUM_STEPS, timestepper_list=["RK4", "Euler", "SSPRK43", "Euler"],
                                      termlist=[["model"], ["hyperviscosity"], ["dg1limiter"], ["threewayphysics"]],
                                      subcycle_list=[2, 1, 2, 1])
    run_dir = tmp_path_factory.mktemp("h1")
    parameters["output"].update(outfile_name=str(run_dir / "sim"), output_freq=1, stat_freq=1)
    dump_yaml(parameters, run_dir / "run.cfg")
    run_model(parameters)
    return load_run_directory(run_dir)


def convert(run, target, out_dir):
    """Convert a run to a cfg's model; returns (rows of conversion.csv, the converted run)."""
    rows = convert_run(run, converted_parameters(run["parameters"], target), out_dir)
    return rows, load_run_directory(out_dir)


def states(run, index):
    """{variable: Function} of a run at an output index, on a mesh of its own."""
    from workflows.truth_checks import state_variables

    with CheckpointFile(str(run["checkpoint"]), "r") as checkpoint:
        mesh = checkpoint.load_mesh()
        return {name: checkpoint.load_function(mesh, name, idx=index) for name in state_variables(run["parameters"])}


def test_h1_to_lie_poisson_in_entropy_form(h1_run, tmp_path):
    """Every total is kept, the water is copied, and the energy is that of the H1 state up to the projection."""
    rows, converted = convert(h1_run, cfg("mtswe-lp", entropy=True), tmp_path / "lp")
    assert len(rows) == NUM_STEPS + 1
    assert [row["time"] for row in rows] == pytest.approx([k * h1_run["parameters"]["timestepping"]["dt"] for k in range(NUM_STEPS + 1)])
    for row in rows:
        for name in ("h", "Eta", "Qv", "Qc", "Qr"):
            assert abs(row[f"total_{name}__change"]) < 1e-12, name
        assert abs(row["total_water__change"]) < 1e-12
        assert 0 < abs(row["total_energy__change"]) < 1e-2
        assert 0 < row["saturation_error__rms"] <= row["saturation_error__max"] < 0.1
    source, target = states(h1_run, NUM_STEPS), states(converted, NUM_STEPS)
    assert list(target) == ["m", "h", "Eta", "Qv", "Qc", "Qr"]
    assert source["Qc"].dat.data_ro.max() > 0
    for name in ("Qv", "Qc", "Qr"):
        old, new = source[name].dat.data_ro, target[name].dat.data_ro
        assert np.sort(new) == pytest.approx(np.sort(old), abs=1e-12)
    # the momentum: total and size of h v
    degree = dx(degree=12)
    old = [float(assemble(source["h"] * source["v"][i] * degree)) for i in (0, 1)]
    new = [float(assemble(target["m"][i] * degree)) for i in (0, 1)]
    assert new == pytest.approx(old, abs=1e-12)
    size = float(assemble(inner(source["h"] * source["v"], source["h"] * source["v"]) * degree))
    # an L2 projection does not increase the norm; on this coarse mesh it loses about 6 %
    assert 0.9 * size < float(assemble(inner(target["m"], target["m"]) * degree)) <= size * (1 + 1e-12)


def test_same_model_is_the_identity(h1_run, tmp_path):
    """A conversion to the run's own model copies every variable."""
    rows, converted = convert(h1_run, h1_run["parameters"], tmp_path / "h1")
    for index in range(NUM_STEPS + 1):
        old, new = states(h1_run, index), states(converted, index)
        for name in old:
            assert np.array_equal(old[name].dat.data_ro, new[name].dat.data_ro), name
    assert max(row["saturation_error__max"] for row in rows) < 1e-14


def test_both_forms_describe_the_same_state(h1_run, tmp_path):
    """Buoyancy form directly, or through entropy form and curl form, up to the projection errors."""
    _, direct = convert(h1_run, cfg("mtswe-lp"), tmp_path / "direct")
    _, entropy = convert(h1_run, cfg("mtswe-cf", entropy=True), tmp_path / "entropy")
    _, back = convert(entropy, cfg("mtswe-lp"), tmp_path / "back")
    first, second = states(direct, NUM_STEPS), states(back, NUM_STEPS)
    for name, tolerance in (("h", 1e-12), ("S", 2e-2), ("m", 2e-1)):
        a, b = first[name].dat.data_ro, second[name].dat.data_ro
        assert np.linalg.norm(a - b) <= tolerance * np.linalg.norm(a - a.mean(axis=0)), name


def test_the_error_falls_with_resolution():
    """The change of q_v - q_sat of the initial vortices, H1 to LP in both forms, on 6 and 12 cells."""
    from dimswe.logger import EmptyLogger
    from dimswe.models import get_model

    errors = {}
    for entropy in (False, True):
        for cells in (6, 12):
            source, target = cfg("mtswe-h1"), cfg("mtswe-lp", entropy)
            source["mesh"].update(nx=cells, ny=cells)
            h1 = get_model(source, EmptyLogger(), has_dynamics_statistics=False)
            state, state_sub, _ = h1.get_x_var("state")
            h1.initialize(state_sub, h1.get_t_var())
            lp = get_model(converted_parameters(source, target), EmptyLogger(), mesh=h1.mesh, has_dynamics_statistics=False)
            lp.initialize(lp.get_x_var("initial")[1], lp.get_t_var())
            converter = StateConverter(lp, h1.get_x_var_list(), state)
            converter.convert(state)
            errors[entropy, cells] = converter.report()["saturation_error__rms"]
        assert errors[entropy, 12] < 0.4 * errors[entropy, 6], errors


def test_optimization_and_validation_on_a_converted_run(h1_run, tmp_path, monkeypatch):
    """A Lie-Poisson model is trained on the H1 run, which it rejects unconverted, and validated from the same state."""
    from workflows import convert_state, validate

    target = cfg("mtswe-lp-physics")
    dump_yaml(target, tmp_path / "lp.cfg")
    spec = {"optimization_name": "lp", "truth": {"runs": [str(tmp_path / "converted")]}, "target": "coeffs",
            "model_changes": {"overrides": {"model.poisson_bracket": "lp"}},
            "parameters": {"thermodynamics.L": {"initial": 0.012}, "thermodynamics.alpha": {"fixed": True}},
            "window": {"num_steps": NUM_STEPS}, "losses": [{"type": "final"}], "optimizer": {"maxiter": 1}}
    changes = {"model.type": "metriplectic", "model.poisson_bracket": "lp"}
    with pytest.raises((ValueError, RuntimeError), match="component by component"):
        run_optimization(monkeypatch, tmp_path, {**spec, "optimization_name": "raw", "model_changes": {"overrides": changes},
                                                 "truth": {"runs": [str(h1_run["run_dir"])]}})
    run_workflow_main(monkeypatch, convert_state, h1_run["run_dir"], "--target", tmp_path / "lp.cfg", "--out", tmp_path / "converted")
    assert load_yaml(tmp_path / "converted" / "conversion.yaml")["variables"] == ["m", "h", "S", "Qv", "Qc", "Qr"]
    name, result = next(iter(run_optimization(monkeypatch, tmp_path, spec).items()))
    # the source's constants are the true values
    assert result["parameters"]["thermodynamics.L"]["true"] == h1_run["parameters"]["thermodynamics"]["L"]

    job_dir = tmp_path / "opt" / "lp" / name
    run_workflow_main(monkeypatch, validate, job_dir, "--no-initial-guess", "--fields", "h", "S", "m")
    first = read_csv(job_dir / "validation" / "optimal" / "errors.csv")[0]
    assert all(first[f"{field}__rel_l2"] < 1e-13 for field in ("h", "S", "m"))
