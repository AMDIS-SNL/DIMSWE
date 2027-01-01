"""Workflow support for learned components (plans/jax-nn-plan.md section 6), without running a model.

Spec handling (model_changes, networks, second-order methods, weight decay), the
learned-model cfg used for optimization and validation, history columns, the weight-decay
wrapper and the pretraining spec. Everything here is pure Python and runs on any install.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from workflows.common import PROJECT_ROOT, WORKFLOWS_DIR, load_yaml
from workflows.learned import (
    active_learned_blocks,
    add_weight_decay,
    apply_model_changes,
    check_learned_optimizer,
    coefficient_sections,
    normalize_model_changes,
    normalize_network_specs,
    parameters_for_case,
    resolve_networks,
    set_weights_file,
    weight_file_paths,
)
from workflows.optimize_params import (
    DEFAULT_OPTIMIZER,
    HESSP_METHODS,
    History,
    check_spec_against_truth,
    load_spec,
    true_values,
)

EXAMPLES = WORKFLOWS_DIR / "examples"


def tswe_nn_truth():
    """The truth cfg of the learned-Hamiltonian twin: cfg/tswe-nn.cfg with teacher weights."""
    parameters = load_yaml(PROJECT_ROOT / "cfg" / "tswe-nn.cfg")
    parameters["neural_hamiltonian"]["weights_file"] = "runs/teachers/tswe-energy.npz"
    parameters["neural_hamiltonian"]["treat_as_coeffs"] = False
    return parameters


def physics_truth():
    """The analytic truth cfg of the physics example (cfg/mtswe-h1-physics.cfg)."""
    return load_yaml(PROJECT_ROOT / "cfg" / "mtswe-h1-physics.cfg")


# ---------------------------------------------------------------------------------------------
# Learned blocks and model changes
# ---------------------------------------------------------------------------------------------

def test_active_blocks_follow_parameter_vector_order():
    """The Hamiltonian comes first, then the forcing terms in order."""
    parameters = {"model": {"hamiltonian": "mtswe-nn", "forcing_terms": ["hyperviscosity", "neuralthreewayphysics"]}}
    assert active_learned_blocks(parameters) == ["neural_hamiltonian", "neuralthreewayphysics"]
    assert coefficient_sections(parameters) == ["neural_hamiltonian", "hyperviscosity", "neuralthreewayphysics"]
    assert active_learned_blocks({"model": {"hamiltonian": "tswe", "forcing_terms": ["threewayphysics"]}}) == []


def mobility_parameters(model_type="metriplectic"):
    """A cfg with a learned Hamiltonian, threewaymetric with a mobility network and neuralthreewayphysics listed."""
    return {"model": {"type": model_type, "hamiltonian": "mtswe-nn", "metric_bracket": "threewaymetric",
                      "forcing_terms": ["hyperviscosity"]},
            "thermodynamics": {"L": 0.01},
            "threewaymetric": {"k_cv": 1.0e-3, "networks": {"mobility": {"mode": "residual"}}}}


def test_mobility_network_block_order_and_weights_file():
    """threewaymetric is learned with networks.mobility: after the Hamiltonian (CF/LP), last on H1."""
    parameters = mobility_parameters()
    assert active_learned_blocks(parameters) == ["neural_hamiltonian", "threewaymetric"]
    assert coefficient_sections(parameters) == ["neural_hamiltonian", "thermodynamics", "threewaymetric",
                                                "hyperviscosity"]
    h1 = mobility_parameters("advdens-cf-h1")
    h1["model"]["hamiltonian"] = "mtswe"
    h1["model"]["forcing_terms"] = ["hyperviscosity", "neuralthreewayphysics"]
    assert active_learned_blocks(h1) == ["neuralthreewayphysics", "threewaymetric"]
    assert coefficient_sections(h1) == ["thermodynamics", "hyperviscosity", "neuralthreewayphysics", "threewaymetric"]
    # without networks.mobility (or without the bracket) there is no learned mobility
    parameters["threewaymetric"].pop("networks")
    assert active_learned_blocks(parameters) == ["neural_hamiltonian"]
    parameters = mobility_parameters()
    parameters["thermoviscousmetric"] = {"nu": 1.0e-4}
    parameters["model"]["metric_bracket"] = ["thermoviscousmetric", "threewaymetric"]
    assert coefficient_sections(parameters)[:4] == ["neural_hamiltonian", "thermodynamics", "thermoviscousmetric", "threewaymetric"]
    parameters["model"]["metric_bracket"] = "none"
    assert "threewaymetric" not in active_learned_blocks(parameters)
    # the weights file lives in networks.mobility
    parameters = mobility_parameters()
    set_weights_file(parameters, "threewaymetric", "w.npz")
    assert parameters["threewaymetric"]["networks"]["mobility"]["weights_file"] == "w.npz"
    assert "weights_file" not in parameters["threewaymetric"]


def test_transport_network_block_order_and_weights_file():
    """The networks of several metric brackets follow model.metric_bracket; each has its own weights file."""
    parameters = mobility_parameters()
    parameters["thermoviscousmetric"] = {"nu": 1.0e-4, "networks": {"transport": {}}}
    parameters["model"]["metric_bracket"] = ["thermoviscousmetric", "threewaymetric"]
    assert active_learned_blocks(parameters) == ["neural_hamiltonian", "thermoviscousmetric", "threewaymetric"]
    set_weights_file(parameters, "thermoviscousmetric", "w.npz")
    assert parameters["thermoviscousmetric"]["networks"]["transport"]["weights_file"] == "w.npz"
    parameters["model"].update(type="advdens-cf-h1", hamiltonian="mtswe", forcing_terms=["neuralthreewayphysics"])
    assert active_learned_blocks(parameters) == ["neuralthreewayphysics", "thermoviscousmetric", "threewaymetric"]
    parameters["thermoviscousmetric"]["networks"] = {"transport": None}
    assert "thermoviscousmetric" not in active_learned_blocks(parameters)


def test_mobility_weights_in_validation_cfgs(tmp_path):
    """parameters_for_case points threewaymetric.networks.mobility at the case's weights."""
    files = weight_file_paths(tmp_path / "job", ["threewaymetric"])["threewaymetric"]
    result = {"target": "coeffs",
              "networks": {"threewaymetric": {"initial_weights_file": files["initial"],
                                              "optimal_weights_file": files["optimal"]}}}
    optimal = parameters_for_case(mobility_parameters(), result, "optimal")
    assert optimal["threewaymetric"]["networks"]["mobility"]["weights_file"] == files["optimal"]


def test_model_changes_add_blocks_then_apply_overrides():
    """Blocks are added first, so overrides can set entries of a new block; the truth is not changed."""
    truth = physics_truth()
    changes = {"blocks": {"neuralthreewayphysics": {"mode": "residual", "k_r": 3.0e-6}},
               "overrides": {"model.forcing_terms": ["neuralthreewayphysics"], "neuralthreewayphysics.k_r": 2.0e-6}}
    parameters = apply_model_changes(truth, changes)
    assert parameters["model"]["forcing_terms"] == ["neuralthreewayphysics"]
    assert parameters["neuralthreewayphysics"] == {"mode": "residual", "k_r": 2.0e-6}
    assert "neuralthreewayphysics" not in truth and truth["model"]["forcing_terms"][-1] == "threewayphysics"
    with pytest.raises(KeyError, match="unknown configuration path"):
        apply_model_changes(truth, {"overrides": {"neuralthreewayphysics.k_r": 2.0e-6}})
    with pytest.raises(ValueError, match="unknown keys"):
        normalize_model_changes({"override": {}})


@pytest.mark.parametrize("networks, match", [
    ({"hyperviscosity": {}}, "not a learned component"),
    ({"neural_hamiltonian": {"train": True}}, "unknown keys"),
    ({"neural_hamiltonian": {"scale": 0.0}}, "must be positive"),
    ({"neural_hamiltonian": {"fixed": "yes"}}, "true or false"),
])
def test_network_spec_errors(networks, match):
    """Invalid networks sections are rejected when the spec is loaded."""
    with pytest.raises(ValueError, match=match):
        normalize_network_specs(networks)


def test_networks_default_to_trained_for_coeffs_and_fixed_for_initial_conditions():
    """coeffs trains every active network; ic targets keep them fixed and reject trained ones."""
    truth = tswe_nn_truth()
    assert resolve_networks({"target": "coeffs", "networks": {}}, truth) == {"neural_hamiltonian": {"free": True, "scale": 1.0}}
    assert resolve_networks({"target": "ic-params", "networks": {}}, truth)["neural_hamiltonian"]["free"] is False
    # coeffs+ic-field optimizes the parameters too, so it trains them like coeffs (section 8.3)
    assert resolve_networks({"target": "coeffs+ic-field", "networks": {}}, truth)["neural_hamiltonian"]["free"] is True
    assert resolve_networks({"target": "ic-field", "networks": {}}, truth)["neural_hamiltonian"]["free"] is False
    with pytest.raises(ValueError, match="only optimizes the initial condition"):
        resolve_networks({"target": "ic-params", "networks": normalize_network_specs({"neural_hamiltonian": {}})}, truth)
    with pytest.raises(ValueError, match="does not use"):
        resolve_networks({"target": "coeffs", "networks": normalize_network_specs({"neuralthreewayphysics": {}})}, truth)


def test_second_order_methods_are_allowed_with_network_weights():
    """Hessian-vector products cover network weights, so every method passes; weight decay needs weights."""
    truth = tswe_nn_truth()
    for method in HESSP_METHODS:
        check_learned_optimizer({**DEFAULT_OPTIMIZER, "method": method}, truth)
    check_learned_optimizer({**DEFAULT_OPTIMIZER, "method": "trust-constr", "weight_decay": 1e-3}, truth)
    with pytest.raises(ValueError, match="model has none"):
        check_learned_optimizer({**DEFAULT_OPTIMIZER, "weight_decay": 1e-3}, physics_truth())


# ---------------------------------------------------------------------------------------------
# Optimization specs
# ---------------------------------------------------------------------------------------------

def test_hamiltonian_example_spec_against_its_truth():
    """The twin example: residual_scale fixed, the energy network trained, no true value for weights."""
    spec = load_spec(EXAMPLES / "optimize_nn_hamiltonian.cfg")
    check_spec_against_truth(spec, tswe_nn_truth())
    assert spec["optimizer"]["weight_decay"] == 0.0


def test_physics_example_spec_against_its_truth():
    """The physics example adds the neuralthreewayphysics block to the analytic truth."""
    spec = load_spec(EXAMPLES / "optimize_nn_physics.cfg")
    check_spec_against_truth(spec, physics_truth())
    # without model_changes the block and its coefficients do not exist
    spec["model_changes"] = normalize_model_changes(None)
    with pytest.raises(KeyError, match="unknown configuration path"):
        check_spec_against_truth(spec, physics_truth())


def test_spec_with_learned_components_accepts_second_order_methods(tmp_path):
    """trust-constr (Hessian-vector products) with the learned Hamiltonian passes the truth check."""
    text = (EXAMPLES / "optimize_nn_hamiltonian.cfg").read_text(encoding="utf-8")
    assert "method: L-BFGS-B" in text
    path = tmp_path / "spec.cfg"
    path.write_text(text.replace("method: L-BFGS-B", "method: trust-constr"), encoding="utf-8")
    spec = load_spec(path)
    assert spec["optimizer"]["method"] == "trust-constr"
    check_spec_against_truth(spec, tswe_nn_truth())


@pytest.mark.parametrize("name, method", [("optimize_nn_hamiltonian_newton_cg.cfg", "Newton-CG"),
                                          ("optimize_nn_hamiltonian_trust_constr.cfg", "trust-constr")])
def test_second_order_twin_examples(name, method):
    """The second-order twin examples load, pass the truth check, and differ only in name and optimizer."""
    spec = load_spec(EXAMPLES / name)
    assert spec["optimizer"]["method"] == method
    check_spec_against_truth(spec, tswe_nn_truth())
    first_order, second_order = load_yaml(EXAMPLES / "optimize_nn_hamiltonian.cfg"), load_yaml(EXAMPLES / name)
    for key in set(first_order) | set(second_order):
        if key not in ("optimization_name", "optimizer"):
            assert first_order.get(key) == second_order.get(key), key


def test_networks_alone_need_something_free(tmp_path):
    """A learned spec may have no free coefficient, but then a network must be trained."""
    text = (EXAMPLES / "optimize_nn_hamiltonian.cfg").read_text(encoding="utf-8")
    path = tmp_path / "spec.cfg"
    path.write_text(text.replace("neural_hamiltonian: {scale: 1.0}", "neural_hamiltonian: {fixed: true}"),
                    encoding="utf-8")
    with pytest.raises(ValueError, match="must be free"):
        check_spec_against_truth(load_spec(path), tswe_nn_truth())


@pytest.mark.parametrize("value", [-1.0, "big", True])
def test_weight_decay_must_be_nonnegative(tmp_path, value):
    """optimizer.weight_decay is validated with the optimizer section."""
    import yaml

    spec = yaml.safe_load((EXAMPLES / "optimize_nn_hamiltonian.cfg").read_text(encoding="utf-8"))
    spec["optimizer"]["weight_decay"] = value
    path = tmp_path / "spec.cfg"
    path.write_text(yaml.safe_dump(spec), encoding="utf-8")
    with pytest.raises(ValueError, match="weight_decay"):
        load_spec(path)


def test_true_values_skip_parameters_the_truth_does_not_have():
    """Coefficients of a block added by model_changes have no true value."""
    job = {"truth_runs": [{"parameters": physics_truth()}]}
    values = true_values(job, ["neuralthreewayphysics.k_r", "thermodynamics.L"])
    assert values == {"thermodynamics.L": 0.01}


# ---------------------------------------------------------------------------------------------
# History, validation cfgs, weight decay
# ---------------------------------------------------------------------------------------------

def test_history_records_network_norms_instead_of_weights():
    """One column per coefficient, and per network its norm and its change from the start."""
    initial = np.array([1.0, 0.0])
    history = History(["a.b"], networks=[("neural_hamiltonian", 1, 3, initial)])
    history(0, np.array([2.0, 1.0, 0.0]), 1.0, 0.1)
    history(1, np.array([2.5, 3.0, 4.0]), 0.5, 0.01)
    assert list(history.rows[0]) == ["iteration", "loss", "grad_norm", "a.b", "neural_hamiltonian.weights_norm",
                                     "neural_hamiltonian.weights_change"]
    assert history.rows[1]["neural_hamiltonian.weights_norm"] == pytest.approx(5.0)
    assert history.rows[1]["neural_hamiltonian.weights_change"] == pytest.approx(np.hypot(2.0, 4.0))
    with pytest.raises(ValueError, match="expected 3"):
        history(2, np.array([1.0, 2.0]), 0.1, 0.1)


def test_validation_cfgs_use_the_trained_model_and_weights(tmp_path):
    """Validation applies the job's model_changes and points each network at the case's weights."""
    from workflows.validate import case_parameters

    files = weight_file_paths(tmp_path / "job", ["neural_hamiltonian"])["neural_hamiltonian"]
    result = {
        "target": "coeffs",
        "model_changes": normalize_model_changes({"overrides": {"neural_hamiltonian.weights_file": None}}),
        "networks": {"neural_hamiltonian": {"initial_weights_file": files["initial"],
                                            "optimal_weights_file": files["optimal"], "change_norm": 0.5}},
        "parameters": {"neural_hamiltonian.residual_scale": {"initial": 1e-3, "optimal": 2e-3, "free": True}},
    }
    optimal = case_parameters(result, "optimal", tswe_nn_truth())
    assert optimal["neural_hamiltonian"]["weights_file"] == files["optimal"]
    assert optimal["neural_hamiltonian"]["residual_scale"] == 2e-3
    assert optimal["neural_hamiltonian"]["treat_as_coeffs"] is False
    initial = case_parameters(result, "initial-guess", tswe_nn_truth())
    assert initial["neural_hamiltonian"]["weights_file"] == files["initial"]
    assert Path(files["optimal"]).name == "optimal__neural_hamiltonian.npz"
    # results without learned components keep the truth cfg
    assert parameters_for_case(physics_truth(), {"target": "coeffs"}, "optimal") == physics_truth()


def test_weight_decay_wraps_objective_gradient_and_hessp():
    """(lambda/2)||theta - theta0||^2 on the masked entries, with matching derivatives."""
    problem = SimpleNamespace(full_fun=lambda x: float(np.sum(x ** 2)), full_jac=lambda x: 2 * x,
                              full_hessp=lambda x, v: 2 * v)
    mask = np.array([False, True, True])
    theta0 = np.array([1.0, -1.0])
    add_weight_decay(problem, mask, theta0, 0.5)
    x = np.array([1.0, 2.0, 3.0])
    assert problem.full_fun(x) == pytest.approx(14.0 + 0.25 * (1.0 + 16.0))
    assert np.allclose(problem.full_jac(x), [2.0, 4.0 + 0.5, 6.0 + 2.0])
    assert np.allclose(problem.full_hessp(x, np.ones(3)), [2.0, 2.5, 2.5])
    # zero decay leaves the problem unchanged
    untouched = SimpleNamespace(full_fun=1, full_jac=2, full_hessp=None)
    add_weight_decay(untouched, mask, theta0, 0.0)
    assert (untouched.full_fun, untouched.full_jac) == (1, 2)


# ---------------------------------------------------------------------------------------------
# Pretraining specs, scripts and examples
# ---------------------------------------------------------------------------------------------

def test_pretraining_spec_and_block_checks(tmp_path):
    """The example loads; residual networks have nothing to pretrain."""
    from workflows.pretrain_nn import check_block, load_pretrain_spec

    spec = load_pretrain_spec(EXAMPLES / "pretrain_nn_hamiltonian.cfg")
    check_block(spec, apply_model_changes(tswe_nn_truth(), spec["model_changes"]))
    with pytest.raises(ValueError, match="mlp or icnn"):
        check_block(spec, tswe_nn_truth())
    physics = {**spec, "block": "neuralthreewayphysics"}
    parameters = apply_model_changes(physics_truth(), load_spec(EXAMPLES / "optimize_nn_physics.cfg")["model_changes"])
    with pytest.raises(ValueError, match="mode: rates"):
        check_block(physics, parameters)
    path = tmp_path / "bad.cfg"
    path.write_text("block: neural_hamiltonian\nepochs: 3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown pretraining spec keys"):
        load_pretrain_spec(path)
    # outputs may be left out: all truth outputs are used
    path.write_text("block: neuralthreewayphysics\n", encoding="utf-8")
    assert load_pretrain_spec(path)["outputs"] is None


@pytest.mark.parametrize("name, learned", [("optimize_threewaymetric.cfg", []),
                                           ("optimize_nn_mobility.cfg", ["threewaymetric"])])
def test_threewaymetric_example_specs_against_their_truth(name, learned):
    """The threewaymetric examples replace threewayphysics by the bracket on the H1 truth; k_cv is a coefficient."""
    spec = load_spec(EXAMPLES / name)
    check_spec_against_truth(spec, physics_truth())
    parameters = apply_model_changes(physics_truth(), spec["model_changes"])
    assert parameters["model"]["metric_bracket"] == "threewaymetric"
    assert "threewayphysics" not in parameters["model"]["forcing_terms"]
    assert active_learned_blocks(parameters) == learned
    assert list(resolve_networks(spec, parameters)) == learned
    assert "threewaymetric" in coefficient_sections(parameters)


@pytest.mark.parametrize("name, truth, learned, trained", [
    ("optimize_thermoviscous.cfg", "cfg/mtswe-lp-thermoviscous.cfg", [], {"nu", "kappa", "D_v"}),
    ("optimize_thermoviscous_cross.cfg", "cfg/mtswe-lp-thermoviscous.cfg", [], {"s_v_theta", "a_cv"}),
    ("optimize_nn_transport.cfg", "cfg/mtswe-h1-thermoviscous.cfg", ["thermoviscousmetric"], set())])
def test_thermoviscous_example_specs_against_their_truth(name, truth, learned, trained):
    """The examples train coefficients of the truth's bracket, or its network."""
    from dimswe.nondimensional import FlowNumbers
    from dimswe.thermoviscous import parse_thermoviscous_config

    spec, parameters = load_spec(EXAMPLES / name), load_yaml(PROJECT_ROOT / truth)
    check_spec_against_truth(spec, parameters)
    parameters = apply_model_changes(parameters, spec["model_changes"])
    assert active_learned_blocks(parameters) == learned == list(resolve_networks(spec, parameters))
    assert {path.split(".")[1] for path in spec["parameters"]} == trained
    config = parse_thermoviscous_config(parameters, FlowNumbers(Bu=13.8, Ro=0.84, Fr=0.226, flow_length=0.075))
    assert (config.network is not None) == bool(learned)


def test_hyperthermoviscous_blocks_in_the_workflow():
    """The example trains the strengths of the truth's bracket; with a network in the block the bracket is a learned component."""
    from dimswe.hyperthermoviscous import parse_hyperthermoviscous_config

    spec, parameters = load_spec(EXAMPLES / "optimize_hyperthermoviscous.cfg"), load_yaml(PROJECT_ROOT / "cfg/mtswe-h1-hyperthermoviscous.cfg")
    check_spec_against_truth(spec, parameters)
    assert active_learned_blocks(parameters) == [] and "hyperthermoviscousmetric" in coefficient_sections(parameters)
    assert {path.split(".")[1] for path in spec["parameters"]} == {"c_nu4", "c_kappa4"}
    assert parse_hyperthermoviscous_config(parameters).values["c_nu4"] == pytest.approx(0.0178)
    parameters["hyperthermoviscousmetric"]["networks"] = {"transport": {"hidden": [8]}}
    assert active_learned_blocks(parameters) == ["hyperthermoviscousmetric"]
    assert parse_hyperthermoviscous_config(parameters).network.outputs == ("c_nu4", "c_kappa4")


def test_the_h1_transport_truth_has_constant_coefficients(tmp_path, monkeypatch):
    """The truth of optimize_nn_transport.cfg: twice the coefficients the network starts from, no eddy viscosity, although its template
    cfg/mtswe-h1-thermoviscous.cfg has one; hyperviscosity in every place that switches it on."""
    from dimswe.nondimensional import FlowNumbers
    from dimswe.thermoviscous import parse_thermoviscous_config
    from tests.workflow_runs import run_workflow_main
    from workflows import generate_cfgs

    run_workflow_main(monkeypatch, generate_cfgs, EXAMPLES / "truth_thermoviscous_h1.cfg", "--output-dir", tmp_path)
    (path,) = tmp_path.glob("*.cfg")
    parameters = load_yaml(path)
    config = parse_thermoviscous_config(parameters, FlowNumbers(Bu=13.8, Ro=0.84, Fr=0.226, flow_length=0.075))
    nonzero = {name: value for name, value in config.values.items() if value != 0}
    assert nonzero == pytest.approx({"nu": 3.4e-4, "lam": 6.8e-4, "kappa": 3.4e-4, "D_v": 1.7e-4, "D_c": 1.7e-4, "D_r": 1.7e-4})
    assert "hyperviscosity" in parameters["model"]["forcing_terms"]
    timestepping = parameters["timestepping"]
    assert ["hyperviscosity"] in timestepping["termlist"]
    assert len(timestepping["termlist"]) == len(timestepping["timestepper_list"]) == len(timestepping["subcycle_list"])
    spec = load_spec(EXAMPLES / "optimize_nn_transport.cfg")
    check_spec_against_truth(spec, parameters)
    assert active_learned_blocks(apply_model_changes(parameters, spec["model_changes"])) == ["thermoviscousmetric"]


@pytest.mark.parametrize("name", ["truth_nn_hamiltonian.cfg", "optimize_nn_hamiltonian.cfg", "optimize_nn_physics.cfg",
                                  "optimize_threewaymetric.cfg", "optimize_nn_mobility.cfg",
                                  "pretrain_nn_hamiltonian.cfg", "pretrain_nn_physics.cfg",
                                  "optimize_nn_hamiltonian_newton_cg.cfg",
                                  "optimize_nn_hamiltonian_trust_constr.cfg"])
def test_learned_examples_are_valid_yaml(name):
    """The learned-component examples parse."""
    assert load_yaml(EXAMPLES / name)


def test_learned_example_cfgs_select_learned_components():
    """cfg/tswe-nn.cfg and cfg/mtswe-cf-nnphysics.cfg activate their learned blocks."""
    assert active_learned_blocks(load_yaml(PROJECT_ROOT / "cfg" / "tswe-nn.cfg")) == ["neural_hamiltonian"]
    assert active_learned_blocks(load_yaml(PROJECT_ROOT / "cfg" / "mtswe-cf-nnphysics.cfg")) == ["neuralthreewayphysics"]
    # entropy-form learned energy with a learned mobility (CF), and a learned energy on H1
    assert active_learned_blocks(load_yaml(PROJECT_ROOT / "cfg" / "mtswe-cf-entropy-nn.cfg")) == ["neural_hamiltonian",
                                                                                      "threewaymetric"]
    assert active_learned_blocks(load_yaml(PROJECT_ROOT / "cfg" / "mtswe-h1-nn.cfg")) == ["neural_hamiltonian"]
    assert active_learned_blocks(load_yaml(PROJECT_ROOT / "cfg" / "mtswe-lp-entropy-threewaymetric.cfg")) == []


@pytest.mark.parametrize("name", ["pretrain_nn", "make_teacher_weights", "optimize_params", "run_pipeline"])
def test_wrappers_honour_dimswe_venv(name):
    """Every wrapper activates ${DIMSWE_VENV:-~/venv-firedrake}, so Firedrake main can be selected."""
    wrapper = (WORKFLOWS_DIR / f"{name}.sh").read_text(encoding="utf-8")
    assert 'source "${DIMSWE_VENV:-$HOME/venv-firedrake}/bin/activate"' in wrapper


def test_an_unused_thermoviscousmetric_block_does_not_separate_joint_truth_runs():
    """The block counts only when model.metric_bracket names the bracket."""
    from workflows.truth_checks import check_joint_parameters

    def run(name, nu, bracket):
        """A truth run with this viscosity and metric bracket."""
        return {"run_name": name, "parameters": {"model": {"type": "metriplectic", "metric_bracket": bracket, "forcing_terms": []},
                                                 "thermoviscousmetric": {"nu": nu}}}

    spec = {"parameters": {}, "overrides": {}, "model_changes": None}
    check_joint_parameters(spec, [run("a", 1e-4, "none"), run("b", 2e-4, "none")])
    with pytest.raises(ValueError, match="thermoviscousmetric.nu"):
        check_joint_parameters(spec, [run("a", 1e-4, "thermoviscousmetric"), run("b", 2e-4, "thermoviscousmetric")])
