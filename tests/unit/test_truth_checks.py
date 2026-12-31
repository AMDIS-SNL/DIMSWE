"""Truth runs must fit the model being trained (workflows/truth_checks.py, opt_helpers.check_joint_initial_conditions).

The state variables must be the truth's, and jointly optimized runs must share everything the one model is built
from. The cfg checks are pure Python; the tests that build models need Firedrake and skip without it.
"""

from copy import deepcopy

import pytest

from workflows.common import PROJECT_ROOT, WORKFLOWS_DIR, dump_yaml, load_yaml, validate_target_and_losses
from workflows.learned import normalize_model_changes
from workflows.optimize_params import load_spec, plan_jobs
from workflows.truth_checks import check_joint_networks, check_state_variables, state_variables

EXAMPLES = WORKFLOWS_DIR / "examples"


def cfg(name, **sections):
    """Load a cfg by its path from the repository root, with changes given as section={key: value}."""
    parameters = load_yaml(PROJECT_ROOT / name)
    for section, changes in sections.items():
        parameters.setdefault(section.replace("initial_conditions", "initial-conditions"), {}).update(changes)
    return parameters


def truth_runs(*runs_parameters):
    """Run entries as resolve_truth_runs returns them, for cfgs without files."""
    return [{"run_name": f"run-{i}", "run_dir": None, "checkpoint": None, "parameters": parameters}
            for i, parameters in enumerate(runs_parameters)]


def write_spec(tmp_path, mode="joint", parameters=None, model_changes=None, overrides=None):
    """Write and load a coeffs spec that trains physics coefficients of a moist truth."""
    path = tmp_path / "optimize.cfg"
    dump_yaml({"optimization_name": "test", "truth": {"runs": ["unused"], "mode": mode}, "target": "coeffs",
               "parameters": parameters or {"threewayphysics.k_r": {"initial": 2.0e-6}},
               "model_changes": model_changes or {}, "overrides": overrides or {},
               "window": {"num_steps": 2}, "losses": [{"type": "final"}]}, path)
    return load_spec(path)


def moist_truth(name="cfg/mtswe-h1-physics.cfg", **sections):
    """A moist truth cfg whose steps are all saved, so any short window is available."""
    parameters = cfg(name, **sections)
    parameters["output"]["output_freq"] = 1
    parameters["timestepping"]["num_steps"] = 10
    return parameters


# ---------------------------------------------------------------------------------------------
# State variables
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("bracket, thermo_variable", [("lp", "buoyancy"), ("cf", "entropy"), ("lp", "entropy")])
def test_a_model_with_other_state_variables_is_rejected(tmp_path, bracket, thermo_variable):
    """H1 truth (v, h, S, ...) cannot be read as an LP (m) or entropy-form (Eta) state; planning a job says so."""
    changes = {"overrides": {"model.type": "metriplectic", "model.poisson_bracket": bracket,
                             "model.thermo_variable": thermo_variable}}
    spec = write_spec(tmp_path, mode="per-run", model_changes=changes)
    with pytest.raises(ValueError, match=r"truth run's state is \(v, h, S, Qv, Qc, Qr\).*component by component"):
        plan_jobs(spec, truth_runs(moist_truth(model={"thermo_variable": "buoyancy"})), tmp_path)


def test_overrides_are_part_of_the_checked_model(tmp_path):
    """The spec's overrides can change the state variables just as model_changes can."""
    spec = write_spec(tmp_path, mode="per-run", overrides={"model.poisson_bracket": "lp"})
    with pytest.raises(ValueError, match="component by component"):
        plan_jobs(spec, truth_runs(moist_truth("cfg/mtswe-cf-physics.cfg")), tmp_path)


def test_h1_truth_fits_a_curl_form_model():
    """H1 and the CF model in buoyancy form have the same variables, on different spaces."""
    truth = moist_truth()
    model = deepcopy(truth)
    model["model"].update({"type": "metriplectic", "poisson_bracket": "cf"})
    check_state_variables(truth, model, "test")


def test_models_without_known_names_must_have_the_truths_type():
    """Other models have no name list here, so only their type is compared."""
    advection = load_yaml(PROJECT_ROOT / "cfg" / "advection.cfg")
    assert state_variables(advection) is None
    check_state_variables(advection, deepcopy(advection), "test")
    with pytest.raises(ValueError, match="model.type is 'advection'"):
        check_state_variables(advection, moist_truth(), "test")


def test_pretraining_checks_the_state_variables():
    """pretrain_nn copies truth states onto the changed model too, before anything is loaded."""
    pytest.importorskip("firedrake")
    from workflows.pretrain_nn import gather_points

    # pretraining needs an architecture that does not start at the analytic energy
    truth = cfg("cfg/tswe-nn.cfg", neural_hamiltonian={"architecture": "mlp"})
    bracket = "lp" if truth["model"]["poisson_bracket"] == "cf" else "cf"
    spec = {"model_changes": normalize_model_changes({"overrides": {"model.poisson_bracket": bracket}}),
            "block": "neural_hamiltonian", "outputs": None}
    with pytest.raises(ValueError, match="pretraining on run-0.*component by component"):
        gather_points(spec, truth_runs(truth))


# (cfg, changes of the model section, tracers with initial conditions)
MODELS = {
    "h1-dry": ("tests/tswe_small.cfg", {}, {}),
    "h1-moist-tracers": ("tests/mtswe-h1.cfg", {"tracer_names": ["T1"]}, {"tracer_init_conds": ["gaussian"]}),
    "cf-dry": ("tests/mtswe-cf.cfg", {"hamiltonian": "tswe"}, {}),
    "cf-moist-tracers": ("tests/mtswe-cf.cfg", {"tracer_names": ["T1"]}, {"tracer_init_conds": ["gaussian"]}),
    "lp-moist": ("tests/mtswe-lp.cfg", {}, {}),
    "cf-entropy-tracers": ("tests/mtswe-cf.cfg", {"thermo_variable": "entropy", "tracer_names": ["T1"]},
                           {"tracer_init_conds": ["gaussian"]}),
    "lp-entropy": ("tests/mtswe-lp.cfg", {"thermo_variable": "entropy"}, {}),
}


@pytest.mark.parametrize("name", MODELS)
def test_state_variables_are_the_models_own(name):
    """The names read off the cfg are the built model's state vector, in order."""
    pytest.importorskip("firedrake")
    from dimswe.logger import EmptyLogger
    from dimswe.models import get_model
    from dimswe.parameters import get_parameters

    path, model_changes, initial_changes = MODELS[name]
    parameters = get_parameters(path)
    parameters["model"].update(model_changes)
    parameters["initial-conditions"].update(initial_changes)
    model = get_model(parameters, EmptyLogger(), has_dynamics_statistics=False)
    assert state_variables(parameters) == list(model.get_x_var_list())


# ---------------------------------------------------------------------------------------------
# Joint optimization: cfgs
# ---------------------------------------------------------------------------------------------

def test_joint_runs_may_have_different_initial_conditions():
    """The learned-Hamiltonian example: two vortex positions, one model."""
    spec = load_spec(EXAMPLES / "optimize_nn_hamiltonian.cfg")
    fixed = load_yaml(EXAMPLES / "truth_nn_hamiltonian.cfg")["fixed"]
    runs = []
    for ox in (0.1, 0.12):
        parameters = cfg("cfg/tswe-nn.cfg", initial_conditions={"ox": ox})
        for path, value in fixed.items():
            section, key = path.split(".")
            parameters[section][key] = value
        runs.append(parameters)
    jobs = plan_jobs(spec, truth_runs(*runs), EXAMPLES)
    assert jobs and all(len(job["truth_runs"]) == 2 for job in jobs)


@pytest.mark.parametrize("sections, path", [
    ({"threewayphysics": {"q_p": 5.0e-5}}, "threewayphysics.q_p"),
    ({"mesh": {"nx": 7}}, "mesh.nx"),
    ({"hyperviscosity": {"c0": 0.01}}, "hyperviscosity.c0"),
    ({"thermodynamics": {"L": 0.02}}, "thermodynamics.L"),
])
def test_joint_runs_of_different_models_are_rejected(tmp_path, sections, path):
    """A setting the spec does not mention would silently be the first run's for every run."""
    with pytest.raises(ValueError, match=f"'run-0' and 'run-1' differ in .*{path}"):
        plan_jobs(write_spec(tmp_path), truth_runs(moist_truth(), moist_truth(**sections)), tmp_path)


def test_joint_runs_may_differ_in_what_the_spec_sets(tmp_path):
    """Free parameters, fixed values and model_changes replace the truth's values."""
    runs = truth_runs(moist_truth(), moist_truth(threewayphysics={"k_r": 1.0e-6, "q_p": 5.0e-5}, hyperviscosity={"c0": 0.01}))
    parameters = {"threewayphysics.k_r": {"initial": 2.0e-6}, "threewayphysics.q_p": {"fixed": 1.0e-4}}
    changes = {"overrides": {"hyperviscosity.c0": 0.05}}
    assert plan_jobs(write_spec(tmp_path, parameters=parameters, model_changes=changes), runs, tmp_path)
    # fixed without a value keeps the truth's value, and the runs have two
    parameters["threewayphysics.q_p"] = {"fixed": True}
    with pytest.raises(ValueError, match="threewayphysics.q_p"):
        plan_jobs(write_spec(tmp_path, parameters=parameters, model_changes=changes), runs, tmp_path)


def test_joint_runs_may_differ_in_blocks_the_trained_model_does_not_use(tmp_path):
    """A truth's threewayphysics settings do not matter once another physics replaces it."""
    spec = write_spec(tmp_path, parameters={"thermodynamics.L": {"initial": 0.008}},
                      model_changes={"overrides": {"model.forcing_terms": []}})
    runs = truth_runs(moist_truth(), moist_truth(threewayphysics={"k_r": 1.0e-6}, plot={"static_plots": True}))
    assert plan_jobs(spec, runs, tmp_path)


def test_joint_runs_may_have_different_plot_units(tmp_path):
    """physical_scales only sets the units of the plots."""
    runs = truth_runs(moist_truth(physical_scales={"length": 5.0e6}), moist_truth(physical_scales={"length": 1.0e6}))
    assert plan_jobs(write_spec(tmp_path), runs, tmp_path)


def test_separate_runs_may_be_different_models(tmp_path):
    """With truth.mode: per-run every run has its own model."""
    runs = truth_runs(moist_truth(), moist_truth(mesh={"nx": 7}))
    assert len(plan_jobs(write_spec(tmp_path, mode="per-run"), runs, tmp_path)) == 2


def flow_truths(**seamount):
    """The two flows of the joint-models example, with changes to the second."""
    runs = []
    for name in ("truth_flow_vortices.cfg", "truth_flow_seamount.cfg"):
        sweep = load_yaml(EXAMPLES / name)
        parameters = load_yaml((EXAMPLES / sweep["template_cfg"]).resolve())
        for path, value in {**sweep["fixed"], "initial-conditions.subsaturation": 0.01}.items():
            section, key = path.split(".")
            parameters[section][key] = value
        runs.append(parameters)
    for section, changes in seamount.items():
        runs[1][section].update(changes)
    return truth_runs(*runs)


def test_joint_models_may_be_different_models(capsys):
    """The example's flows, and one with another mesh, make one job; the difference is printed."""
    spec = load_spec(EXAMPLES / "optimize_nn_physics_flows.cfg")
    for changes in ({}, {"mesh": {"nx": 20}}):
        (job,) = plan_jobs(spec, flow_truths(**changes), EXAMPLES)
        assert job["name"] == "joint-models__trajectory-2" and len(job["truth_runs"]) == 2
        assert ("also differ in mesh.nx (25 and 20)" in capsys.readouterr().out) == bool(changes)


def test_joint_models_must_share_the_time_step_and_the_networks():
    """Another time step, or other settings of a network, stop the planning."""
    spec = load_spec(EXAMPLES / "optimize_nn_physics_flows.cfg")
    with pytest.raises(ValueError, match="dt is"):
        plan_jobs(spec, flow_truths(timestepping={"dt": 1.0e-2}), EXAMPLES)

    # networks that come from the truth cfgs themselves
    def learned_truths(**block):
        """Two runs with a learned energy whose settings differ in the given ones."""
        runs = [cfg("cfg/tswe-nn.cfg"), cfg("cfg/tswe-nn.cfg", neural_hamiltonian=block)]
        for parameters in runs:
            parameters["output"]["output_freq"] = 1
        return truth_runs(*runs)

    spec = {**spec, "model_changes": normalize_model_changes(None), "parameters": {}, "networks": {}}
    assert check_joint_networks(spec, learned_truths()) is None
    with pytest.raises(ValueError, match=r"weights of neural_hamiltonian, but its settings \['seed'\] differ"):
        check_joint_networks(spec, learned_truths(seed=5))
    # a coefficient of the block may differ if the spec sets it
    scale = {"residual_scale": 0.5}
    with pytest.raises(ValueError, match="residual_scale"):
        check_joint_networks(spec, learned_truths(**scale))
    given = {"neural_hamiltonian.residual_scale": {"initial": 1.0e-3, "fixed": False}}
    check_joint_networks({**spec, "parameters": given}, learned_truths(**scale))


def test_joint_models_are_only_for_coefficients():
    """As joint mode: an initial state belongs to one run."""
    with pytest.raises(ValueError, match="'joint-models' is only supported for the coeffs target"):
        validate_target_and_losses("ic-params", [{"type": "final"}], "joint-models")
    validate_target_and_losses("coeffs", [{"type": "final"}], "joint-models")


# ---------------------------------------------------------------------------------------------
# Joint optimization: data from the initial condition
# ---------------------------------------------------------------------------------------------

def check_initial_conditions(base, section, changes):
    """Build the model of base with an initial-conditions section, and check it against a changed one."""
    pytest.importorskip("firedrake")
    from dimswe.parameters import get_parameters
    from workflows.opt_helpers import build_model, check_joint_initial_conditions

    first = get_parameters(base)
    if section is not None:
        first["initial-conditions"] = {"tracer_init_conds": [], "dg_tracer_init_conds": [], **section}
    second = deepcopy(first)
    second["initial-conditions"].update(changes)
    check_joint_initial_conditions(build_model(first, None), ["first", "second"], [first, second])


SEAMOUNT = {"name": "vortexovertopography", "topography_height": 0.1, "ox": 0.1, "subsaturation": 0.01}
WAVE = {"name": "gravitywave", "mode": "plane-wave", "amplitude": 1.0e-3}
VORTEX = {"name": "doublevortex", "ox": 0.1, "oy": 0.1, "Bu": 13.8, "Ro": 0.84}


@pytest.mark.parametrize("base, section, changes", [
    ("tests/tswe_small.cfg", None, {"ox": 0.12}),
    ("tests/tswe_small.cfg", WAVE, {"amplitude": 2.0e-3}),
    ("tests/mtswe-cf.cfg", SEAMOUNT, {"ox": 0.15, "subsaturation": 0.02}),
    ("tests/tswe_small.cfg", VORTEX, {"Ro": 0.5}),
])
def test_different_initial_states_share_a_model(base, section, changes):
    """Vortex position, wave amplitude, initial humidity and Rossby number (at a fixed Bu) only change the initial state."""
    check_initial_conditions(base, section, changes)


@pytest.mark.parametrize("base, section, changes, different", [
    ("tests/mtswe-cf.cfg", SEAMOUNT, {"topography_height": 0.05}, "bottom_topography"),
    ("tests/tswe_small.cfg", WAVE, {"Bu": 10.0}, "coriolis"),
    ("tests/tswe_small.cfg", VORTEX, {"Bu": 20.0}, "coriolis"),
])
def test_initial_conditions_that_change_the_model_are_rejected(base, section, changes, different):
    """Topography and rotation belong to the model, although the initial condition sets them."""
    with pytest.raises(ValueError, match=f"'first' and 'second' give it different {different}\\."):
        check_initial_conditions(base, section, changes)
