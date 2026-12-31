"""Converting a run into a truth run of another shallow-water model: the cfgs (pure Python).

The states are tested in tests/integration/test_convert_state_runs.py, which needs Firedrake.
"""

from copy import deepcopy

import pytest

from workflows.common import PROJECT_ROOT, load_yaml
from workflows.convert_state import check_convertible, converted_parameters, summarize
from workflows.truth_checks import check_state_variables

H1, CF, LP = "cfg/mtswe-h1-physics.cfg", "cfg/mtswe-cf-physics.cfg", "cfg/mtswe-lp-physics.cfg"
LP_ENTROPY = "cfg/mtswe-lp-entropy-threewaymetric.cfg"


def cfg(name):
    """A cfg, by its path from the repository root."""
    return load_yaml(PROJECT_ROOT / name)


@pytest.mark.parametrize("source, target", [(H1, LP), (H1, LP_ENTROPY), (LP_ENTROPY, H1), (LP, CF), (CF, LP_ENTROPY)])
def test_the_converted_run_has_the_target_models_variables(source, target):
    """The converted run is accepted as truth of the target model, which the source run is not."""
    source, target = cfg(source), cfg(target)
    names, target_names = check_convertible(source, target)
    assert names != target_names
    converted = converted_parameters(source, target)
    check_state_variables(converted, target, "test")
    with pytest.raises(ValueError, match="component by component"):
        check_state_variables(source, target, "test")


def test_what_the_source_run_determines():
    """Mesh, flow, constants, times and shared physics come from the source; formulation and spaces from the target."""
    source, target = cfg(H1), cfg(LP)
    source["mesh"]["nx"] = 25
    source["initial-conditions"]["ox"] = 0.12
    source["thermodynamics"]["L"] = 0.009
    source["threewayphysics"]["k_r"] = 5.0
    source["timestepping"].update(dt=1.0e-2, num_steps=40)
    source["output"].update(output_freq=2, stat_freq=1)
    before = deepcopy((source, target))
    converted = converted_parameters(source, target)
    assert (source, target) == before
    for section in ("mesh", "initial-conditions", "thermodynamics", "threewayphysics"):
        assert converted[section] == source[section]
    assert converted["model"] == target["model"]
    assert converted["spatial-discretization"] == target["spatial-discretization"]
    stepping = converted["timestepping"]
    assert (stepping["dt"], stepping["num_steps"], stepping["dt_type"]) == (1.0e-2, 40, "direct")
    assert stepping["termlist"] == target["timestepping"]["termlist"]
    # statistics only where there are states
    assert (converted["output"]["output_freq"], converted["output"]["stat_freq"]) == (2, 2)


def test_unused_blocks_of_the_source_are_not_taken_over():
    """A leftover block of a term the source run did not use says nothing about the truth."""
    source, target = cfg("cfg/mtswe-h1-threewaymetric.cfg"), cfg(LP)
    source["threewayphysics"] = {"k_r": 99.0, "q_p": 0.5}
    assert converted_parameters(source, target)["threewayphysics"] == target["threewayphysics"]


def test_models_with_other_water_species_or_tracers_are_rejected():
    """Only the momentum and the thermodynamic density can be formed from another state."""
    with pytest.raises(ValueError, match="Only the momentum"):
        check_convertible(cfg(H1), cfg("cfg/tswe-gravitywave.cfg"))
    tracer = cfg(LP)
    tracer["model"]["tracer_names"] = ["T1"]
    with pytest.raises(ValueError, match="T1"):
        check_convertible(cfg(H1), tracer)
    with pytest.raises(ValueError, match="source run is not a shallow-water model"):
        check_convertible(cfg("cfg/advection.cfg"), cfg(LP))


def test_the_summary_keeps_the_worst_values():
    """Largest change in magnitude, with its sign, and the smallest minimum."""
    rows = [{"output_index": 0, "time": 0.0, "total_h__change": 1e-3, "min_Qc": 0.0},
            {"output_index": 1, "time": 0.1, "total_h__change": -2e-3, "min_Qc": -1e-6}]
    assert summarize(rows) == {"total_h__change": -2e-3, "min_Qc": -1e-6}
