"""Tests for black-box moist physics in a model (dimswe.black_box_physics).

- Configuration (any Firedrake).
- BlackBoxPhysics (Firedrake main; skipped elsewhere with the reason):
  - an untrained black box adds nothing; with the formula of threewayphysics in the network's place its sources are
    those of ThreeWayPhysics, on CF, LP and H1;
  - random weights do not conserve water, unlike learned rates;
  - the offline fit has no misfit for the truth's own sources, and these have no defects;
  - Taylor tests of the gradient and the Hessian-vector product in the weights.

Network, fit and penalties without a model: tests/unit/test_penalties.py.
"""

import numpy as np
import pytest
import yaml

pytest.importorskip("firedrake")

from firedrake import assemble  # noqa: E402

from dimswe.black_box_physics import parse_black_box_config  # noqa: E402
from dimswe.ml.compat import incompatibility_message, learned_components_problems  # noqa: E402
from dimswe.models import metric_bracket_names  # noqa: E402
from tests.gradient_helpers import (  # noqa: E402
    assert_repeatable,
    assert_taylor_convergence,
    build_model,
    flat,
    hessian_taylor_test,
    reduced_taylor_test,
    setup_problem,
)
from tests.moist_helpers import direction, jax_analytic_sources, physics_stage_data  # noqa: E402
from tests.unit.test_neural_physics import (  # noqa: E402
    BASE_CFGS,
    analytic_physics,
    branch_switching_state,
    physics_term,
    randomize_weights,
    slightly_supersaturated,
)

_PROBLEMS = learned_components_problems()
needs_learned_components = pytest.mark.skipif(
    bool(_PROBLEMS), reason="learned components unsupported here: "
    + (incompatibility_message(_PROBLEMS) if _PROBLEMS else ""))
NAME = 'blackboxphysics'


def write_cfg(tmp_path, bracket='cf', **block):
    """Write a moist test cfg (CF, LP or H1) with blackboxphysics as its physics; the threewayphysics block stays."""
    with open(BASE_CFGS[bracket]) as handle:
        parameters = yaml.safe_load(handle)
    stepping = parameters['timestepping']
    if bracket == 'h1':
        parameters['model']['forcing_terms'] = list(parameters['model']['forcing_terms']) + [NAME]
        for key, value in (('termlist', [NAME]), ('timestepper_list', 'Euler'), ('subcycle_list', 1)):
            stepping[key] = list(stepping[key]) + [value]
    else:
        parameters['model']['forcing_terms'] = [NAME]
        stepping['termlist'] = [['model'], [NAME]]
    parameters[NAME] = {'hidden': [8], 'seed': 3, **block}
    path = tmp_path / f"black-box-{bracket}.cfg"
    path.write_text(yaml.safe_dump(parameters), encoding="utf-8")
    return str(path)


# ---------------------------------------------------------------------------------------------
# Configuration (any Firedrake)
# ---------------------------------------------------------------------------------------------

def test_config():
    """Defaults, conversions, and that empty entries mean the default."""
    config = parse_black_box_config({NAME: None})
    assert (config.rate_scale, config.features, config.weights_file) == (0.1, 'scaled', None)
    config = parse_black_box_config({NAME: {'hidden': [4, 4], 'rate_scale': 1, 'weights_file': None}})
    assert config.hidden == (4, 4) and config.rate_scale == 1.0


@pytest.mark.parametrize("parameters, match", [
    ({}, "needs a 'blackboxphysics' block"),
    ({NAME: {'mode': 'rates'}}, "unknown blackboxphysics keys"),
    ({NAME: {'k_r': 0.1}}, "unknown blackboxphysics keys"),
    ({NAME: {'hidden': []}}, "blackboxphysics.hidden"),
    ({NAME: {'heating_scale': 0.0}}, "heating_scale must be positive"),
    ({NAME: {'features': 'raw'}}, "blackboxphysics.features must be one of"),
    ({NAME: {}, 'model': {'thermo_variable': 'entropy'}}, "buoyancy"),
])
def test_config_errors(parameters, match):
    """Invalid blocks are rejected before anything is built."""
    with pytest.raises(ValueError, match=match):
        parse_black_box_config(parameters)


def test_not_together_with_the_phase_change_bracket():
    """A black box carries the phase change, so threewaymetric cannot be active as well."""
    with pytest.raises(ValueError, match="already carries the phase change"):
        metric_bracket_names({'model': {'metric_bracket': 'threewaymetric', 'forcing_terms': [NAME]}})


# ---------------------------------------------------------------------------------------------
# In a model (Firedrake main)
# ---------------------------------------------------------------------------------------------

@needs_learned_components
@pytest.mark.jax
@pytest.mark.parametrize("bracket", ["cf", "h1"])
def test_untrained_and_random_black_box(tmp_path, bracket):
    """Untrained it adds nothing; with random weights it creates or destroys water."""
    setup = build_model(write_cfg(tmp_path, bracket))
    model = setup.model
    physics = physics_term(model, NAME)
    assert model.get_coeff_list() == [] and model.get_network_weight_names() == [NAME + '.weights']
    x_split, xhats = branch_switching_state(model)
    assert np.max(np.abs(flat(assemble(physics.rhs(x_split, setup.t0, None, xhats))))) == 0.0
    randomize_weights(physics, seed=1)
    sources = flat(assemble(physics.rhs(x_split, setup.t0, None, xhats)))
    water = direction(model, {'Qv': 1.0, 'Qc': 1.0, 'Qr': 1.0})
    assert abs(float(sources @ water)) > 1e-3 * float(np.sum(np.abs(sources * water)))


@needs_learned_components
@pytest.mark.jax
@pytest.mark.parametrize("bracket", ["cf", "lp", "h1"])
def test_analytic_sources_reproduce_three_way_physics(tmp_path, monkeypatch, bracket):
    """With the formula of threewayphysics as the network's outputs, the assembled sources are ThreeWayPhysics'."""
    cfg = write_cfg(tmp_path, bracket)
    with open(cfg) as handle:
        jax_analytic_sources(monkeypatch, yaml.safe_load(handle))
    setup = build_model(cfg)
    x_split, xhats = branch_switching_state(setup.model)
    learned = flat(assemble(physics_term(setup.model, NAME).rhs(x_split, setup.t0, None, xhats)))
    analytic = flat(assemble(analytic_physics(setup, NAME).rhs(x_split, setup.t0, None, xhats)))
    scale = np.max(np.abs(analytic))
    assert scale > 0
    assert np.allclose(learned, analytic, rtol=0, atol=1e-12 * scale)


@needs_learned_components
@pytest.mark.jax
@pytest.mark.parametrize("bracket", ["h1", "lp"])
def test_fit_and_penalties_are_exact_for_the_same_physics(monkeypatch, bracket):
    """The truth's own sources have no misfit in the offline fit, and no defects in water and energy.

    On H1 this needs the average of the buoyancy source over the cells that share a node, on LP the projection.
    """
    from workflows.penalties import SourcePenalties
    from workflows.pretrain_nn import black_box_loss

    owner, data = physics_stage_data(monkeypatch, BASE_CFGS[bracket], NAME)
    assert ('thermo_nodes' in data) == (bracket == 'h1')
    theta = np.zeros(owner.network.n_params)
    terms = {name: float(value) for name, value in black_box_loss(owner, data)[1](theta).items()}
    comm = owner.spaces.mesh.comm
    report = SourcePenalties(owner, data, {'water': 1.0, 'energy': 1.0, 'entropy': 1.0}, comm).report(theta)
    print(terms, report)
    assert set(terms) == {'S', 'Qv', 'Qc', 'Qr'} and max(terms.values()) < 1e-18
    assert max(report['relative_defects'][name] for name in ('water', 'energy')) < 1e-10


def black_box_problem(tmp_path, bracket):
    """(setup, x, scale): three steps from a slightly supersaturated state, observed twice, and random weights."""
    setup = setup_problem(3, obs_steps=[1, 3], prepare=slightly_supersaturated, cfg=write_cfg(tmp_path, bracket))
    x = 0.3 * np.random.default_rng(6).standard_normal(setup.model.get_weights_size())
    return setup, x, np.abs(x) + 1.0e-2


@needs_learned_components
@pytest.mark.jax
@pytest.mark.parametrize("bracket", ["cf", "h1"])
def test_gradient_in_the_weights(tmp_path, bracket):
    """Taylor test of the gradient, which is not zero."""
    setup, x, scale = black_box_problem(tmp_path, bracket)
    assert np.linalg.norm(setup.optimizer.reduced_problem(x, opt_type='coeffs').full_jac(x)) > 0
    along = np.random.default_rng(7).standard_normal(x.size)

    def run_test():
        """One Taylor test on a new problem."""
        make_problem = lambda: setup.optimizer.reduced_problem(x, opt_type='coeffs', scaling_factors=scale)
        return reduced_taylor_test(make_problem, along, eps_list=list(2.5e-3 * 0.5 ** np.arange(6)))

    _, remainders, rates = assert_repeatable(run_test)
    print(remainders, rates)
    assert_taylor_convergence(rates)


@needs_learned_components
@pytest.mark.jax
def test_hessp_in_the_weights(tmp_path):
    """Taylor test of the Hessian-vector product against gradient differences (CF)."""
    setup, x, scale = black_box_problem(tmp_path, 'cf')
    full_jac = setup.optimizer.reduced_problem(x, opt_type='coeffs').full_jac
    full_hessp = setup.optimizer.full_hessp('coeffs')
    along = 0.1 * scale * np.random.default_rng(8).standard_normal(x.size)
    _, remainders, rates, change = assert_repeatable(
        lambda: hessian_taylor_test(full_jac, full_hessp, x, along, eps_list=list(2.5e-3 * 0.5 ** np.arange(6))))
    print(remainders, rates)
    assert_taylor_convergence(rates, remainders=remainders, change=change)
