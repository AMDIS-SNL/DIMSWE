"""Tests of the learned coefficients of ``thermoviscousmetric`` (plans/thermoviscous-metric-plan.md, phase 5).

They need Firedrake main and JAX (skipped elsewhere with the reason); the configuration is tested in
test_thermoviscous_config.py.

- the values of a network at the points of the cell rule and of the facet rule are those of the same UFL expression;
- residual mode starts at the scalar coefficients (LP, CF entropy form, H1, dry CF);
- random weights: energy, water and LP momentum to round-off, entropy production positive in every process;
- parameters: the weights follow the coefficients; a weights file round-trips; a tied λ follows the learned ν;
- the gradient in [coefficients, weights] passes a Taylor test.
"""
import numpy as np
import pytest

pytest.importorskip('firedrake')

from firedrake import FunctionSpace, TestFunction, assemble, exp  # noqa: E402

from dimswe.ml.compat import incompatibility_message, learned_components_problems  # noqa: E402
from dimswe.thermoviscous import THERMOVISCOUSMETRIC, THERMOVISCOUS_COEFFS  # noqa: E402
from tests.gradient_helpers import (assert_taylor_convergence, build_model, flat, reduced_taylor_test,  # noqa: E402
                                    setup_problem)
from tests.moist_helpers import direction  # noqa: E402
from tests.unit.test_thermoviscous_metric import (COEFFICIENTS, COUPLINGS, TERMS, assert_annihilated, assembled,  # noqa: E402
                                                  fill_smooth, functional_derivatives, metric_term, parameters_for)

_PROBLEMS = learned_components_problems()
pytestmark = [pytest.mark.jax, pytest.mark.skipif(bool(_PROBLEMS), reason='learned components unsupported here: '
                                                  + (incompatibility_message(_PROBLEMS) if _PROBLEMS else ''))]

#: every kind of coefficient: factors, slopes and couplings
EVERYTHING = dict(COEFFICIENTS, D_c=1.0e-3, **COUPLINGS)


def transport(**changes):
    """The ``networks`` entry of a small network."""
    return {'transport': {'hidden': [6], 'seed': 3, **changes}}


def randomize(metric, seed=5, scale=0.4):
    """Give every weight a random value."""
    from dimswe.ml.weights import set_weights
    values = scale * np.random.default_rng(seed).standard_normal(metric.network.n_params)
    set_weights(metric.weights, values)
    return values


@pytest.mark.parametrize('bracket, family', [('lp', 'Q'), ('lp', 'P-'), ('cf', 'P+')])
def test_networks_have_exact_values_on_cells_and_facets(bracket, family):
    """An operator on the nodal point space against the UFL expression of the same function, on both rules of the bracket."""
    from dimswe.assembly import PersistentAssembler
    from dimswe.ml.point_spaces import nodal_point_space
    from dimswe.ml.pointwise_operator import pointwise_operator
    import jax.numpy as jnp
    setup = build_model(parameters=parameters_for(bracket, family=family))
    _, _, _, split_ = assembled(setup)
    measures, h, qv = metric_term(setup.model).measures, split_['h'], split_['Qv'] / split_['h']
    operator = pointwise_operator(lambda z: jnp.exp(z[0] * z[1]), nodal_point_space(setup.model.mesh, metric_term(setup.model).degree), 2)(h, qv)
    test = TestFunction(FunctionSpace(setup.model.mesh, 'DG', 0))
    expected = exp(h * qv)
    pairs = [(operator * test * measures.dx, expected * test * measures.dx)]
    pairs += [(operator(side) * test(side) * measures.dS, expected(side) * test(side) * measures.dS) for side in '+-']
    for got, want in pairs:
        want = PersistentAssembler(want).assemble_flat()
        np.testing.assert_allclose(PersistentAssembler(got).assemble_flat(), want, rtol=0, atol=1e-13 * np.abs(want).max())


@pytest.mark.parametrize('bracket, form, moist', [('lp', 'S', True), ('cf', 'Eta', True), ('h1', 'S', True), ('cf', 'S', False)])
def test_residual_mode_starts_at_the_scalar_coefficients(bracket, form, moist):
    """Zero last layer: the tendencies are those without the network."""
    block = EVERYTHING if moist else {'nu': 2e-3, 'kappa': 1.5e-3}
    scalar = build_model(parameters=parameters_for(bracket, form, moist, **block))
    learned = build_model(parameters=parameters_for(bracket, form, moist, networks=transport(), **block), mesh=scalar.model.mesh)
    assert metric_term(learned.model).config.network.outputs == tuple(name for name in THERMOVISCOUS_COEFFS if name in block)
    expected, actual = (assembled(setup, form)[0] for setup in (scalar, learned))
    assert np.abs(expected).max() > 0
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-11 * np.abs(expected).max())


@pytest.mark.parametrize('bracket, form, family, network', [
    ('lp', 'S', 'Q', {'strain_features': True}), ('cf', 'Eta', 'Q', {'mode': 'rates'}), ('h1', 'S', 'Q', {'strain_features': True}),
    ('lp', 'Eta', 'P-', {'strain_features': True}), ('cf', 'S', 'P+', {}), ('h1', 'S', 'P-', {})])
def test_random_weights_keep_the_structure(bracket, form, family, network):
    """Any weights: energy, water and momentum to round-off, and every process produces entropy."""
    setup = build_model(parameters=parameters_for(bracket, form, family=family, networks=transport(**network), **EVERYTHING))
    model, metric = setup.model, metric_term(setup.model)
    before = assembled(setup, form)[0]
    randomize(metric)
    rhs, _, full_sub, full_split = assembled(setup, form)
    assert np.abs(rhs - before).max() > 1e-2 * np.abs(before).max()  # the network changes the tendencies
    energy, entropy = functional_derivatives(model, full_sub, form)
    assert_annihilated(rhs, energy, 'energy')
    assert_annihilated(rhs, direction(model, {'Qv': 1.0, 'Qc': 1.0, 'Qr': 1.0}), 'water')
    if bracket == 'lp':
        uniform, uniform_sub, _ = model.get_x_var('uniform')
        uniform_sub['m'].dat.data[:, 0] = 1.0
        assert_annihilated(rhs, flat(uniform), 'momentum')
    production = {name: float(assemble(form_)) for name, form_ in metric.entropy_production_forms(full_split, {}).items()}
    assert min(production.values()) > 0
    assert -float(rhs @ entropy) == pytest.approx(sum(production.values()), rel=1e-10)


def test_parameters_and_weights_file(tmp_path):
    """Coefficients first, then the weights; save_weights and weights_file round-trip; λ = 2ν also when ν is learned."""
    from dimswe.ml.weights import get_weights
    block = dict(nu=2e-3, kappa=1e-3, networks=transport(outputs=['nu']))
    setup = build_model(parameters=parameters_for('lp', treat_as_coeffs=True, **block))
    model, metric = setup.model, metric_term(setup.model)
    assert model.get_coeff_list() == ['nu', 'kappa'] and model.get_network_weight_names() == [THERMOVISCOUSMETRIC + '.transport']
    assert model.get_parameter_size() == 2 + metric.network.n_params
    assert 'a network changes nu' in '\n'.join(model.term_reports())
    values = randomize(metric)
    path = str(tmp_path / 'transport.npz')
    metric.save_weights(path)
    block['networks']['transport']['weights_file'] = path
    loaded = build_model(parameters=parameters_for('lp', **block))
    assert np.array_equal(get_weights(metric_term(loaded.model).weights), values)
    _, _, _, full_split = assembled(loaded)
    coefficients = metric_term(loaded.model).coefficients(full_split, {})
    space = FunctionSpace(loaded.model.mesh, 'DG', 0)
    nu, lam = (assemble(coefficients[name] * TestFunction(space) * metric_term(loaded.model).measures.dx).dat.data_ro for name in ('nu', 'lam'))
    np.testing.assert_allclose(lam, 2 * nu, rtol=1e-13)
    assert np.ptp(nu) > 1e-3 * np.abs(nu).max() and np.min(nu) > 0


def test_the_factor_is_bounded():
    """However large the weights, the viscosity stays between 1/max_factor and max_factor times its scalar value."""
    setup = build_model(parameters=parameters_for('lp', nu=2e-3, networks=transport(max_factor=3.0)))
    metric = metric_term(setup.model)
    space, results = FunctionSpace(setup.model.mesh, 'DG', 0), []
    for seed in range(4):
        randomize(metric, seed=seed, scale=100.0)
        _, _, _, full_split = assembled(setup)
        averages = [assemble(value * TestFunction(space) * metric.measures.dx).dat.data_ro for value in (metric.coefficients(full_split, {})['nu'], full_split['h'] ** 0)]
        results.append(averages[0] / averages[1])
    assert 2e-3 / 3 * (1 - 1e-9) <= np.min(results) and np.max(results) <= 6e-3 * (1 + 1e-9)
    assert np.max(results) > 5e-3 or np.min(results) < 1e-3


@pytest.mark.slow
@pytest.mark.parametrize('bracket, family, network', [('h1', 'Q', {'strain_features': True}), ('lp', 'Q', {'mode': 'rates'}),
                                                      ('lp', 'P-', {'strain_features': True})])
def test_gradient_in_coefficients_and_weights(bracket, family, network):
    """Taylor test through three steps of the bracket's stage, with a learned factor and a learned slope."""
    parameters = parameters_for(bracket, family=family, nu=2e-3, kappa=1.5e-3, s_v_theta=2.0, treat_as_coeffs=True,
                                networks=transport(outputs=['nu', 's_v_theta'], **network))
    parameters['timestepping'].update(termlist=[TERMS], timestepper_list=['SSPRK33'], subcycle_list=[1])
    setup = setup_problem(3, obs_steps=[1, 3], parameters=parameters, prepare=lambda setup: fill_smooth(setup.model, setup.x0_sub, 'S'))
    model, rng = setup.model, np.random.default_rng(6)
    count = model.get_coeff_size()
    x = np.concatenate([1.2 * flat(setup.coeff), model.get_numpy_weights() + 0.1 * rng.standard_normal(model.get_weights_size())])
    scale = np.concatenate([model.get_coeff_scaling_factors(), np.ones(x.size - count)])
    problem = lambda: setup.optimizer.reduced_problem(x, opt_type='coeffs', scaling_factors=scale)
    _, remainders, rates = reduced_taylor_test(problem, rng.standard_normal(x.size), eps_list=list(2e-2 * 0.5 ** np.arange(6)))
    print(remainders, rates)
    assert_taylor_convergence(rates)
