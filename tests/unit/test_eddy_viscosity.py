"""Firedrake tests of the Smagorinsky viscosity of ``thermoviscousmetric`` (``C_s``, ``Pr_t``, ``Sc_t``).

The configuration and the formula are tested in test_thermoviscous_config.py. Here:

- energy, water and momentum to round-off, and entropy production positive by process, with nothing but the eddy viscosity;
- the tendencies converge to the strong form;
- a flow at rest or with a uniform velocity has no eddy viscosity, and the eddy parts are added to the constant ones;
- the statistic ``eddy_viscosity_max`` and the setup report;
- first and second derivatives in the three constants and in the state.
"""
import numpy as np
import pytest

pytest.importorskip('firedrake')

from firedrake import Function, FunctionSpace, SpatialCoordinate, TestFunction, as_vector, assemble, cos, dx, grad, inner, pi, sin, sym, tr  # noqa: E402

from dimswe.logger import EmptyLogger  # noqa: E402
from dimswe.models import get_model  # noqa: E402
from dimswe.thermoviscous import eddy_viscosity  # noqa: E402
from tests.gradient_helpers import (assert_repeatable, assert_taylor_convergence, build_model, flat, hessian_taylor_test,  # noqa: E402
                                    reduced_taylor_test, setup_problem)
from tests.moist_helpers import direction  # noqa: E402
from tests.unit.test_thermoviscous_metric import (TERMS, SmoothState, assert_annihilated, assembled, fill_smooth,  # noqa: E402
                                                  functional_derivatives, metric_term, parameters_for)

EDDY = {'C_s': 0.3, 'Pr_t': 0.8, 'Sc_t': 1.3}


@pytest.mark.parametrize('bracket, form, moist, family', [('lp', 'S', True, 'Q'), ('cf', 'Eta', True, 'Q'), ('h1', 'S', True, 'Q'),
                                                          ('cf', 'S', False, 'Q'), ('cf', 'S', True, 'P+')])
def test_the_eddy_viscosity_keeps_the_structure(bracket, form, moist, family):
    """Every constant coefficient is 0, so all of the dissipation is eddy viscosity and diffusivity."""
    block = EDDY if moist else {'C_s': 0.3, 'Pr_t': 0.8}
    setup = build_model(parameters=parameters_for(bracket, form, moist, family=family, **block))
    model, metric = setup.model, metric_term(setup.model)
    rhs, _, full_sub, full_split = assembled(setup, form)
    energy, entropy = functional_derivatives(model, full_sub, form)
    assert_annihilated(rhs, energy, 'energy')
    if moist:
        assert_annihilated(rhs, direction(model, {'Qv': 1.0, 'Qc': 1.0, 'Qr': 1.0}), 'water')
        assert np.abs(rhs[direction(model, {'Qr': 1.0}) != 0]).max() > 0  # Sc_t mixes cloud and rain too
    if bracket == 'lp':
        uniform, uniform_sub, _ = model.get_x_var('uniform')
        uniform_sub['m'].dat.data[:, 0] = 1.0
        assert_annihilated(rhs, flat(uniform), 'momentum')
    production = {name: float(assemble(form_)) for name, form_ in metric.entropy_production_forms(full_split, {}).items()}
    assert set(production) == {'shear', 'bulk', 'heat'} | ({'water'} if moist else set())
    assert min(production.values()) > 0
    assert -float(rhs @ entropy) == pytest.approx(sum(production.values()), rel=1e-10)


@pytest.mark.parametrize('bracket, form', [('lp', 'S'), ('cf', 'Eta'), ('h1', 'S')])
def test_tendencies_converge_to_the_strong_form(bracket, form):
    """With ``C_s Δ`` fixed the closure does not depend on the mesh; its tendencies converge at order >= 1.7."""
    length, constant = 0.05, {'nu': 1e-3, 'kappa': 5e-4, 'D_c': 2e-3}  # C_s Δ, and constant parts next to the eddy parts
    names, errors = ['m' if bracket == 'lp' else 'v', form, 'Qv', 'Qc', 'Qr'], []
    for n in (4, 8) if bracket == 'h1' else (6, 12):
        order = 3 if bracket == 'h1' else 2
        setup = build_model(parameters=parameters_for(bracket, form, n=n, C_s=length * n * order, Pr_t=EDDY['Pr_t'], Sc_t=EDDY['Sc_t'], **constant))
        model = setup.model
        rhs, *_ = assembled(setup, form, fill_smooth)
        state = SmoothState(model.mesh, model.dynamics.thermodynamics.entropy)
        strain = sym(grad(state.u))
        from firedrake import sqrt
        eddy = eddy_viscosity(length, 1.0, 2 * inner(strain, strain) - tr(strain) ** 2, sqrt)
        nu = constant['nu'] + eddy
        exact = state.tendencies({'nu': nu, 'lam': 2 * nu, 'kappa': constant['kappa'] + eddy / EDDY['Pr_t'], 'D_v': eddy / EDDY['Sc_t'],
                                  'D_c': constant['D_c'] + eddy / EDDY['Sc_t'], 'D_r': eddy / EDDY['Sc_t']})
        x, y = (2 * pi * X for X in SpatialCoordinate(model.mesh))
        scalar = cos(x + 0.3) * sin(y - 0.4) + 0.5 * sin(2 * x + y) + 0.4 * cos(y + 0.2) + 0.3 * sin(x)
        row = []
        for name in names:
            smooth = as_vector([scalar, sin(x - 0.5) + 0.7 * cos(x + y + 0.1)]) if name in 'mv' else scalar
            test, test_sub, _ = model.get_x_var('test')
            test_sub[name].project(smooth, solver_parameters={'ksp_type': 'preonly', 'pc_type': 'lu'})
            value = float(assemble(inner(smooth, exact[name]) * dx(degree=14)))
            size = float(assemble(abs(inner(smooth, exact[name])) * dx(degree=14)))
            row.append(abs(-float(rhs @ flat(test)) - value) / size)
        errors.append(row)
    errors = np.array(errors)
    print(names, errors)
    assert np.all(errors[1] < 0.05), errors
    assert np.log2(np.linalg.norm(errors[0]) / np.linalg.norm(errors[1])) > 1.7, errors


def eddy_viscosity_of(velocity):
    """Cell means of ν_t for a velocity (a function of the scaled coordinates) at uniform depth, with C_s Δ = 0.05."""
    def fill(model, sub, thermo_variable):
        """h = θ = 1 with this velocity."""
        x, y = SpatialCoordinate(model.mesh)
        model.dynamics.hamiltonian.bottom_topography.assign(0.0)
        for name, value in (('h', 1.0), ('S', 1.0), ('Qv', 0.6), ('Qc', 0.1), ('Qr', 0.0)):
            sub[name].assign(value)
        sub['m'].project(velocity(x, y))

    setup = build_model(parameters=parameters_for('lp', C_s=0.05 * 6 * 2, nu=1e-3))
    metric, full_split = metric_term(setup.model), assembled(setup, fill=fill)[3]
    test = TestFunction(FunctionSpace(setup.model.mesh, 'DG', 0))
    volume = assemble(test * metric.measures.dx).dat.data_ro
    return assemble(metric.coefficients(full_split, {})['nu'] * test * metric.measures.dx).dat.data_ro / volume - 1e-3


def test_only_deformation_makes_eddy_viscosity():
    """None for a uniform flow or pure convergence; ``(C_s Δ)² S`` for a shear, whichever way it points."""
    np.testing.assert_allclose(eddy_viscosity_of(lambda x, y: as_vector([0.3 + 0 * x, -0.2 + 0 * y])), 0.0, atol=1e-12)
    interior = np.zeros(36, dtype=bool)
    shear = eddy_viscosity_of(lambda x, y: as_vector([0.4 * (y - 0.5), 0 * x]))
    turned = eddy_viscosity_of(lambda x, y: as_vector([0.2 * (x - 0.5), -0.2 * (y - 0.5)]))
    convergent = eddy_viscosity_of(lambda x, y: as_vector([-0.2 * (x - 0.5), -0.2 * (y - 0.5)]))
    expected = eddy_viscosity(0.05, 1.0, 0.16)
    for values in (shear, turned):
        interior = np.isclose(values, expected, rtol=1e-8)
        assert interior.all(), values  # the strain is that inside the cells, so the jump at the periodic boundary does not enter
    assert np.abs(convergent).max() < 1e-12


def test_statistic_and_report():
    """``eddy_viscosity_max`` is the largest nodal value, and the log names the constants and the value at the initial strain rate."""
    setup = build_model(parameters=parameters_for('cf', **EDDY))
    model = get_model(setup.parameters, EmptyLogger(), has_dynamics_statistics=True, mesh=setup.model.mesh)
    state, state_sub, _ = model.get_x_var('state')
    fill_smooth(model, state_sub, 'S')
    model.create_statistics(state_sub, model.get_t_var(), {})
    model.compute_statistics(0, 0)
    statistics = {name: float(array[0]) for name, array in model.get_statistics().items()}
    x, y = (2 * pi * X for X in SpatialCoordinate(model.mesh))
    u = 0.2 * as_vector([sin(y) + 0.3 * cos(x), cos(x) + 0.2 * sin(x + y)])
    strain = sym(grad(u))
    fine = Function(FunctionSpace(model.mesh, 'DG', 6)).interpolate(2 * inner(strain, strain) - tr(strain) ** 2)
    expected = eddy_viscosity(EDDY['C_s'], (1 / 12) ** 2, fine.dat.data_ro.max())
    assert statistics['eddy_viscosity_max'] == pytest.approx(expected, rel=0.15)
    assert statistics['entropy_production_water'] > 0
    report = '\n'.join(model.term_reports())
    assert 'C_s = 0.3' in report and 'Pr_t = 0.8' in report and 'lambda_max' in report


@pytest.mark.jax
def test_a_learned_constant_starts_at_the_scalar_one():
    """``networks.transport`` with ``C_s`` and ``Pr_t`` as outputs: zero last layer, the tendencies of the scalars."""
    from dimswe.ml.compat import learned_components_problems
    problems = learned_components_problems()
    if problems:
        pytest.skip('learned components unsupported here: ' + '; '.join(map(str, problems)))
    scalar = build_model(parameters=parameters_for('lp', **EDDY))
    network = {'transport': {'hidden': [6], 'outputs': ['C_s', 'Pr_t'], 'strain_features': True}}
    learned = build_model(parameters=parameters_for('lp', networks=network, **EDDY), mesh=scalar.model.mesh)
    expected, actual = (assembled(setup)[0] for setup in (scalar, learned))
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-11 * np.abs(expected).max())


# --------------------------------------------------------------------------------------------- derivatives
def optimization(bracket, form='S'):
    """Three steps of the bracket's stage with the three constants as coefficients."""
    parameters = parameters_for(bracket, form, treat_as_coeffs=True, **EDDY)
    parameters['timestepping'].update(termlist=[TERMS], timestepper_list=['SSPRK33'], subcycle_list=[1])
    return setup_problem(3, obs_steps=[1, 3], parameters=parameters, prepare=lambda setup: fill_smooth(setup.model, setup.x0_sub, form))


@pytest.mark.parametrize('bracket, form', [('lp', 'S'), pytest.param('cf', 'Eta', marks=pytest.mark.slow), pytest.param('h1', 'S', marks=pytest.mark.slow)])
def test_gradient_in_the_constants(bracket, form):
    """Taylor test in [C_s, Pr_t, Sc_t]."""
    setup = optimization(bracket, form)
    assert setup.model.get_coeff_list() == list(EDDY)
    x, scale = 1.2 * flat(setup.coeff), setup.model.get_coeff_scaling_factors()
    problem = lambda: setup.optimizer.reduced_problem(x, opt_type='coeffs', scaling_factors=scale)
    _, remainders, rates = reduced_taylor_test(problem, np.array([1.0, -0.6, 0.5]), eps_list=list(5e-2 * 0.5 ** np.arange(6)))
    print(remainders, rates)
    assert_taylor_convergence(rates)


@pytest.mark.slow
@pytest.mark.parametrize('opt_type', ['coeffs', 'ics'])
def test_hessian_vector_products(opt_type):
    """The viscosity depends on the state through S, so the second-order adjoint in the initial state sees its second derivative."""
    setup = optimization('lp')
    x = 1.2 * flat(setup.coeff) if opt_type == 'coeffs' else flat(setup.x0[0])
    vector = np.random.default_rng(4).standard_normal(x.size) * (x if opt_type == 'coeffs' else 1e-2 * np.abs(x).max())
    given = {} if opt_type == 'coeffs' else {'coeffs0': setup.coeff}
    make = lambda: setup.optimizer.reduced_problem(x, opt_type=opt_type, scaling_factors=np.ones(x.size), **given)
    _, remainders, rates, change = assert_repeatable(
        lambda: hessian_taylor_test(make().full_jac, setup.optimizer.full_hessp(opt_type, **given), x, vector, eps_list=list(5e-2 * 0.5 ** np.arange(5))))
    print(remainders, rates)
    assert_taylor_convergence(rates, remainders=remainders, change=change)
