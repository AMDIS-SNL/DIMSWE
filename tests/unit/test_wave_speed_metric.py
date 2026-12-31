"""The metric bracket ``wavespeedmetric`` (dimswe.wave_speed_metric): wave-speed penalties of LP that conserve the total energy.

- structure at a rough state, with the aux variables solved as the dynamics solves them: energy, mass, water, tracers and momentum to round-off, entropy
  production positive and equal to its form (buoyancy and entropy form, moist and dry, triangles, walls, a sphere);
- the mass flux keeps uniform velocities, buoyancies and tracers uniform, and leaves a lake at rest alone;
- the largest eigenvalue behind the time-step rule, and its warning;
- gradients and Hessian-vector products in the initial state;
- configuration errors.

That the plane wave converges at second order with it is tested in tests/integration/test_tswe_initial_condition_runs.py.
"""
import numpy as np
import pytest

pytest.importorskip('firedrake')

from firedrake import assemble  # noqa: E402

from dimswe.logger import EmptyLogger  # noqa: E402
from dimswe.models import get_model  # noqa: E402
from dimswe.optimize_common import taylor_test  # noqa: E402
from dimswe.parameters import get_parameters  # noqa: E402
from dimswe.wave_speed_metric import WAVESPEEDMETRIC, parse_wave_speed_config  # noqa: E402
from tests.gradient_helpers import (assert_repeatable, assert_taylor_convergence, build_model, flat, reduced_hessian_taylor_test,  # noqa: E402
                                    setup_problem)
from tests.moist_helpers import direction, state_with_aux  # noqa: E402
from tests.unit.test_thermoviscous_metric import assert_annihilated, fill_rough  # noqa: E402
from tests.unit.test_well_balanced import lake_parameters, speed_after_one_step  # noqa: E402

TERMS = [WAVESPEEDMETRIC]


def wave_speed_parameters(form='S', moist=True, family='Q', walls=False, tracers=(), n=6, limiter=None, **block):
    """An LP cfg with ``wavespeedmetric``.

    Args:
        form: thermodynamic variable, 'S' or 'Eta'.
        moist: ``mtswe`` instead of ``tswe``.
        family: 'Q' on squares, or 'P-' or 'P+' on triangles.
        walls: a box with walls on its x faces instead of a doubly periodic one.
        tracers: names of DG tracers.
        n: cells per direction.
        limiter: the ``positivity_limiter`` block (default: off).
        block: the ``wavespeedmetric`` block.
    """
    parameters = get_parameters('tests/mtswe-lp.cfg')
    parameters['model'].update(metric_bracket=WAVESPEEDMETRIC, hamiltonian='mtswe' if moist else 'tswe', dg_tracer_names=list(tracers),
                               tracer_names=list(tracers), tracer_degrees={}, thermo_variable='entropy' if form == 'Eta' else 'buoyancy')
    parameters['initial-conditions'].update(dg_tracer_init_conds=['gaussian'] * len(tracers), tracer_init_conds=['gaussian'] * len(tracers))
    parameters['mesh'].update(nx=n, ny=n)
    parameters['spatial-discretization']['positivity_limiter'] = limiter or {'densities': []}
    if family != 'Q':
        parameters['mesh']['simplicial_cells'] = True
        parameters['spatial-discretization'].update(family=family, order=3 if family == 'P+' else 2)
    if walls:
        parameters['mesh'].update(type='rectangle', periodic_directions=['y'])
        parameters['model']['boundary_conditions'] = {'left': 'essential', 'right': 'essential'}
        parameters['initial-conditions'] = {'name': 'densitywave', 'Bu': 0.2, 'Ro': 0.2, 'tracer_init_conds': [], 'dg_tracer_init_conds': []}
    parameters['timestepping'].update(dt=1e-3)
    if block:
        parameters[WAVESPEEDMETRIC] = block
    return parameters


def fill_with_tracers(model, sub, thermo_variable):
    """The rough state of the thermoviscous tests, with rough tracers."""
    fill_rough(model, sub, thermo_variable)
    rng = np.random.default_rng(3)
    for name in sub:
        if name.startswith('T') and name[1:].isdigit():
            sub[name].dat.data[...] = rng.uniform(0.5, 1.5, sub[name].dat.data_ro.shape)


def bracket_rates(setup, form='S', fill=fill_with_tracers):
    """(rhs vector, state and aux Functions, their split components) of the bracket alone."""
    _, full_sub, full_split, xhats = state_with_aux(setup, TERMS, form, fill)
    rhs = flat(assemble(setup.model.rhs(full_split, setup.t0, setup.coeff_sub, xhats, terms=TERMS)))
    return rhs, full_sub, full_split


def functional_derivatives(model, state, form):
    """The discrete derivatives of the energy and the entropy, as vectors of the state space."""
    moist = model.dynamics.thermodynamics.moist
    energy = {'m': state['u'], 'h': state['B_h']}
    if form == 'S':
        energy.update({'S': state['B_S']}, **({'Qv': -float(model.dynamics.thermodynamics.latent_energy())} if moist else {}))
        entropy = {'h': state['dSdh'], 'S': state['dSdS'], **({'Qv': state['dSdQv']} if moist else {})}
    else:
        energy.update({'Eta': state['B_Eta']}, **({'Qv': state['B_Qv']} if moist else {}))
        entropy = {'Eta': 1.0}
    return direction(model, energy), direction(model, entropy)


# ------------------------------------------------------------------------------------------ structure
@pytest.mark.parametrize('options', [{}, {'moist': False}, {'form': 'Eta'}, {'form': 'Eta', 'moist': False}, {'family': 'P-'},
                                     {'form': 'Eta', 'walls': True, 'moist': False}, {'walls': True, 'moist': False},
                                     pytest.param({'family': 'P+', 'form': 'Eta'}, marks=pytest.mark.slow),
                                     {'alpha_depth': 0.0}, {'alpha_velocity': 0.0, 'moist': False}],
                         ids=lambda options: '-'.join(str(value) for value in options.values()) or 'moist')
def test_energy_is_exact_and_entropy_grows(options):
    """``(H, ·) = 0``; mass, water and momentum to round-off; ``(S, S)`` positive and equal to its form."""
    form = options.get('form', 'S')
    setup = build_model(parameters=wave_speed_parameters(**options))
    model, metric = setup.model, setup.model.dynamics.metric_brackets[0]
    # without boundaries nothing leaves; without the mass flux there is nothing to compare the depth with
    rhs, state, split = bracket_rates(setup, form)
    energy, entropy = functional_derivatives(model, state, form)
    assert_annihilated(rhs, energy, 'energy')
    if options.get('alpha_depth', 1.0) > 0:
        for name in ('h',) + (('Qv', 'Qc', 'Qr') if options.get('moist', True) else ()):
            assert_annihilated(rhs, direction(model, {name: 1.0}), name)
    else:
        assert not np.any(rhs * direction(model, {'h': 1.0}))
    if not options.get('walls'):
        for component in (0, 1):
            uniform, uniform_sub, _ = model.get_x_var('uniform')
            uniform_sub['m'].dat.data[:, component] = 1.0
            assert_annihilated(rhs, flat(uniform), 'momentum')
    production = float(assemble(metric.entropy_production_forms(split, {})['waves']))
    # M ẋ = −rhs; mixing the vapour of the buoyancy form (outside the bracket) changes the entropy too
    rate = -float(rhs @ entropy)
    print(options, production, rate)
    assert production > 0
    if form == 'Eta' or not options.get('moist', True) or options.get('alpha_depth') == 0.0:
        assert rate == pytest.approx(production, rel=1e-9)
    else:
        assert rate > 0


def test_uniform_velocity_buoyancy_and_tracers_stay_uniform():
    """The mass flux carries momentum, buoyancy and tracers with it: from a rough depth, ``ṁ = u ḣ``, and the same for S and the tracer.

    The heat makes the buoyancy grow a little, by the work of the mass flux over B_S.
    """
    def fill(model, sub, thermo_variable):
        """Uniform u, s and tracer ratio on a rough depth."""
        fill_rough(model, sub, thermo_variable)
        h = sub['h'].dat.data_ro
        sub['m'].dat.data[:] = np.array([0.3, -0.2]) * h[:, None]
        sub['S'].dat.data[:], sub['T1'].dat.data[:] = 1.2 * h, 0.7 * h

    setup = build_model(parameters=wave_speed_parameters(moist=False, tracers=['T1']))
    rhs, _, _ = bracket_rates(setup, fill=fill)
    space, rates = setup.model.dynamics.xspace, {}
    parts = np.split(rhs, np.cumsum([part.dim() for part in space.subspaces])[:-1])
    for name, part in zip(setup.model.get_x_var_list(), parts):
        rates[name] = part
    size = np.abs(rates['h']).max()
    assert size > 1e-6
    momentum = rates['m'].reshape(-1, 2)
    np.testing.assert_allclose(momentum[:, 0], 0.3 * rates['h'], atol=1e-11 * size)
    np.testing.assert_allclose(momentum[:, 1], -0.2 * rates['h'], atol=1e-11 * size)
    np.testing.assert_allclose(rates['T1'], 0.7 * rates['h'], atol=1e-11 * size)
    heat = -(rates['S'] - 1.2 * rates['h'])
    assert heat.sum() > 0 and np.abs(heat).max() < 0.5 * size


@pytest.mark.parametrize('kind', ['lp', 'lp-entropy'])
def test_lake_at_rest(kind):
    """A lake over topography stays at rest to round-off with the penalties, which act on the free surface and not on the depth."""
    parameters = lake_parameters(kind)
    parameters['model']['metric_bracket'] = WAVESPEEDMETRIC
    parameters['timestepping']['dt'] = 1e-3
    speed = speed_after_one_step(build_model(parameters=parameters))
    print(kind, speed)
    assert speed < 1e-13


def test_structure_on_a_sphere():
    """The whole LP right-hand side with the penalties conserves the energy and the mass on a sphere, to round-off (the heat raises the total of S)."""
    from tests.unit.test_lp_sphere import check_structure, lp_parameters
    check_structure(lp_parameters(model={'metric_bracket': WAVESPEEDMETRIC}), ('h',))


@pytest.mark.parametrize('form', ['S', pytest.param('Eta', marks=pytest.mark.slow)])
def test_a_run_with_the_limiters(form):
    """With the limiters on, a step from a rough state conserves energy, mass and water, and leaves cloud and rain non-negative in the mean."""
    parameters = wave_speed_parameters(form, limiter={'densities': 'auto'})
    parameters['timestepping']['method'] = 'SSPKG64'
    setup = build_model(parameters=parameters)
    model = setup.model
    fill_rough(model, setup.x0_sub, form)
    # cloud in a few cells only
    cloud = setup.x0_sub['Qc'].dat.data
    cloud[...] = np.where(np.arange(cloud.size) // 4 % 7 == 0, cloud, 0.0)
    after, after_sub, _ = model.get_full_var('after', split_x_and_aux=True)
    setup.timestepper.take_forward_step(after, after_sub, setup.x0, setup.t0, setup.dt)
    dx, energy = model.spaces.dx, model.dynamics.hamiltonian.compute_total_energy
    for before, now in [(setup.x0_sub[name], after_sub[name]) for name in ('h', 'Qv', 'Qc', 'Qr')] + [(energy(setup.x0_sub), energy(after_sub))]:
        assert float(assemble(now * dx)) == pytest.approx(float(assemble(before * dx)), rel=1e-7)
    from firedrake import FunctionSpace, TestFunction
    means = assemble(after_sub['Qc'] * TestFunction(FunctionSpace(model.mesh, 'DG', 0)) * dx)
    assert means.dat.data_ro.min() > -1e-14


# ------------------------------------------------------------------------------------------ time step
@pytest.mark.parametrize('family', ['Q', 'P-'])
def test_time_step_constant_is_the_largest_eigenvalue(family):
    """At rest with S = h the bracket is ``∂t h = −(c/2) [h][ĥ]`` and ``∂t m = −(c/2) [m · n][m̂ · n]``, whose largest eigenvalue is that of the
    rule (triangles: not more, and not much less)."""
    from firedrake import TestFunction, TrialFunction, dot, inner
    setup = build_model(parameters=wave_speed_parameters(moist=False, family=family, n=4))
    model, spaces = setup.model, setup.model.spaces
    n = spaces.n
    jumps = {'h': lambda a: a('+') - a('-'), 'm': lambda v: dot(v('+'), n('+')) + dot(v('-'), n('-'))}
    stiffness, largest = {}, {}
    for name, jump in jumps.items():
        space = model.dynamics.vars.get_variable(name).space(spaces)
        trial, test = TrialFunction(space), TestFunction(space)
        stiffness[name] = assemble(0.5 * jump(trial) * jump(test) * spaces.dS).M.values
        largest[name] = np.linalg.eigvals(np.linalg.solve(assemble(inner(trial, test) * spaces.dx).M.values, stiffness[name])).real.max()
    rule = model.dynamics.metric_brackets[0].time_step.product / setup.dt
    print(family, largest, rule)
    assert max(largest.values()) <= 1.0001 * rule and max(largest.values()) > (0.9999 if family == 'Q' else 0.75) * rule

    # the bracket is that operator: the tendencies of small rough disturbances of h (with S = h) and of m
    amplitude, rng = 1e-6, np.random.default_rng(0)
    disturbance = {name: rng.uniform(-1, 1, matrix.shape[0]) for name, matrix in stiffness.items()}

    def disturb(model, sub, thermo_variable):
        """Rest with small disturbances."""
        model.dynamics.hamiltonian.bottom_topography.assign(0.0)
        for name in ('h', 'S'):
            sub[name].dat.data[:] = 1.0 + amplitude * disturbance['h']
        sub['m'].dat.data[:] = amplitude * disturbance['m'].reshape(-1, 2)

    rhs, _, _ = bracket_rates(setup, fill=disturb)
    size = disturbance['m'].size
    for name, rates in (('m', rhs[:size]), ('h', rhs[size:size + disturbance['h'].size])):
        expected = stiffness[name] @ disturbance[name]
        np.testing.assert_allclose(rates / amplitude, expected, atol=1e-4 * np.abs(expected).max(), err_msg=name)


def test_large_steps_warn():
    """A step beyond the rule warns; the model without the bracket does not."""
    parameters = wave_speed_parameters(moist=False)
    parameters['timestepping']['dt'] = 0.05
    with pytest.warns(UserWarning, match='too large for the penalties'):
        get_model(parameters, EmptyLogger(), has_dynamics_statistics=False)


# ---------------------------------------------------------------------------------------- derivatives
@pytest.mark.parametrize('options', [{'moist': False}, pytest.param({}, marks=pytest.mark.slow),
                                     pytest.param({'form': 'Eta', 'walls': True, 'moist': False}, marks=pytest.mark.slow)], ids=['dry', 'moist', 'entropy-walls'])
def test_derivatives_in_the_initial_state(options):
    """The adjoint gradient and the Hessian-vector product in the initial state are exact (2 steps)."""
    parameters = wave_speed_parameters(**options)
    # smooth upwinding in the range of the perturbations
    parameters['spatial-discretization']['upwind_width'] = 0.05
    setup = setup_problem(2, parameters=parameters)
    x0 = flat(setup.x0[0])
    vector = np.random.default_rng(40).standard_normal(x0.size)
    make_problem = lambda: setup.optimizer.reduced_problem(x0 * 1.01, opt_type='ics', coeffs0=None, scaling_factors=0.1 * np.abs(x0) + 0.1)
    _, remainders, rates = assert_repeatable(lambda: taylor_test(make_problem(), vector))
    print(remainders, rates)
    assert_taylor_convergence(rates)
    _, remainders, rates, change = assert_repeatable(lambda: reduced_hessian_taylor_test(make_problem, vector))
    print(remainders, rates)
    assert_taylor_convergence(rates, remainders=remainders, change=change)


# -------------------------------------------------------------------------------------- configuration
@pytest.mark.parametrize('block, message', [({'alpha': 1.0}, 'unknown'), ({'alpha_depth': -1.0}, '>= 0'), ({'alpha_velocity': True}, '>= 0'),
                                            ({'alpha_depth': 0.0, 'alpha_velocity': 0}, 'both weights')])
def test_bad_blocks(block, message):
    """Unknown keys, negative or non-numeric weights, and a block that switches everything off."""
    with pytest.raises(ValueError, match=message):
        parse_wave_speed_config({WAVESPEEDMETRIC: block})


@pytest.mark.parametrize('kind', ['cf', 'h1'])
def test_only_lp_has_it(kind):
    """CF and H1 have a continuous normal velocity and need no penalty."""
    parameters = wave_speed_parameters(moist=False)
    parameters['model']['poisson_bracket'] = kind
    parameters['spatial-discretization']['upwind_v'] = True
    if kind == 'h1':
        parameters['model'].update(type='advdens-cf-h1', poisson_bracket='none')
        parameters['spatial-discretization'].update(use_split_form={'h': True, 'S': True})
    with pytest.raises(ValueError, match='is for the LP model'):
        get_model(parameters, EmptyLogger(), has_dynamics_statistics=False)


def test_lie_split_must_advance_it():
    """A LieSplit whose termlist leaves the bracket out is an error."""
    parameters = wave_speed_parameters(moist=False)
    parameters['timestepping'].update(method='LieSplit', termlist=[['model']], timestepper_list=['RK4'], subcycle_list=[1])
    with pytest.raises(ValueError, match='termlist'):
        get_model(parameters, EmptyLogger(), has_dynamics_statistics=False)
    parameters['timestepping']['termlist'] = [['model', WAVESPEEDMETRIC]]
    assert get_model(parameters, EmptyLogger(), has_dynamics_statistics=False).dynamics.metric_brackets[0].name == WAVESPEEDMETRIC
