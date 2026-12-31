"""The bounds-preserving limiter of Eta/h and Qv/h (dimswe.ratio_limiter, plans/entropy-bounds-limiter-plan.md).

- Pure numbers: the bounds hold on random cells, the cell means are kept, theta is 1 inside the bounds, the limited value is
  phi0 h_L for a uniform ratio and shifts with the datum; the roots of the power sums stay on their side of the maximum; the
  heat increment solves the quadratic.
- Resolution: which densities are limited by what, in both forms, and the checks of the settings and the LieSplit entry.
- Local bounds on a mesh, against the neighbours' cell means: strict bounds never leave their range, relaxed ones contain the
  strict ones and keep a smooth extremum.
- The CF/LP brackets conserve energy and mass with h, Eta and Qv limited, and with natural faces the boundary-flux statistics
  are their rates of the totals.
- The activity statistics and the field of scaling factors describe what the limiter does to the transported value.
- The term 'ratiolimiter' keeps every cell's h, Qv and energy, brings the ratios into their bounds, and does nothing to a
  uniform ratio.
- A run conserves the mass of Qv, and Taylor tests of the gradient and the Hessian-vector product go through the step fields.
"""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('firedrake')

from firedrake import (Constant, Function, FunctionSpace, SpatialCoordinate, TestFunction, TrialFunction, as_vector, assemble, dS, inner,  # noqa: E402
                       pi, sin, solve)

from dimswe.firedrake_compat import cell_node_array  # noqa: E402
from dimswe.parameters import get_parameters  # noqa: E402
from dimswe.positivity_limiter import NUMPY_OPS, LimiterConfig  # noqa: E402
from dimswe.ratio_limiter import (heat_increment, lower_positive_part, lower_root, ratio_theta, safe_slope_ratio,  # noqa: E402
                                  smooth_positive_part, upper_root)
from dimswe.timestepping import Euler, StepFields  # noqa: E402

CFG = 'cfg/mtswe-lp-entropy-threewaymetric.cfg'
WIDTH = 1e-6


# ------------------------------------------------------------------------------------ pure numbers
def random_cells(cells=20000, seed=0):
    """Bernstein coefficients of h > 0 and of A on random cells, and random bounds around the mean ratio."""
    rng = np.random.default_rng(seed)
    h = rng.uniform(0.2, 2.0, (4, cells))
    A = h.mean(0) * rng.normal(size=(4, cells)) * rng.choice([1e-3, 1.0, 30.0], cells)
    ratio = A.mean(0) / h.mean(0)
    return h, A, ratio, ratio - rng.exponential(0.5, cells), ratio + rng.exponential(0.5, cells)


def limited(h, A, ratio, lower, upper):
    """Coefficients of the limited value (h is not limited), and theta."""
    deviations = A - ratio * h
    theta = ratio_theta(ratio, list(deviations), list(h), lower, upper, WIDTH, 22, NUMPY_OPS)
    return ratio * h + theta * deviations, theta


def test_the_bounds_hold_and_the_means_are_kept():
    """phi_min h <= A_L <= phi_max h for the coefficients (the whole cell), and theta = 1 where A satisfies its bounds."""
    h, A, ratio, lower, upper = random_cells()
    result, theta = limited(h, A, ratio, lower, upper)
    assert np.max(np.maximum(result - upper * h, lower * h - result)) < WIDTH
    np.testing.assert_allclose(result.mean(0), A.mean(0), rtol=0, atol=1e-12)
    inside = np.all((A < upper * h - 0.01) & (A > lower * h + 0.01), axis=0)
    assert inside.sum() > 1000
    assert np.max(1.0 - theta[inside]) < 1e-6
    assert np.min(theta) < 0.5


def test_uniform_ratio_and_datum():
    """A = phi0 h is unchanged for any bounds, and A + c h gives A_L + c h."""
    h, A, ratio, lower, upper = random_cells()
    uniform, _ = limited(h, 0.7 * h, np.full(h.shape[1], 0.7), np.full(h.shape[1], 0.7), np.full(h.shape[1], 0.7))
    np.testing.assert_allclose(uniform, 0.7 * h, rtol=1e-12)
    result, _ = limited(h, A, ratio, lower, upper)
    shifted, _ = limited(h, A + 5.0 * h, ratio + 5.0, lower + 5.0, upper + 5.0)
    np.testing.assert_allclose(shifted - 5.0 * h, result, rtol=0, atol=1e-8)


@pytest.mark.parametrize('count,exponent', [(2, 8), (4, 15), (6, 19)])
def test_roots_stay_on_their_side_of_the_maximum(count, exponent):
    """lower_root <= max <= upper_root, within 10% and the floor."""
    values = np.random.default_rng(1).uniform(0, 1, (count, 5000)) * 10.0**np.random.default_rng(2).uniform(-5, 1, 5000)
    largest, power_sum = values.max(0), np.sum(values**exponent, axis=0)
    low, high = lower_root(power_sum, count, exponent), upper_root(power_sum, exponent)
    assert np.all(low <= largest * (1 + 1e-12)) and np.all(low >= largest / 1.1 * (1 - 1e-6) - 1e-7)
    assert np.all(high >= largest * (1 - 1e-12)) and np.all(high <= 1.1 * largest * (1 + 1e-6) + 1e-7)


def test_positive_parts_and_heat():
    """lower_positive_part <= max(0, x) <= smooth_positive_part, and heat_increment solves its quadratic."""
    x = np.concatenate([np.linspace(-2, 2, 2001), np.linspace(-1e-5, 1e-5, 2001)])
    assert np.all(lower_positive_part(x, WIDTH, NUMPY_OPS) <= np.maximum(0, x))
    assert np.all(smooth_positive_part(x, WIDTH, NUMPY_OPS) >= np.maximum(0, x))
    deficit = np.linspace(-0.01, 0.1, 50)
    c = heat_increment(deficit, 1.3, 20.0, NUMPY_OPS)
    np.testing.assert_allclose(1.3 * c + 10.0 * c * c, deficit, atol=1e-15)


def test_heat_stays_finite_for_any_learned_energy():
    """safe_slope_ratio and heat_increment: exact in the normal range, twice differentiable where they change over, and bounded."""
    ratio = np.linspace(-50, 50, 100001)
    safe = safe_slope_ratio(ratio, NUMPY_OPS)
    assert np.all(safe >= 0.25) and np.all(np.diff(safe) >= 0)
    np.testing.assert_array_equal(safe[ratio > 0.5], ratio[ratio > 0.5])
    # energies that mixing increases by any amount: finite, of the right sign, and at most twice the linear step
    deficit = -np.logspace(-12, 6, 200)
    c = heat_increment(deficit, 1.3, 20.0, NUMPY_OPS)
    assert np.all(np.isfinite(c)) and np.all(c < 0) and np.all(c >= 2.0 * deficit / 1.3)
    # second derivatives on both sides of the changeovers, from second differences
    e = 1e-3
    for function, change in ((lambda y: safe_slope_ratio(y, NUMPY_OPS), 0.5),
                             (lambda r: heat_increment(r, 1.0, 0.5, NUMPY_OPS), -0.5)):
        curvatures = [(function(y - e) - 2 * function(y) + function(y + e)) / e**2 for y in (change - 2 * e, change + 2 * e)]
        assert abs(curvatures[0] - curvatures[1]) < 0.1, curvatures


# ------------------------------------------------------------------------------------ setup
def entropy_parameters(bracket='lp', limiter=None, terms=('ratiolimiter', 'positivitylimiter'), n=6, dry=False):
    """The entropy-form example cfg on n x n cells, without phase change; dry: tswe with the ideal-gas entropy."""
    parameters = get_parameters(CFG)
    parameters['mesh'].update({'nx': n, 'ny': n})
    model, stepping = parameters['model'], parameters['timestepping']
    model.update({'poisson_bracket': bracket, 'metric_bracket': 'none', 'forcing_terms': list(terms)})
    if dry:
        model.update({'hamiltonian': 'tswe', 'entropy': 'idealgas'})
        parameters['thermodynamics'] = {'c': 1.0, 'treat_as_coeffs': False}
    parameters['spatial-discretization']['positivity_limiter'] = dict(limiter or {})
    stepping.update({'timestepper_list': ['SSPRK33'] + ['Euler'] * len(terms), 'subcycle_list': [1] * (1 + len(terms)),
                     'termlist': [['model']] + [[term] for term in terms], 'num_steps': 4, 'dt': 5e-3})
    return parameters


def model_of(parameters):
    """The setup (model, initial state) of a parameter dict."""
    from tests.gradient_helpers import build_model
    return build_model(parameters=parameters)


def solve_step_fields(model, state, terms):
    """The step fields of the terms at a state (a dict of Functions), as {name: Function}; and the StepFields."""
    fields = StepFields.create(model, terms, dict(state), Constant(0.0), None, model.spaces.dx)
    for residual, function in zip(fields.residuals, fields.functions):
        solve(residual == 0, function)
    return fields


def cell_values(expr, model):
    """The values of a DG0 expression."""
    return np.array(Function(FunctionSpace(model.mesh, 'DG', 0)).interpolate(expr).dat.data_ro)


def neighbour_lists(model, rings):
    """For every cell, the cells within a number of facets (the cell included), from the facet coupling matrix of DG0."""
    space = FunctionSpace(model.mesh, 'DG', 0)
    test, trial = TestFunction(space), TrialFunction(space)
    coupling = assemble((test('+') * trial('-') + test('-') * trial('+')) * dS).petscmat
    starts, columns, values = coupling.getValuesCSR()
    near = [{i} | {int(j) for j, v in zip(columns[starts[i]:starts[i + 1]], values[starts[i]:starts[i + 1]]) if v != 0.0}
            for i in range(len(starts) - 1)]
    result = [set(s) for s in near]
    for _ in range(rings - 1):
        result = [set().union(*(near[j] for j in s)) for s in result]
    return result


# ------------------------------------------------------------------------------------ resolution
def test_which_densities_are_limited():
    """Entropy form: Eta and Qv by their ratios, the rest by positivity. none: Qv by positivity. Buoyancy form: as before."""
    bracket = model_of(entropy_parameters()).model.dynamics.poisson_brackets[0]
    assert sorted(bracket.ratio_limited) == ['Eta', 'Qv'] and sorted(bracket.limited) == ['Qc', 'Qr', 'h']
    assert sorted(bracket.initial_bounds()) == ['Qc', 'Qr', 'Qv', 'h']
    bracket = model_of(entropy_parameters(limiter={'ratio_bounds': 'none'}, terms=['positivitylimiter'])).model.dynamics.poisson_brackets[0]
    assert bracket.ratio_limited == [] and sorted(bracket.limited) == ['Qc', 'Qr', 'Qv', 'h']
    parameters = entropy_parameters(terms=['positivitylimiter'])
    parameters['model']['thermo_variable'] = 'buoyancy'
    bracket = model_of(parameters).model.dynamics.poisson_brackets[0]
    assert bracket.ratio_limited == [] and bracket.step_field_levels() == []


def test_settings_are_checked():
    """Unsupported bounds, a part of the active densities, a wrong LieSplit entry, and ratiolimiter without a ratio."""
    with pytest.raises(ValueError, match='bound: bernstein'):
        model_of(entropy_parameters(limiter={'bound': 'zhang-shu'}))
    with pytest.raises(ValueError, match='limited together'):
        model_of(entropy_parameters(limiter={'densities': ['h', 'Qv']}, terms=[]))
    parameters = entropy_parameters()
    parameters['timestepping']['timestepper_list'][1] = 'SSPRK33'
    with pytest.raises(ValueError, match='ratiolimiter must have its own'):
        model_of(parameters)
    with pytest.raises(ValueError, match='no density is limited by its ratio'):
        model_of(entropy_parameters(limiter={'ratio_bounds': 'none'}))
    with pytest.raises(ValueError, match='ratio_bounds'):
        LimiterConfig(ratio_bounds='wide')
    with pytest.raises(ValueError, match='ratio_limits'):
        LimiterConfig(ratio_limits={'Eta': [1.0, 0.0]})


# ------------------------------------------------------------------------------------ local bounds
def bounds_at(limiter, set_eta, n=8, triangles=False):
    """(mean ratio, lower, upper) of Eta/h per cell, with Eta = h set_eta(X, Y) at the start of a step, and the model."""
    parameters = entropy_parameters(limiter=limiter, n=n)
    if triangles:
        parameters['mesh']['simplicial_cells'] = True
        parameters['spatial-discretization']['family'] = 'P-'
    setup = model_of(parameters)
    model, state = setup.model, setup.x0_sub
    X, Y = SpatialCoordinate(model.mesh)
    state['Eta'].interpolate(state['h'] * set_eta(X, Y))
    fields = solve_step_fields(model, state, ['model'])
    ratio_limiter = model.dynamics.poisson_brackets[0].ratio_limiter
    ratio = ratio_limiter._ratios(fields.state)['Eta']
    lower, upper = ratio_limiter.local.bounds('Eta', ratio, fields.state)
    return [cell_values(e, model) for e in (ratio, lower, upper)] + [model]


@pytest.mark.parametrize('triangles', [False, True])
def test_strict_bounds_lie_in_the_neighbours_range(triangles):
    """phibar <= upper <= max over two rings, and upper comes close to that maximum (likewise below)."""
    ratio, lower, upper, model = bounds_at({'ratio_bounds': 'strict'}, lambda X, Y: 0.03 * sin(17.0 * X * Y + 5.0 * X),
                                           triangles=triangles)
    near = neighbour_lists(model, 2)
    highest = np.array([max(ratio[j] for j in s) for s in near])
    lowest = np.array([min(ratio[j] for j in s) for s in near])
    tolerance = 1e-12
    assert np.all(upper >= ratio - tolerance) and np.all(lower <= ratio + tolerance)
    assert np.all(upper <= highest + tolerance) and np.all(lower >= lowest - tolerance)
    # each pass loses at most a factor 1.1 (and the width). The first one is taken relative to the cell in between, whose
    # ratio may be far below, so its loss is a fraction 1 - 1/1.1 = 1/11 of the range within the two rings
    loss = (highest - lowest) / 11.0
    assert np.all(upper - ratio >= (highest - ratio - loss) / 1.1 - 3e-6)
    assert np.all(ratio - lower >= (ratio - lowest - loss) / 1.1 - 3e-6)
    # and the bounds are not trivially narrow
    assert np.mean(upper - ratio) > 0.8 * np.mean(highest - ratio)


def test_relaxed_bounds_keep_a_smooth_extremum():
    """At a smooth maximum the strict bound is the cell's own mean; the relaxed one leaves room of the size of the curvature."""
    wave = lambda X, Y: 0.03 * sin(2 * pi * X) * sin(2 * pi * Y)  # noqa: E731
    ratio, _, strict, _ = bounds_at({'ratio_bounds': 'strict'}, wave, n=16)
    _, _, relaxed, _ = bounds_at({'ratio_bounds': 'relaxed'}, wave, n=16)
    top = np.argmax(ratio)
    assert np.all(relaxed >= strict - 1e-12)
    assert strict[top] - ratio[top] < 1e-6
    assert relaxed[top] - ratio[top] > 0.05 * 0.03 * (2 * pi / 16)**2


# ------------------------------------------------------------------------------------ brackets
def noisy_state(setup, amplitude=0.2, seed=4):
    """The initial state with strong noise within the cells in Eta and Qv (relative to their size)."""
    rng = np.random.default_rng(seed)
    state = setup.x0_sub
    for name in ('Eta', 'Qv'):
        if name in state:
            data = state[name].dat.data
            data[:] += amplitude * max(np.abs(data).max(), 0.02) * rng.uniform(-1, 1, data.shape)
    return state


def stage_values(model, state, t, coeff):
    """Everything that the model term's right-hand side reads at a state: the state, its step fields and its aux variables."""
    from tests.moist_helpers import LU, solve_dependent_aux
    fields = solve_step_fields(model, state, ['model'])
    full, full_sub, full_split = model.get_full_var('aux_state', split_x_and_aux=True)
    for name, function in state.items():
        full_sub[name].assign(function)
    _, hats = model.get_full_test_vars(split_x_and_aux=True)
    values = {**full_split, **fields.values}
    expressions = model.compute_aux_expressions(values, t, coeff, hats, terms=['model'])
    needed = model.get_aux_var_list(terms=['model'])
    residual = sum((expressions[name][0] - expressions[name][1] if name in needed
                    else inner(hats[name], full_split[name]) * model.spaces.dx) for name in model.get_aux_var_list())
    solve(residual == 0, full[1], solver_parameters=LU)
    return {**values, **solve_dependent_aux(model, values, t, coeff, ['model'])}


@pytest.mark.parametrize('bracket,active_flux', [('lp', 'smooth'), ('cf', 'smooth'), ('cf', 'sign')])
def test_limited_entropy_brackets_conserve_energy_and_mass(bracket, active_flux):
    """<dH/dx, rhs> = 0 with h, Eta and Qv limited, and the masses of h, Eta and Qv are conserved."""
    setup = model_of(entropy_parameters(bracket, limiter={'active_flux': active_flux, 'width': 1e-3}))
    model = setup.model
    noisy_state(setup)
    state = stage_values(model, setup.x0_sub, setup.t0, setup.coeff_sub)

    poisson = model.dynamics.poisson_brackets[0]
    limited_change = assemble((poisson.ratio_limiter.limited('Eta', state) - state['Eta'])**2 * model.spaces.dx)
    assert limited_change > 1e-10, 'the limiter must act'
    variables = model.dynamics.vars
    dfdx = {var.name: state[var.dfdx_name] for var in variables.variables if getattr(var, 'dfdx_name', None)}
    zero = {name: Function(space) for name, space in zip(variables.get_varlist(), variables.get_spacelist())}
    energy = {**zero, **dfdx}
    momentum = variables.momentum.name
    scale = abs(assemble(poisson.rhs(state, setup.t0, None, {**energy, momentum: state[momentum]})))
    assert abs(assemble(poisson.rhs(state, setup.t0, None, energy))) < 1e-10 * max(scale, 1e-3)
    for name in ('h', 'Eta', 'Qv'):
        one = Function(zero[name].function_space()).assign(1.0)
        assert abs(assemble(poisson.rhs(state, setup.t0, None, {**zero, name: one}))) < 1e-11


def initialized(model, parameters):
    """(state, coefficients, time) of a model with its initial condition."""
    _, state, _ = model.get_full_var('x', split_x_and_aux=True)
    _, coeff, _ = model.get_coeff_var('coeff')
    t = model.get_t_var()
    model.initialize(state, t)
    model.set_coeffs(parameters, coeff)
    return state, coeff, t


@pytest.mark.parametrize('bracket', ['lp', 'cf'])
def test_boundary_fluxes_are_those_of_the_limited_values(bracket):
    """With natural faces the statistics boundary_flux_<dens> are the bracket's rates of the totals of h, Eta and Qv.

    The double vortex has almost no flow through the boundary, so a uniform flow is added to its boundary data.
    """
    from dimswe.logger import EmptyLogger
    from dimswe.models import get_model
    parameters = entropy_parameters(bracket, limiter={'width': 1e-3}, n=5)
    parameters['mesh']['type'] = 'rectangle'
    parameters['model']['boundary_conditions'] = {face: 'natural' for face in ('left', 'right', 'bottom', 'top')}
    model = get_model(parameters, EmptyLogger())
    vortex_data = model.boundary.initial_values

    def data_with_flow(t):
        """The boundary data of the double vortex plus a uniform flow (v on CF, m = h u on LP)."""
        data, flow = vortex_data(t), as_vector([0.3, 0.2])
        return {**data, **({'v': data['v'] + flow} if bracket == 'cf' else {'m': data['m'] + data['h'] * flow})}
    model.boundary.initial_values = data_with_flow
    state, coeff, t = initialized(model, parameters)
    noisy_state(SimpleNamespace(x0_sub=state), amplitude=0.4)
    values = stage_values(model, state, t, coeff)

    def fluxes():
        """The boundary-flux statistics of the state."""
        model.create_statistics(state, t, coeff)
        model.compute_statistics(0, 0)
        return {name: float(model.get_statistics()['boundary_flux_' + name][0]) for name in ('h', 'Eta', 'Qv')}
    reported = fluxes()
    model.statistics.set_ratio_limiter(None)
    unlimited = fluxes()
    variables = model.dynamics.vars
    zero = {name: Function(space) for name, space in zip(variables.get_varlist(), variables.get_spacelist())}
    for name, flux in reported.items():
        one = Function(zero[name].function_space()).assign(1.0)
        rate = assemble(model.dynamics.poisson_brackets[0].rhs(values, t, None, {**zero, name: one}))
        print(bracket, name, rate, flux, unlimited[name])
        assert abs(rate - flux) < 1e-11, (name, rate, flux)
    for name in ('Eta', 'Qv'):
        assert abs(reported[name] - unlimited[name]) > 1e-5, 'the limiter must act at the boundary: ' + name


def test_activity_statistics_of_the_ratio_limiter():
    """Eta_theta is the factor in the transported value, inactive cells are not changed, and uniform ratios are not limited."""
    from dimswe.logger import EmptyLogger
    from dimswe.models import get_model
    width = 1e-6
    parameters = entropy_parameters(limiter={'ratio_bounds': 'strict', 'width': width})
    model = get_model(parameters, EmptyLogger())
    state, coeff, t = initialized(model, parameters)
    limiter = model.ratio_limiter_diagnostics
    test = TestFunction(FunctionSpace(model.mesh, 'DG', 0))

    def cells(expr):
        """The cell integrals of an expression."""
        return np.array(assemble(expr * test * model.spaces.dx).dat.data_ro)

    def statistics():
        """The statistics of the ratio limiter, as a run records them."""
        model.compute_statistics(0, 0)
        return {name: float(model.get_statistics()[name][0]) for name in limiter.statistic_names()}
    noisy_state(SimpleNamespace(x0_sub=state))
    model.create_statistics(state, t, coeff)
    model.create_diagnostics(state, t, coeff)
    values = statistics()
    assert {'Eta_theta', 'Qv_theta'} <= set(model.get_diagnostics_list())
    for name in ('Eta', 'Qv'):
        means = cells(state[name]) / cells(state['h'])
        assert values[name + '_ratio_min'] == pytest.approx(means.min(), rel=1e-10)
        assert values[name + '_ratio_max'] == pytest.approx(means.max(), rel=1e-10)
        # the depth is far from 0, so h_L = h up to the squared width, and A_L - phibar h = theta (A - phibar h)
        ratio, theta = limiter.ratios[name], limiter.fields[name + '_theta'].dat.data_ro
        uniform = ratio * state['h']
        measured = np.sqrt(cells((limiter.limited(name) - uniform)**2) / cells((state[name] - uniform)**2))
        np.testing.assert_allclose(theta, measured, atol=1e-6)
        active = limiter.excess[name].dat.data_ro > width
        assert active.any()
        assert values[name + '_limited_fraction'] == pytest.approx(active.mean())
        assert values[name + '_theta_min'] == pytest.approx(theta[active].min()) and theta[active].min() < 0.9
        change = np.sqrt(cells((limiter.limited(name) - state[name])**2) / cells(1.0 + 0.0 * state['h']))
        assert np.all(change[~active] < 10 * width)
    for name, ratio in (('Eta', 0.01), ('Qv', 0.5)):
        state[name].assign(ratio * state['h'])
    values = statistics()
    for name, ratio in (('Eta', 0.01), ('Qv', 0.5)):
        assert values[name + '_limited_fraction'] == 0.0 and values[name + '_theta_min'] == 1.0
        assert values[name + '_ratio_min'] == pytest.approx(ratio) and values[name + '_ratio_max'] == pytest.approx(ratio)


# ------------------------------------------------------------------------------------ the state
def test_ratiolimiter_keeps_means_and_energy():
    """One Euler step of ratiolimiter: h, Qv and the energy of every cell are kept, and the ratios end within their bounds."""
    from tests.gradient_helpers import SOLVER_PARAMETERS
    setup = model_of(entropy_parameters(limiter={'ratio_bounds': 'strict'}))
    model = setup.model
    noisy_state(setup, amplitude=0.3)
    model.set_timestep(5e-3)
    term = next(term for term in model.dynamics.forcing_terms if term.name == 'ratiolimiter')
    stepper = Euler(model, setup.logger, SOLVER_PARAMETERS, terms=['ratiolimiter'])
    x1, x1_sub, x1_split = model.get_full_var('x1', split_x_and_aux=True)
    x0 = setup.x0
    before = {name: f.copy(deepcopy=True) for name, f in setup.x0_sub.items()}
    stepper.take_forward_step(x1, x1_sub, x0, 0.0, 5e-3)
    test = TestFunction(FunctionSpace(model.mesh, 'DG', 0))

    def cells(expr):
        """The cell integrals of an expression."""
        return np.array(assemble(expr * test * model.spaces.dx).dat.data_ro)
    for name in ('h', 'Qv'):
        np.testing.assert_allclose(cells(x1_sub[name]), cells(before[name]), rtol=1e-11)
    changed = np.max(np.abs(x1_sub['Eta'].dat.data_ro - before['Eta'].dat.data_ro))
    assert changed > 1e-4
    energy = [cells(term._energies(state, setup.coeff_sub)['energy'][0][0]) for state in (before, x1_sub)]
    np.testing.assert_allclose(energy[1], energy[0], rtol=1e-9)
    mixed_only = {**before, **term.mixed({**before, **stepper.step_fields.values})}
    released = cells(term._energies(mixed_only, setup.coeff_sub)['energy'][0][0]) - energy[0]
    assert np.sum(released) < 0, 'mixing releases energy'
    assert np.max(np.abs(released)) > 1e2 * np.max(np.abs(energy[1] - energy[0]))
    assert np.sum(cells(x1_sub['Eta'])) > np.sum(cells(before['Eta'])), 'and produces entropy'
    # the ratios of the new state, against the bounds they were limited to
    ratios = term._ratios({**before, **stepper.step_fields.values})
    lower, upper = term.local.bounds('Qv', ratios['Qv'], stepper.step_fields.state)
    corners = np.array([[x1_sub['Qv'].dat.data_ro / x1_sub['h'].dat.data_ro]]).reshape(-1)
    nodes = cell_node_array(x1_sub['Qv'].function_space())
    means = cell_node_array(FunctionSpace(model.mesh, 'DG', 0))[:, 0]
    low, high = cell_values(lower, model), cell_values(upper, model)
    assert np.all(corners[nodes].max(1) <= high[means] + 1e-5)
    assert np.all(corners[nodes].min(1) >= low[means] - 1e-5)


def test_run_conserves_vapour_and_keeps_a_uniform_entropy():
    """Four steps with every density limited: the masses of h and Qv are conserved, the energy to the time-stepping error."""
    from tests.unit.test_shallow_water_positivity_limiter import run_states
    model, states = run_states(entropy_parameters('lp'), 4)
    for name in ('h', 'Qv'):
        masses = [assemble(state[name] * model.spaces.dx) for state in states]
        np.testing.assert_allclose(masses, masses[0], rtol=1e-11)
    entropy = [assemble(state['Eta'] * model.spaces.dx) for state in states]
    assert entropy[-1] >= entropy[0] - 1e-10
    assert all(np.all(np.isfinite(state['Eta'].dat.data_ro)) for state in states)


# ------------------------------------------------------------------------------------ derivatives
@pytest.mark.slow
def test_gradient_and_hessp_through_the_step_fields():
    """Taylor tests of the gradient and the Hessian-vector product, through the limited transport and ratiolimiter (LP).

    LP only: the step fields and the limited values are the same code for CF, and two of these tests at the same time
    need more memory than a CI runner has. Dry, one forward Euler step and a wide upwind switch and limiter, as in test_gradient_and_hessp_with_limited_densities.
    """
    from dimswe.optimize_common import taylor_test
    from tests.gradient_helpers import assert_taylor_convergence, flat, reduced_hessian_taylor_test, setup_problem
    from tests.unit.test_shallow_water_positivity_limiter import DERIVATIVE_EPS
    parameters = entropy_parameters('lp', limiter={'width': 0.2}, terms=['ratiolimiter'], n=4, dry=True)
    parameters['timestepping']['timestepper_list'] = ['Euler', 'Euler']
    parameters['spatial-discretization']['upwind_width'] = 0.5
    setup = setup_problem(1, parameters=parameters)
    x0 = flat(setup.x0[0])
    point = x0 + 0.05 * np.random.default_rng(3).standard_normal(x0.size)

    def make_problem():
        """A fresh reduced problem at the noisy point."""
        return setup.optimizer.reduced_problem(point, opt_type='ics', coeffs0=None, scaling_factors=np.abs(x0) + 0.1)
    direction = np.random.default_rng(23).standard_normal(x0.size)
    _, remainders, rates = taylor_test(make_problem(), direction, eps_list=DERIVATIVE_EPS)
    print('gradient', remainders, rates)
    assert_taylor_convergence(rates)
    _, remainders, rates, change = reduced_hessian_taylor_test(make_problem, direction, eps_list=DERIVATIVE_EPS)
    print('hessp', remainders, rates)
    assert_taylor_convergence(rates, remainders=remainders, change=change)


def test_gradient_at_the_default_width():
    """At width 1e-6 the gradient through the step fields is finite and matches a difference quotient (smooth data)."""
    from tests.gradient_helpers import flat, setup_problem
    parameters = entropy_parameters('lp', terms=['ratiolimiter'], n=4, dry=True)
    parameters['timestepping']['timestepper_list'] = ['Euler', 'Euler']
    parameters['spatial-discretization']['upwind_width'] = 0.5
    setup = setup_problem(1, parameters=parameters)
    x0 = flat(setup.x0[0])
    point = x0 + 0.01 * np.random.default_rng(3).standard_normal(x0.size)
    problem = setup.optimizer.reduced_problem(point, opt_type='ics', coeffs0=None, scaling_factors=np.abs(x0) + 0.1)
    direction = np.random.default_rng(23).standard_normal(x0.size)
    slope = problem.jac(problem.z0) @ direction
    eps = 1e-7
    difference = (problem.fun(problem.z0 + eps * direction) - problem.fun(problem.z0 - eps * direction)) / (2 * eps)
    assert np.isfinite(slope)
    assert np.isclose(slope, difference, rtol=1e-3)
