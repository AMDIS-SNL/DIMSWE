"""Unit tests of the advection model's dynamics and model setup (TODO-advection-model step 2).

The tests check, on fully periodic meshes with a steady velocity (the fixed velocity mode):

- model setup: get_model dispatch, the state spaces, no aux variables or coefficients, the
  velocity projected by initialize, get_max_wavespeed, the vector-variable names, and the
  errors for missing boundary conditions and a frozen time-dependent velocity;
- the right-hand side equals the sum of the lie_derivative terms of the quantities;
- the weak right-hand side equals the strong Lie derivative for continuous fields (every
  quantity type in 1D, 2D (both complexes) and 3D, with an H(div) and a DGV velocity);
- a forward RK4 step with direct solves conserves the total of every density exactly, keeps the
  energy of a centred transport by a divergence-free velocity to the RK4 error, and moves the
  translated profile (it approaches the exact solution).
"""
from types import SimpleNamespace

import numpy as np
import pytest
from firedrake import Function, SpatialCoordinate, TestFunctions, assemble, dx, inner

from dimswe.advection import AdvectionModel
from dimswe.differential_forms import lie_derivative_expr
from dimswe.logger import EmptyLogger
from dimswe.models import get_model
from dimswe.timestepping import get_timestepper
from dimswe.transport_operators import TransportVelocity, lie_derivative
from tests.conftest import make_advection_parameters
from tests.gradient_helpers import SOLVER_PARAMETERS

# every implemented quantity type, per dimension
QUANTITIES = {
    1: [{'name': 'a0', 'degree': 0}, {'name': 'a1'}, {'name': 'm', 'bundle': 'CV'}],
    2: [{'name': 'a0', 'degree': 0}, {'name': 'a1c', 'degree': 1, 'complex': 'grad-curl', 'index_set': ['y']},
        {'name': 'a1d', 'degree': 1, 'complex': 'curl-div', 'index_set': ['x']}, {'name': 'a2'},
        {'name': 'm', 'bundle': 'CV', 'direction': [1.0, 0.5]}],
    3: [{'name': 'a0', 'degree': 0}, {'name': 'a1', 'degree': 1, 'index_set': ['z']},
        {'name': 'a2', 'degree': 2, 'index_set': ['x', 'z']}, {'name': 'a3'},
        {'name': 'm', 'bundle': 'CV', 'direction': [0.3, 1.0, -0.5]}],
}


def build(dim=2, quantities=None, n=4, order=2, simplicial=False, velocity_space='hdiv', ic='advection-translation',
          ics=None, alpha_s=1.0, switch='tanh'):
    """An initialized advection model (with statistics) and its state on a periodic mesh."""
    ics = dict(ics or {})
    ics.setdefault('width', 0.3)
    ics.setdefault('direction', [1.0, 0.6, -0.3][:dim])
    parameters = make_advection_parameters(dim, QUANTITIES[dim] if quantities is None else quantities, ic=ic,
                                           n=n, order=order, simplicial=simplicial, ics=ics,
                                           velocity_space=velocity_space)
    parameters['spatial-discretization']['alpha_s'] = alpha_s
    parameters['spatial-discretization']['upwind_switch'] = switch
    model = get_model(parameters, EmptyLogger())
    x, x_sub, _ = model.get_full_var('x0', split_x_and_aux=True)
    t = model.get_t_var()
    model.initialize(x_sub, t)
    return SimpleNamespace(parameters=parameters, model=model, x=x, x_sub=x_sub, t=t)


def test_model_setup():
    """get_model builds an AdvectionModel: quantity spaces, no aux or coefficients, the velocity projected."""
    setup = build(2)
    model = setup.model
    assert isinstance(model, AdvectionModel)
    assert model.get_x_var_list() == [entry['name'] for entry in QUANTITIES[2]]
    assert model.get_aux_var_list() == [] and not model.has_aux() and not model.has_coeff()
    assert model.get_coeff_list() == [] and model.get_coeff_size() == 0
    assert model.velocity_mode == 'fixed'
    # the translation velocity u0 * direction / |direction| (u0 = 1), projected into Hdiv
    speed = model.get_max_wavespeed()
    assert abs(speed - 1.0) < 1e-8, speed
    vectors = {'a1c', 'a1d', 'm'}
    assert set(model.get_vector_variable_names()) == (vectors | {name + suffix for name in vectors for suffix in ('_exact', '_error')}
                                                       | {'u', 'velocity'})
    statistics = model.get_statistics_list()
    assert all('energy_' + entry['name'] in statistics for entry in QUANTITIES[2])
    assert model.get_diagnostics_list()[:2] == ['velocity', 'div_velocity']


def test_invalid_model_setups_raise():
    """A frozen time-dependent velocity and missing boundary conditions on a bounded mesh are errors."""
    fixed = make_advection_parameters(2, ic='advection-deformation', velocity_mode='fixed')
    with pytest.raises(ValueError):
        get_model(fixed, EmptyLogger())
    bounded = make_advection_parameters(2, ic='advection-translation', periodic=False)
    bounded['model']['boundary_conditions'] = {}
    with pytest.raises(ValueError):
        get_model(bounded, EmptyLogger())


@pytest.mark.parametrize("velocity_space", ['hdiv', 'dgv'])
def test_rhs_is_the_sum_of_lie_derivatives(velocity_space):
    """model.rhs is sum_a lie_derivative(a) with the projected velocity and the cfg's upwind switch."""
    setup = build(2, velocity_space=velocity_space)
    model = setup.model
    tests = dict(zip(model.get_x_var_list(), TestFunctions(model.dynamics.xspace)))
    rhs = flat(assemble(model.rhs(setup.x_sub, setup.t, None, tests)))
    dynamics = model.dynamics
    velocity = TransportVelocity.from_field(dynamics.velocity)
    expected = 0
    for var in dynamics.vars.variables:
        expected = expected + lie_derivative(var.form, velocity, setup.x_sub[var.name], tests[var.name], dynamics.switch,
                                             model.spaces.n, model.spaces.dx, model.spaces.dS)
    expected = flat(assemble(expected))
    assert np.max(np.abs(expected)) > 1e-6
    assert np.max(np.abs(rhs - expected)) < 1e-12 * np.max(np.abs(expected))
    assert model.rhs(setup.x_sub, setup.t, None, tests, terms=['hyperviscosity']) == 0


def flat(cofunction):
    """All entries of an assembled (possibly mixed) cofunction as one numpy array."""
    data = cofunction.dat.data_ro
    if isinstance(data, tuple):
        return np.concatenate([np.ravel(block) for block in data])
    return np.ravel(data)


def smooth_cg(mesh, dim, scalar, rng):
    """A periodic trigonometric CG2 field (scalar, or a dim-vector; scalar in 1D)."""
    from firedrake import FunctionSpace, VectorFunctionSpace, as_vector, cos, pi, sin
    X = SpatialCoordinate(mesh)

    def component():
        value = float(rng.uniform(-1, 1))
        for i in range(dim):
            value = value + float(rng.uniform(-1, 1)) * sin(2 * pi * X[i]) + float(rng.uniform(-1, 1)) * cos(2 * pi * X[i])
        return value

    if scalar or dim == 1:
        return Function(FunctionSpace(mesh, 'CG', 2)).interpolate(component())
    return Function(VectorFunctionSpace(mesh, 'CG', 2)).interpolate(as_vector([component() for _ in range(dim)]))


STRONG_CASES = [(dim, simplicial) for dim, simplicial in [(1, False), (2, False), (2, True), (3, True)]]


@pytest.mark.parametrize("dim, simplicial", STRONG_CASES)
def test_weak_rhs_is_strong_for_continuous_fields(dim, simplicial):
    """With continuous fields (and a continuous velocity) the weak rhs is the strong Lie derivative.

    The quantities and the velocity are CG2 fields, so every facet term is consistent, and the weak
    form tested with continuous test functions must equal int ahat . L_u a (for CV forms
    div(m (x) u) + (grad u)^T m), for any upwinding. The velocity is a CG2 field put in place of
    the dynamics' velocity Function (the projection into Hdiv or DGV would make it
    discontinuous); the two velocity spaces are compared in test_rhs_is_the_sum_of_lie_derivatives.
    """
    from firedrake import div, dot, grad, outer
    setup = build(dim, n=3, simplicial=simplicial)
    model = setup.model
    mesh = model.mesh
    rng = np.random.default_rng(10 + dim)
    u = smooth_cg(mesh, dim, False, rng)
    model.dynamics.velocity = u
    state, tests = {}, {}
    for spec in model.quantities.specs:
        scalar = spec.proxy_kind in ('scalar', 'density')
        state[spec.name] = smooth_cg(mesh, dim, scalar, rng)
        tests[spec.name] = smooth_cg(mesh, dim, scalar, rng)
    for spec in model.quantities.specs:
        # only this quantity's test function is nonzero (zero Functions for the others)
        only = {name: (tests[name] if name == spec.name else Function(tests[name].function_space())) for name in tests}
        weak = assemble(model.rhs(state, setup.t, None, only))
        a, ahat = state[spec.name], tests[spec.name]
        if spec.proxy_kind == 'cv':
            if dim == 1:
                strong_expr = (a * u).dx(0) + u.dx(0) * a
            else:
                strong_expr = div(outer(a, u)) + dot(grad(u).T, a)
        else:
            strong_expr = lie_derivative_expr(u, a, spec.degree, dim, spec.form.complex)
        strong = assemble(inner(strong_expr, ahat) * dx)
        assert abs(strong) > 1e-4, spec.name
        assert abs(weak - strong) < 1e-9 * max(1.0, abs(strong)), (spec.name, weak, strong)


def forward_steps(setup, nsteps, dt):
    """Take nsteps RK4 steps with direct solves; return the final state (x, x_sub)."""
    model = setup.model
    timestepper = get_timestepper(setup.parameters, model, EmptyLogger(), SOLVER_PARAMETERS)
    x0, x1 = setup.x, model.get_full_var('x1', split_x_and_aux=True)
    current = [x0[0], x0[1]]
    nxt, nxt_sub = x1[0], x1[1]
    t = setup.t
    for _ in range(nsteps):
        timestepper.take_forward_step(nxt, nxt_sub, current, t, dt)
        current[0].assign(nxt[0])
        t.assign(t + dt)
    return current, {name: current[0].subfunctions[i] for i, name in enumerate(model.get_x_var_list())}


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_forward_step_conserves_density_totals(dim):
    """RK4 steps with LU solves keep the total of every density to round-off (any upwinding)."""
    setup = build(dim, n=3, order=1 if dim == 3 else 2)
    totals = {name: assemble(setup.x_sub[name] * dx) for name in setup.model.quantities.density_names}
    before = {name: Function(setup.x_sub[name]) for name in setup.model.get_x_var_list()}
    _, after = forward_steps(setup, 2, 0.02)
    for name, total in totals.items():
        assert abs(assemble(after[name] * dx) - total) < 1e-12 * max(1.0, abs(total)), name
    moved = max(np.max(np.abs(after[name].dat.data_ro - before[name].dat.data_ro)) for name in before)
    assert moved > 1e-6


def test_centred_energy_and_translation_accuracy():
    """Centred fluxes and a constant velocity: the energy is kept to the RK4 error, and the profile translates.

    For a density and a 0-form transported by a constant (divergence-free) velocity with
    alpha_s = 0 the semi-discrete energy is conserved; after a few RK4 steps it changes only at the
    time-integration error. The numerical solution follows the exact translated profile: its error
    after the steps is much smaller than the change of the solution. The error is dominated by the
    projection of the (continuous) profile into the spaces (DG1 for the density, CG2 for the
    0-form), so the mesh must resolve the profile. On 8 x 8 cells the squared error of the density
    was 1.8e-4 against a squared change of 3.2e-3 (6%); the DG1 error is O(h^2), so its square drops
    about 16x on 16 x 16 cells, well below the 5% threshold.
    """
    from dimswe.advection_initial_conditions import get_advection_initcond
    quantities = [{'name': 'rho'}, {'name': 'phi', 'degree': 0}]
    setup = build(2, quantities=quantities, n=16, order=2, alpha_s=0.0, ics={'width': 0.25})
    model = setup.model
    energy = {name: assemble(inner(setup.x_sub[name], setup.x_sub[name]) * dx) for name in ('rho', 'phi')}
    initial = {name: Function(setup.x_sub[name]) for name in ('rho', 'phi')}
    dt, nsteps = 0.01, 5
    _, after = forward_steps(setup, nsteps, dt)
    exact = get_advection_initcond(setup.parameters).exact(model.mesh, nsteps * dt)
    for name in ('rho', 'phi'):
        new_energy = assemble(inner(after[name], after[name]) * dx)
        assert abs(new_energy - energy[name]) < 1e-6 * energy[name], (name, new_energy, energy[name])
        change = assemble(inner(after[name] - initial[name], after[name] - initial[name]) * dx)
        error = assemble(inner(after[name] - exact[name], after[name] - exact[name]) * dx)
        # squared L2 norms: error / change < 5e-2 means the L2 error is below ~22% of the L2 change
        assert change > 1e-6 and error < 5e-2 * change, (name, error, change)


def test_run_model_writes_output(tmp_path):
    """run_model runs the advection model (no aux variables) and writes the checkpoint and statistics."""
    import h5py
    from run_model import run_model
    parameters = make_advection_parameters(2, ic='advection-translation', n=4, ics={'width': 0.3})
    parameters['output'].update({'outfile_name': str(tmp_path / 'adv'), 'output_aux_vars': True})
    model = run_model(parameters)
    with h5py.File(tmp_path / 'adv.h5', 'r') as handle:
        for name in model.get_statistics_list():
            values = np.array(handle[name])
            assert values.shape == (parameters['timestepping']['num_steps'] + 1,) and np.all(np.isfinite(values))


def test_cfl_time_step():
    """dt_type: cfl uses the advection model's maximum speed and the mesh spacing."""
    from run_model import minimum_cell_spacing
    setup = build(2, n=4)
    spacing = minimum_cell_spacing(setup.model.mesh)
    assert abs(spacing - 0.25) < 1e-12
    assert setup.model.get_max_wavespeed() > 0.9
