"""The density transport options: ``density_velocity: U`` (CF) and ``use_split_form`` (CF, LP, advection, H1 tracers).

- Configuration: which densities use the split form, and the errors for wrong values, half-split active densities and
  the U form outside CF.
- Energy: every option keeps the bracket antisymmetric, so the semi-discrete energy rate vanishes to round-off, with
  exact and with inexact (lumped) quadrature, with walls, and with the positivity limiter, for a rough state.
- Mass: the totals of h, S and the water species are kept to round-off (the split form's cell-mean fields).
- The U form transports with U(F), which equals v, and its dynamics agree with the F form up to the
  discretization error. The split form equals the plain one where the quadrature is exact.
- A balanced lake stays at rest with every option.
- Derivatives: the adjoint step is the transpose of the tangent step (to round-off), and the tangent and second-order
  adjoint steps pass Taylor tests, with and without the limiter. These cover the dependent aux variables of the time stepper.
"""
import copy

import numpy as np
import pytest

pytest.importorskip("firedrake")

from firedrake import (Function, SpatialCoordinate, TestFunction, TrialFunction, as_vector, assemble, cos,  # noqa: E402
                       derivative, inner, pi, sin, solve, split)

from dimswe.logger import EmptyLogger  # noqa: E402
from dimswe.models import get_model  # noqa: E402
from dimswe.parameters import get_parameters  # noqa: E402
from dimswe.poisson_brackets import density_velocity  # noqa: E402
from dimswe.split_form import split_form_densities  # noqa: E402
from tests.conftest import make_advection_parameters  # noqa: E402
from tests.gradient_helpers import assert_taylor_convergence, build_model, flat, random_direction  # noqa: E402
from tests.unit.test_timestepping_second_order import EPS_LIST, taylor_remainders  # noqa: E402
from tests.unit.test_well_balanced import lake_parameters, speed_after_one_step  # noqa: E402

CFGS = {'cf': 'tests/mtswe-cf.cfg', 'lp': 'tests/mtswe-lp.cfg', 'cf-walls': 'tests/tswe-cf-walls.cfg'}
#: option name: (density_velocity, use_split_form)
OPTIONS = {'F': (None, None), 'F-split': ('F', True), 'U': ('U', None), 'U-split': ('U', True), 'split': (None, True)}
LU = {'ksp_type': 'preonly', 'pc_type': 'lu'}


def set_option(parameters, option):
    """Set the density transport option (a key of OPTIONS) in the cfg dict, and return it."""
    velocity, split_form = OPTIONS[option]
    disc = parameters['spatial-discretization']
    if velocity is not None:
        disc['density_velocity'] = velocity
    if split_form is not None:
        disc['use_split_form'] = split_form
    return parameters


def option_parameters(kind, option, method='Euler', limited=False, moist=False, **disc):
    """A CF or LP test cfg with a density transport option.

    Args:
        kind: a key of CFGS.
        option: a key of OPTIONS.
        method: the integrator of the model term.
        limited: whether the positivity limiter is on (the test cfgs switch it off).
        moist: use the moist Hamiltonian, which adds the water densities (more forms to compile).
        **disc: further ``spatial-discretization`` keys.
    """
    parameters = set_option(get_parameters(CFGS[kind]), option)
    parameters['model']['hamiltonian'] = 'mtswe' if moist else 'tswe'
    parameters['timestepping'].update(method=method, num_steps=1)
    parameters['spatial-discretization'].update(disc)
    if limited:
        parameters['spatial-discretization']['positivity_limiter'] = {'densities': 'auto'}
    return parameters


def forward_step(setup, start=None):
    """One step of the setup's integrator from start (default: its initial state); returns the state Function."""
    x1, x1_sub, _ = setup.model.get_full_var('x1', split_x_and_aux=True)
    setup.timestepper.take_forward_step(x1, x1_sub, start or setup.x0, setup.t0, setup.dt)
    return x1[0]


def roughen(setup, amplitude=0.05, seed=5):
    """Add random values to every degree of freedom of the velocity or momentum, h and S (walls kept).

    The initial states are smooth and nearly balanced, so their energy exchanges are tiny (1e-6 of the energy) and
    round-off of the state would hide a defect. For the rough state they are of the order of the amplitude.
    """
    rng = np.random.default_rng(seed)
    for name in setup.model.get_x_var_list()[:3]:
        values = setup.x0_sub[name].dat
        values.data[:] += amplitude * rng.uniform(-1.0, 1.0, values.data_ro.shape)
    setup.model.apply_essential_bcs(setup.x0)


def tendency(setup):
    """The semi-discrete right-hand side at the initial state, from one Euler step."""
    x0 = setup.x0[0]
    xdot = Function(x0.function_space())
    xdot.assign((forward_step(setup) - x0) / float(setup.dt))
    return xdot


# ------------------------------------------------------------------------------------- configuration
def test_split_form_densities_reads_every_form_of_the_option():
    """Absent, null and false: none; true: all; a mapping: the true entries, in state order."""
    names = ['h', 'S', 'T1']

    def read(value):
        return split_form_densities({'spatial-discretization': {'use_split_form': value}}, names)

    assert split_form_densities({'spatial-discretization': {}}, names) == []
    assert read(None) == [] and read(False) == [] and read(True) == names
    assert read({'T1': True, 'h': True, 'S': False}) == ['h', 'T1']
    for value, message in (({'Q': True}, 'not densities'), ({'h': 1}, 'true or false'), ('yes', 'must be true')):
        with pytest.raises(ValueError, match=message):
            read(value)


def test_density_velocity_is_validated():
    """F is the default, U needs a model that has it, anything else is an error."""
    def read(value, **options):
        return density_velocity({'spatial-discretization': {'density_velocity': value}}, **options)

    assert density_velocity({'spatial-discretization': {}}) == 'F'
    assert read('F') == 'F' and read('U', supports_u=True) == 'U'
    with pytest.raises(ValueError, match='CF bracket only'):
        read('U')
    with pytest.raises(ValueError, match='must be one of'):
        read('v', supports_u=True)


def test_invalid_models_raise():
    """U on LP and H1, and a split form for only some of the active densities, are errors when the model is built."""
    h1 = get_parameters('tests/mtswe-h1.cfg')
    h1['spatial-discretization']['density_velocity'] = 'U'
    half = option_parameters('cf', 'F')
    half['spatial-discretization']['use_split_form'] = {'h': True}
    for parameters, message in ((option_parameters('lp', 'U'), 'CF bracket only'), (h1, 'CF bracket only'),
                                (half, 'together or not at all')):
        with pytest.raises(ValueError, match=message):
            get_model(parameters, EmptyLogger(), has_dynamics_statistics=False)


def test_dependent_aux_variables_of_each_option():
    """The U form has the weighted diamond term, the split F and LP forms the cell-mean fields, the U split form none."""
    names = {}
    for kind, option in (('cf', 'F'), ('cf', 'F-split'), ('cf', 'U'), ('cf', 'U-split'), ('lp', 'split')):
        model = get_model(option_parameters(kind, option, moist=True), EmptyLogger(), has_dynamics_statistics=False)
        names[kind, option] = [name for name, _ in model.get_dependent_aux()]
        assert model.get_dependent_aux(terms=['threewayphysics']) == []
    means = [name + '_splitmean' for name in ('h', 'S', 'Qv', 'Qc', 'Qr')] + ['B_h_cellmean', 'B_S_cellmean']
    assert names == {('cf', 'F'): [], ('cf', 'F-split'): means, ('cf', 'U'): ['diamond_U'],
                     ('cf', 'U-split'): ['diamond_U'], ('lp', 'split'): means}


# ------------------------------------------------------------------------------------- energy and mass
# (kind, option, spatial-discretization keys, limiter on, moist)
LUMPED = {'lump_mass': True}
# order 3 with lumped mass: the GLL rule is inexact for the U form too, so its split form differs from the plain one
LUMPED_3 = {'order': 3, 'lump_mass': True}
ENERGY_CASES = [('cf', 'F-split', {}, False, True), ('cf', 'U', {}, False, False), ('lp', 'split', {}, False, False),
                ('cf', 'F-split', LUMPED, True, False), ('cf', 'U', LUMPED, True, False), ('lp', 'split', LUMPED, True, False),
                ('cf-walls', 'F-split', LUMPED, False, False), ('cf-walls', 'U', LUMPED, False, False),
                ('cf', 'F-split', LUMPED_3, False, False), ('cf', 'U-split', LUMPED_3, False, False)]


def case_id(case):
    """Readable pytest id of an energy case."""
    kind, option, disc, limited, moist = case
    return '-'.join([kind, option, 'order' + str(disc.get('order', 2)), 'lumped' if disc.get('lump_mass') else 'exact']
                    + (['limited'] if limited else []) + (['moist'] if moist else []))


@pytest.mark.parametrize('case', ENERGY_CASES, ids=case_id)
def test_energy_and_mass_are_conserved(case):
    """dH/dt = dH/dx[f(x0)] and the rate of every density's total vanish to round-off."""
    kind, option, disc, limited, moist = case
    setup = build_model(parameters=option_parameters(kind, option, limited=limited, moist=moist, **disc))
    roughen(setup)
    model, x0 = setup.model, setup.x0[0]
    xdot = tendency(setup)
    names = model.get_x_var_list()
    energy = model.dynamics.hamiltonian.total_energy_form(dict(zip(names, split(x0))), None, model.spaces.dx)
    parts = {}
    for k, name in enumerate(names):
        direction = Function(x0.function_space())
        direction.subfunctions[k].assign(xdot.subfunctions[k])
        parts[name] = float(assemble(derivative(energy, x0, direction)))
    scale = sum(abs(value) for value in parts.values())
    print(case_id(case), 'dH/dt', sum(parts.values()), 'relative', abs(sum(parts.values())) / scale)
    assert scale > 0 and abs(sum(parts.values())) <= 1e-10 * scale, parts
    for k, name in enumerate(names):
        if name in model.dynamics.vars.density_names:
            rate = xdot.subfunctions[k]
            size = assemble(abs(rate) * model.spaces.dx)
            assert abs(assemble(rate * model.spaces.dx)) <= 1e-11 * max(size, 1e-3), name


# ------------------------------------------------------------------------------------- the U form
def test_recovered_velocity_equals_the_state_velocity():
    """U(F), the solution of (h z, U) = (z, F), is v: the U form may transport with v."""
    setup = build_model(parameters=option_parameters('cf', 'U'))
    dx = setup.model.spaces.dx
    v, h = setup.x0_sub['v'], setup.x0_sub['h']
    z, trial = TestFunction(v.function_space()), TrialFunction(v.function_space())
    F, U = Function(v.function_space()), Function(v.function_space())
    solve(inner(z, trial) * dx == inner(z, h * v) * dx, F, solver_parameters=LU)
    solve(inner(z, h * trial) * dx == inner(z, F) * dx, U, solver_parameters=LU)
    assert np.max(np.abs(U.dat.data_ro - v.dat.data_ro)) <= 1e-11 * np.max(np.abs(v.dat.data_ro))


def test_u_form_converges_to_the_f_form():
    """The tendencies of the two forms differ by the discretization error, which decreases under refinement.

    The state is smooth and not balanced. (In a nearly balanced vortex div(h v) almost vanishes, and the
    discretization error of both forms is large relative to it.)
    """
    differences = {}
    for n in (6, 12):
        fields = {}
        for option in ('F', 'U'):
            parameters = option_parameters('cf', option)
            parameters['mesh'].update(nx=n, ny=n)
            setup = build_model(parameters=parameters)
            x, y = SpatialCoordinate(setup.model.mesh)
            a, b = 2 * pi * x, 2 * pi * y   # the box has unit length
            setup.x0_sub['v'].project(as_vector([sin(a) * cos(b) + 0.3, 0.5 * cos(a + b)]), solver_parameters=LU)
            setup.x0_sub['h'].project(1 + 0.2 * cos(a + 1) * sin(b), solver_parameters=LU)
            setup.x0_sub['S'].project(1 + 0.15 * sin(a - b), solver_parameters=LU)
            fields[option] = tendency(setup)
        for k, name in enumerate(('v', 'h', 'S')):
            f, u = (fields[option].subfunctions[k] for option in ('F', 'U'))
            difference = Function(f.function_space())
            difference.dat.data[:] = u.dat.data_ro - f.dat.data_ro
            differences.setdefault(name, []).append(np.sqrt(norm_squared(difference) / norm_squared(f)))
    print('relative differences', differences)
    for coarse, fine in differences.values():
        assert 0 < fine < 0.4 * coarse and fine < 0.1


def norm_squared(f):
    """The squared L2 norm of a Function."""
    from firedrake import dx
    return assemble(inner(f, f) * dx)


# ------------------------------------------------------------------------------------- the split form
def relative_change(kind, plain, option, **disc):
    """The largest relative difference of the tendencies of two options, over the state's fields."""
    fields = [tendency(build_model(parameters=option_parameters(kind, name, **disc))) for name in (plain, option)]
    changes = [np.max(np.abs(b.dat.data_ro - a.dat.data_ro)) / np.max(np.abs(a.dat.data_ro))
               for a, b in zip(fields[0].subfunctions, fields[1].subfunctions) if np.max(np.abs(a.dat.data_ro)) > 0]
    return max(changes)


@pytest.mark.parametrize('kind,plain,option', [('cf', 'U', 'U-split'), ('lp', 'F', 'split')])
def test_split_form_equals_the_plain_form_with_exact_quadrature(kind, plain, option):
    """With a polynomial flux and the default quadrature the two forms differ by round-off only."""
    assert relative_change(kind, plain, option) <= 1e-9


@pytest.mark.parametrize('plain,option,disc', [('F', 'F-split', {}), ('F', 'F-split', {'lump_mass': True}),
                                              ('U', 'U-split', {'order': 3, 'lump_mass': True})])
def test_split_form_changes_inexactly_integrated_terms(plain, option, disc):
    """F / h is rational, and the GLL rule of order 3 is inexact for a U: there the split form is another scheme."""
    change = relative_change('cf', plain, option, **disc)
    print(option, disc, change)
    assert 1e-12 < change < 0.2


# ------------------------------------------------------------------------------------- lake at rest
@pytest.mark.parametrize('kind,option', [('cf', 'F-split'), ('cf', 'U'), ('lp', 'split'), ('cf-walls', 'U'), ('cf-entropy', 'U')])
def test_balanced_lake_stays_at_rest(kind, option):
    """One Euler step over topography: the balanced lake stays at rest to round-off, far below the unbalanced one."""
    speeds = []
    for balanced in (None, False):
        parameters = set_option(lake_parameters(kind, well_balanced=balanced, topography='seamount'), option)
        parameters['timestepping']['method'] = 'Euler'
        speeds.append(speed_after_one_step(build_model(parameters=parameters)))
    print(kind, option, 'RMS speed: balanced, unbalanced', speeds)
    assert speeds[1] > 0 and speeds[0] <= 1e-6 * speeds[1]


# ------------------------------------------------------------------------------------- derivatives
# Walls on 6 x 6 cells: (option, integrator, limiter on). SSPRK22 has a stage that depends on another one through the
# dependent aux. The limiter makes their equations nonlinear in the aux variables; one stage keeps those forms small.
DERIVATIVE_CASES = [('U', 'SSPRK22', False), ('F-split', 'SSPRK22', False), ('U', 'Euler', True)]


def derivative_setup(option, method, limited):
    """The model and integrator of a derivative test, with random directions (w, lam, lam_dot)."""
    setup = build_model(parameters=option_parameters('cf-walls', option, method=method, limited=limited))
    model = setup.model
    assert setup.timestepper.dependent_aux is not None
    w, _, _ = model.get_full_var('w_direction', split_x_and_aux=True)
    lam, _, _ = model.get_x_var('lam_base')
    lam_dot, _, _ = model.get_x_var('lam_direction')
    random_direction(w[0], base=setup.x0[0], seed=1)
    random_direction(lam, base=setup.x0[0], seed=3)
    random_direction(lam_dot, base=lam, seed=4)
    return setup, w, lam, lam_dot


@pytest.mark.parametrize('option,method,limited', DERIVATIVE_CASES)
def test_tangent_step_and_its_transpose(option, method, limited):
    """The tangent step passes a Taylor test, and the adjoint step is its transpose:
    <w_1, lam_1> = <w_0, lam_1> + <w_0, delta lam>, to round-off."""
    setup, w, lam, _ = derivative_setup(option, method, limited)
    model, integrator = setup.model, setup.timestepper
    x_pert, _, _ = model.get_full_var('x_pert', split_x_and_aux=True)

    def forward(eps):
        """N(x0 + eps w)."""
        x_pert[0].assign(setup.x0[0] + float(eps) * w[0])
        integrator.reset_internal_vars()
        return flat(forward_step(setup, start=x_pert))

    x1 = forward(0.0)
    w1, _, _ = model.get_full_var('w1', split_x_and_aux=True)
    integrator.reset_internal_vars()
    integrator.take_tangent_step(w1, w, x_pert, setup.t0, setup.dt)
    remainders, rates, change = taylor_remainders(forward, x1, flat(w1[0]))
    print(option, method, remainders, rates)
    assert_taylor_convergence(rates, remainders=remainders, change=change)

    t1 = model.get_t_var()
    t1.assign(setup.t0 + setup.dt)
    delta_lambda, _, _ = model.get_x_var('delta_lambda')
    integrator.reset_internal_vars()
    delta_rhs, _ = integrator.take_adjoint_step(None, delta_lambda, lam, setup.x0, t1, setup.dt)
    dx = model.spaces.dx
    left = assemble(inner(w1[0] - w[0], lam) * dx)
    right = float(np.dot(delta_rhs, flat(w[0])))
    print(option, method, 'transpose', left, right)
    assert abs(left) > 0 and abs(left - right) <= 1e-9 * abs(left)


@pytest.mark.parametrize('option,method,limited', DERIVATIVE_CASES)
def test_second_order_adjoint_step(option, method, limited):
    """The second-order outputs are the directional derivative of the adjoint step (Taylor test)."""
    setup, w, lam, lam_dot = derivative_setup(option, method, limited)
    model, integrator = setup.model, setup.timestepper
    t1 = model.get_t_var()
    t1.assign(setup.t0 + setup.dt)
    x_pert, _, _ = model.get_full_var('x_pert', split_x_and_aux=True)
    lam_pert, _, _ = model.get_x_var('lam_pert')
    delta_lambda, _, _ = model.get_x_var('delta_lambda')
    delta_lambda_dot, _, _ = model.get_x_var('delta_lambda_dot')

    def adjoint_increment(eps):
        """The dual increment of take_adjoint_step at (x0 + eps w, lam + eps lam_dot)."""
        x_pert[0].assign(setup.x0[0] + float(eps) * w[0])
        lam_pert.assign(lam + float(eps) * lam_dot)
        integrator.reset_internal_vars()
        return copy.copy(integrator.take_adjoint_step(None, delta_lambda, lam_pert, x_pert, t1, setup.dt)[0])

    base = adjoint_increment(0.0)
    integrator.reset_internal_vars()
    first, _, second, _ = integrator.take_second_order_adjoint_step(delta_lambda, delta_lambda_dot, lam_pert, lam_dot,
                                                                    x_pert, w, t1, setup.dt)
    assert np.allclose(first, base, rtol=1e-10, atol=1e-10 * np.max(np.abs(base)))
    assert len(EPS_LIST) > 3
    remainders, rates, change = taylor_remainders(adjoint_increment, base, second)
    print(option, method, remainders, rates)
    assert_taylor_convergence(rates, remainders=remainders, change=change)


# ------------------------------------------------------------------------------------- advection and H1 tracers
@pytest.mark.parametrize('velocity_space', ['hdiv', 'dgv'])
@pytest.mark.parametrize('periodic,simplicial', [(True, False), (False, False), (True, True)])
def test_advection_split_form(velocity_space, periodic, simplicial):
    """On affine cells with exact quadrature the split form gives the plain step, boundary faces included."""
    states = []
    for split_form in (False, True):
        parameters = make_advection_parameters(periodic=periodic, simplicial=simplicial, velocity_space=velocity_space,
                                               ics={'width': 0.3, 'direction': [1.0, 0.6]})
        parameters['spatial-discretization']['use_split_form'] = split_form
        setup = build_model(parameters=parameters)
        assert (setup.model.dynamics.split is not None) == split_form
        assert bool(setup.model.get_dependent_aux()) == (split_form and velocity_space == 'dgv')
        states.append(flat(forward_step(setup)) - flat(setup.x0[0]))
    assert np.max(np.abs(states[0])) > 1e-6
    assert np.max(np.abs(states[1] - states[0])) <= 1e-10 * np.max(np.abs(states[0]))


def test_advection_rejects_the_split_form_of_other_forms():
    """use_split_form names a density of the advection model, not its 0-form."""
    parameters = make_advection_parameters()
    parameters['spatial-discretization']['use_split_form'] = {'phi': True}
    with pytest.raises(ValueError, match='not densities'):
        build_model(parameters=parameters)


@pytest.mark.parametrize('limited', [False, True])
def test_h1_dg_tracer_split_form(limited):
    """The split transport of an H1 DG tracer (order 3, lumped mass: exact for v q) gives the plain step."""
    states = []
    for split_form in (False, True):
        parameters = get_parameters('tests/mtswe-h1.cfg')
        parameters['model'].update(hamiltonian='tswe', dg_tracer_names=['DGT1'], forcing_terms=['dg1limiter'])
        parameters['timestepping'].update(termlist=[['model'], ['dg1limiter']], timestepper_list=['Euler', 'Euler'],
                                          subcycle_list=[1, 1])
        parameters['initial-conditions']['dg_tracer_init_conds'] = ['gaussian']
        parameters['spatial-discretization']['use_split_form']['DGT1'] = split_form
        if limited:
            parameters['spatial-discretization']['positivity_limiter'] = {'densities': 'auto'}
        setup = build_model(parameters=parameters)
        assert bool(setup.model.get_dependent_aux(terms=['dg1limiter'])) == split_form
        assert setup.model.get_dependent_aux(terms=['model']) == []
        index = setup.model.get_x_var_list().index('DGT1')
        states.append((forward_step(setup).subfunctions[index].dat.data_ro.copy(), setup.x0_sub['DGT1'].dat.data_ro.copy()))
    change = np.max(np.abs(states[0][0] - states[0][1]))
    assert change > 0
    assert np.max(np.abs(states[1][0] - states[0][0])) <= 1e-9 * change
