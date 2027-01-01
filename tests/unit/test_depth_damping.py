"""The metric bracket ``depthdamping`` (dimswe.depth_damping): damping of grid-scale gravity waves of CF that leaves the potential vorticity alone.

- structure at a rough state, with the aux variables solved as the dynamics solves them: energy to round-off, the heat equal to the loss, nothing in the
  depth, nothing in the equation of the potential vorticity, entropy production positive and equal to its form (squares, triangles, lumped mass,
  walls, a sphere), and without heat the energy falls by exactly the loss;
- it acts on the grid scale only: on a smooth flow its effect falls much faster than without the filter;
- the time-step constants are not below the largest eigenvalue, and the warning;
- a lake stays at rest, and with the variance form and the stabilized q a run conserves energy, and the damping removes divergence;
- gradients and Hessian-vector products in the initial state;
- configuration errors.
"""
import numpy as np
import pytest

pytest.importorskip('firedrake')

from firedrake import (Function, SpatialCoordinate, TestFunction, TrialFunction, as_vector, assemble, cos, div, grad, inner,  # noqa: E402
                       perp, pi, sin)

from dimswe.depth_damping import DEPTHDAMPING, RESOLVED_DIVERGENCE, DepthDampingConfig, parse_depth_damping_config  # noqa: E402
from dimswe.logger import EmptyLogger  # noqa: E402
from dimswe.models import get_model  # noqa: E402
from dimswe.optimize_common import taylor_test  # noqa: E402
from dimswe.parameters import get_parameters  # noqa: E402
from run_model import run_model  # noqa: E402
from tests.gradient_helpers import (assert_repeatable, assert_taylor_convergence, build_model, flat, reduced_hessian_taylor_test,  # noqa: E402
                                    setup_problem)
from tests.moist_helpers import direction, solve_dependent_aux, state_with_aux  # noqa: E402
from tests.surface_helpers import randomize_state, sphere_parameters  # noqa: E402
from tests.unit.test_thermoviscous_metric import assert_annihilated, fill_rough  # noqa: E402
from tests.unit.test_well_balanced import lake_parameters, speed_after_one_step  # noqa: E402

TERMS = [DEPTHDAMPING]
#: a common mass flux for h, S and q, with an upwinded buoyancy and the stabilized q
COMMON_FLUX = {'density_velocity': 'F', 'vorticity_velocity': 'F', 'upwind_v': False, 'variance_form': True, 'alpha_depth': 0.0,
               'pv_stabilization': 'projected', 'positivity_limiter': {'densities': []}}


def damping_parameters(family='Q', order=2, walls=False, lumped=False, n=6, block=None, **disc):
    """A dry CF cfg with the common mass flux and ``depthdamping``.

    Args:
        family: 'Q' on squares, or 'P-' or 'P+' on triangles.
        order: spatial-discretization.order.
        walls: the density wave between two walls instead of the periodic double vortex.
        lumped: lumped mass.
        n: cells per direction.
        block: the ``depthdamping`` block.
        disc: further ``spatial-discretization`` keys.
    """
    parameters = get_parameters('tests/tswe-cf-walls.cfg' if walls else 'tests/mtswe-cf.cfg')
    parameters['model'].update(hamiltonian='tswe', metric_bracket=DEPTHDAMPING)
    parameters['mesh'].update(nx=n, ny=n)
    parameters['spatial-discretization'].update({**COMMON_FLUX, 'family': family, 'order': order, 'lump_mass': lumped, **disc})
    if family != 'Q':
        parameters['mesh'].update(simplicial_cells=True, diagonal='left')
    parameters['timestepping'].update(method='Euler', dt=1e-3, num_steps=1)
    if block:
        parameters[DEPTHDAMPING] = block
    return parameters


def bracket_rates(setup, fill=fill_rough):
    """(rhs vector, state and aux Functions, their split components with the dependent ones) of the bracket alone."""
    model = setup.model
    bcs = model.get_essential_aux_bcs() or []
    _, full_sub, full_split, xhats = state_with_aux(setup, TERMS, 'S', fill, bcs)
    full_split = {**full_split, **solve_dependent_aux(model, full_split, setup.t0, setup.coeff_sub, TERMS)}
    rhs = flat(assemble(model.rhs(full_split, setup.t0, setup.coeff_sub, xhats, terms=TERMS)))
    return rhs, full_sub, full_split


def fill_sphere(model, sub, thermo_variable):
    """The initial state of the sphere's cfg, perturbed."""
    start, start_sub, _ = model.get_x_var('start')
    model.initialize(start_sub, model.get_t_var())
    randomize_state(start)
    for name in ('v', 'h', 'S'):
        sub[name].assign(start_sub[name])


# ------------------------------------------------------------------------------------------ structure
@pytest.mark.parametrize('options', [{}, {'order': 3}, {'family': 'P-'}, {'family': 'P+', 'order': 3}, {'lumped': True}, {'walls': True}, {'sphere': True}],
                         ids=lambda options: '-'.join(key + str(value) for key, value in options.items()) or 'squares')
def test_energy_potential_vorticity_and_entropy(options):
    """``(H, ·) = 0``; h and, for v, every divergence-free test function see nothing; ``(S, S)`` is positive and equal to its form."""
    sphere = options.get('sphere', False)
    if sphere:
        parameters = sphere_parameters('cubed', 2, **{key: value for key, value in COMMON_FLUX.items() if key != 'positivity_limiter'})
        parameters['model']['metric_bracket'] = DEPTHDAMPING
    else:
        parameters = damping_parameters(**options)
    setup = build_model(parameters=parameters)
    model, metric = setup.model, setup.model.dynamics.metric_brackets[0]
    rhs, state, split = bracket_rates(setup, fill_sphere if sphere else fill_rough)
    assert_annihilated(rhs, direction(model, {'v': state['F'], 'S': state['B_S']}), 'energy', tolerance=1e-11)
    assert not np.any(rhs * direction(model, {'h': 1.0}))
    loss = float(assemble(metric.energy_loss(split) * model.spaces.dx))
    # M dx/dt = -rhs: the flow loses nu r^2, and the heat returns it
    assert float(rhs @ direction(model, {'v': state['F']})) == pytest.approx(loss, rel=1e-9) and loss > 0
    # the potential vorticity sees the momentum equation through the skew gradients of CG
    if not sphere:
        potential = Function(model.spaces.CG)
        potential.dat.data[:] = np.random.default_rng(1).uniform(-1, 1, potential.dat.data_ro.shape)
        free = Function(model.spaces.Hdiv).project(perp(grad(potential)), solver_parameters={'ksp_type': 'preonly', 'pc_type': 'lu'})
        assert_annihilated(rhs, direction(model, {'v': free}), 'potential vorticity', tolerance=1e-11)
    production = float(assemble(metric.entropy_production_forms(split, {})['waves']))
    dSdS = Function(state['S'].function_space()).project(model.dynamics.entropy.raw_derivatives(state)['dSdS'],
                                                         solver_parameters={'ksp_type': 'preonly', 'pc_type': 'lu'})
    print(options, loss, production)
    assert production > 0
    if not options.get('lumped'):   # (the projection above is exact)
        assert -float(rhs @ direction(model, {'S': dSdS})) == pytest.approx(production, rel=1e-3)


def test_without_heat_only_the_velocity_changes():
    """``heat: false``: S sees nothing, and the energy falls by the loss."""
    setup = build_model(parameters=damping_parameters(block={'heat': False}))
    model = setup.model
    assert 'B_S' not in model.get_aux_var_list(terms=TERMS)
    rhs, state, split = bracket_rates(setup)
    for name in ('h', 'S'):
        assert not np.any(rhs * direction(model, {name: 1.0}))
    loss = float(assemble(model.dynamics.metric_brackets[0].energy_loss(split) * model.spaces.dx))
    assert float(rhs @ direction(model, {'v': state['F']})) == pytest.approx(loss, rel=1e-9) and loss > 0


def test_it_acts_on_the_grid_scale():
    """On a smooth flow the force of the filtered term on a smooth test velocity is of third order, that of an unfiltered one of first order."""
    def smooth(model, sub, thermo_variable):
        """A smooth divergent flow."""
        x, y = SpatialCoordinate(model.mesh)
        a, b = 2 * pi * x, 2 * pi * y   # the box has unit length
        values = {'v': as_vector([0.3 + sin(a) * cos(b), 0.5 * cos(a + b)]), 'h': 1 + 0.2 * cos(a + 1) * sin(b), 'S': 1 + 0.15 * sin(a - b)}
        for name, value in values.items():
            sub[name].project(value, solver_parameters={'ksp_type': 'preonly', 'pc_type': 'lu'})

    forces = {'filtered': [], 'unfiltered': []}
    for cells in (8, 16):
        setup = build_model(parameters=damping_parameters(n=cells))
        model, metric = setup.model, setup.model.dynamics.metric_brackets[0]
        rhs, _, split = bracket_rates(setup, smooth)
        x, y = SpatialCoordinate(model.mesh)
        test = Function(model.spaces.Hdiv).project(as_vector([cos(2 * pi * (x + y) + 0.3), sin(2 * pi * x + 1)]),
                                                   solver_parameters={'ksp_type': 'preonly', 'pc_type': 'lu'})
        forces['filtered'].append(abs(float(rhs @ direction(model, {'v': test}))))
        forces['unfiltered'].append(abs(float(assemble(div(test) * metric.viscosity(split) * div(split['F']) * model.spaces.dx))))
    rates = {name: np.log2(coarse / fine) for name, (coarse, fine) in forces.items()}
    print(forces, rates)
    assert rates['filtered'] > 2.5 and 0.7 < rates['unfiltered'] < 1.3
    assert forces['filtered'][1] < 0.05 * forces['unfiltered'][1]


# ------------------------------------------------------------------------------------------ time step
@pytest.mark.parametrize('family,order', [('Q', 2), ('Q', 3), ('P-', 2), ('P-', 3), ('P+', 3)])
def test_time_step_constant_bounds_the_largest_eigenvalue(family, order):
    """Around rest the damping is ``dv/dt = (c_d/k) Delta c grad(r)``, whose largest eigenvalue is at most that of the rule, and not much less."""
    setup = build_model(parameters=damping_parameters(family=family, order=order, n=4, block={'c_d': 0.01}))
    model, spaces = setup.model, setup.model.spaces
    metric = model.dynamics.metric_brackets[0]
    v, w = TrialFunction(spaces.Hdiv), TestFunction(spaces.Hdiv)
    space = metric.filter.get_spacelist()[0]
    p, q = TrialFunction(space), TestFunction(space)
    dx = spaces.dx
    mass, full, mixed, small = (assemble(form * dx).M.values for form in (inner(v, w), div(v) * div(w), div(v) * q, p * q))
    stiffness = full - mixed.T @ np.linalg.solve(small, mixed)
    largest = np.linalg.eigvals(np.linalg.solve(mass, stiffness)).real.max()
    rate = largest * 0.01 / (metric.degree + 1) * metric.smallest_cell * metric.rest_speed
    rule = metric.time_step.product / setup.dt
    print(family, order, 'eigenvalue times Delta^2', largest * metric.smallest_cell ** 2, 'ratio to the rule', rate / rule)
    assert 0.6 * rule < rate <= 1.0001 * rule


def test_large_steps_warn():
    """A step beyond the rule warns."""
    parameters = damping_parameters(block={'c_d': 5.0})
    parameters['timestepping']['dt'] = 0.05
    with pytest.warns(UserWarning, match='too large for the damping'):
        get_model(parameters, EmptyLogger(), has_dynamics_statistics=False)


# ------------------------------------------------------------------------------------------ rest and runs
def test_balanced_lake_stays_at_rest():
    """A lake at rest over topography has no mass flux, so nothing to damp."""
    speeds = []
    for balanced in (None, False):
        parameters = lake_parameters('cf', well_balanced=balanced, topography='seamount')
        parameters['model']['metric_bracket'] = DEPTHDAMPING
        parameters['spatial-discretization'].update(COMMON_FLUX)
        parameters['timestepping']['method'] = 'Euler'
        speeds.append(speed_after_one_step(build_model(parameters=parameters)))
    print(speeds)
    assert speeds[1] > 0 and speeds[0] <= 1e-6 * speeds[1]


def test_run_conserves_energy_and_removes_divergence(tmp_path):
    """A short run with bores ahead: the energy is that of the undamped run, entropy is produced, and less unresolved divergence is left."""
    left = {}
    for name in ('none', DEPTHDAMPING):
        parameters = damping_parameters(walls=True, n=8, block={'c_d': 0.2})
        parameters['model']['metric_bracket'] = name
        parameters['timestepping'].update(method='RK4', dt=0.01, num_steps=60)
        parameters['output'].update(outfile_name=str(tmp_path / name), output_freq=60, stat_freq=20)
        final = {}

        def keep(model, xn, xn_sub, t, step, output_step):
            """The unresolved divergence of the velocity at the end."""
            means = Function(model.dynamics.metric_brackets[0].filter.get_spacelist()[0] if name == DEPTHDAMPING else final_space(model))
            means.project(div(xn_sub['v']), solver_parameters={'ksp_type': 'preonly', 'pc_type': 'lu'})
            final['divergence'] = assemble((div(xn_sub['v']) - means) ** 2 * model.spaces.dx)

        model = run_model(parameters, output_callback=keep)
        statistics = model.get_statistics()
        left[name] = final['divergence']
        energy = statistics['total_energy'][:4]
        print(name, left[name], energy / energy[0] - 1)
        assert np.max(np.abs(energy / energy[0] - 1)) < 1e-5
        if name == DEPTHDAMPING:
            assert np.all(statistics['entropy_production'][1:4] > 0)
    assert 0 < left[DEPTHDAMPING] < 0.8 * left['none']


def final_space(model):
    """The cellwise constant space of a model's mesh, that of ``div_F_resolved`` at order 2."""
    from firedrake import FunctionSpace
    return FunctionSpace(model.mesh, 'DG', 0)


# ---------------------------------------------------------------------------------------- derivatives
@pytest.mark.parametrize('walls', [False, True], ids=['periodic', 'walls'])
def test_derivatives_in_the_initial_state(walls):
    """The adjoint gradient and the Hessian-vector product in the initial state are exact (2 steps, which reads F through another aux level)."""
    parameters = damping_parameters(walls=walls, n=4, pv_stabilization='none')
    parameters['timestepping']['method'] = 'SSPRK22'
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
def test_block_is_parsed():
    """The defaults, and a full block."""
    assert parse_depth_damping_config({}) == DepthDampingConfig('divergence', 0.1, True)
    assert parse_depth_damping_config({DEPTHDAMPING: {'c_d': 0.2, 'heat': False}}) == DepthDampingConfig('divergence', 0.2, False)


@pytest.mark.parametrize('block, message', [({'alpha': 1.0}, 'unknown'), ({'c_d': 0.0}, '> 0'), ({'c_d': True}, '> 0'), ({'form': 'laplace'}, 'must be one of'),
                                            ({'heat': 1}, 'true or false')])
def test_bad_blocks(block, message):
    """Unknown keys and forms, a constant that is not positive, and a heat that is not a boolean."""
    with pytest.raises(ValueError, match=message):
        parse_depth_damping_config({DEPTHDAMPING: block})


def test_invalid_models_raise():
    """LP, H1, order 1, the entropy form, and a LieSplit that does not advance the bracket."""
    lp, h1, entropy, split = get_parameters('tests/mtswe-lp.cfg'), get_parameters('tests/mtswe-h1.cfg'), damping_parameters(), damping_parameters()
    lp['model']['metric_bracket'] = h1['model']['metric_bracket'] = DEPTHDAMPING
    entropy['model']['thermo_variable'] = 'entropy'
    entropy['spatial-discretization'].update(variance_form=False, alpha_depth=None)
    split['timestepping'].update(method='LieSplit', termlist=[['model']], timestepper_list=['RK4'], subcycle_list=[1])
    for parameters, message in ((lp, 'is for the CF model'), (h1, 'is for the CF model'), (damping_parameters(order=1), 'higher spatial-discretization.order'),
                                (entropy, 'buoyancy form'), (split, 'termlist')):
        with pytest.raises(ValueError, match=message):
            get_model(parameters, EmptyLogger(), has_dynamics_statistics=False)


def test_aux_variables():
    """Alone the bracket reads F and B_S, and solves for the resolved divergence; with the model it shares them."""
    model = get_model(damping_parameters(), EmptyLogger(), has_dynamics_statistics=False)
    assert model.get_aux_var_list(terms=TERMS) == ['F', 'B_S']
    assert [name for name, _ in model.get_dependent_aux(terms=TERMS)] == [RESOLVED_DIVERGENCE]
    assert [name for name, _ in model.get_dependent_aux()] == ['h_dot', 'S_Y', 'q_advection', RESOLVED_DIVERGENCE]
