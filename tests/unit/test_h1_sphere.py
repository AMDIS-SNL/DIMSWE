"""The H1 model on the cubed and the icosahedral sphere (plans/embedded-manifolds-h1-lp-plan.md phase 2).

- the operators for tangential fields: divergence theorem, curl and strain rate of a rotation;
- the tendencies of the model converge to the exact ones of a sheared, divergent flow, in plain and in split form;
- a rough state conserves energy, and the totals of the densities and of the CG and DG tracers;
- ``hyperviscosity`` leaves solid-body rotation alone, also with learned coefficients, and dissipates everything else;
- ``fields`` and ``divergence`` of ``hyperviscosity``, the default mesh degree, the vorticity diagnostics;
- an initial velocity that is optimized stays tangential, with exact gradients and Hessian-vector products;
- a moist run with LieSplit through run_model.
"""
import warnings

import numpy as np
import pytest

pytest.importorskip("firedrake")

from firedrake import (CellNormal, FacetNormal, Function, SpatialCoordinate, TestFunction, as_vector, assemble, cross, dot, grad,  # noqa: E402
                       inner, norm)

from dimswe.dissipation import Hyperviscosity  # noqa: E402
from dimswe.meshes import get_mesh_and_spaces, surface_mesh_degree  # noqa: E402
from dimswe.parameters import get_parameters  # noqa: E402
from dimswe.tangency import surface_curl, surface_divergence, surface_strain, tangential  # noqa: E402
from dimswe.timestepping import INTEGRATORS  # noqa: E402
from tests.gradient_helpers import (SOLVER_PARAMETERS, assert_repeatable, assert_taylor_convergence, build_model, flat,  # noqa: E402
                                    reduced_hessian_taylor_test, reduced_taylor_test, setup_problem)
from tests.surface_helpers import energy_rate, euler_tendency, mass_rate, randomize_state, resting_force  # noqa: E402
from tests.tangential_helpers import smooth_flow, surface_parameters  # noqa: E402

OMEGA = (0.3, -0.5, 0.8)
#: the two discretizations: quadrilaterals with lumped mass and triangles with a consistent mass
CASES = {'lumped': dict(sphere='cubed', order=3, lump_mass=True), 'triangles': dict(sphere='icosahedral', order=2)}
ROUNDOFF = 1e-10


def h1_parameters(case='lumped', refinement=None, split=False, method='Euler', terms=(), **sections):
    """The cfg of thermal Williamson 2 for H1 on a coarse sphere.

    Args:
        case: a key of CASES; refinement: of the mesh (default: the coarsest useful one).
        split: use_split_form of all densities; method: the Runge-Kutta method; terms: the forcing terms.
        sections: {section: keys to change}, with ``_`` for ``-`` in the section names.
    """
    parameters = surface_parameters('H1', method=method, dt=1e-3, **CASES[case])
    if refinement is not None:
        parameters['mesh']['refinement'] = refinement
    parameters['spatial-discretization']['use_split_form'] = split
    parameters['model']['forcing_terms'] = list(terms)
    for section, keys in sections.items():
        parameters[section.replace('_', '-')].update(keys)
    return parameters


def rotation_field(space):
    """Omega x x at the nodes: solid-body rotation, which is in the velocity space for the default mesh degree."""
    return Function(space).interpolate(cross(as_vector(OMEGA), SpatialCoordinate(space.mesh())))


def term_tendency(setup, terms):
    """The tendency of the selected terms at the initial state: the stage value of a forward Euler step (a mixed Function)."""
    integrator = INTEGRATORS['Euler'](setup.model, setup.logger, SOLVER_PARAMETERS, terms=list(terms))
    integrator.set_coeff(setup.coeff)
    x1, x1_sub, _ = setup.model.get_full_var('x1', split_x_and_aux=True)
    integrator.take_forward_step(x1, x1_sub, [setup.x0[0], None], setup.t0, 1e-3)
    return integrator.Fi[0][0][0]


# --------------------------------------------------------------------------------------------- operators
@pytest.mark.parametrize('case', CASES)
def test_operators_of_tangential_fields(case):
    """Divergence theorem in every curved cell; curl 2 Omega . k and no strain for a rotation."""
    parameters = h1_parameters(case)
    setup = build_model(parameters=parameters)
    mesh, V = setup.model.mesh, setup.model.spaces.CGV
    from firedrake import dS, dx
    v = Function(V)
    v.dat.data[...] = np.random.default_rng(2).normal(size=v.dat.data_ro.shape)
    w, n = tangential(v), FacetNormal(mesh)
    from firedrake import FunctionSpace
    q = TestFunction(FunctionSpace(mesh, 'DG', 0))
    volume = assemble(q * surface_divergence(w) * dx(degree=16)).dat.data_ro
    boundary = assemble((q('+') * dot(w('+'), n('+')) + q('-') * dot(w('-'), n('-'))) * dS(degree=16)).dat.data_ro
    print(case, 'divergence theorem', np.abs(volume - boundary).max() / np.abs(volume).max())
    assert np.abs(volume - boundary).max() < 1e-6 * np.abs(volume).max()
    R, k = rotation_field(V), CellNormal(mesh)
    assert assemble((surface_curl(tangential(R)) - 2 * dot(as_vector(OMEGA), k)) ** 2 * dx(degree=8)) < 1e-20
    assert assemble(inner(surface_strain(R), surface_strain(R)) * dx(degree=8)) < 1e-20 * assemble(inner(grad(R), grad(R)) * dx(degree=8))


# --------------------------------------------------------------------------------------------- the model
@pytest.mark.slow
@pytest.mark.parametrize('split', [False, True], ids=['plain', 'split'])
@pytest.mark.parametrize('case', CASES)
def test_tendencies_converge(case, split):
    """The tendencies of v, h and S of a general flow converge to the exact ones."""
    errors = []
    for refinement in (1, 2, 3) if case == 'lumped' else (0, 1, 2):
        setup = build_model(parameters=h1_parameters(case, refinement, split))
        (v, h, S), exact = smooth_flow(setup.model.mesh)
        setup.model.dynamics.coriolis.interpolate(2 * SpatialCoordinate(setup.model.mesh)[2])
        for part, expression in zip(setup.x0[0].subfunctions, (v, h, S)):
            part.interpolate(expression)
        tendency = euler_tendency(setup)
        errors.append([assemble(inner(part - value, part - value) * setup.model.spaces.dx) ** 0.5
                       for part, value in zip(tendency.subfunctions, exact)])
    rates = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    print(case, split, 'errors (v, h, S)', errors, 'rates', rates)
    assert (rates[-1] > (2.5 if case == 'lumped' else 1.5)).all()


@pytest.mark.parametrize('split', [False, True], ids=['plain', 'split'])
@pytest.mark.parametrize('case', CASES)
def test_energy_and_totals(case, split):
    """A rough state conserves energy and the totals of h, S and of a CG and two DG tracers (limited and not) to round-off."""
    parameters = h1_parameters(case, split=split, terms=['dg1limiter'], model={'tracer_names': ['T1'], 'dg_tracer_names': ['DGT1', 'DGT2']},
                               initial_conditions={'tracer_init_conds': ['gaussian'], 'dg_tracer_init_conds': ['gaussian', 'block']},
                               spatial_discretization={'positivity_limiter': {'densities': ['DGT2']}})
    setup = build_model(parameters=parameters)
    randomize_state(setup.x0[0])
    setup.model.get_x_tangency().project(setup.x0[0])
    tendency = euler_tendency(setup)
    rate, size = energy_rate(setup, tendency)
    totals = {name: mass_rate(setup, tendency, name) for name in ('h', 'S', 'T1', 'DGT1', 'DGT2')}
    print(case, split, 'energy', abs(rate) / size, 'totals', totals)
    assert size > 0 and abs(rate) < ROUNDOFF * size
    assert max(totals.values()) < ROUNDOFF
    assert setup.model.get_x_tangency().normal_part(tendency) < 1e-12


@pytest.mark.parametrize('case', CASES)
def test_split_form_at_rest(case):
    """Constant potentials exert no force in split form, although the divergence theorem is not exact in the curved cells."""
    assert resting_force(build_model(parameters=h1_parameters(case, split=True))) < 1e-11


@pytest.mark.parametrize('case', CASES)
def test_default_solver_parameters(case):
    """The package's default (iterative) stage solvers give the same step: constrained fields are always solved directly."""
    from dimswe.parameters import overall_solver_parameters
    from dimswe.timestepping import get_timestepper
    setup = build_model(parameters=h1_parameters(case, method='SSPRK22'))
    states = []
    for solver_parameters in (SOLVER_PARAMETERS, overall_solver_parameters):
        stepper = get_timestepper(setup.parameters, setup.model, setup.logger, solver_parameters)
        x1, x1_sub, _ = setup.model.get_full_var('x1', split_x_and_aux=True)
        stepper.take_forward_step(x1, x1_sub, setup.x0, setup.t0, 1e-2)
        states.append(flat(x1[0]))
        assert setup.model.get_x_tangency().normal_part(x1[0]) < 1e-14
    assert np.abs(states[0] - flat(setup.x0[0])).max() > 1e-6 and np.allclose(*states, rtol=0, atol=1e-12)


# --------------------------------------------------------------------------------------------- hyperviscosity
@pytest.mark.parametrize('learned', [False, True], ids=['fixed', 'coefficients'])
@pytest.mark.parametrize('case', CASES)
def test_hyperviscosity_leaves_rotation_alone(case, learned, monkeypatch):
    """No tendency for a rotation, dissipation without a torque for a rough flow; the componentwise form damps the rotation (control)."""
    parameters = h1_parameters(case, terms=['hyperviscosity'], hyperviscosity={'fields': ['v'], 'treat_as_coeffs': learned})
    setup = build_model(parameters=parameters)
    assert setup.model.dynamics.forcing_terms[0].get_aux_vars_list() == ['Q_v']
    v, dx = setup.x0[0].subfunctions[0], setup.model.spaces.dx
    R = rotation_field(v.function_space())

    def damping():
        """|tendency| / |v| of hyperviscosity at the current state, and the tendency of the velocity."""
        part = term_tendency(setup, ['hyperviscosity']).subfunctions[0]
        return norm(part) / norm(v), part
    v.dat.data[...] = np.random.default_rng(1).normal(size=v.dat.data_ro.shape)
    setup.model.get_x_tangency().project(setup.x0[0])
    rough, part = damping()
    work, torque = assemble(inner(v, part) * dx), assemble(inner(R, part) * dx)
    assert work < 0 and abs(torque) < ROUNDOFF * norm(R) * norm(part)
    v.assign(R)
    still, _ = damping()
    print(case, learned, 'rotation', still, 'rough flow', rough, 'torque', torque)
    assert still < 1e-9 * rough
    if not learned:
        monkeypatch.setattr(Hyperviscosity, '_velocity_product', lambda self, a, b: inner(grad(a), grad(b)))
        setup = build_model(parameters=parameters)
        v, dx = setup.x0[0].subfunctions[0], setup.model.spaces.dx
        v.assign(rotation_field(v.function_space()))
        term = setup.model.dynamics.forcing_terms[0]
        rate = -assemble(inner(v, damping()[1]) * dx) / norm(v) ** 2
        print(case, 'componentwise: damping rate of the rotation / nu', rate / (term.c0 * term.factor ** term.s))
        # each component of the rotation is a spherical harmonic of degree 1: its Laplacian is -2 times it
        assert np.isclose(rate, 4 * term.c0 * term.factor ** term.s, rtol=0.15)


def test_hyperviscosity_divergence_and_fields():
    """divergence adds damping of a divergent flow only; fields selects the variables, v by default; an unsmoothed S in plain form warns; wrong entries raise."""
    works = {}
    with pytest.warns(UserWarning, match='use_split_form'):
        setup = build_model(parameters=h1_parameters(terms=['hyperviscosity']))
    assert setup.model.dynamics.forcing_terms[0].get_aux_vars_list() == ['Q_v']
    for divergence in (0.0, 1.0):
        with warnings.catch_warnings():
            warnings.filterwarnings('error', message='hyperviscosity')
            build_model(parameters=h1_parameters(split=True, terms=['hyperviscosity'], hyperviscosity={'divergence': divergence}))
            setup = build_model(parameters=h1_parameters(terms=['hyperviscosity'], hyperviscosity={'divergence': divergence, 'fields': ['S', 'h', 'v']}))
        assert setup.model.dynamics.forcing_terms[0].get_aux_vars_list() == ['Q_v', 'Q_h', 'Q_S']
        v, x = setup.x0[0].subfunctions[0], SpatialCoordinate(setup.model.mesh)
        psi = x[0] * x[1] * x[2]
        for name, field in (('rotational', cross(x, grad(psi))), ('divergent', tangential(as_vector([x[1] * x[2], x[0] * x[2], x[0] * x[1]])))):
            v.interpolate(field)
            setup.model.get_x_tangency().project(setup.x0[0])
            works[name, divergence] = assemble(inner(v, term_tendency(setup, ['hyperviscosity']).subfunctions[0]) * setup.model.spaces.dx)
    print(works)
    assert np.isclose(works['rotational', 1.0], works['rotational', 0.0], rtol=1e-2)
    assert works['divergent', 1.0] < 1.5 * works['divergent', 0.0] < 0
    for keys, message in (({'fields': ['v', 'Qv']}, 'fields'), ({'fields': []}, 'fields'), ({'divergence': -1.0}, 'divergence')):
        with pytest.raises(ValueError, match='hyperviscosity.' + message):
            build_model(parameters=h1_parameters(terms=['hyperviscosity'], hyperviscosity=keys))


def test_hyperviscosity_on_a_flat_mesh():
    """fields works there too, with the same tendency for the selected variables; divergence raises."""
    def tendency(**keys):
        """The tendencies of hyperviscosity for the double vortex."""
        parameters = get_parameters('tests/mtswe-h1.cfg')
        parameters['hyperviscosity'].update(keys)
        return [np.array(part.dat.data_ro) for part in term_tendency(build_model(parameters=parameters), ['hyperviscosity']).subfunctions[:3]]
    everything, only_v = tendency(), tendency(fields='v')
    assert np.array_equal(everything[0], only_v[0]) and np.abs(everything[0]).max() > 0
    assert np.abs(everything[1]).max() > 0 and np.abs(only_v[1]).max() == 0 and np.abs(only_v[2]).max() == 0
    with pytest.raises(ValueError, match='only available on spheres'):
        tendency(divergence=1.0)


# --------------------------------------------------------------------------------------------- mesh, diagnostics
def test_mesh_degree():
    """The default is the velocity degree for H1 and 1 for CF; other degrees warn."""
    parameters = h1_parameters()
    assert surface_mesh_degree(parameters) == 3
    mesh, _ = get_mesh_and_spaces(parameters, None)
    radii = np.linalg.norm(mesh.coordinates.dat.data_ro, axis=1)
    assert np.allclose(radii, 1.0, atol=1e-12) and mesh.coordinates.dat.data_ro.shape[0] == 6 * 4 * 9 + 2
    assert surface_mesh_degree({'mesh': {}, 'model': {'type': 'metriplectic'}}) == 1
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message='mesh.degree')
        build_model(parameters=parameters)
    for degree, message in ((2, 'below'), (4, 'above')):
        parameters['mesh']['degree'] = degree
        with pytest.warns(UserWarning, match=message):
            build_model(parameters=parameters)


def test_viscous_bracket_still_raises():
    """thermoviscousmetric is written for CF on spheres only; H1 is phase 4 of the plan."""
    parameters = h1_parameters(model={'metric_bracket': 'thermoviscousmetric'})
    parameters['thermoviscousmetric'] = {'nu': 1e-3}
    with pytest.raises(ValueError, match='only available with the CF model'):
        build_model(parameters=parameters)


# --------------------------------------------------------------------------------------------- optimization of the initial state
@pytest.mark.slow
@pytest.mark.parametrize('opt_type', ['ics', 'coeffs+ics'])
def test_optimized_initial_velocity_is_tangential(opt_type):
    """The problem projects its points, gradients and Hessian-vector products; a guess and a direction with normal parts have none left.

    'ics' uses the split form, so it differentiates the cell means of dimswe.split_form as well.
    """
    parameters = h1_parameters('triangles', split=opt_type == 'ics', method='SSPRK22', terms=['hyperviscosity', 'dg1limiter'], timestepping={'dt': 2e-2},
                               model={'dg_tracer_names': ['DGT1']}, initial_conditions={'dg_tracer_init_conds': ['gaussian']},
                               hyperviscosity={'treat_as_coeffs': True})
    setup = setup_problem(2, parameters=parameters)
    tangency = setup.model.get_x_tangency()
    x0, rng = flat(setup.x0[0]), np.random.default_rng(4)
    guess = 1.01 * x0 + 0.01 * rng.standard_normal(x0.size)
    assert np.abs(tangency.project_flat(guess) - guess).max() > 1e-3
    coefficients = np.array([]) if opt_type == 'ics' else 1.1 * setup.model.get_coeff_scaling_factors()
    start = np.concatenate([coefficients, guess])
    scale = np.abs(start) + 1.0

    def make_problem():
        """The reduced problem from the guess, with different scales of the three components."""
        return setup.optimizer.reduced_problem(start, opt_type=opt_type, coeffs0=setup.coeff, scaling_factors=scale)
    problem = make_problem()
    point = problem.to_full(problem.z0)
    ncoeff = coefficients.size
    assert np.array_equal(point[:ncoeff], start[:ncoeff]) and np.allclose(point[ncoeff:], tangency.project_flat(guess), rtol=0, atol=1e-14)
    # a step along the gradient keeps the state tangential, although the scales differ between the components
    moved = problem.to_full(problem.z0 - 1e-2 * problem.jac(problem.z0))[ncoeff:]
    assert np.abs(moved - point[ncoeff:]).max() > 0 and np.allclose(tangency.project_flat(moved), moved, rtol=0, atol=1e-14)
    direction = 0.05 * rng.standard_normal(start.size)
    _, remainders, rates = assert_repeatable(lambda: reduced_taylor_test(make_problem, direction))
    print(opt_type, remainders, rates)
    assert_taylor_convergence(rates)
    _, remainders, rates, change = assert_repeatable(lambda: reduced_hessian_taylor_test(make_problem, direction))
    print(opt_type, remainders, rates)
    assert_taylor_convergence(rates, remainders=remainders, change=change)


# --------------------------------------------------------------------------------------------- a run
@pytest.mark.slow
def test_moist_run(tmp_path):
    """run_model with LieSplit, moisture, physics, both limiters and output: water and mass are kept, the velocity stays tangential, zeta is right."""
    from run_model import run_model
    parameters = h1_parameters('lumped')
    parameters['model'].update(hamiltonian='mtswe', dg_tracer_names=['DGT1'],
                               forcing_terms=['hyperviscosity', 'dg1limiter', 'positivitylimiter', 'threewayphysics'])
    parameters['initial-conditions'].update(dg_tracer_init_conds=['block'])
    parameters['spatial-discretization']['positivity_limiter'] = {'densities': 'auto'}
    parameters['timestepping'].update(method='LieSplit', dt=0.05, num_steps=4, subcycle_list=[2, 1, 2, 1, 1],
                                      termlist=[['model'], ['hyperviscosity'], ['dg1limiter'], ['positivitylimiter'], ['threewayphysics']],
                                      timestepper_list=['RK4', 'Euler', 'SSPRK43', 'Euler', 'Euler'])
    parameters['output'].update(outfile_name=str(tmp_path / 'sim'), output_freq=4, stat_freq=1)
    states = []
    model = run_model(parameters, output_callback=lambda model, xn, xn_sub, t, step, output_step: states.append(xn[0].copy(deepcopy=True)))
    statistics = model.get_statistics()
    for name in ('total_h', 'total_water', 'total_DGT1'):
        values = np.asarray(statistics[name])
        print(name, values)
        assert values.size == 5 and np.ptp(values) < 1e-10 * abs(values[0])
    assert len(states) == 2 and model.get_x_tangency().normal_part(states[-1]) < 1e-13
    names = model.get_x_var_list()
    for name in ('Qv', 'Qc', 'Qr', 'DGT1'):
        assert states[-1].subfunctions[names.index(name)].dat.data_ro.min() > -1e-12
    # the flow is still close to the solid-body rotation with the speed u0 = Fr about the tilted axis: |zeta| <= 2 u0
    zeta = model.get_diagnostics()['zeta'].dat.data_ro
    assert np.isclose(np.abs(zeta).max(), 2 * model.initcond.flow.Fr, rtol=0.1)
