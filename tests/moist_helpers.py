"""Shared helpers for tests of the moist thermal shallow-water physics (plan metriplectic-moist-tswe)."""

from firedrake import (Function, LinearVariationalProblem, LinearVariationalSolver, SpatialCoordinate, TestFunction,
                       TrialFunction, cos, inner, pi, sin, solve)

from tests.gradient_helpers import flat

LU = {'snes_type': 'ksponly', 'ksp_type': 'preonly', 'pc_type': 'lu', 'mat_type': 'aij'}


def physics_term(model, name='threewayphysics'):
    """The forcing term of that name."""
    return next(term for term in model.dynamics.forcing_terms if term.name == name)


def with_discrete_B_S(model, x_split):
    """The state dict plus the projected ``B_S = P(h/2 + b)`` that the CF/LP moist physics reads.

    ``physics.rhs`` reads the Hamiltonian's aux ``B_S`` on CF/LP in buoyancy form (the stepper solves it in
    the physics stage). Tests that assemble ``rhs`` directly from a state project it here, as the
    Hamiltonian's aux equation does. Other models get the dict unchanged.
    """
    hamiltonian = model.dynamics.hamiltonian
    # on H1 the dynamics has no such aux: the physics reads h/2 + b pointwise
    if 'B_S' not in hamiltonian.get_aux_vars_list() or 'B_S' not in getattr(model.dynamics, 'auxvarlist', []):
        return x_split
    space = model.dynamics.auxspacelist[model.dynamics.auxvarlist.index('B_S')]
    B_S = Function(space, name='B_S')
    test, trial = TestFunction(space), TrialFunction(space)
    dx = model.spaces.dx
    problem = LinearVariationalProblem(inner(test, trial) * dx,
                                       inner(test, x_split['h'] / 2. + hamiltonian.bottom_topography) * dx, B_S)
    LinearVariationalSolver(problem, solver_parameters={'ksp_type': 'preonly', 'pc_type': 'lu'}).solve()
    return dict(x_split, B_S=B_S)


def physics_integrator(timestepper, name='threewayphysics'):
    """The LieSplit sub-integrator whose terms are exactly [name]."""
    return next(integrator for integrator in timestepper.time_integrators if integrator.terms == [name])


def bracket_of(model):
    """The model's threewaymetric term: the metric bracket (CF/LP) or the forcing term (H1)."""
    terms = list(getattr(model.dynamics, 'metric_brackets', [])) + list(model.dynamics.forcing_terms)
    return next(term for term in terms if term.name == 'threewaymetric')


def fill_moist_state(model, sub, thermo_variable='S'):
    """Vapour ±5 % around saturation, cloud around q_p and some rain, on a varying depth (as phase 2's tests)."""
    entropy = model.dynamics.thermodynamics.entropy
    X, Y = SpatialCoordinate(model.mesh)
    L = model.initcond.Lx
    h0, g = model.initcond.H0, model.initcond.g
    terms = list(getattr(model.dynamics, 'metric_brackets', [])) + list(model.dynamics.forcing_terms)
    q_p = next((term.q_p for term in terms if hasattr(term, 'q_p')), 0.05)
    h = h0 + 0.013 * sin(2 * pi * X / L) * cos(2 * pi * Y / L)
    theta = g * (1.0 + 0.002 * cos(2 * pi * Y / L))
    b = model.dynamics.hamiltonian.bottom_topography
    qv = entropy.qsat(theta, h / 2. + b) * (1.0 + 0.05 * sin(6 * pi * X / L))
    sub['h'].interpolate(h)
    if thermo_variable == 'Eta':
        sub['Eta'].interpolate(h * entropy.eta(theta, qv))
    else:
        sub['S'].interpolate(h * theta)
    sub['Qv'].interpolate(h * qv)
    sub['Qc'].interpolate(h * q_p * (1.0 + 0.8 * sin(6 * pi * Y / L)))
    sub['Qr'].interpolate(h * q_p * 0.5)


def solve_dependent_aux(model, values, t, coeff, terms):
    """``{name: value}`` of the aux variables that depend on the others (the CF U forms' ``momentum_U``), empty without them.

    Args:
        model: the model.
        values: state and aux variables, with the other aux variables already solved for.
        t, coeff: time and coefficients.
        terms: the terms of the right-hand side.
    """
    from dimswe.timestepping import DependentAux
    dependent = DependentAux.create(model, terms)
    if dependent is None:
        return {}
    lhs, rhs = dependent.lhs_and_rhs({**values, **dependent.values}, t, coeff)
    solve(lhs - rhs == 0, dependent.placeholder, bcs=dependent.bcs, solver_parameters=LU)
    return dependent.values


def state_with_aux(setup, terms, thermo_variable='S', fill=fill_moist_state, bcs=()):
    """A moist state and the aux variables of terms, solved from the dynamics' own aux equations.

    Args:
        fill: function ``(model, sub, thermo_variable)`` that sets the state.
        bcs: essential conditions of the aux solve, on the aux space (walls).

    Returns (full, full_sub, full_split, xhat_subs): x and aux Functions, their sub-functions and split
    components, and the state's test functions.
    """
    model = setup.model
    full, full_sub, full_split = model.get_full_var('aux_state', split_x_and_aux=True)
    fill(model, full_sub, thermo_variable)
    _, xhat_subs = model.get_full_test_vars(split_x_and_aux=True)
    coeff = setup.coeff_sub
    names = model.get_aux_var_list(terms=terms)
    expressions = model.compute_aux_expressions(full_split, setup.t0, coeff, xhat_subs, terms=terms)
    residual = 0
    for var in model.get_aux_var_list():
        if var in names:
            residual = residual + expressions[var][0] - expressions[var][1]
        else:
            residual = residual + inner(xhat_subs[var], full_split[var]) * model.spaces.dx
    solve(residual == 0, full[1], bcs=list(bcs), solver_parameters=LU)
    return full, full_sub, full_split, xhat_subs


def direction(model, values):
    """A Function of the state space with the given components (Functions, numbers) and 0 elsewhere."""
    f, f_sub, _ = model.get_x_var('direction')
    for name, value in values.items():
        if isinstance(value, (int, float)):
            f_sub[name].assign(value)
        else:
            f_sub[name].dat.data[:] = value.dat.data_ro
    return flat(f)


def jax_analytic_rates(monkeypatch, parameters):
    """Make the rates-mode network rates the analytic ThreeWayPhysics rates, in JAX (call before building).

    Condensation, evaporation and autoconversion of one threewayphysics Newton step, from the features
    (qv, qc, qr, s, h, q_sat, b), with k_r, q_p from the neuralthreewayphysics block, L and alpha from
    the thermodynamics block, and ``ϖ = h/2 + b`` (the projected B_S equals it here: b = 0 and h is in
    the B_S space); the network and its weights are ignored. Autoconversion acts on the cloud after the
    phase change, ``max(q_c + γ (q_v − q_sat), 0)``. The caps, sources and measure of
    NeuralThreeWayPhysics then run unchanged on these rates, so the term must reproduce ThreeWayPhysics.
    """
    import jax.numpy as jnp

    from dimswe.ml.rates import PhysicsRate

    block_values = parameters['neuralthreewayphysics']
    dt = float(parameters['timestepping']['dt'])
    k_r, q_p = (float(block_values[name]) for name in ('k_r', 'q_p'))
    L = float(parameters['thermodynamics']['L'])
    alpha = float(parameters['thermodynamics'].get('alpha', 20.0))

    def analytic(self, z, theta):
        """The analytic rate of this component at one point."""
        qv, qc, h, q_sat, b = z[0], z[1], z[4], z[5], z[6]
        gamma = 1. / (1. + alpha * L * q_sat / (self.g * (h / 2. + b)))
        cloud = jnp.maximum(qc + gamma * (qv - q_sat), 0.0)
        rates = (jnp.maximum(0.0, gamma * (qv - q_sat) / dt), jnp.maximum(0.0, gamma * (q_sat - qv) / dt),
                 k_r * jnp.maximum(0.0, cloud - q_p))
        return rates[self.component]

    monkeypatch.setattr(PhysicsRate, '__call__', analytic)


def jax_analytic_sources(monkeypatch, parameters):
    """Make the black box's sources those of ThreeWayPhysics (one Newton step), in JAX (call before building).

    As jax_analytic_rates, with the caps, for blackboxphysics: ``k_r`` and ``q_p`` come from the threewayphysics block.
    """
    import jax.numpy as jnp

    from dimswe.ml.rates import capped_changes
    from dimswe.ml.sources import PhysicsSource

    dt = float(parameters['timestepping']['dt'])
    k_r, q_p = (float(parameters['threewayphysics'][name]) for name in ('k_r', 'q_p'))
    L = float(parameters['thermodynamics']['L'])
    alpha = float(parameters['thermodynamics'].get('alpha', 20.0))

    def analytic(self, z, theta):
        """The analytic source of this component at one point, per unit mass."""
        qv, qc, h, q_sat, b = z[0], z[1], z[4], z[5], z[6]
        varpi = h / 2. + b
        net = (qv - q_sat) / (1. + alpha * L * q_sat / (self.g * varpi)) / dt
        rain = k_r * jnp.maximum(0.0, jnp.maximum(qc + dt * net, 0.0) - q_p)
        condensed, rain = capped_changes(jnp.maximum(0.0, net), jnp.maximum(0.0, -net), rain, qv, qc, dt)
        return (-L / varpi * condensed, -condensed, condensed - rain, rain)[self.component]

    monkeypatch.setattr(PhysicsSource, '__call__', analytic)


def physics_stage_data(monkeypatch, base, block='neuralthreewayphysics'):
    """A truth's physics stage, and a model whose learned physics is replaced by the truth's formula.

    The truth is base (tests/mtswe-{h1,cf,lp}*.cfg) with one threewayphysics stage, the model the same with block in its
    place, and the state one that condenses, evaporates and rains.

    Args:
        monkeypatch: pytest's fixture.
        base: path of the cfg.
        block: 'neuralthreewayphysics' or 'blackboxphysics'.

    Returns:
        (owner, data): the model's learned term, and the arrays of workflows.pretrain_nn.physics_stage_points.
    """
    import copy

    import yaml

    from tests.gradient_helpers import build_model
    from workflows.opt_helpers import build_model as build_workflow_model
    from workflows.physics_stage import physics_stage_states
    from workflows.pretrain_nn import physics_stage_points

    with open(base) as handle:
        truth = yaml.safe_load(handle)
    stepping = truth['timestepping']
    if 'threewayphysics' not in truth['model']['forcing_terms']:
        truth['model']['forcing_terms'] = list(truth['model']['forcing_terms']) + ['threewayphysics']
        for name, value in (('termlist', ['threewayphysics']), ('timestepper_list', 'Euler'), ('subcycle_list', 1)):
            stepping[name] = list(stepping[name]) + [value]

    def learned(names):
        """names with the learned block in the place of threewayphysics."""
        return [block if name == 'threewayphysics' else name for name in names]

    parameters = copy.deepcopy(truth)
    parameters['model']['forcing_terms'] = learned(truth['model']['forcing_terms'])
    parameters['timestepping']['termlist'] = [learned(terms) for terms in stepping['termlist']]
    if block == 'blackboxphysics':
        parameters[block] = {'hidden': [4]}
        jax_analytic_sources(monkeypatch, parameters)
    else:
        parameters[block] = {'mode': 'rates', 'hidden': [4], 'k_r': truth['threewayphysics']['k_r'],
                             'q_p': truth['threewayphysics']['q_p']}
        jax_analytic_rates(monkeypatch, parameters)

    setup = build_model(parameters=truth)
    fill_moist_state(setup.model, setup.x0_sub)
    # the truth's own model steps from this state; index 0 is the initial time
    truth.setdefault('output', {}).setdefault('output_freq', 1)
    pairs = physics_stage_states(truth, setup.model.mesh, {0: setup.x0[0]})
    model = build_workflow_model(parameters, setup.model.mesh)
    owner = physics_term(model, block)
    return owner, physics_stage_points(model, owner, pairs, stepping['dt'])


def physics_stage_misfit(monkeypatch, base):
    """The misfit of the offline fit to a truth's physics stage when the network's rates are the truth's.

    Returns:
        (terms, unprojected): the relative squared misfits of workflows.pretrain_nn.physics_stage_loss for
        physics_stage_data, and the same without the projection of the rates onto the space of the water variables.
    """
    import numpy as np

    from workflows.pretrain_nn import physics_stage_loss

    owner, data = physics_stage_data(monkeypatch, base)
    identity = {**data, 'projectors': np.eye(data['projectors'].shape[1])[None],
                'projector_of': np.zeros_like(data['projector_of'])}
    theta = np.zeros(owner.network.n_params)
    return tuple({name: float(value) for name, value in physics_stage_loss(owner, values)[1](theta).items()}
                 for values in (data, identity))
