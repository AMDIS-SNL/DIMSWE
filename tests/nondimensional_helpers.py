"""Helpers for short runs of the shallow-water models that compare values of the state and of initial conditions.

Used by the reference results (tests/shallow_water_references.py) and by the tests of the initial conditions.
"""
import numpy as np

from dimswe.initial_conditions import get_advdens_initcond
from dimswe.meshes import get_mesh_and_spaces
from tests.gradient_helpers import build_model


def fill_moist_state(model, sub):
    """Overwrite all but the momentum by a moist state (g = H0 = q0 = 1; written out where the unit matters).

    Vapour within 5 % of saturation on both sides, cloud around the default autoconversion threshold
    (0.05 q0) and some rain, so every branch of the phase change is active.
    """
    from firedrake import SpatialCoordinate, cos, pi, sin
    ic, entropy = model.initcond, model.dynamics.thermodynamics.entropy
    x, y = (2. * pi * X / ic.Lx for X in SpatialCoordinate(model.mesh))
    b = model.dynamics.hamiltonian.bottom_topography
    h = ic.H0 * (1. + 0.013 * sin(x) * cos(y))
    theta = ic.g * (1. + 0.002 * cos(y))
    qv = entropy.qsat(theta, h / 2. + b) * (1. + 0.05 * sin(3. * x)) if entropy.moist else None
    values = {'h': h, 'S': h * theta, 'Eta': h * entropy.eta(theta, qv)}
    if entropy.moist:
        values.update(Qv=h * qv, Qc=0.05 * ic.q0 * h * (1. + 0.8 * sin(3. * y)), Qr=0.025 * ic.q0 * h)
    for name, value in values.items():
        if name in sub:
            sub[name].interpolate(value)


def sample_state(setup):
    """Point values of the state of a ``build_model`` setup.

    Returns:
        dict of arrays: every state variable at the nodes of a DG space (physical point values, whatever
        the variable's own space and Piola map), the total energy under ``'energy'`` and the mesh
        coordinates under ``'mesh'``.
    """
    from firedrake import Function, FunctionSpace, VectorFunctionSpace, assemble
    model = setup.model
    samples = {'mesh': model.mesh.coordinates.dat.data_ro.copy()}
    for name in model.get_x_var_list():
        field = setup.x0_sub[name]
        make_space = VectorFunctionSpace if len(field.ufl_shape) == 1 else FunctionSpace
        space = make_space(model.mesh, 'DG', model.spaces.order)
        samples[name] = Function(space).interpolate(field).dat.data_ro.copy()
    energy = model.dynamics.hamiltonian.total_energy_form(setup.x0_sub, setup.coeff_sub, model.spaces.dx)
    samples['energy'] = np.array([float(assemble(energy))])
    return samples


def randomize_weights(model, seed=5, scale=0.3):
    """Give the weights of every learned component random values (the same ones for the same networks).

    The residual networks start with a zero last layer, i.e. at the analytic model, so without this a comparison
    would not see them.

    Returns:
        the number of weights.
    """
    from dimswe.ml.weights import get_weights, set_weights
    rng, total = np.random.default_rng(seed), 0
    for weights in model.get_network_weights():
        size = get_weights(weights).size
        set_weights(weights, scale * rng.standard_normal(size))
        total += size
    return total


def run_steps(parameters, num_steps, moist_state=False, random_weights=False):
    """Build the model of parameters and take num_steps steps with direct solves.

    Args:
        parameters: the cfg dict.
        num_steps: number of time steps.
        moist_state: start from ``fill_moist_state`` instead of the initial condition's own fields.
        random_weights: ``randomize_weights`` of the learned components.

    Returns:
        (start, end): ``sample_state`` before and after the steps.
    """
    setup = build_model(parameters=parameters)
    if moist_state:
        fill_moist_state(setup.model, setup.x0_sub)
    if random_weights:
        assert randomize_weights(setup.model) > 0
    start = sample_state(setup)
    for _ in range(num_steps):
        setup.timestepper.take_forward_step(setup.x0, setup.x0_sub, setup.x0, setup.t0, setup.dt)
        setup.t0.assign(setup.t0 + setup.dt)
    return start, sample_state(setup)


def initial_fields(parameters, t=0.0):
    """Point values of every field of a cfg's initial condition, without building the model.

    Args:
        parameters: the cfg dict (its mesh and discretization give the sample points).
        t: time, in the cfg's units.

    Returns:
        dict of arrays, as ``sample_state``: the state variables, ``'coriolis'`` and ``'bottom_topography'`` at the
        nodes of a DG2 space, and ``'mesh'``.
    """
    import ufl
    from firedrake import Function, FunctionSpace, VectorFunctionSpace
    from ufl.domain import extract_domains
    ic = get_advdens_initcond(parameters)
    mesh, _ = get_mesh_and_spaces(parameters, ic)
    samples = {'mesh': mesh.coordinates.dat.data_ro.copy()}
    for name, value in ic.get_value(mesh, t).items():
        value = ufl.as_ufl(value)
        field = Function((VectorFunctionSpace if len(value.ufl_shape) == 1 else FunctionSpace)(mesh, 'DG', 2))
        if extract_domains(value):
            field.interpolate(value)
        elif not isinstance(value, ufl.constantvalue.Zero):
            field.assign(float(value))  # a constant without a mesh cannot be interpolated
        samples[name] = field.dat.data_ro.copy()
    return samples
