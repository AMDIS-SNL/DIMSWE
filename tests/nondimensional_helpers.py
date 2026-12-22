"""Helpers that compare a dimensional shallow-water run with its nondimensional counterpart.

Used while both forms exist (plans/nondimensional-tswe-plan.md, section 6): a dimensional cfg is
converted with workflows/nondimensionalize_cfg.py, both are run, and the fields of the dimensional
run divided by their units must equal those of the nondimensional one to round-off.
"""
import math

import numpy as np

from dimswe.initial_conditions import get_advdens_initcond
from dimswe.meshes import get_mesh_and_spaces
from tests.gradient_helpers import build_model


def fill_moist_state(model, sub):
    """Overwrite all but the momentum by a moist state defined relative to the case's g, H0 and q0.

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


def output_unit(name, units, integral):
    """The unit of a statistic or a diagnostic field of a 2D run (DIMSWE entropy).

    Args:
        name: a name of ``Model.get_statistics_list`` or ``Model.get_diagnostics_list``.
        units: Units of the dimensional run.
        integral: True for a statistic (domain integrals, and extrema of cell means), False for a field.

    Raises:
        KeyError: a name without a known unit, so that a new output has to be added here.
    """
    area, energy = units.length ** 2, units.depth * units.velocity ** 2
    for measure in ('_cellmean', '_cellmin'):
        if measure in name:
            return units.state(name.split(measure)[0])
    if integral:
        if name == 'entropy_production':
            return units.state('Eta') * area / units.time
        if name.endswith('_energy'):
            return energy * area
        named = {'total_density': units.depth, 'total_water': units.depth * units.humidity,
                 'total_entropy': units.state('Eta')}
        return (named[name] if name in named else units.state(name.removeprefix('total_'))) * area
    if name.endswith('_l'):  # per unit mass
        return units.state(name[:-2]) / units.depth
    return {'q': units.coriolis / units.depth, 'eta': units.coriolis, 'zeta': units.coriolis, 'coriolis': units.coriolis,
            'bottom_topography': units.depth, 'entropy_density': units.state('Eta'), 'buoyancy_density': units.state('S'),
            'temperature': units.depth, 'affinity_cv': units.gravity / units.humidity, 'rh': 1.0,
            'qsat': units.humidity}[name]


def relative_differences(dimensional, nondimensional, units, floor=0.0):
    """Per variable, max |dimensional / unit - nondimensional| / max |nondimensional| (inf if not finite).

    Args:
        dimensional, nondimensional: ``sample_state`` (or ``initial_fields``) of the two runs at the same step.
        units: Units of the dimensional run.
        floor: smallest scale to divide by, in model units. Fields that are zero up to round-off, such as the velocity of
            a lake at rest, need one: every unit is the size of a typical value, so 1 is natural.

    Returns:
        dict of floats, by variable (with ``'mesh'`` and, for runs, ``'energy'``).
    """
    assert set(dimensional) == set(nondimensional)
    dim = dimensional['mesh'].shape[1] if dimensional['mesh'].ndim == 2 else 1
    unit_of = {'mesh': units.length, 'energy': units.depth * units.velocity ** 2 * units.length ** dim,
               'coriolis': units.coriolis, 'bottom_topography': units.depth}

    def difference(a, b):
        """Relative maximum difference; a run that blew up differs."""
        if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
            return math.inf
        scale = max(float(np.max(np.abs(b))), floor)
        error = float(np.max(np.abs(a - b)))
        return error / scale if scale > 0 else error

    return {name: difference(values / (unit_of[name] if name in unit_of else units.state(name)), nondimensional[name])
            for name, values in dimensional.items()}
