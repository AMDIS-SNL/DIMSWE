"""Helpers that compare a dimensional shallow-water run with its nondimensional counterpart.

Used while both forms exist (plans/nondimensional-tswe-plan.md, section 6): a dimensional cfg is
converted with workflows/nondimensionalize_cfg.py, both are run, and the fields of the dimensional
run divided by their units must equal those of the nondimensional one to round-off.
"""
import math

import numpy as np

from dimswe.initial_conditions import DoubleVortex
from tests.gradient_helpers import build_model


def scaled_double_vortex(parameters, units):
    """The double vortex with every physical constant divided by its unit.

    Stands in for the nondimensional ``doublevortex`` until the class has one (phase 2). The formulas do
    not depend on the units, so rescaling the constants is all it takes.

    Args:
        parameters: the cfg dict (either form: only ``ox``, ``oy``, the saturation and the tracers are read).
        units: Units of the dimensional case.
    """
    ic = DoubleVortex(parameters)
    unit_of = {units.length: ('Lx', 'Ly', 'xc', 'yc', 'xc1', 'yc1', 'xc2', 'yc2', 'sigmax', 'sigmay', 'D'),
               units.depth: ('H0', 'dh'), units.gravity: ('g',), units.humidity: ('q0',), units.coriolis: ('f0',)}
    for unit, names in unit_of.items():
        for name in names:
            setattr(ic, name, getattr(ic, name) / unit)
    ic.const_state = {'h': ic.H0, 'S': ic.g * ic.H0, 'u': 0., 'm': 0.}
    return ic


def fill_moist_state(model, sub):
    """Overwrite all but the momentum by a moist state defined relative to the case's g, H0 and q0.

    Vapour within 5 % of saturation on both sides, cloud around the default autoconversion threshold
    (0.05 q0) and some rain, so every branch of the phase change is active.
    """
    from firedrake import SpatialCoordinate, cos, pi, sin
    ic, entropy = model.initcond, model.dynamics.thermodynamics.entropy
    x, y = (2. * pi * X / ic.Lx for X in SpatialCoordinate(model.mesh))
    h = ic.H0 * (1. + 0.013 * sin(x) * cos(y))
    theta = ic.g * (1. + 0.002 * cos(y))
    qv = entropy.qsat(theta, h / 2.) * (1. + 0.05 * sin(3. * x))
    values = {'h': h, 'S': h * theta, 'Eta': h * entropy.eta(theta, qv), 'Qv': h * qv,
              'Qc': 0.05 * ic.q0 * h * (1. + 0.8 * sin(3. * y)), 'Qr': 0.025 * ic.q0 * h}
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


def run_steps(parameters, num_steps, moist_state=False):
    """Build the model of parameters and take num_steps steps with direct solves.

    Args:
        parameters: the cfg dict.
        num_steps: number of time steps.
        moist_state: start from ``fill_moist_state`` instead of the initial condition's own fields.

    Returns:
        (start, end): ``sample_state`` before and after the steps.
    """
    setup = build_model(parameters=parameters)
    if moist_state:
        fill_moist_state(setup.model, setup.x0_sub)
    start = sample_state(setup)
    for _ in range(num_steps):
        setup.timestepper.take_forward_step(setup.x0, setup.x0_sub, setup.x0, setup.t0, setup.dt)
        setup.t0.assign(setup.t0 + setup.dt)
    return start, sample_state(setup)


def relative_differences(dimensional, nondimensional, units):
    """Per variable, max |dimensional / unit - nondimensional| / max |nondimensional| (inf if not finite).

    Args:
        dimensional, nondimensional: ``sample_state`` of the two runs at the same step.
        units: Units of the dimensional run.

    Returns:
        dict of floats, by variable (with ``'energy'`` and ``'mesh'``).
    """
    assert set(dimensional) == set(nondimensional)
    unit_of = {'mesh': units.length, 'energy': units.depth * units.velocity ** 2 * units.length ** 2}

    def difference(a, b):
        """Relative maximum difference; a run that blew up differs."""
        if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
            return math.inf
        scale = float(np.max(np.abs(b)))
        error = float(np.max(np.abs(a - b)))
        return error / scale if scale > 0 else error

    return {name: difference(values / (unit_of[name] if name in unit_of else units.state(name)), nondimensional[name])
            for name, values in dimensional.items()}
