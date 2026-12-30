"""CF setups on spheres and their energy and mass rates, for the tests of immersed surfaces."""
import copy

import numpy as np
from firedrake import Function, assemble, derivative, split

from dimswe.parameters import get_parameters

#: the spheres of the tests: mesh section and FEEC family (the coarsest useful refinement)
SPHERES = {
    'cubed': ({'type': 'cubed-sphere', 'refinement': 1}, 'Q'),
    'icosahedral': ({'type': 'icosahedral-sphere', 'refinement': 0, 'simplicial_cells': True}, 'P-'),
}


def sphere_parameters(sphere='cubed', degree=2, refinement=None, limiter=None, hamiltonian='tswe', tracer=False, ic=None,
                      viscosity=None, **discretization):
    """The cfg of a CF run on a sphere, from tests/mtswe-cf.cfg.

    Args:
        sphere: a key of SPHERES.
        degree: coordinate degree of the mesh.
        refinement: refinement level (default: that of SPHERES).
        limiter: the positivity_limiter section (default: off).
        hamiltonian: tswe or mtswe.
        tracer: transport the tracer T1 as well, a block.
        ic: the initial-conditions section without the tracers (default: the thermal sphere-tc2, whose buoyancy varies).
        viscosity: the thermoviscousmetric block; the bracket is then the only term, advanced by one Euler step (default: no bracket).
        discretization: more keys of the spatial-discretization section.
    """
    parameters = copy.deepcopy(get_parameters('tests/mtswe-cf.cfg'))
    mesh, family = SPHERES[sphere]
    parameters['mesh'] = dict(mesh, degree=degree)
    if refinement is not None:
        parameters['mesh']['refinement'] = refinement
    parameters['model'].update(hamiltonian=hamiltonian, tracer_names=['T1'] if tracer else [])
    parameters['initial-conditions'] = dict(ic or {'name': 'sphere-tc2', 'c': 0.05}, dg_tracer_init_conds=[],
                                            tracer_init_conds=['block'] if tracer else [])
    parameters['spatial-discretization'].update({'family': family, 'positivity_limiter': limiter or {'densities': []}, **discretization})
    parameters['timestepping'].update(method='Euler', dt=1e-3)
    if viscosity is not None:
        parameters['model']['metric_bracket'] = 'thermoviscousmetric'
        parameters['thermoviscousmetric'] = dict(viscosity)
        parameters['timestepping'].update(method='LieSplit', termlist=[['thermoviscousmetric']], timestepper_list=['Euler'], subcycle_list=[1])
    return parameters


def randomize_state(x0, seed=0, size=0.05):
    """Add random noise to every component of a state: ``size`` for the velocity, relative ``size`` for the densities."""
    rng = np.random.default_rng(seed)
    for k, part in enumerate(x0.subfunctions):
        noise = size * rng.uniform(-1, 1, size=part.dat.data_ro.shape)
        part.dat.data[...] = part.dat.data_ro + noise if k == 0 else part.dat.data_ro * (1. + noise)


def euler_tendency(setup):
    """``(x1 - x0)/dt`` of one explicit Euler step of a setup (tests.gradient_helpers.build_model): the semi-discrete tendency."""
    x0 = setup.x0[0]
    x1, x1_sub, _ = setup.model.get_full_var('x1', split_x_and_aux=True)
    setup.timestepper.take_forward_step(x1, x1_sub, setup.x0, setup.t0, setup.dt)
    tendency = Function(x0.function_space())
    tendency.assign((x1[0] - x0) / float(setup.dt))
    return tendency


def energy_rate(setup, tendency):
    """The rate of the total energy for a tendency, and the sum of the sizes of its parts per variable."""
    model, x0 = setup.model, setup.x0[0]
    names = model.get_x_var_list()
    energy = model.dynamics.hamiltonian.total_energy_form(dict(zip(names, split(x0))), None, model.spaces.dx)
    parts = []
    for k in range(len(names)):
        direction = Function(x0.function_space())
        direction.subfunctions[k].assign(tendency.subfunctions[k])
        parts.append(float(assemble(derivative(energy, x0, direction))))
    return sum(parts), sum(abs(part) for part in parts)


def resting_force(setup):
    """The largest nodal tendency of the velocity or momentum of a fluid at rest with uniform depth and buoyancy (0 without quadrature errors)."""
    values = {'h': 1.3, 'S': 1.4}
    for name, part in zip(setup.model.get_x_var_list(), setup.x0[0].subfunctions):
        part.assign(values.get(name, 0.0))
    return np.abs(euler_tendency(setup).subfunctions[0].dat.data_ro).max()


def mass_rate(setup, tendency, name):
    """The relative rate of the total of a density: the integral of its tendency over that of the tendency's size."""
    part = tendency.subfunctions[setup.model.get_x_var_list().index(name)]
    size = float(assemble(abs(part) * setup.model.spaces.dx))
    return abs(float(assemble(part * setup.model.spaces.dx))) / size
