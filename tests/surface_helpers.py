"""A thermal shallow-water case on the unit sphere, and CF setups on spheres, for the tests of immersed surfaces.

The case is the thermal Williamson 2 flow of plans/embedded-manifolds-plan.md section 2: a steady state for every ``b`` and ``C``.
It is a test fixture until the initial conditions for spheres exist (phase 2 of the plan).
"""
import copy

import numpy as np
from firedrake import Function, SpatialCoordinate, assemble, derivative, split
from ufl import as_vector, conditional, dot, gt, sqrt

from dimswe import initial_conditions
from dimswe.parameters import get_parameters
from dimswe.tswe_initial_conditions import ThermalShallowWaterIC

#: cfg name of the case, once ``register_sphere_case`` was called
CASE = 'test-sphere-tc2'

#: the spheres of the tests: mesh section and FEEC family (the coarsest useful refinement)
SPHERES = {
    'cubed': ({'type': 'cubed-sphere', 'refinement': 1}, 'Q'),
    'icosahedral': ({'type': 'icosahedral-sphere', 'refinement': 0, 'simplicial_cells': True}, 'P-'),
}


class SphereTC2(ThermalShallowWaterIC):
    """Steady solid-body flow about the z axis with a buoyancy that varies with latitude (units: g = H0 = c = radius = 1).

    With ``W = -(Omega u0 + u0^2/2) sin(lat)^2``: ``h = 1 + b W`` and ``s = 2 (W + b W^2/2 + C)/h^2``, eastward speed
    ``u0 cos(lat)`` and ``f = 2 Omega sin(lat)``. ``b = 1, C = 1/2`` has the uniform buoyancy ``s = 1``.
    A tracer ``T1`` is ``0.1 h`` for ``x > 1/2`` and 0 elsewhere.
    """
    supports_surfaces = True
    DEFAULTS = {'b': 0.8, 'C': 0.52}
    FLOW_DEFAULTS = {'Bu': 0.034, 'Ro': 0.042}

    def flow_length(self):
        """The radius."""
        return 1.0

    def set_tracers(self, xs, t, initcond):
        """The tracer T1 (the tracers of the planar cases use the box)."""
        if 'T1' in self.parameters['model']['tracer_names']:
            initcond['T1'] = conditional(gt(xs[0], 0.5), 0.1 * initcond['h'], 0.0)

    def get_value(self, mesh, t):
        """The fields; positions are projected onto the sphere, since the cells of the mesh lie slightly inside."""
        xs = SpatialCoordinate(mesh)
        x = xs / sqrt(dot(xs, xs))
        u0, omega = self.flow.Fr, 0.5 * self.f0
        W = -(omega * u0 + 0.5 * u0 ** 2) * x[2] ** 2
        h = 1. + self.b * W
        s = 2. * (W + 0.5 * self.b * W ** 2 + self.C) / h ** 2
        return self.finish(x, t, h, as_vector([-u0 * x[1], u0 * x[0], 0. * x[2]]), s=s, f=2. * omega * x[2])


def register_sphere_case(monkeypatch):
    """Make the case available as ``initial-conditions.name: test-sphere-tc2`` for one test."""
    monkeypatch.setitem(initial_conditions.ADVDENS_INITCONDS, CASE, SphereTC2)


def sphere_parameters(sphere='cubed', degree=2, refinement=None, limiter=None, hamiltonian='tswe', tracer=False, **discretization):
    """The cfg of a CF run on a sphere, from tests/mtswe-cf.cfg.

    Args:
        sphere: a key of SPHERES.
        degree: coordinate degree of the mesh.
        refinement: refinement level (default: that of SPHERES).
        limiter: the positivity_limiter section (default: off).
        hamiltonian: tswe or mtswe.
        tracer: transport the tracer T1 as well.
        discretization: more keys of the spatial-discretization section.
    """
    parameters = copy.deepcopy(get_parameters('tests/mtswe-cf.cfg'))
    mesh, family = SPHERES[sphere]
    parameters['mesh'] = dict(mesh, degree=degree)
    if refinement is not None:
        parameters['mesh']['refinement'] = refinement
    parameters['model'].update(hamiltonian=hamiltonian, tracer_names=['T1'] if tracer else [])
    parameters['initial-conditions'] = {'name': CASE, 'tracer_init_conds': [], 'dg_tracer_init_conds': []}
    parameters['spatial-discretization'].update(family=family, positivity_limiter=limiter or {'densities': []}, **discretization)
    parameters['timestepping'].update(method='Euler', dt=1e-3)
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


def mass_rate(setup, tendency, name):
    """The relative rate of the total of a density: the integral of its tendency over that of the tendency's size."""
    part = tendency.subfunctions[setup.model.get_x_var_list().index(name)]
    size = float(assemble(abs(part) * setup.model.spaces.dx))
    return abs(float(assemble(part * setup.model.spaces.dx))) / size
