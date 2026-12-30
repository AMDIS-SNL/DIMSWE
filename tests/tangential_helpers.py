"""H1 and LP models on spheres for the tests: cfgs, and a smooth flow with its exact tendencies."""
import copy

from firedrake import SpatialCoordinate, as_vector, cross, dot, grad, sqrt

from dimswe.parameters import get_parameters

#: model -> (cfg, name of the velocity variable, orders tested)
MODELS = {'H1': ('tests/mtswe-h1.cfg', 'v'), 'LP': ('tests/mtswe-lp.cfg', 'm')}


def surface_parameters(model, sphere='cubed', order=2, lump_mass=False, method='SSPRK22', dt=2e-2):
    """The cfg of thermal Williamson 2 on a coarse sphere, with coordinates of the velocity's degree (the default).

    Args:
        model: 'H1' or 'LP'; sphere: 'cubed' or 'icosahedral'; order, lump_mass: of the discretization.
        method: the Runge-Kutta method; dt: its step.
    """
    parameters = copy.deepcopy(get_parameters(MODELS[model][0]))
    parameters['mesh'] = {'type': sphere + '-sphere', 'refinement': 1 if sphere == 'cubed' else 0, 'simplicial_cells': sphere != 'cubed'}
    parameters['model'].update(hamiltonian='tswe', forcing_terms=[], tracer_names=[], dg_tracer_names=[])
    parameters['initial-conditions'] = {'name': 'sphere-tc2', 'c': 0.05, 'tilt': 0.3, 'tracer_init_conds': [], 'dg_tracer_init_conds': []}
    parameters['spatial-discretization'].update(order=order, family='Q' if sphere == 'cubed' else 'P-', lump_mass=lump_mass, use_split_form=False)
    if model == 'LP':
        # wide enough for the Taylor tests to see a smooth switch
        parameters['spatial-discretization']['upwind_width'] = 5e-2
    parameters['timestepping'].update(method=method, dt=dt, dt_type='direct')
    return parameters


def rotated_cosine(mesh):
    """A smooth scalar on the sphere that is not balanced with the flow, to perturb the depth."""
    x = SpatialCoordinate(mesh)
    return 0.05 * x[0] * x[1] + 0.03 * x[2]


def smooth_flow(mesh):
    """A sheared, divergent flow with variable depth and buoyancy on the unit sphere with ``f = 2 z``, and its exact tendencies.

    Only scalars are differentiated: the vorticity and the divergence are known in closed form.

    Returns:
        ``((v, h, S), (dv, dh, dS))`` as UFL expressions.
    """
    X = SpatialCoordinate(mesh)
    r = sqrt(dot(X, X))
    s = X / r
    x, y, z = s[0], s[1], s[2]

    def part(g):
        """The tangential part on the exact sphere."""
        return g - dot(g, s) * s

    def slope(a):
        """The surface gradient on the unit sphere of a function of X / |X|."""
        return r * grad(a)
    u = 0.2 * (cross(s, part(as_vector([y * z, x * z, x * y]))) + 0.5 * part(as_vector([2 * x, -2 * y, 0 * z])))
    h = 1 + 0.2 * x * z + 0.1 * y
    S = h * (1 + 0.1 * y * z - 0.1 * x)
    zeta, divergence, f = -2.4 * x * y * z, -0.6 * (x ** 2 - y ** 2), 2 * z
    dh, dS = -(h * divergence + dot(u, slope(h))), -(S * divergence + dot(u, slope(S)))
    dv = -(zeta + f) * cross(s, u) - 0.5 * slope(dot(u, u)) - 0.5 * slope(S) - 0.5 * S / h * slope(h)
    return (u, h, S), (dv, dh, dS)
