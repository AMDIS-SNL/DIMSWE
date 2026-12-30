"""H1 and LP models on spheres for the tests of tangential velocities (dimswe.tangency).

The package does not support LP on surfaces yet (models.check_surface_support): the constraint of the momentum is there, the forms are
not. ``enable_surface_models`` lifts the check for LP and puts a surface version of its right-hand side in place, that of
spikes/embedded_surfaces/spike_h1_lp.py, so the time steppers, their adjoints and the initialization run as they are. H1 needs none of this.
"""
import copy

import ufl
from firedrake import CellNormal, FacetNormal, SpatialCoordinate, as_vector, avg, cross, dot, grad, inner, sqrt

from dimswe.parameters import get_parameters
from dimswe.tangency import tangential

#: model -> (cfg, name of the velocity variable, orders tested)
MODELS = {'H1': ('tests/mtswe-h1.cfg', 'v'), 'LP': ('tests/mtswe-lp.cfg', 'm')}


def surface_grad(v, k):
    """The gradient of a vector field times the projection onto the cell's tangent plane (UFL differentiates x in all three directions)."""
    return dot(grad(v), ufl.Identity(3) - ufl.outer(k, k))


def lp_rhs(self, xvars, t, coeff, xhats):
    """LiePoisson_AdvectedQuantities_Bracket.rhs on a sphere, with centred fluxes (M dx/dt = -rhs)."""
    k, n = CellNormal(self.spaces.mesh), FacetNormal(self.spaces.mesh)
    m, u, z = xvars['m'], tangential(xvars['u']), tangential(xhats['m'])
    d = 0.5 * (n('+') - n('-'))
    un = dot(avg(u), d)
    cell = inner(m, dot(surface_grad(z, k), u) - dot(surface_grad(u, k), z)) - xvars['h'] * self.coriolis * inner(z, cross(k, u))
    facet = -un * dot(avg(m), z('+') - z('-')) + dot(u('+') - u('-'), avg(m)) * dot(avg(z), d)
    for name in ('h', 'S'):
        a, B, q = xvars[name], xvars['B_' + name], xhats[name]
        cell = cell - a * dot(z, grad(B)) + a * dot(u, grad(q))
        facet = facet + avg(a) * (B('+') - B('-')) * dot(avg(z), d) - avg(a) * un * (q('+') - q('-'))
    return -(cell * self.dx + facet * self.dS)


def enable_surface_models(monkeypatch):
    """Lift the check for surfaces for the LP model and use the right-hand side above (undone with the pytest fixture)."""
    from dimswe import models
    original = models.check_surface_support
    monkeypatch.setattr(models, 'check_surface_support', lambda parameters, *args: None if parameters['model'].get('poisson_bracket') == 'lp'
                        else original(parameters, *args))
    monkeypatch.setattr('dimswe.poisson_brackets.LiePoisson_AdvectedQuantities_Bracket.rhs', lp_rhs)


def surface_parameters(model, sphere='cubed', order=2, lump_mass=False, method='SSPRK22', dt=2e-2):
    """The cfg of thermal Williamson 2 on a coarse sphere, with coordinates of the velocity's degree.

    Args:
        model: 'H1' or 'LP'; sphere: 'cubed' or 'icosahedral'; order, lump_mass: of the discretization.
        method: the Runge-Kutta method; dt: its step.
    """
    parameters = copy.deepcopy(get_parameters(MODELS[model][0]))
    parameters['mesh'] = {'type': sphere + '-sphere', 'refinement': 1 if sphere == 'cubed' else 0, 'simplicial_cells': sphere != 'cubed'}
    if model == 'LP':
        parameters['mesh']['degree'] = order - 1  # H1 has its velocity degree by default
    parameters['model'].update(hamiltonian='tswe', forcing_terms=[], tracer_names=[], dg_tracer_names=[])
    parameters['initial-conditions'] = {'name': 'sphere-tc2', 'c': 0.05, 'tilt': 0.3, 'tracer_init_conds': [], 'dg_tracer_init_conds': []}
    parameters['spatial-discretization'].update(order=order, family='Q' if sphere == 'cubed' else 'P-', lump_mass=lump_mass, use_split_form=False)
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
