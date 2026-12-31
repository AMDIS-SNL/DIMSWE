"""An exact, time-dependent solution of the thermal shallow-water equations with flow through every boundary face.

A uniform wind turns with the Coriolis force, and a depth and a buoyancy with uniform pressure s h² are carried by it:

    v(t) = V (cos ft, −sin ft),    h(x, t) = h₀(x − X(t)),    s = 1/h²,    X(t) = ∫ v dt.

The pressure force (1/h) ∇(s h²/2) vanishes, so every term of the equations does its part: advection of h and S, vorticity (0), Coriolis and
the balance of the Bernoulli terms. The tracers are h q₀(x − X(t)). On a box the normal velocity changes its sign in time on each face.
"""
import pytest

from dimswe import models
from dimswe.parameters import get_parameters

FACES = ('left', 'right', 'bottom', 'top')
BRACKETS = {'cf': {}, 'cf-F': {'density_velocity': 'F', 'vorticity_velocity': 'F'}, 'lp': {}, 'h1': {}, 'h1-plain': {}}
KINDS = tuple(BRACKETS)


def open_parameters(kind, n=6, tracers=False, faces=None, **timestepping):
    """The cfg of a model kind (KINDS) on the unit box with essential faces, from tests/tswe-cf-walls.cfg.

    Args:
        kind: 'cf' (U form), 'cf-F' (F form), 'lp', 'h1' (split form, lumped mass) or 'h1-plain' (exact quadrature).
        n: cells per direction.
        tracers: add a density tracer T1, and on H1 also a DG one, DGT1, with its transport stage.
        faces: {face: type}; the default is essential for all.
        timestepping: overrides of that block.
    """
    parameters = get_parameters('tests/tswe-cf-walls.cfg')
    parameters['mesh'].update(nx=n, ny=n, periodic_directions=[])
    parameters['model']['boundary_conditions'] = dict(faces or dict.fromkeys(FACES, 'essential'))
    parameters['spatial-discretization'].update(BRACKETS[kind])
    if tracers:
        parameters['model']['tracer_names'] = ['T1']
        parameters['initial-conditions']['tracer_init_conds'] = ['gaussian']
    if kind.startswith('h1'):
        split = kind == 'h1'
        parameters['model'].update(type='advdens-cf-h1', poisson_bracket='none')
        parameters['spatial-discretization'].update(lump_mass=split, use_split_form={'h': split, 'S': split, 'T1': split, 'DGT1': split})
        if tracers:
            parameters['model'].update(dg_tracer_names=['DGT1'], forcing_terms=['dg1limiter'])
            parameters['initial-conditions']['dg_tracer_init_conds'] = ['gaussian']
            parameters['timestepping'].update(method='LieSplit', termlist=[['model'], ['dg1limiter']], timestepper_list=['RK4', 'SSPRK33'],
                                              subcycle_list=[1, 1])
    else:
        parameters['model']['poisson_bracket'] = kind[:2]
    parameters['timestepping'].update(timestepping)
    return parameters


def turning_flow(mesh, t, f=2.0, speed=0.3, amplitude=0.1, wavelength=1.0):
    """The exact solution at time t as a dict of expressions (f = 0: a steady wind along (1, 1/2)).

    With the wavelength 1 the boundary fluxes of opposite faces of the unit box cancel.
    """
    from firedrake import Constant, SpatialCoordinate, as_vector, cos, pi, sin
    x, y = SpatialCoordinate(mesh)
    if f == 0.0:
        v = speed * as_vector([1.0, 0.5])
        X, Y = speed * t, 0.5 * speed * t
    else:
        v = speed * as_vector([cos(f * t), -sin(f * t)])
        X, Y = speed / f * sin(f * t), speed / f * (cos(f * t) - 1.0)
    k = 2 * pi / wavelength
    wave = sin(k * (x - X)) * cos(k * (y - Y))
    h = 1.0 + amplitude * wave
    q = 1.0 + 0.5 * cos(k * (x - X))
    return {'h': h, 'v': v, 'm': h * v, 'S': 1.0 / h, 'T1': h * q, 'DGT1': h * q, 'coriolis': Constant(f), 'bottom_topography': Constant(0.0)}


@pytest.fixture
def use_flow(monkeypatch):
    """use_flow(expressions): give the models built in this test the initial condition expressions(mesh, t) (turning_flow by default)."""
    def patch(expressions=turning_flow):
        """Patch the initial conditions of all shallow-water models."""
        for owner in (models.AdvDensH1Model, models.MetriplecticModel):
            build = owner.create_initcond

            def changed(self, parameters, build=build):
                """The cfg's initial condition with other values."""
                initcond = build(self, parameters)
                original = initcond.get_value
                initcond.get_value = lambda mesh, t: {**original(mesh, t), **expressions(mesh, t)}
                return initcond

            monkeypatch.setattr(owner, 'create_initcond', changed)
    return patch
