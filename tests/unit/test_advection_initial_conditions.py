"""Unit tests of the advection initial conditions and their exact solutions (TODO-advection-model step 1).

The exact solutions of the affine flows (rotations, strain, shear, with time-dependent amplitudes
and moving centres, §1.5) are derived by hand, so they are checked against the strong equation:
d a/dt + L_u a = 0 with the time derivative from ufl.diff (time_derivative) and the Lie derivative from
dimswe.differential_forms.lie_derivative_expr (for CV forms the written-out
d m/dt + div(m (x) u) + (grad u)^T m). The squared residual, integrated over the mesh with a high
quadrature degree, must vanish to round-off relative to the size of the terms.

Also checked: the affine-flow helper (F G = I, the ODE F' = alpha A_0 F, orthogonal rotations),
the reversing cosine amplitude, the helix, the profiles, the translation on periodic meshes and
the validation of the IC parameters.
"""
import math

import numpy as np
import pytest
import ufl
from firedrake import Constant, SpatialCoordinate, assemble, div, dot, dx, grad, inner, outer
from ufl.algorithms import expand_derivatives

from dimswe.advection_initial_conditions import (AffineFlow, Amplitude, Profile, get_advection_initcond,
                                                  rotation_generator, time_derivative)
from dimswe.differential_forms import lie_derivative_expr
from dimswe.meshes import get_mesh_and_spaces
from tests.conftest import make_advection_parameters

# every implemented quantity type, per dimension (index sets chosen to exercise every component)
QUANTITIES = {
    1: [{'name': 'a0', 'degree': 0}, {'name': 'a1'}, {'name': 'm', 'bundle': 'CV'}],
    2: [{'name': 'a0', 'degree': 0}, {'name': 'a1c', 'degree': 1, 'complex': 'grad-curl', 'index_set': ['y']},
        {'name': 'a1d', 'degree': 1, 'complex': 'curl-div', 'index_set': ['x']}, {'name': 'a2'},
        {'name': 'm', 'bundle': 'CV', 'direction': [1.0, 0.5]}],
    3: [{'name': 'a0', 'degree': 0}, {'name': 'a1', 'degree': 1, 'index_set': ['z']},
        {'name': 'a2', 'degree': 2, 'index_set': ['x', 'z']}, {'name': 'a3'},
        {'name': 'm', 'bundle': 'CV', 'direction': [0.3, 1.0, -0.5]}],
}
# quadrature degree of the residual integrals (the exact solutions are not polynomials)
QDEGREE = 8


def setup(dim, ic, periodic=False, n=2, **ics):
    """(initial condition, mesh, t) for an IC on a coarse mesh; t is the time Constant (0.37)."""
    ics.setdefault('width', 0.3)
    parameters = make_advection_parameters(dim, QUANTITIES[dim], ic=ic, periodic=periodic, n=n, order=1, ics=ics)
    initcond = get_advection_initcond(parameters)
    mesh, _ = get_mesh_and_spaces(parameters, initcond)
    return initcond, mesh, Constant(0.37)


def strong_residual(spec, a, u, t, dim):
    """d a/dt + L_u a for the quantity spec (a, u: UFL expressions in the variable t)."""
    dadt = time_derivative(a, t)
    if spec.proxy_kind == 'cv':
        if dim == 1:
            return dadt + (a * u).dx(0) + u.dx(0) * a
        return dadt + div(outer(a, u)) + dot(grad(u).T, a)
    return dadt + lie_derivative_expr(u, a, spec.degree, dim, spec.form.complex)


def assert_exact(initcond, mesh, t, label=''):
    """Every quantity's exact solution satisfies the strong advection equation at the time t."""
    values = initcond.exact(mesh, t)
    assert values is not None
    u = initcond.velocity(list(SpatialCoordinate(mesh)), t)
    measure = dx(domain=mesh, degree=QDEGREE)
    for spec in initcond.config.quantities:
        a = values[spec.name]
        residual = expand_derivatives(strong_residual(spec, a, u, t, initcond.dim))
        dadt = time_derivative(a, t)
        scale = assemble(inner(dadt, dadt) * measure)
        error = assemble(inner(residual, residual) * measure)
        assert scale > 1e-8, (label, spec.name, 'the solution does not move', scale)
        assert error < 1e-20 * max(scale, 1.0), (label, spec.name, error, scale)


# ---------------------------------------------------------------------------------------------
# Strong residual of every exact solution
# ---------------------------------------------------------------------------------------------

AFFINE_CASES = (
    [('rotation', dim, amplitude, translation) for dim in (2, 3) for amplitude in ('constant', 'cosine', 'ramp')
     for translation in (None, 'normal')]
    + [('rotation', 3, amplitude, 'axial') for amplitude in ('constant', 'cosine')]
    + [(flow, dim, amplitude, translation) for flow in ('strain', 'shear') for dim in (2, 3)
       for amplitude in ('constant', 'cosine', 'ramp') for translation in (None, 'normal')]
)


def case_id(case):
    """Readable pytest id of an affine case."""
    flow, dim, amplitude, translation = case
    return flow + '-' + str(dim) + 'D-' + amplitude + ('' if translation is None else '-' + translation)


def affine_ics(flow, dim, amplitude, translation):
    """(IC name, initial-conditions keys) of an affine case."""
    ics = {'amplitude': amplitude, 'period': 1.3}
    if flow == 'rotation':
        name = 'advection-rotation'
        if dim == 3:
            ics['axis'] = [1.0, 1.0, 1.0]
    else:
        name = 'advection-affine'
        ics['flow'] = flow
        ics['lambdas'] = [0.7, -0.2, 0.4][:dim]     # a divergent strain
        ics['gamma'] = 0.8
    if translation == 'normal':
        ics['translation_velocity'] = [0.3, -0.2, 0.1][:dim] if dim == 2 or flow != 'rotation' else [1.0, -1.0, 0.0]
    elif translation == 'axial':
        ics['translation_velocity'] = [0.2, 0.2, 0.2]
    return name, ics


@pytest.mark.parametrize("case", AFFINE_CASES, ids=case_id)
def test_affine_exact_solutions_satisfy_the_equation(case):
    """Rotation, strain and shear exact solutions (every quantity type, amplitude and moving centre) are exact."""
    flow, dim, amplitude, translation = case
    name, ics = affine_ics(flow, dim, amplitude, translation)
    initcond, mesh, t = setup(dim, name, **ics)
    assert_exact(initcond, mesh, t, case_id(case))


@pytest.mark.parametrize("dim, periodic", [(1, True), (2, True), (3, True), (2, False), (3, False)])
def test_translation_exact_solution(dim, periodic):
    """The translated profile satisfies the equation, on periodic (periodic profiles) and bounded meshes."""
    direction = [1.0, 0.6, -0.3][:dim]
    initcond, mesh, t = setup(dim, 'advection-translation', periodic=periodic, n=3, u0=0.8, direction=direction)
    assert_exact(initcond, mesh, t, 'translation')


def test_swapping_covector_and_flux_rules_fails():
    """For a strain the covector rule G^T and the flux rule det(G) G^{-1} differ, and only the right one is exact.

    This guards the proxy conventions: a 3D 1-form transported with the flux rule violates the
    equation.
    """
    initcond, mesh, t = setup(3, 'advection-affine', flow='strain', lambdas=[0.7, -0.2, 0.4])
    spec = initcond.config.get('a1')
    X = list(SpatialCoordinate(mesh))
    flow = initcond.flow
    a0 = initcond.initial_value(spec, flow.back_trace(X, t))
    wrong = flow.transform('flux', a0, t)
    u = initcond.velocity(X, t)
    residual = expand_derivatives(strong_residual(spec, wrong, u, t, 3))
    assert assemble(inner(residual, residual) * dx(domain=mesh, degree=QDEGREE)) > 1e-6


# ---------------------------------------------------------------------------------------------
# The affine-flow helper
# ---------------------------------------------------------------------------------------------

def _evaluate(expr, mesh):
    """The value of a spatially constant UFL expression (or number), by averaging it over the mesh."""
    measure = dx(domain=mesh)
    volume = assemble(Constant(1.0) * measure)
    return assemble((ufl.as_ufl(expr) + Constant(0.0)) * measure) / volume


@pytest.mark.parametrize("kind, dim", [('rotation', 2), ('rotation', 3), ('strain', 2), ('strain', 3),
                                       ('shear', 2), ('shear', 3)])
def test_affine_flow_maps(kind, dim):
    """F G = I, F' = alpha A_0 F (via time_derivative), and rotations are orthogonal."""
    extra = {} if kind == 'rotation' else {'flow': kind, 'lambdas': [0.7, -0.2, 0.4][:dim], 'gamma': 0.8}
    initcond, mesh, t = setup(dim, 'advection-rotation' if kind == 'rotation' else 'advection-affine',
                                  amplitude='cosine', period=1.3, **extra)
    flow = initcond.flow
    F, G = flow.forward_map(t), flow.backward_map(t)
    A = flow.generator
    alpha = flow.amplitude.alpha(t)
    for i in range(dim):
        for j in range(dim):
            product = sum(F[i][k] * G[k][j] for k in range(dim))
            assert abs(_evaluate(product, mesh) - (i == j)) < 1e-12
            dF = time_derivative(F[i][j], t)
            rhs = alpha * sum(A[i][k] * F[k][j] for k in range(dim))
            difference = dF - rhs
            assert abs(_evaluate(difference, mesh)) < 1e-12
            if kind == 'rotation':
                orthogonality = sum(F[k][i] * F[k][j] for k in range(dim))
                assert abs(_evaluate(orthogonality, mesh) - (i == j)) < 1e-12


def test_rotation_generator_and_axis():
    """The 3D generator is omega [n]_x for the unit axis; a 2D rotation by a quarter period turns dx into dy."""
    A = rotation_generator(3, 2.0, [0.0, 0.0, 1.0])
    assert A == [[0.0, -2.0, 0.0], [2.0, 0.0, -0.0], [-0.0, 0.0, 0.0]]
    from firedrake import UnitSquareMesh
    mesh = UnitSquareMesh(1, 1)
    flow = AffineFlow('rotation', rotation_generator(2, 2 * math.pi), [0.0, 0.0], Amplitude('constant'))
    R = flow.forward_map(Constant(0.25))    # a quarter turn
    values = [[_evaluate(ufl.as_ufl(entry) + 0 * SpatialCoordinate(mesh)[0], mesh) for entry in row] for row in R]
    assert np.allclose(values, [[0.0, -1.0], [1.0, 0.0]], atol=1e-12)


def test_reversing_amplitude_returns_to_the_initial_state():
    """With the cosine amplitude the exact solution at t = T equals the initial state (every quantity)."""
    initcond, mesh, _ = setup(2, 'advection-affine', flow='shear', amplitude='cosine', period=1.3, gamma=1.5)
    at_period = initcond.exact(mesh, Constant(1.3))
    initial = initcond.get_value(mesh, Constant(0.0))
    for spec in initcond.config.quantities:
        difference = at_period[spec.name] - initial[spec.name]
        assert assemble(inner(difference, difference) * dx(domain=mesh, degree=QDEGREE)) < 1e-24, spec.name


def test_amplitudes():
    """beta is the integral of alpha (checked with time_derivative), and beta(0) = 0."""
    from firedrake import UnitSquareMesh
    mesh = UnitSquareMesh(1, 1)
    t = Constant(0.4)
    for kind in ('constant', 'cosine', 'ramp'):
        amplitude = Amplitude(kind, 1.3)
        difference = time_derivative(amplitude.beta(t), t) - amplitude.alpha(t)
        assert abs(_evaluate(difference, mesh)) < 1e-14, kind
        assert abs(_evaluate(ufl.as_ufl(amplitude.beta(Constant(0.0))), mesh)) < 1e-14
    assert Amplitude('constant').is_constant and not Amplitude('cosine').is_constant
    with pytest.raises(ValueError):
        Amplitude('sine')
    with pytest.raises(ValueError):
        Amplitude('cosine', 0.0)


@pytest.mark.parametrize("translation, steady", [(None, True), ('axial', True), ('normal', False)])
def test_steady_velocities(translation, steady):
    """A rotation about a fixed centre and the axial helix have steady velocities; a normal translation does not."""
    name, ics = affine_ics('rotation', 3, 'constant', translation)
    initcond, mesh, _ = setup(3, name, **ics)
    assert initcond.velocity_is_steady(mesh) == steady
    # time-dependent amplitudes make every velocity unsteady
    name, ics = affine_ics('rotation', 3, 'cosine', translation)
    assert not setup(3, name, **ics)[0].velocity_is_steady(mesh)


# ---------------------------------------------------------------------------------------------
# Profiles, other ICs and validation
# ---------------------------------------------------------------------------------------------

def test_profiles():
    """The profiles peak at their centre, the cosine bell and slotted cylinder are compactly supported."""
    from firedrake import UnitSquareMesh
    mesh = UnitSquareMesh(8, 8)
    X = list(SpatialCoordinate(mesh))
    measure = dx(domain=mesh)
    for kind in ('gaussian', 'cosine-bell', 'slotted-cylinder', 'constant'):
        profile = Profile(kind, [0.5, 0.5], 0.25, amplitude=2.0, background=0.5)
        value = profile(X)
        integral = assemble(value * measure)
        assert 0.5 < integral <= 2.5 + 1e-12, kind
    with pytest.raises(ValueError):
        Profile('square', [0.5, 0.5], 0.25)
    with pytest.raises(ValueError):
        Profile('gaussian', [0.5, 0.5], 0.0)
    # a periodic profile is periodic: equal values at x and x + L (here at x = 0 and x = 1)
    periodic = Profile('gaussian', [0.2, 0.5], 0.2, periods=[1.0, None])
    shift = periodic([X[0] + 1.0, X[1]]) - periodic(X)
    assert assemble(shift * shift * measure) < 1e-28


def test_get_value_is_the_exact_solution_and_initial_value():
    """get_value(t) is the exact solution at t, and equals the initial value at t = 0."""
    initcond, mesh, _ = setup(2, 'advection-rotation', amplitude='constant')
    X = list(SpatialCoordinate(mesh))
    later = initcond.get_value(mesh, Constant(0.21))
    exact = initcond.exact(mesh, Constant(0.21))
    initial = initcond.get_value(mesh, Constant(0.0))
    measure = dx(domain=mesh, degree=QDEGREE)
    for spec in initcond.config.quantities:
        assert assemble(inner(later[spec.name] - exact[spec.name], later[spec.name] - exact[spec.name]) * measure) < 1e-28
        a0 = initcond.initial_value(spec, X)
        assert assemble(inner(initial[spec.name] - a0, initial[spec.name] - a0) * measure) < 1e-24
    assert 'u' in later


def test_deformation_and_compression():
    """The deformation flow is divergence-free and exact only at t0 and t0 + T; the compression flow is divergent."""
    initcond, mesh, _ = setup(2, 'advection-deformation', periodic=True, n=3, period=1.5)
    X = list(SpatialCoordinate(mesh))
    u = initcond.velocity(X, Constant(0.3))
    assert assemble(div(u) ** 2 * dx(domain=mesh, degree=QDEGREE)) < 1e-24
    assert initcond.exact_times() == (0.0, 1.5)
    assert not initcond.velocity_is_steady(mesh)
    compression, mesh, _ = setup(2, 'advection-compression', periodic=True, n=3)
    u = compression.velocity(list(SpatialCoordinate(mesh)), Constant(0.0))
    assert assemble(div(u) ** 2 * dx(domain=mesh, degree=QDEGREE)) > 1.0
    assert compression.exact(mesh, Constant(0.0)) is None and compression.velocity_is_steady(mesh)


@pytest.mark.parametrize("ic, dim, periodic, ics", [
    ('advection-rotation', 1, False, {}),                    # rotations need 2D/3D
    ('advection-rotation', 2, True, {}),                     # affine flows need a bounded mesh
    ('advection-affine', 2, False, {'flow': 'twist'}),
    ('advection-rotation', 2, False, {'amplitude': 'sine'}),
    ('advection-rotation', 3, False, {'axis': [0, 0, 0]}),
    ('advection-translation', 2, True, {'direction': [0, 0]}),
    ('advection-translation', 2, True, {'profiles': {'nope': 'gaussian'}}),
    ('advection-translation', 2, True, {'profiles': {'rho': 'square'}}),
    ('advection-deformation', 3, True, {}),
    ('advection-unknown', 2, True, {}),
])
def test_invalid_initial_conditions(ic, dim, periodic, ics):
    """Invalid IC names, dimensions, meshes and parameters are ValueErrors."""
    quantities = [{'name': 'rho'}]
    with pytest.raises(ValueError):
        get_advection_initcond(make_advection_parameters(dim, quantities, ic=ic, periodic=periodic, ics=ics))


def test_set_params_rebuilds_the_profiles():
    """set_params changes the profiles (IC-parameter optimization) but keeps the velocity."""
    parameters = make_advection_parameters(2, [{'name': 'rho'}], ic='advection-translation')
    initcond = get_advection_initcond(parameters)
    speed = list(initcond.speed)
    new = make_advection_parameters(2, [{'name': 'rho'}], ic='advection-translation',
                                    ics={'centers': {'rho': [0.2, 0.3]}, 'u0': 5.0})
    initcond.set_params(new)
    assert initcond.profiles['rho'].center == [0.2, 0.3]
    assert initcond.speed == speed
