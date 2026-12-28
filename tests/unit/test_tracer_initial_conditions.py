"""Unit tests of the k-form tracer initial conditions (TODO-diff-forms step 5, §4.9).

tracer_form_value turns the block/gaussian tracer profiles into initial values of tracers of any
form degree: densities (k = dim) keep h * profile, 0-forms are the profile itself, and the other
degrees are the profile times a constant form dx^I in the proxy convention of the complex.
set_form_tracers applies model.tracer_degrees / tracer_complexes and
initial-conditions.tracer_index_sets to the tracers of an initial condition.
"""
from types import SimpleNamespace

import pytest
from firedrake import SpatialCoordinate, UnitIntervalMesh, UnitSquareMesh, as_vector, assemble, dx, inner

from ufl import as_ufl
from ufl.classes import Zero

from dimswe.initial_conditions import set_form_tracers, tracer_form_value


def squared_difference(a, b, mesh):
    """int |a - b|^2 dx over the mesh (0 if the difference simplifies to a UFL zero).

    a or b may be plain numbers (the profiles of fake_ic give 2.0 for a 0-form), whose difference
    has no domain to integrate over.
    """
    diff = as_ufl(a) - as_ufl(b)
    if isinstance(diff, Zero):
        return 0.0
    return assemble(inner(diff, diff) * dx(domain=mesh))


def test_tracer_form_value_2d():
    """Densities keep h * profile; 0-forms are the profile; 1-forms are profile * dx^I."""
    mesh = UnitSquareMesh(3, 3)
    X = SpatialCoordinate(mesh)
    h = 1.0 + 0.1 * X[0]

    def profile(depth):
        """A tracer proportional to the depth."""
        return 0.5 * depth * (1.0 + X[1])

    assert squared_difference(tracer_form_value(profile, h, 2, 2, 'curl-div'), profile(h), mesh) < 1e-28
    assert squared_difference(tracer_form_value(profile, h, 0, 2, 'curl-div'), profile(1.0), mesh) < 1e-28
    p = profile(1.0)
    cases = [('curl-div', None, as_vector([0.0, p])),        # dx -> (0, 1) in curl-div
             ('grad-curl', None, as_vector([p, 0.0])),       # dx -> (1, 0) in grad-curl
             ('curl-div', ('y',), as_vector([-p, 0.0])),     # dy -> (-1, 0) in curl-div
             ('grad-curl', ('y',), as_vector([0.0, p]))]
    for cx, index_set, expected in cases:
        value = tracer_form_value(profile, h, 1, 2, cx, index_set)
        assert squared_difference(value, expected, mesh) < 1e-28, (cx, index_set)


def test_tracer_form_value_1d():
    """In 1D a 1-form tracer is a density and a 0-form tracer is the profile."""
    mesh = UnitIntervalMesh(4)
    X = SpatialCoordinate(mesh)
    h = 2.0 + X[0]

    def profile(depth):
        """A tracer proportional to the depth."""
        return 0.1 * depth * X[0]

    assert squared_difference(tracer_form_value(profile, h, 1, 1, None), profile(h), mesh) < 1e-28
    assert squared_difference(tracer_form_value(profile, h, 0, 1, None), profile(1.0), mesh) < 1e-28


def fake_ic(tracer_names, init_conds, degrees=None, complexes=None, index_sets=None):
    """An object with the parameters and tracer profiles set_form_tracers reads."""
    model = {'tracer_names': tracer_names, 'dg_tracer_names': ['D']}
    if degrees is not None:
        model['tracer_degrees'] = degrees
    if complexes is not None:
        model['tracer_complexes'] = complexes
    ics = {'tracer_init_conds': init_conds, 'dg_tracer_init_conds': ['block']}
    if index_sets is not None:
        ics['tracer_index_sets'] = index_sets
    return SimpleNamespace(parameters={'model': model, 'initial-conditions': ics},
                           square_tracer=lambda h, x, t: 2.0 * h,
                           gaussian_tracer=lambda h, x, t: 3.0 * h * (1.0 + x[0]))


def test_set_form_tracers_defaults_are_densities():
    """Without tracer_degrees every tracer is h * profile, as before step 5."""
    mesh = UnitSquareMesh(2, 2)
    X = SpatialCoordinate(mesh)
    h = 1.0 + X[1]
    initcond = {'h': h}
    set_form_tracers(fake_ic(['A', 'B'], ['block', 'gaussian']), X, 0.0, initcond, 2)
    assert squared_difference(initcond['A'], 2.0 * h, mesh) < 1e-28
    assert squared_difference(initcond['B'], 3.0 * h * (1.0 + X[0]), mesh) < 1e-28
    assert squared_difference(initcond['D'], 2.0 * h, mesh) < 1e-28  # DG tracers are densities


def test_set_form_tracers_with_degrees():
    """tracer_degrees, tracer_complexes and tracer_index_sets shape the tracer values."""
    mesh = UnitSquareMesh(2, 2)
    X = SpatialCoordinate(mesh)
    h = 1.0 + X[1]
    initcond = {'h': h}
    ic = fake_ic(['A', 'B', 'C'], ['block', 'gaussian', 'gaussian'], degrees={'A': 0, 'C': 1},
                 complexes={'C': 'grad-curl'}, index_sets={'C': ['y']})
    set_form_tracers(ic, X, 0.0, initcond, 2)
    assert squared_difference(initcond['A'], 2.0, mesh) < 1e-28                       # 0-form
    assert squared_difference(initcond['B'], 3.0 * h * (1.0 + X[0]), mesh) < 1e-28    # density
    expected_C = as_vector([0.0, 3.0 * (1.0 + X[0])])                               # dy in grad-curl
    assert squared_difference(initcond['C'], expected_C, mesh) < 1e-28


def test_set_form_tracers_rejects_unknown_profiles():
    """Unknown tracer init conds raise a ValueError, as before."""
    mesh = UnitSquareMesh(2, 2)
    X = SpatialCoordinate(mesh)
    with pytest.raises(ValueError):
        set_form_tracers(fake_ic(['A'], ['wave']), X, 0.0, {'h': 1.0 + X[0]}, 2)


def test_density_wave_sets_its_tracers():
    """The density wave fills model.tracer_names like the other 2D cases (it used to leave them out, a KeyError at setup)."""
    from firedrake import UnitSquareMesh
    from dimswe.initial_conditions import DensityWave
    from dimswe.parameters import get_parameters
    parameters = get_parameters('tests/tswe-cf-walls.cfg')
    parameters['model'].update({'tracer_names': ['A', 'B'], 'dg_tracer_names': []})
    parameters['initial-conditions'].update({'tracer_init_conds': ['block', 'gaussian'], 'dg_tracer_init_conds': []})
    value = DensityWave(parameters).get_value(UnitSquareMesh(2, 2), 0.0)
    assert {'A', 'B'} <= set(value)
