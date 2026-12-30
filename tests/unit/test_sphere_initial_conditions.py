"""The thermal shallow-water cases on the sphere (dimswe.sphere_initial_conditions; plans/embedded-manifolds-plan.md section 2).

- the defaults are the Earth values of Wimmer et al. (2020), and the integrals of Galewsky's jet agree with quadrature;
- sphere-tc2 and sphere-galewsky without its bump are steady: their tendencies converge to 0, also with a varying buoyancy and a
  tilted axis. With the wrong buoyancy they do not;
- sphere-tc5: the shape of the mountain, a discrete lake at rest (up to quadrature), and conservation of energy and mass over the mountain;
- sphere-galewsky: mean depth, largest speed and bump; its gradient in the parameters passes a Taylor test;
- wrong meshes and parameters raise.
"""
import math

import numpy as np
import pytest

pytest.importorskip('firedrake')

from firedrake import Function, FunctionSpace, UnitSquareMesh, assemble, dot, dx, norm, sqrt  # noqa: E402

from dimswe.initial_conditions import get_advdens_initcond  # noqa: E402
from dimswe.sphere_initial_conditions import SphereGalewsky  # noqa: E402
from tests.gradient_helpers import build_model  # noqa: E402
from tests.surface_helpers import energy_rate, euler_tendency, mass_rate, randomize_state, sphere_parameters  # noqa: E402


def make_case(name, **keys):
    """An initial condition for a cubed sphere."""
    return get_advdens_initcond(sphere_parameters('cubed', ic=dict(keys, name=name)))


def sphere_mesh(refinement=3):
    """A curved cubed sphere."""
    from dimswe.meshes import get_mesh_and_spaces
    return get_mesh_and_spaces(sphere_parameters('cubed', refinement=refinement), None)[0]


# ------------------------------------------------------------------------------------------------ parameters
@pytest.mark.parametrize('name, depth, speed', [('sphere-tc2', 5960., 38.61), ('sphere-tc5', 5960., 20.), ('sphere-galewsky', 1.0e4, 80.)])
def test_defaults_are_those_of_the_earth(name, depth, speed):
    """Fr = U/sqrt(g H0), and the Coriolis parameter at the pole is 2 Omega a/sqrt(g H0)."""
    ic = make_case(name)
    celerity = math.sqrt(9.80616 * depth)
    assert ic.flow.Fr == pytest.approx(speed / celerity, rel=1e-3)
    assert ic.f0 == pytest.approx(2 * 7.292e-5 * 6.37122e6 / celerity, rel=1e-12)


def test_jet_integrals():
    """A, B and their means against scipy's quadrature."""
    from scipy.integrate import quad
    lat0, lat1 = SphereGalewsky.LAT0, SphereGalewsky.LAT1

    def jet(lat):
        """The profile of the jet."""
        return math.exp(1. / ((lat - lat0) * (lat - lat1)) + 4. / (lat1 - lat0) ** 2) if lat0 < lat < lat1 else 0.
    latitudes = np.array([-1.0, 0.6, 0.8, 1.0, 1.5])
    values, means = SphereGalewsky.jet_integrals(latitudes)
    for value, mean, integrand in zip(values, means, (lambda lat: jet(lat) * math.sin(lat), lambda lat: jet(lat) ** 2 * math.tan(lat))):
        exact = [quad(integrand, lat0, min(max(lat, lat0), lat1), epsabs=1e-13, limit=200)[0] for lat in latitudes]
        assert np.abs(value - exact).max() < 1e-11
        # mean by exchanging the integrals: int_lat0^lat1 f(lat) (1 - sin(lat))/2 dlat
        assert mean == pytest.approx(quad(lambda lat: integrand(lat) * 0.5 * (1. - math.sin(lat)), lat0, lat1, epsabs=1e-13, limit=200)[0], abs=1e-11)


# ------------------------------------------------------------------------------------------------ balance
def tendency_sizes(ic, refinements):
    """Norms of the tendencies of v, h and S on cubed spheres."""
    return np.array([[norm(part) for part in euler_tendency(build_model(parameters=sphere_parameters('cubed', refinement=level, ic=ic))).subfunctions]
                     for level in refinements])


@pytest.mark.parametrize('ic', [{'name': 'sphere-tc2'}, {'name': 'sphere-tc2', 'c': 0.1, 'tilt': 0.7}], ids=['classical', 'thermal-tilted'])
def test_williamson_2_is_steady(ic):
    """The tendencies converge to 0, with a uniform and a varying buoyancy, aligned with the mesh and not."""
    sizes = tendency_sizes(ic, (1, 2, 3))
    rates = np.log2(sizes[:-1] / sizes[1:])
    print(ic, sizes.tolist(), rates.tolist())
    assert (rates[-1] > 0.9).all()


@pytest.mark.slow
def test_galewsky_jet_is_steady_without_its_bump():
    """The same for the jet, whose width needs finer meshes; a buoyancy anomaly breaks the balance (control)."""
    ic = {'name': 'sphere-galewsky', 'c': 0.05, 'perturbation_height': 0.0}
    sizes = tendency_sizes(ic, (3, 4))
    control = tendency_sizes(dict(ic, perturbation_buoyancy=0.04), (4,))
    print(sizes.tolist(), control.tolist())
    assert (sizes[1] < 0.6 * sizes[0]).all()
    assert control[0, 0] > 1.5 * sizes[1, 0]


# ------------------------------------------------------------------------------------------------ the mountain
def test_mountain():
    """The mountain has its height at the summit and the volume of a cone on the latitude-longitude plane; the free surface is that of the flow."""
    from scipy.integrate import quad
    ic, mesh = make_case('sphere-tc5'), sphere_mesh(4)
    fields = ic.get_value(mesh, 0.0)
    B = fields['bottom_topography']
    # int B dA = height int (1 - r/R) cos(lat0 + r sin a) r dr da: the average over a is a Bessel function
    from scipy.special import j0
    R, lat0 = ic.RADIUS, ic.CENTRE[1]
    volume = ic.mountain_height * 2 * math.pi * math.cos(lat0) * quad(lambda r: (1 - r / R) * j0(r) * r, 0, R)[0]
    assert assemble(B * dx(mesh, degree=10)) == pytest.approx(volume, rel=2e-3)
    top = Function(FunctionSpace(mesh, 'DG', 3)).interpolate(B).dat.data_ro
    assert 0.9 * 2000. / 5960. < top.max() <= 2000. / 5960. and top.min() >= 0.
    surface = 1. - ic.surface_drop() * ic.position(mesh)[2] ** 2
    assert assemble((fields['h'] + B - surface) ** 2 * dx(mesh, degree=6)) < 1e-28


def test_lake_at_rest_over_the_mountain():
    """Without flow the free surface is flat and the discrete state is steady up to the quadrature of the curved cells.

    The initial state is projected with Firedrake's own quadrature and B_S with the model's. They agree for polynomials, but the area
    factor of a curved cell is not one. The remaining tendency must vanish as the model's degree grows; with another cause it would not.
    """
    def largest_tendency(**discretization):
        """The largest norm of a tendency at rest."""
        parameters = sphere_parameters('cubed', refinement=2, ic={'name': 'sphere-tc5', 'Ro': 0.0}, **discretization)
        return max(norm(part) for part in euler_tendency(build_model(parameters=parameters)).subfunctions)
    default, fine = largest_tendency(), largest_tendency(quadrature_degree=16)
    print('tendency at rest', default, 'with quadrature degree 16', fine)
    assert default < 1e-6
    assert fine < 1e-9


@pytest.mark.parametrize('sphere', ['cubed', 'icosahedral'])
def test_energy_and_mass_over_the_mountain(sphere):
    """dE/dt = 0 and constant totals for a random state over the mountain."""
    setup = build_model(parameters=sphere_parameters(sphere, refinement=1, ic={'name': 'sphere-tc5'}))
    randomize_state(setup.x0[0])
    tendency = euler_tendency(setup)
    rate, scale = energy_rate(setup, tendency)
    assert scale > 0 and abs(rate) <= 1e-10 * scale
    assert max(mass_rate(setup, tendency, density) for density in ('h', 'S')) < 1e-10


# ------------------------------------------------------------------------------------------------ Galewsky
def test_galewsky_fields():
    """The mean depth is 1 without the bump, the largest speed is Fr, the velocity is tangential, and the bump has its height."""
    mesh = sphere_mesh(4)
    plain, bumped = (make_case('sphere-galewsky', perturbation_height=size) for size in (0.0, 0.012))
    fields, with_bump = plain.get_value(mesh, 0.0), bumped.get_value(mesh, 0.0)
    measure = dx(mesh, degree=8)
    assert assemble(fields['h'] * measure) / assemble(1.0 * measure) == pytest.approx(1.0, abs=1e-5)
    space = FunctionSpace(mesh, 'DG', 3)
    speed = Function(space).interpolate(sqrt(dot(fields['v'], fields['v']))).dat.data_ro
    assert speed.max() == pytest.approx(plain.flow.Fr, rel=1e-2)
    x = plain.position(mesh)
    assert assemble(dot(fields['v'], x) ** 2 * measure) < 1e-28
    bump = Function(space).interpolate(with_bump['h'] - fields['h']).dat.data_ro
    assert bump.max() == pytest.approx(0.012 * math.cos(math.pi / 4), rel=2e-2)


@pytest.mark.slow
def test_galewsky_parameter_gradient():
    """The gradient in Ro and the height of the bump passes a Taylor test (the tabulated integrals do not depend on them)."""
    from tests.unit.test_tswe_ic_params import ic_params_rates
    from tests.gradient_helpers import assert_taylor_convergence
    parameters = sphere_parameters('cubed', refinement=2, ic={'name': 'sphere-galewsky', 'Ro': 0.0861, 'perturbation_height': 0.012})
    remainders, rates = ic_params_rates(parameters, ['Ro', 'perturbation_height'], [0.005, 0.003], [0.05, 0.01], [1.0, 0.5])
    print(remainders, rates)
    assert_taylor_convergence(rates)


# ------------------------------------------------------------------------------------------------ errors
def test_wrong_setups_raise():
    """A planar mesh, another radius, a beta-plane and a flow that empties the layer raise with a message."""
    def build(mesh=None, **ic):
        """The case with changed mesh and initial-conditions entries."""
        parameters = sphere_parameters('cubed', ic=dict({'name': 'sphere-tc2'}, **ic))
        parameters['mesh'].update(mesh or {})
        return get_advdens_initcond(parameters)
    with pytest.raises(ValueError, match='needs a sphere'):
        build({'type': 'rectangle-periodic'})
    with pytest.raises(ValueError, match='mesh.radius'):
        build({'radius': 6.37e6})
    with pytest.raises(ValueError, match='beta'):
        build(beta=1.0)
    with pytest.raises(ValueError, match='not positive'):
        build(Bu=0.01, Ro=0.05)
    with pytest.raises(ValueError, match='not positive'):
        build(name='sphere-tc5', mountain_height=1.0)
    with pytest.raises(ValueError, match='defined on a sphere only'):
        build().get_value(UnitSquareMesh(2, 2), 0.0)
