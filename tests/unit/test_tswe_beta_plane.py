"""The β-plane of the TSWE initial conditions (TODO-thermal-sw-initial-conditions.md §9, Phase 7).

``initial-conditions.beta`` gives the Coriolis parameter ``f = f0 + beta (y - y_mid)``, which needs walls
in ``y`` (``mesh.periodic_directions: [x]``). These tests check, on a channel mesh:

- the ``coriolis`` field is the β-plane, and is ``f0`` without ``beta``;
- ``galewsky`` in a channel stays in exact geostrophic balance with the variable ``f`` (closed-form
  depth) and keeps the mean depth ``H0``;
- ``vortexovertopography`` with ``balance: geostrophic`` is exactly balanced with the variable ``f``;
- ``isolatedvortices`` uses the local ``f`` at the vortex centre: its gradient-wind residual is of the
  order ``beta R / f0`` (``spikes/tswe_initial_conditions/check_phase7.py`` measured 0.067 for 0.081);
- ``beta`` with a periodic ``y``, with the plane wave and with geostrophic turbulence raises;
- ``log_cosh_integral`` (the β-jet mean) matches quadrature, for numbers and UFL values;
- with essential walls (``model.boundary_conditions``) the vortex wind has exactly zero normal component
  on them (``taper_at_walls``), which the CF wall check requires, and is unchanged inside.

The pure-UFL checks ran without Firedrake in ``check_phase7.py`` (17/17).
"""
import math

import pytest
import ufl
from firedrake import FacetNormal, Function, FunctionSpace, RectangleMesh, VectorFunctionSpace, assemble, ds, dx
from scipy.integrate import quad

from dimswe.initial_conditions import ADVDENS_INITCONDS
from dimswe.tswe_ic_helpers import log_cosh_integral, thermal_pressure_force

#: 2e-11 /m/s on a 5000 km box, the latitude of the double vortex's f0 (about 25°N): f stays positive across the channel
BETA = 5.83


def cfg(name, **ic):
    """A minimal cfg for initial condition ``name`` with the given ``initial-conditions`` keys."""
    section = {'name': name, 'tracer_init_conds': [], 'dg_tracer_init_conds': []}
    section.update(ic)
    return {'initial-conditions': section, 'model': {'tracer_names': [], 'dg_tracer_names': []}}


def make_ic(name, walls=False, **keys):
    """Construct the named initial condition; ``walls`` adds essential bottom and top faces to the cfg."""
    parameters = cfg(name, **keys)
    if walls:
        parameters['model']['boundary_conditions'] = {'bottom': 'essential', 'top': 'essential'}
    return ADVDENS_INITCONDS[name](parameters)


def channel_mesh(ic, nx=16, ny=16):
    """A quadrilateral mesh of the IC's domain, annotated as periodic in x only (a channel)."""
    mesh = RectangleMesh(nx, ny, ic.Lx, ic.Ly, quadrilateral=True)
    mesh.periodic_directions = ('x',)
    mesh.domain_bounds = ((0.0, ic.Lx), (0.0, ic.Ly))
    return mesh


def periodic_box(ic):
    """A mesh annotated as doubly periodic (the coordinates are not used before the check raises)."""
    mesh = RectangleMesh(4, 4, ic.Lx, ic.Ly, quadrilateral=True)
    mesh.periodic_directions = ('x', 'y')
    mesh.domain_bounds = ((0.0, ic.Lx), (0.0, ic.Ly))
    return mesh


def norm(expr, mesh, degree=16):
    """L2 norm of a UFL expression, with a fixed quadrature degree."""
    return math.sqrt(abs(assemble(ufl.inner(expr, expr) * dx(domain=mesh, degree=degree))))


def residual(fields, advection):
    """``[(u·∇)u +] f k×u + G`` with the fields' own Coriolis parameter, and ``G``."""
    u, h = fields['v'], fields['h']
    G = thermal_pressure_force(h, fields['S'] / h, fields['bottom_topography'])
    r = fields['coriolis'] * ufl.perp(u) + G
    if advection:
        r = r + ufl.dot(u, ufl.nabla_grad(u))
    return r, G


def test_coriolis_is_the_beta_plane():
    """f = f0 + beta (y - y_mid) with beta, f0 without."""
    ic = make_ic('isolatedvortices', n_vortices=1, ox=0.0, oy=0.0, signs=[1], beta=BETA)
    mesh = channel_mesh(ic)
    y = ufl.SpatialCoordinate(mesh)[1]
    f = ic.get_value(mesh, 0.0)['coriolis']
    assert norm(f - (ic.f0 + BETA * (y - 0.5 * ic.Ly)), mesh) <= 1e-12 * norm(f, mesh)
    plain = make_ic('isolatedvortices', n_vortices=1, ox=0.0, oy=0.0, signs=[1])
    assert plain.get_value(mesh, 0.0)['coriolis'] == plain.f0


def test_galewsky_channel_jet_is_balanced_on_the_beta_plane():
    """The channel jet is in exact geostrophic balance with the variable f, and the mean depth is H0."""
    ic = make_ic('galewsky', beta=BETA, perturbation_height=0.0, perturbation_buoyancy=0.0)
    mesh = channel_mesh(ic, 16, 8)
    fields = ic.get_value(mesh, 0.0)
    r, G = residual(fields, advection=False)
    assert norm(r, mesh) <= 1e-10 * norm(G, mesh)
    area = ic.Lx * ic.Ly
    assert assemble(fields['h'] * dx(domain=mesh, degree=16)) / area == pytest.approx(ic.H0, rel=1e-8)
    # the beta term is there: the depth differs from the f-plane jet's
    plain = make_ic('galewsky', perturbation_height=0.0, perturbation_buoyancy=0.0).get_value(mesh, 0.0)
    assert norm(fields['h'] - plain['h'], mesh) > 1e-3 * norm(plain['h'] - ic.H0, mesh)


def test_geostrophic_vortex_over_topography_is_balanced_on_the_beta_plane():
    """balance: geostrophic uses the variable f, so f k×u + G = 0 to round-off."""
    ic = make_ic('vortexovertopography', beta=BETA, balance='geostrophic')
    mesh = channel_mesh(ic, 24, 24)
    r, G = residual(ic.get_value(mesh, 0.0), advection=False)
    assert norm(r, mesh) <= 1e-10 * norm(G, mesh)


def test_isolated_vortex_uses_the_local_coriolis_parameter():
    """A single cyclone: the gradient-wind residual is of order beta R / f0 (the local-f start of β-drift
    experiments), and the vortex balanced off-centre uses the f at its centre."""
    ic = make_ic('isolatedvortices', n_vortices=1, ox=0.0, oy=0.0, radius=0.05, signs=[1], beta=BETA)
    mesh = channel_mesh(ic, 32, 32)
    r, G = residual(ic.get_value(mesh, 0.0), advection=True)
    ratio = norm(r, mesh) / norm(G, mesh)
    scale = BETA * 0.05 * ic.Lx / ic.f0
    print('gradient-wind residual', ratio, 'beta R / f0', scale)
    assert ratio < 2.0 * scale
    shifted = make_ic('isolatedvortices', n_vortices=1, ox=0.0, oy=0.2, signs=[1], beta=BETA)
    assert shifted.local_coriolis(0.7) == pytest.approx(shifted.f0 + BETA * 0.2 * ic.Ly, rel=1e-14)


@pytest.mark.parametrize('name', ['isolatedvortices', 'galewsky', 'vortexovertopography', 'gravitywave'])
def test_beta_with_a_periodic_y_raises(name):
    """f would jump at the y seam, so the cases refuse beta on a doubly periodic mesh."""
    ic = make_ic(name, beta=BETA)
    with pytest.raises(ValueError, match='periodic_directions'):
        ic.get_value(periodic_box(ic), 0.0)


def test_plane_wave_rejects_beta():
    """The plane wave is an exact solution only on an f-plane."""
    with pytest.raises(ValueError, match='beta'):
        make_ic('gravitywave', mode='plane-wave', beta=BETA)


def test_geostrophic_turbulence_rejects_beta():
    """Its Fourier basis needs a doubly periodic mesh."""
    with pytest.raises(ValueError, match='beta'):
        make_ic('geostrophicturbulence', beta=BETA)


def test_equatorial_pulse_has_f_zero_at_mid_channel():
    """No rotation at y_mid (Bu infinite) with beta: the KLZ equatorial adjustment problem; f = beta (y - y_mid)."""
    ic = make_ic('gravitywave', Bu=math.inf, beta=BETA)
    mesh = channel_mesh(ic)
    f = Function(FunctionSpace(mesh, 'CG', 1)).interpolate(ic.get_value(mesh, 0.0)['coriolis'])
    assert abs(f.at((0.3 * ic.Lx, 0.5 * ic.Ly))) < 1e-14
    assert f.at((0.3 * ic.Lx, 0.75 * ic.Ly)) == pytest.approx(BETA * 0.25 * ic.Ly, rel=1e-12)


@pytest.mark.parametrize('a', [0.3, 1.0, 5.0, 21.5])
def test_log_cosh_integral_matches_quadrature(a):
    """The closed form of ∫_0^a ln cosh z dz, for numbers (scipy) and UFL values (series)."""
    exact = quad(lambda z: math.log(math.cosh(z)), 0.0, a, limit=200)[0]
    assert log_cosh_integral(a) == pytest.approx(exact, rel=1e-9)
    mesh = RectangleMesh(1, 1, 1.0, 1.0, quadrilateral=True)
    symbolic = log_cosh_integral(a + 0.0 * ufl.SpatialCoordinate(mesh)[0])
    assert assemble(symbolic * dx(domain=mesh)) == pytest.approx(exact, rel=1e-9)



@pytest.mark.parametrize('name,keys', [
    ('isolatedvortices', {'n_vortices': 1, 'ox': 0.0, 'oy': 0.0, 'signs': [1], 'beta': BETA}),
    ('isolatedvortices', {}),
    ('vortexovertopography', {'beta': BETA, 'balance': 'geostrophic'}),
])
def test_wind_is_tangential_on_essential_walls(name, keys):
    """With essential walls the normal wind vanishes on them exactly, and the interior wind is unchanged."""
    ic = make_ic(name, walls=True, **keys)
    mesh = channel_mesh(ic)
    u = ic.get_value(mesh, 0.0)['v']
    plain = make_ic(name, **keys).get_value(mesh, 0.0)['v']
    # only the walls: channel_mesh is a RectangleMesh (markers 1, 2 = x faces, 3, 4 = y faces) that is
    # only annotated as periodic in x, and its x faces are not walls
    walls = ds((3, 4), domain=mesh, degree=8)
    n = FacetNormal(mesh)
    tapered = assemble(ufl.dot(u, n) ** 2 * walls)
    untapered = assemble(ufl.dot(plain, n) ** 2 * walls)
    print(name, 'wall integral of (u.n)^2: tapered', tapered, ' untapered', untapered)
    # the taper is 0 on the walls up to the rounding of the facet coordinates (1e-16 against l = 0.02)
    assert tapered <= 1e-30 + 1e-20 * untapered
    # without walls in the cfg the wind is not tapered; 0.45 Ly from the nearer wall the taper differs
    # from 1 by e^{-22.5} = 1.7e-10 (check_phase7.py measured 1.5e-11 of the vortex wind there)
    V = VectorFunctionSpace(mesh, 'CG', 2)
    tapered, untapered = Function(V).interpolate(u), Function(V).interpolate(plain)
    centre = (0.5 * ic.Lx, 0.55 * ic.Ly)
    assert tapered.at(centre) == pytest.approx(untapered.at(centre), rel=1e-8, abs=1e-10)


def test_wall_faces_match_the_boundary_face_table():
    """``WALL_FACES`` (the taper's copy) agrees with ``boundary_conditions.FACE_LOCATIONS`` in 2D."""
    from dimswe.boundary_conditions import FACE_LOCATIONS
    from dimswe.tswe_initial_conditions import WALL_FACES
    axes = {'x': 0, 'y': 1}
    expected = {name: (axes[axis], side) for name, (axis, side) in FACE_LOCATIONS.items() if axis in axes}
    assert WALL_FACES == expected
