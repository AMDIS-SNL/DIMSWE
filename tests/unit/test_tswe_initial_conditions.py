"""Unit tests of the thermal shallow-water initial conditions (TODO-thermal-sw-initial-conditions.md §6).

The five cases of ``dimswe.tswe_initial_conditions`` and the existing TSWE cases they share the
contract with (``doublevortex``, ``TC2``, ``TC5``, ``densitywave``), on small Firedrake meshes:

- **contract:** ``get_value`` returns every key the CF, LP and H1 (moist) variable sets read; the
  fields project without NaN; depth and buoyancy are positive; the mean depth is ``H0`` where the
  case promises it;
- **balance:** the momentum residual of the analytic fields. Geostrophic cases are exact to
  round-off. The gradient-wind vortices are exact in the plane, and the thresholds on the periodic box
  come from check D2 (plan §10): 1.9e-2 for the default ``isolatedvortices`` pair (tested at 3e-2),
  about 1e-3 for a single small vortex (3e-3), 4.4e-3 for the vortex over topography (1e-2);
- **lake at rest:** with ``Ro: 0`` the topography case has ``u = 0``, constant ``h + B`` and ``s``;
- **periodicity:** each field matches across the seams of the periodic box (the Galewsky velocity to
  ``2 u0 sech²(Ly/4Lj)``, its documented two-jet mismatch);
- **determinism:** the turbulence field depends only on its seed, and the MPI test (``mpiexec -n 2
  pytest -m mpi``) checks that 2-rank projections agree with serial ones;
- **plane wave:** the analytic fields satisfy the linearized equations to round-off, at any ``t``;
- **saturation:** ``Qv = (1 - ζ) h qsat`` for every new case; range checks and the warning; ``q0``
  override; the ``rh`` diagnostic of a model scales exactly with ``1 - ζ``.

The ``ic-params`` Taylor tests are in ``test_tswe_ic_params.py``.
"""
import math
import warnings

import numpy as np
import pytest
import ufl
from firedrake import (COMM_SELF, COMM_WORLD, Function, FunctionSpace, PeriodicRectangleMesh, RectangleMesh,
                       VectorFunctionSpace, assemble, dx, project)
from ufl.domain import extract_domains

from dimswe.initial_conditions import ADVDENS_INITCONDS
from dimswe.physics import qsat
from dimswe.tswe_ic_helpers import thermal_pressure_force
from dimswe.tswe_initial_conditions import (Galewsky, GeostrophicTurbulence, GravityWave, IsolatedVortices,
                                            ThermalShallowWaterIC, VortexOverTopography)

#: keys every 2D TSWE initial condition provides: the CF (v), LP (m) and H1 (v) variable sets of the
#: dry and moist Hamiltonians, plus the fixed fields of the dynamics and the Hamiltonian
REQUIRED_KEYS = {'h', 'v', 'm', 'S', 'Qv', 'Qc', 'Qr', 'coriolis', 'bottom_topography'}

#: (factory name, cfg overrides) of the new cases and their variants
NEW_CASES = {
    'isolatedvortices': ('isolatedvortices', {}),
    'isolatedvortices-single': ('isolatedvortices', {'n_vortices': 1, 'lambda': 0.5, 'mode_amplitude': 0.1}),
    'galewsky': ('galewsky', {'perturbation_buoyancy': 0.02}),
    'gravitywave': ('gravitywave', {'buoyancy_amplitude': 0.02}),
    'gravitywave-planewave': ('gravitywave', {'mode': 'plane-wave', 'wave_numbers': [2, 1]}),
    'geostrophicturbulence': ('geostrophicturbulence', {}),
    'geostrophicturbulence-random': ('geostrophicturbulence', {'buoyancy': 'random'}),
    'vortexovertopography': ('vortexovertopography', {}),
    'vortexovertopography-ridge': ('vortexovertopography', {'topography': 'ridge', 'lambda': 0.8}),
}
#: the existing 2D TSWE cases (they need the double vortex offsets)
EXISTING_CASES = {name: (name, {'ox': 0.1, 'oy': 0.1}) for name in ('doublevortex', 'TC2', 'TC5', 'densitywave')}
ALL_CASES = dict(NEW_CASES, **EXISTING_CASES)

_MESHES = {}


# ----------------------------------------------------------------- helpers
def cfg(name, **ic):
    """A minimal cfg for initial condition ``name``: no tracers, and the given ``initial-conditions`` keys."""
    section = {'name': name, 'tracer_init_conds': [], 'dg_tracer_init_conds': []}
    section.update(ic)
    return {'initial-conditions': section, 'model': {'tracer_names': [], 'dg_tracer_names': []}}


def make_ic(case, **overrides):
    """Construct the initial condition of a case of ``ALL_CASES``, with extra cfg overrides."""
    name, base = ALL_CASES[case]
    keys = dict(base)
    keys.update(overrides)
    return ADVDENS_INITCONDS[name](cfg(name, **keys))


def periodic_mesh(ic, n=8, comm=COMM_WORLD):
    """A doubly periodic quadrilateral mesh of the IC's domain, n x n cells (cached per domain and comm).

    It carries no ``periodic_directions`` annotation, so ``ThermalShallowWaterIC.frame`` sees the
    default: periodic in x and y, on ``[0, Lx] x [0, Ly]``.
    """
    key = (n, ic.Lx, ic.Ly, comm is COMM_SELF)
    if key not in _MESHES:
        _MESHES[key] = PeriodicRectangleMesh(n, n, ic.Lx, ic.Ly, quadrilateral=True, comm=comm)
    return _MESHES[key]


def norm(expr, mesh, degree=12):
    """L2 norm of a UFL expression on mesh, with a fixed quadrature degree."""
    return math.sqrt(abs(assemble(ufl.inner(expr, expr) * dx(domain=mesh, degree=degree))))


def mean(expr, mesh, degree=12):
    """Domain mean of a scalar UFL expression."""
    area = assemble(1.0 * dx(domain=mesh))
    return assemble(expr * dx(domain=mesh, degree=degree)) / area


def has_domain(expr):
    """True if expr is a UFL expression defined on a mesh (not a number, Constant or UFL Zero)."""
    if isinstance(expr, (int, float)):
        return False
    return len(extract_domains(ufl.as_ufl(expr))) > 0


def is_zero(expr):
    """True for a plain 0 or a UFL Zero (what the models skip in ``Variables.initialize``)."""
    return isinstance(expr, ufl.constantvalue.Zero) or (isinstance(expr, (int, float)) and expr == 0)


def buoyancy(fields):
    """``s = S/h`` of a field dict."""
    return fields['S'] / fields['h']


def geostrophic_residual(fields, f):
    """``f k×u + G``: zero in thermo-geostrophic balance."""
    G = thermal_pressure_force(fields['h'], buoyancy(fields), fields['bottom_topography'])
    return f * ufl.perp(fields['v']) + G, G


def gradient_wind_residual(fields, f):
    """``(u·∇)u + f k×u + G``: zero for a steady flow (gradient-wind balance)."""
    u = fields['v']
    residual, G = geostrophic_residual(fields, f)
    return ufl.dot(u, ufl.nabla_grad(u)) + residual, G


# ----------------------------------------------------------------- contract
@pytest.mark.parametrize('case', sorted(ALL_CASES))
def test_get_value_has_every_required_key(case):
    """Every 2D TSWE case returns the keys the CF, LP and H1 variable sets (dry and moist) read."""
    ic = make_ic(case)
    fields = ic.get_value(periodic_mesh(ic), 0.0)
    assert REQUIRED_KEYS <= set(fields), REQUIRED_KEYS - set(fields)
    assert ic.g > 0 and ic.H0 > 0 and ic.q0 > 0 and ic.get_t0() == 0.0


@pytest.mark.parametrize('case', sorted(ALL_CASES))
def test_fields_project_finite_with_positive_depth_and_buoyancy(case):
    """Every field projects (DQ1) to finite values; h and s are positive at the nodes."""
    ic = make_ic(case)
    mesh = periodic_mesh(ic)
    fields = ic.get_value(mesh, 0.0)
    Q, VQ = FunctionSpace(mesh, 'DQ', 1), VectorFunctionSpace(mesh, 'DQ', 1)
    for key in ('h', 'S', 'v', 'm', 'Qv'):
        expr = fields[key]
        if not has_domain(expr):
            continue  # a number or UFL Zero: Variables.initialize skips zeros, constants need no check
        target = VQ if ufl.as_ufl(expr).ufl_shape else Q
        values = project(expr, target).dat.data_ro
        assert np.all(np.isfinite(values)), key
    h = Function(Q).interpolate(fields['h']).dat.data_ro
    assert h.min() > 0
    s = buoyancy(fields)
    if has_domain(s):
        assert Function(Q).interpolate(s).dat.data_ro.min() > 0


@pytest.mark.parametrize('case,overrides', [
    ('isolatedvortices', {}),
    ('isolatedvortices', {'n_vortices': 1, 'lambda': 0.5}),
    ('galewsky', {'perturbation_height': 0.0}),
    ('geostrophicturbulence', {}),
    ('geostrophicturbulence', {'buoyancy': 'random'}),
    ('vortexovertopography', {}),
    ('vortexovertopography', {'topography': 'ridge'}),
    ('gravitywave-planewave', {}),
])
def test_mean_depth_is_H0(case, overrides):
    """The cases that promise it have domain-mean depth H0 (rtol 1e-6), with the exact torus means.

    Galewsky's promise is for the balanced jets, so its bump is switched off here.
    """
    ic = make_ic(case, **overrides)
    mesh = periodic_mesh(ic, n=32)
    h = ic.get_value(mesh, 0.0)['h']
    assert mean(h, mesh) == pytest.approx(ic.H0, rel=1e-6)


# ----------------------------------------------------------------- balance
@pytest.mark.parametrize('case,overrides', [
    ('galewsky', {'perturbation_height': 0.0, 'perturbation_buoyancy': 0.0}),
    ('galewsky', {'perturbation_height': 0.0, 'perturbation_buoyancy': 0.0, 'c': 0.0}),
    ('geostrophicturbulence', {'buoyancy': 'uniform'}),
    ('geostrophicturbulence', {'buoyancy': 'balanced'}),
    ('geostrophicturbulence', {'buoyancy': 'random'}),
    ('vortexovertopography', {'balance': 'geostrophic'}),
    ('vortexovertopography', {'balance': 'geostrophic', 'lambda': 0.5, 'ox': 0.02}),
    ('vortexovertopography', {'balance': 'geostrophic', 'topography': 'ridge'}),
])
def test_geostrophic_cases_are_balanced_to_round_off(case, overrides):
    """f k×u + G = 0 to round-off (check D2 measured 2.4e-16 for turbulence)."""
    ic = make_ic(case, **overrides)
    mesh = periodic_mesh(ic, n=16)
    residual, G = geostrophic_residual(ic.get_value(mesh, 0.0), ic.f0)
    assert norm(residual, mesh, degree=16) <= 1e-10 * norm(G, mesh, degree=16)


@pytest.mark.parametrize('lam', [0.0, 0.8, 1.0])
def test_default_vortex_pair_is_near_gradient_wind_balance(lam):
    """The default pair: 1.9e-2 in check D2 (pair superposition plus the periodic mapping), tested at 3e-2."""
    ic = make_ic('isolatedvortices', **{'lambda': lam})
    mesh = periodic_mesh(ic, n=32)
    residual, G = gradient_wind_residual(ic.get_value(mesh, 0.0), ic.f0)
    assert norm(residual, mesh, degree=20) <= 3e-2 * norm(G, mesh, degree=20)


@pytest.mark.parametrize('lam,sign', [(0.0, 1), (0.8, 1), (1.0, 1), (0.8, -1)])
def test_single_small_vortex_is_in_gradient_wind_balance(lam, sign):
    """One vortex of radius 0.02 L: only the periodic-mapping error, O(Ro (2πR/L)²), about 1e-3; tested at 3e-3."""
    ic = make_ic('isolatedvortices', **{'n_vortices': 1, 'ox': 0.0, 'oy': 0.0, 'radius': 0.02,
                                        'lambda': lam, 'signs': [sign]})
    mesh = periodic_mesh(ic, n=32)
    residual, G = gradient_wind_residual(ic.get_value(mesh, 0.0), ic.f0)
    assert norm(residual, mesh, degree=20) <= 3e-3 * norm(G, mesh, degree=20)


@pytest.mark.parametrize('overrides', [{}, {'ox': 0.0, 'oy': 0.0}, {'sign': -1}])
def test_vortex_over_topography_is_near_gradient_wind_balance(overrides):
    """λ = 1: exact in the plane at any offset, even centred on the seamount; 4.4e-3 in check D2, tested at 1e-2."""
    ic = make_ic('vortexovertopography', **overrides)
    mesh = periodic_mesh(ic, n=32)
    residual, G = gradient_wind_residual(ic.get_value(mesh, 0.0), ic.f0)
    assert norm(residual, mesh, degree=20) <= 1e-2 * norm(G, mesh, degree=20)


@pytest.mark.parametrize('topography', ['seamount', 'ridge'])
def test_lake_at_rest_without_vortex(topography):
    """Ro = 0: u = 0, h + B and s are constant, and the topography is not flat."""
    ic = make_ic('vortexovertopography', Ro=0.0, topography=topography)
    mesh = periodic_mesh(ic, n=16)
    fields = ic.get_value(mesh, 0.0)
    B = fields['bottom_topography']
    assert is_zero(fields['v']) or norm(fields['v'], mesh) == 0.0
    slope = norm(ufl.grad(B), mesh)
    assert slope > 0
    assert norm(ufl.grad(fields['h'] + B), mesh) <= 1e-12 * slope
    s = buoyancy(fields)
    assert not has_domain(s) or norm(ufl.grad(s), mesh) <= 1e-12 * ic.g * slope / ic.H0


def test_ridge_has_a_single_crest():
    """The diagonal ridge is at its height on its crest line and negligible half a period across it
    (the squared 2π offset would put a second crest there)."""
    ic = make_ic('vortexovertopography', topography='ridge')
    mesh = periodic_mesh(ic, n=16)
    B = Function(FunctionSpace(mesh, 'CG', 2)).interpolate(ic.get_value(mesh, 0.0)['bottom_topography'])
    L, B0 = ic.Lx, ic.topography_height * ic.H0
    assert B.at((0.25 * L, 0.25 * L)) == pytest.approx(B0, rel=1e-6)          # on y - x = 0
    assert B.at((0.75 * L, 0.25 * L)) < 1e-6 * B0                             # y - x = -L/2


def test_galewsky_channel_has_one_balanced_jet():
    """With y bounded (a channel) there is one eastward jet at mid-channel, exactly balanced, mean depth H0.

    Both bumps are switched off: they are unbalanced by design (the case's variant in NEW_CASES has a
    2% buoyancy bump, which alone gives a 6% residual)."""
    ic = make_ic('galewsky', perturbation_height=0.0, perturbation_buoyancy=0.0)
    mesh = RectangleMesh(16, 8, ic.Lx, ic.Ly, quadrilateral=True)
    mesh.periodic_directions = ('x',)
    mesh.domain_bounds = ((0.0, ic.Lx), (0.0, ic.Ly))
    fields = ic.get_value(mesh, 0.0)
    residual, G = geostrophic_residual(fields, ic.f0)
    assert norm(residual, mesh, degree=16) <= 1e-10 * norm(G, mesh, degree=16)
    assert mean(fields['h'], mesh, degree=16) == pytest.approx(ic.H0, rel=1e-6)
    u = Function(VectorFunctionSpace(mesh, 'CG', 2)).interpolate(fields['v'])
    assert u.at((0.5 * ic.Lx, 0.5 * ic.Ly))[0] == pytest.approx(ic.u0, rel=1e-12)
    assert abs(u.at((0.5 * ic.Lx, 0.0))[0]) < 1e-3 * ic.u0


# ----------------------------------------------------------------- periodicity
@pytest.mark.parametrize('case', sorted(NEW_CASES))
def test_fields_match_across_the_periodic_seams(case):
    """h, s and u at x = 0 equal those at x = Lx, and at y = 0 those at y = Ly.

    The fields are evaluated on a non-periodic mesh of the same box (frame still sees a periodic
    domain), so each seam has nodes on both sides. Galewsky's two jets are periodic in u only to
    ``2 u0 sech²(Ly/(4 Lj))`` (about 0.013 m/s at the defaults); everything else is exact.
    """
    ic = make_ic(case)
    mesh = RectangleMesh(8, 8, ic.Lx, ic.Ly, quadrilateral=True)
    fields = ic.get_value(mesh, 0.0)
    V, VV = FunctionSpace(mesh, 'CG', 2), VectorFunctionSpace(mesh, 'CG', 2)
    h = Function(V).interpolate(fields['h'])
    s = Function(V).interpolate(buoyancy(fields)) if has_domain(buoyancy(fields)) else None
    u = None if is_zero(fields['v']) else Function(VV).interpolate(fields['v'])
    u_scale = 1.0 if u is None else max(np.abs(u.dat.data_ro).max(), 1e-30)
    u_tol = 1e-9 * u_scale
    if isinstance(ic, Galewsky):
        u_tol = 2.0 * ic.u0 / math.cosh(ic.Ly / (4.0 * ic.jet_width)) ** 2 * 1.01 + u_tol
    for k in range(9):
        a = k / 8.0
        for p, q in (((0.0, a * ic.Ly), (ic.Lx, a * ic.Ly)), ((a * ic.Lx, 0.0), (a * ic.Lx, ic.Ly))):
            assert h.at(p) == pytest.approx(h.at(q), rel=1e-12)
            if s is not None:
                assert s.at(p) == pytest.approx(s.at(q), rel=1e-12)
            if u is not None:
                tol = u_tol if p[1] == 0.0 and q[1] == ic.Ly else 1e-9 * u_scale
                assert np.max(np.abs(u.at(p) - u.at(q))) <= tol


# ----------------------------------------------------------------- determinism
def turbulence_depth(seed, **overrides):
    """Nodal values of the turbulence depth for a seed."""
    ic = make_ic('geostrophicturbulence', seed=seed, **overrides)
    mesh = periodic_mesh(ic)
    return Function(FunctionSpace(mesh, 'DQ', 1)).interpolate(ic.get_value(mesh, 0.0)['h']).dat.data_ro.copy()


def test_turbulence_depends_only_on_its_seed():
    """The same seed gives the same field, another seed a different one, also when the shell is thinned."""
    np.testing.assert_array_equal(turbulence_depth(0), turbulence_depth(0))
    assert np.max(np.abs(turbulence_depth(0) - turbulence_depth(1))) > 1.0
    thinned = {'k_max': 10, 'max_modes': 20}
    np.testing.assert_array_equal(turbulence_depth(3, **thinned), turbulence_depth(3, **thinned))
    ic = make_ic('geostrophicturbulence', **thinned)
    modes, _ = ic.modes()
    assert len(modes) == 20 and len(set(modes)) == 20


@pytest.mark.mpi
@pytest.mark.parametrize('case', ['geostrophicturbulence', 'isolatedvortices', 'vortexovertopography'])
def test_parallel_projection_matches_serial(case):
    """Under mpiexec -n 2: the projection error of h on a 2-rank mesh equals that of a serial mesh on each rank."""
    if COMM_WORLD.size < 2:
        pytest.skip('run with mpiexec -n 2 pytest -m mpi')
    ic = make_ic(case)
    errors = []
    for comm in (COMM_SELF, COMM_WORLD):
        mesh = periodic_mesh(ic, n=12, comm=comm)
        h = ic.get_value(mesh, 0.0)['h']
        errors.append(norm(project(h, FunctionSpace(mesh, 'DQ', 1)) - h, mesh))
    assert errors[1] == pytest.approx(errors[0], rel=1e-8)
    # the analytic field itself is the same on every rank (the RNG runs before the mesh is used)
    gathered = COMM_WORLD.allgather(errors[0])
    assert max(gathered) == min(gathered)


# ----------------------------------------------------------------- plane wave
@pytest.mark.parametrize('overrides', [{}, {'wave_numbers': [2, 1]}, {'wave_numbers': [0, 3], 'f0': 0.0}])
def test_plane_wave_solves_the_linearized_equations(overrides):
    """∂t h + H0 ∇·u = 0 and ∂t u + f0 k×u + g ∇h = 0 to round-off, at a time t ≠ 0."""
    ic = make_ic('gravitywave-planewave', **overrides)
    mesh = periodic_mesh(ic, n=8)
    t = Function(FunctionSpace(mesh, 'R', 0)).assign(4321.0)
    fields = ic.get_value(mesh, t)
    h, u = fields['h'], fields['v']
    continuity = ufl.diff(h, t) + ic.H0 * ufl.div(u)
    momentum = ufl.diff(u, t) + ic.f0 * ufl.perp(u) + ic.g * ufl.grad(h)
    assert norm(continuity, mesh, 16) <= 1e-10 * norm(ic.H0 * ufl.div(u), mesh, 16)
    assert norm(momentum, mesh, 16) <= 1e-10 * norm(ic.g * ufl.grad(h), mesh, 16)
    # s = S/h = (h g)/h: uniform up to round-off
    assert norm(ufl.grad(buoyancy(fields)), mesh) <= 1e-12 * ic.g * norm(ufl.grad(h), mesh) / ic.H0


def test_plane_wave_has_the_requested_amplitude():
    """h = H0 + A cos θ with A = amplitude H0: the depth anomaly's maximum is A."""
    ic = make_ic('gravitywave-planewave', amplitude=2e-3)
    mesh = periodic_mesh(ic, n=8)
    h = Function(FunctionSpace(mesh, 'CG', 2)).interpolate(ic.get_value(mesh, 0.0)['h'])
    assert h.dat.data_ro.max() - ic.H0 == pytest.approx(2e-3 * ic.H0, rel=0.05)


# ----------------------------------------------------------------- saturation
@pytest.mark.parametrize('zeta', [0.0, 0.01])
@pytest.mark.parametrize('case', sorted(NEW_CASES))
def test_vapour_is_the_requested_fraction_of_saturation(case, zeta):
    """Qv = (1 - ζ) h qsat(h, s, B) for every new case, so the initial relative humidity is 1 - ζ;
    Qc = Qr = 0."""
    ic = make_ic(case, subsaturation=zeta)
    mesh = periodic_mesh(ic)
    fields = ic.get_value(mesh, 0.0)
    h = fields['h']
    saturated = h * qsat(h, buoyancy(fields), fields['bottom_topography'], ic.q0, ic.H0, ic.g)
    assert norm(fields['Qv'] - (1.0 - zeta) * saturated, mesh) <= 1e-12 * norm(saturated, mesh)
    assert is_zero(fields['Qc']) and is_zero(fields['Qr'])


@pytest.mark.parametrize('case', sorted(NEW_CASES))
def test_subsaturation_range_and_warning(case):
    """ζ < 0 or ζ ≥ 1 raise; ζ = 0.2 warns that it is no longer slight; ζ = 0.05 is silent."""
    for bad in (-0.01, 1.0):
        with pytest.raises(ValueError, match='subsaturation'):
            make_ic(case, subsaturation=bad)
    with pytest.warns(UserWarning, match='slightly'):
        make_ic(case, subsaturation=0.2)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        make_ic(case, subsaturation=0.05)


@pytest.mark.parametrize('case', sorted(NEW_CASES))
def test_q0_override_scales_vapour(case):
    """initial-conditions.q0 replaces the case's Q0_DEFAULT, and Qv scales with it."""
    ic_default, ic_override = make_ic(case), make_ic(case, q0=0.004)
    assert ic_default.q0 == ThermalShallowWaterIC.Q0_DEFAULT and ic_override.q0 == 0.004
    mesh = periodic_mesh(ic_default)
    qv_default = ic_default.get_value(mesh, 0.0)['Qv']
    qv_override = ic_override.get_value(mesh, 0.0)['Qv']
    ratio = 0.004 / ThermalShallowWaterIC.Q0_DEFAULT
    assert norm(qv_override - ratio * qv_default, mesh) <= 1e-12 * norm(qv_override, mesh)


@pytest.mark.parametrize('cls,name', [(IsolatedVortices, 'isolatedvortices'), (Galewsky, 'galewsky'),
                                      (GravityWave, 'gravitywave'), (GeostrophicTurbulence, 'geostrophicturbulence'),
                                      (VortexOverTopography, 'vortexovertopography')])
def test_new_cases_declare_moisture_bounds(cls, name):
    """Every new case bounds subsaturation to [0, 1] and q0 to [0, inf) for the ic-params target (§4a)."""
    assert ADVDENS_INITCONDS[name] is cls
    assert cls.PARAMETER_BOUNDS['subsaturation'] == (0.0, 1.0)
    assert cls.PARAMETER_BOUNDS['q0'] == (0.0, math.inf)


def relative_humidity(case, zeta):
    """The model's rh diagnostic (percent) and its domain mean, for the moist CF test model."""
    from dimswe.logger import EmptyLogger
    from dimswe.models import get_model
    from dimswe.parameters import get_parameters
    parameters = get_parameters('tests/mtswe-cf.cfg')
    name, base = ALL_CASES[case]
    parameters['initial-conditions'] = dict(cfg(name, **base)['initial-conditions'], subsaturation=zeta)
    model = get_model(parameters, EmptyLogger())
    _, x_sub, _ = model.get_full_var('x0', split_x_and_aux=True)
    t = model.get_t_var()
    model.initialize(x_sub, t)
    coeff, coeff_sub, _ = model.get_coeff_var('coeff')
    model.create_diagnostics(x_sub, t, coeff_sub)
    model.compute_diagnostics()
    rh = model.get_diagnostics()['rh']
    return rh.dat.data_ro.copy(), mean(rh, model.mesh)


@pytest.mark.parametrize('case', ['doublevortex', 'isolatedvortices'])
def test_rh_diagnostic_follows_subsaturation(case):
    """The projected rh is 100 (1 - ζ) to projection error, and scales exactly with 1 - ζ (Qv is linear in it)."""
    rh0, mean0 = relative_humidity(case, 0.0)
    rh1, mean1 = relative_humidity(case, 0.01)
    # the 6 x 6 test mesh barely resolves the vortices, so only the mean is checked against 100
    assert mean0 == pytest.approx(100.0, abs=1.0)
    np.testing.assert_allclose(rh1, 0.99 * rh0, rtol=1e-6, atol=1e-6 * np.abs(rh0).max())
    assert mean1 == pytest.approx(0.99 * mean0, rel=1e-6)
