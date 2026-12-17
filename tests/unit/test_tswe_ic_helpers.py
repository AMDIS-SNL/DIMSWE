"""Unit tests of the shared thermal shallow-water IC pieces (TODO-thermal-sw-initial-conditions.md, Phase 1).

- the saturation knob: ``initial-conditions.subsaturation`` and ``initial-conditions.q0`` on every
  existing TSWE initial condition (default unchanged, ``Qv`` scaled by ``1 - ζ``, validation);
- ``ThermalShallowWaterIC``: parameter reading, ``frame``, ``finish``, ``set_params``;
- the helpers of ``dimswe.tswe_ic_helpers``: thermo-geostrophic balance, the gradient-wind vortex,
  periodic offsets and pairwise sums.
"""
import math
import warnings

import pytest
import ufl
from firedrake import Function, FunctionSpace, PeriodicRectangleMesh, SpatialCoordinate, assemble, dx

from dimswe.initial_conditions import DensityWave, DoubleVortex, Gaussian, TC2, TC5
from dimswe.tswe_ic_helpers import (balanced_sum, check_subsaturation, check_vortex_positive,
                                    gradient_wind_vortex, periodic_distance2, periodic_offset,
                                    read_ic_parameters, thermal_pressure_force,
                                    thermogeostrophic_velocity)
from dimswe.tswe_initial_conditions import Frame, ThermalShallowWaterIC

L = 5.0e6
MOIST_CLASSES_2D = [DoubleVortex, TC2, TC5, DensityWave]


def cfg(**ic):
    """A minimal cfg: the double vortex offsets, no tracers, and the given IC keys."""
    section = {'name': 'test', 'ox': 0.1, 'oy': 0.1}
    section.update(ic)
    return {'initial-conditions': section, 'model': {'tracer_names': [], 'dg_tracer_names': []}}


@pytest.fixture(scope='module')
def mesh():
    """The double vortex box, coarse."""
    return PeriodicRectangleMesh(8, 8, L, L, quadrilateral=True)


def norm(expr, mesh, degree=10):
    """L2 norm of a UFL expression on mesh."""
    return math.sqrt(abs(assemble(ufl.inner(expr, expr) * dx(domain=mesh, degree=degree))))


# ----------------------------------------------------------------- saturation on the existing cases
@pytest.mark.parametrize('cls', MOIST_CLASSES_2D)
def test_default_is_saturated(cls, mesh):
    """Without the new keys, Qv = h qsat (ζ = 0) and there is no cloud or rain."""
    ic = cls(cfg())
    fields = ic.get_value(mesh, 0.0)
    assert ic.subsaturation == 0.0
    assert fields['Qc'] == 0.0 and fields['Qr'] == 0.0
    assert {'Qv', 'h', 'S'} <= set(fields)


@pytest.mark.parametrize('cls', MOIST_CLASSES_2D)
def test_subsaturation_scales_vapour(cls, mesh):
    """Qv with ζ = 0.01 is 0.99 times the saturated Qv everywhere."""
    saturated = cls(cfg()).get_value(mesh, 0.0)['Qv']
    sub = cls(cfg(subsaturation=0.01)).get_value(mesh, 0.0)['Qv']
    assert norm(sub - 0.99 * saturated, mesh) <= 1e-12 * norm(saturated, mesh)


def test_gaussian_1d_gets_moisture():
    """The 1D Gaussian now sets Qv, Qc, Qr, at the configured saturation."""
    from firedrake import PeriodicIntervalMesh
    mesh1 = PeriodicIntervalMesh(16, 1.0)
    fields = Gaussian(cfg(subsaturation=0.02)).get_value(mesh1, 0.0)
    saturated = Gaussian(cfg()).get_value(mesh1, 0.0)
    assert norm(fields['Qv'] - 0.98 * saturated['Qv'], mesh1) <= 1e-12 * norm(saturated['Qv'], mesh1)


def test_q0_override(mesh):
    """initial-conditions.q0 replaces the case's reference humidity (TC2: 0.007)."""
    default = TC2(cfg()).get_value(mesh, 0.0)['Qv']
    override = TC2(cfg(q0=0.01)).get_value(mesh, 0.0)['Qv']
    assert norm(override - (0.01 / 0.007) * default, mesh) <= 1e-12 * norm(override, mesh)


@pytest.mark.parametrize('bad', [-0.01, 1.0, 2.0])
def test_subsaturation_out_of_range_raises(bad):
    """ζ must lie in [0, 1)."""
    with pytest.raises(ValueError, match='subsaturation'):
        DoubleVortex(cfg(subsaturation=bad))


def test_subsaturation_warning_above_slight():
    """ζ above 0.1 is accepted with a warning; ζ = 0.05 is not warned about."""
    with pytest.warns(UserWarning, match='slightly'):
        check_subsaturation(0.2)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        check_subsaturation(0.05)


def test_q0_must_be_positive():
    """q0 <= 0 raises."""
    with pytest.raises(ValueError, match='q0'):
        TC2(cfg(q0=0.0))


def test_null_keys_mean_defaults():
    """YAML null for subsaturation and q0 gives the defaults."""
    ic = TC2(cfg(subsaturation=None, q0=None))
    assert ic.subsaturation == 0.0 and ic.q0 == 0.007


def test_set_params_rereads_saturation(mesh):
    """DoubleVortex.set_params (Model.initialize with new parameters) updates the saturation too."""
    ic = DoubleVortex(cfg())
    ic.set_params(cfg(subsaturation=0.01, q0=0.003))
    assert ic.subsaturation == 0.01 and ic.q0 == 0.003


def test_symbolic_subsaturation_is_differentiable(mesh):
    """An R-space subsaturation (as ParametricInitialCondition substitutes) is accepted unchecked,
    and dQv/dζ = -h qsat."""
    R = FunctionSpace(mesh, 'R', 0)
    zeta = Function(R).assign(0.01)
    ic = DoubleVortex(cfg(subsaturation=zeta))
    fields = ic.get_value(mesh, 0.0)
    saturated = DoubleVortex(cfg()).get_value(mesh, 0.0)['Qv']
    dQv = ufl.algorithms.expand_derivatives(ufl.derivative(fields['Qv'], zeta, Function(R).assign(1.0)))
    assert norm(dQv + saturated, mesh) <= 1e-12 * norm(saturated, mesh)


@pytest.mark.parametrize('cls', MOIST_CLASSES_2D + [Gaussian])
def test_parameter_bounds_declared(cls):
    """Every TSWE case declares the ic-params default bounds of the shared keys."""
    assert cls.PARAMETER_BOUNDS['subsaturation'] == (0.0, 1.0)
    assert cls.PARAMETER_BOUNDS['q0'] == (0.0, math.inf)


# ----------------------------------------------------------------- ThermalShallowWaterIC
class Bump(ThermalShallowWaterIC):
    """A geostrophically balanced Gaussian depth bump: a minimal concrete case."""
    DEFAULTS = {'amplitude': 10.0, 'width': 0.1}
    Q0_DEFAULT = 0.003

    def validate(self):
        """width must be positive."""
        if not isinstance(self.width, ufl.core.expr.Expr) and self.width <= 0:
            raise ValueError('width must be positive')

    def get_value(self, mesh, t):
        """Bump at the domain centre, u from thermo-geostrophic balance, uniform s = g."""
        xs = SpatialCoordinate(mesh)
        fr = self.frame(mesh)
        r2 = periodic_distance2(xs, self.point(fr, 0.5, 0.5), (self.Lx, self.Ly), fr.periodic)
        h = self.H0 + self.amplitude * ufl.exp(-r2 / (2 * (self.width * self.Lx) ** 2))
        return self.finish(xs, t, h, thermogeostrophic_velocity(h, self.g, 0.0, self.f0), self.g)


def test_base_reads_defaults_and_overrides():
    """DEFAULTS become attributes; cfg values override; null means default; shared keys are read."""
    ic = Bump(cfg(amplitude=None, width=0.2, subsaturation=0.01))
    assert (ic.amplitude, ic.width, ic.subsaturation, ic.q0) == (10.0, 0.2, 0.01, 0.003)
    assert (ic.Lx, ic.Ly, ic.xc, ic.yc, ic.t0) == (L, L, L / 2, L / 2, 0.0)
    assert ic.const_state['h'] == ic.H0


def test_base_validate_runs():
    """A case's validate() is called by the constructor."""
    with pytest.raises(ValueError, match='width'):
        Bump(cfg(width=-1.0))


def test_base_finish_keys_and_balance(mesh):
    """finish() returns every model key; the bump's velocity is in geostrophic balance."""
    ic = Bump(cfg())
    fields = ic.get_value(mesh, 0.0)
    assert {'h', 'v', 'm', 'S', 'coriolis', 'bottom_topography', 'Qv', 'Qc', 'Qr'} <= set(fields)
    residual = ic.f0 * ufl.perp(fields['v']) + thermal_pressure_force(fields['h'], ic.g, 0.0)
    assert norm(residual, mesh) <= 1e-12 * norm(thermal_pressure_force(fields['h'], ic.g, 0.0), mesh)


def test_base_frame_plain_and_annotated(mesh):
    """frame(): a plain mesh is the periodic box from the origin; annotations are honoured."""
    ic = Bump(cfg())
    assert ic.frame(mesh) == Frame(0.0, L, 0.0, L, (True, True))

    class Annotated:
        domain_bounds = ((-1.0, 1.0), (-2.0, 2.0))
        periodic_directions = ('x',)
    fr = ic.frame(Annotated())
    assert fr == Frame(-1.0, 1.0, -2.0, 2.0, (True, False))
    assert ic.point(fr, 0.5, 0.5) == (0.0, 0.0)


def test_read_ic_parameters_keeps_symbolic_values(mesh):
    """A UFL value in the cfg (an ic-params R Function) is returned unchanged."""
    R = FunctionSpace(mesh, 'R', 0)
    p = Function(R)
    values = read_ic_parameters(cfg(amplitude=p), {'amplitude': 1.0, 'width': 2.0})
    assert values['amplitude'] is p and values['width'] == 2.0


# ----------------------------------------------------------------- helpers
def test_thermogeostrophic_velocity_reproduces_tc2(mesh):
    """The helper on TC2's depth and buoyancy gives TC2's u = u0 cos(y/a), v = 0."""
    ic = TC2(cfg())
    fields = ic.get_value(mesh, 0.0)
    s = fields['S'] / fields['h']
    u = thermogeostrophic_velocity(fields['h'], s, fields['bottom_topography'], ic.f)
    assert norm(u - fields['v'], mesh) <= 1e-10 * norm(fields['v'], mesh)


def test_thermogeostrophic_lake_at_rest(mesh):
    """Uniform s and h + B constant give u = 0, with any topography."""
    xs = SpatialCoordinate(mesh)
    B = 75.0 * ufl.exp(-periodic_distance2(xs, (L / 2, L / 2), (L, L)) / (2 * 2.5e5 ** 2))
    u = thermogeostrophic_velocity(750.0 - B, 9.80616, B, 6.147e-5)
    # u is the round-off of grad(750 - B + B); compare with the size of one of the cancelling terms
    assert norm(u, mesh) <= 1e-12 * norm(9.80616 * ufl.grad(B) / 6.147e-5, mesh)


def vortex_residual_ratio(mesh, lam, sign, periodic, R):
    """|(u·∇)u + f k×u + G| / |f u| (L2 over the disc r < 2R) for the closed-form vortex."""
    xs = SpatialCoordinate(mesh)
    c = (L / 2, L / 2)
    f = 6.147e-5
    V0 = sign * 0.3 * f * R
    per = (periodic, periodic)
    offsets = (periodic_offset(xs[0], c[0], L, periodic), periodic_offset(xs[1], c[1], L, periodic))
    r2 = periodic_distance2(xs, c, (L, L), per)
    v = gradient_wind_vortex(offsets, r2, R, V0, f, lam, 750.0, 9.80616)
    residual = (ufl.dot(v['u'], ufl.nabla_grad(v['u'])) + f * ufl.perp(v['u'])
                + thermal_pressure_force(v['h'], v['s']))
    disc = ufl.conditional(ufl.lt(r2, 4 * R * R), 1.0, 0.0)
    return norm(disc * residual, mesh, degree=16) / norm(disc * f * v['u'], mesh, degree=16)


@pytest.mark.parametrize('lam,sign', [(1.0, 1), (0.9, 1), (0.9, -1), (0.0, 1)])
def test_gradient_wind_vortex_is_exact_in_the_plane(mesh, lam, sign):
    """With plain (non-periodic) offsets, (u·∇)u + f k×u + G = 0 to round-off, for any λ."""
    assert vortex_residual_ratio(mesh, lam, sign, periodic=False, R=5.0e5) <= 1e-9


@pytest.mark.parametrize('R,bound', [(5.0e5, 0.05), (2.5e5, 0.015)])
def test_gradient_wind_vortex_periodic_mapping_error(mesh, R, bound):
    """On the periodic box the sine-mapped coordinates distort the curvature term, an O(Ro (2πr/L)²)
    imbalance (Phase 1 finding): about 3.5% of f|u| within 2R at R = 500 km, 0.9% at 250 km."""
    assert vortex_residual_ratio(mesh, 0.9, 1, periodic=True, R=R) <= bound


def test_check_vortex_positive():
    """A too-strong anticyclone with λ = 0 has negative centre buoyancy; a moderate one is fine."""
    with pytest.raises(ValueError, match='not positive'):
        check_vortex_positive(2e5, -100.0, 1e-4, 0.0, 750.0, 9.8)
    check_vortex_positive(2e5, 5.0, 1e-4, 0.9, 750.0, 9.8)


def test_periodic_offset_is_periodic_and_signed(mesh):
    """The signed offset matches across the seam and has the sign of x - c near c."""
    xs = SpatialCoordinate(mesh)
    d = periodic_offset(xs[0], 0.3 * L, L)
    V = FunctionSpace(mesh, 'CG', 2)
    fd = Function(V).interpolate(d)
    assert abs(fd.at((0.0, 1.0)) - fd.at((L * (1 - 1e-12), 1.0))) < 1e-6 * L
    assert fd.at((0.31 * L, 1.0)) > 0 > fd.at((0.29 * L, 1.0))


def test_balanced_sum_handles_many_terms(mesh):
    """300 terms: the pairwise sum differentiates (Python's sum() hits the recursion limit)."""
    xs = SpatialCoordinate(mesh)
    terms = [ufl.cos(2 * math.pi * k * xs[0] / L) for k in range(1, 301)]
    total = balanced_sum(terms)
    ufl.algorithms.expand_derivatives(ufl.grad(total))
    with pytest.raises(ValueError):
        balanced_sum([])
