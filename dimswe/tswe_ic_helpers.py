"""Shared helpers for thermal shallow-water (TSWE) initial conditions.

These are the pieces of TODO-thermal-sw-initial-conditions.md §2 that do not depend on the IC
class hierarchy, so both ``initial_conditions`` (the existing cases) and
``tswe_initial_conditions`` (the new base class and cases) can import them without an import
cycle:

- reading IC parameters from the cfg with defaults, keeping symbolic (UFL) values untouched, so
  ``ParametricInitialCondition`` can substitute R-space Functions for any numeric key;
- the saturation knob: ``initial-conditions.subsaturation`` (ζ) and ``initial-conditions.q0``, and
  ``moist_fields``, which sets ``Qv = (1 - ζ) h qsat``, ``Qc = Qr = 0``;
- periodic coordinates for localized features on periodic meshes;
- the thermo-geostrophic velocity, exact geostrophic balance for any depth, buoyancy and
  topography;
- the closed-form gradient-wind vortex with a depth/buoyancy split ``λ``;
- pairwise summation of long UFL sums.

The TSWE pressure force used throughout comes from the Hamiltonian
``H = h|v|²/2 + h S/2 + S B`` with ``S = h s``:

    dv/dt + (v·∇)v + f k×v = -G,    G = s ∇(h + B) + (h/2) ∇s.

Every formula here was checked symbolically in Phase 0 (``spikes/tswe_initial_conditions``).
"""
import math
import numbers
import warnings

import ufl
from ufl.domain import extract_domains

from .nondimensional import check_removed_keys, is_nondimensional

#: ζ above this is no longer "slightly" subsaturated; it is accepted with a warning.
SUBSATURATION_WARN_ABOVE = 0.1


# --------------------------------------------------------------------------- parameters
def is_number(value):
    """Return True for a plain real number (not a bool, not a UFL expression).

    Range checks run only on plain numbers: under ``ParametricInitialCondition`` the cfg values are
    R-space Functions, whose value is not known when the IC is built.

    Args:
        value: any cfg value.

    Returns:
        bool.
    """
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def ic_section(parameters):
    """Return ``parameters['initial-conditions']``, or an empty dict when it is absent.

    Args:
        parameters: the full cfg dict.

    Returns:
        dict.
    """
    section = parameters.get('initial-conditions') if hasattr(parameters, 'get') else None
    return section if section is not None else {}


def read_ic_parameters(parameters, defaults):
    """Merge ``initial-conditions`` values over a dict of defaults.

    Only keys that appear in ``defaults`` are read; other keys of the section (the IC name,
    tracer settings, keys of other cases) are left alone. A cfg value of ``None`` (YAML ``null``)
    means "use the default". Values are returned as they are, so a UFL value (an R-space Function
    put there by ``ParametricInitialCondition``) stays symbolic.

    Args:
        parameters: the full cfg dict.
        defaults: dict mapping key names to default values.

    Returns:
        dict with one entry per key of ``defaults``.
    """
    section = ic_section(parameters)
    values = {}
    for key, default in defaults.items():
        value = section.get(key, None)
        values[key] = default if value is None else value
    return values


def warn_rank0(message):
    """Issue a warning on MPI rank 0 only (everywhere when mpi4py is unavailable).

    Args:
        message: the warning text.
    """
    try:
        from mpi4py import MPI
        rank = MPI.COMM_WORLD.rank
    except ImportError:  # pragma: no cover - mpi4py ships with Firedrake
        rank = 0
    if rank == 0:
        warnings.warn(message, stacklevel=3)


def check_subsaturation(zeta):
    """Validate ``initial-conditions.subsaturation`` (ζ) when it is a plain number.

    ζ must lie in [0, 1): 0 is saturated, and values above ``SUBSATURATION_WARN_ABOVE`` are accepted
    with a rank-0 warning that they are no longer slightly subsaturated. Symbolic values (R-space
    Functions) are not checked; the ``ic-params`` target bounds them instead.

    Args:
        zeta: the subsaturation value.

    Raises:
        ValueError: ζ is a number outside [0, 1).
    """
    if not is_number(zeta):
        return
    if not 0.0 <= zeta < 1.0:
        raise ValueError('initial-conditions.subsaturation must be in [0, 1) (0 = saturated), got '
                         + repr(zeta))
    if zeta > SUBSATURATION_WARN_ABOVE:
        warn_rank0('initial-conditions.subsaturation = %g is more than slightly subsaturated '
                    '(initial relative humidity %.0f%%)' % (zeta, 100.0 * (1.0 - zeta)))


def read_moisture_parameters(parameters, q0_default):
    """Read and validate the saturation settings shared by every TSWE initial condition.

    Keys (all optional) in ``initial-conditions``:

    - ``subsaturation`` (ζ, default 0): the initial vapour is ``(1 - ζ)`` times saturation, so the
      initial relative humidity is ``1 - ζ`` everywhere;
    - ``q0`` (default ``q0_default``): the reference saturation humidity of ``physics.qsat`` (the DIMSWE entropy's curve).
      It is the unit of humidity of a nondimensional run (``dimswe.nondimensional``), where it is 1 and not a key.

    Args:
        parameters: the full cfg dict.
        q0_default: the case's own reference saturation humidity.

    Returns:
        (subsaturation, q0).

    Raises:
        ValueError: ζ is a number outside [0, 1), ``q0`` is a number that is not positive, or a nondimensional cfg
            has a dimensional key (``nondimensional.REMOVED_KEYS``).
    """
    if is_nondimensional(parameters):
        section = ic_section(parameters)
        check_removed_keys(section, str(section.get('name', 'initial condition')))
        q0_default = 1.0
    values = read_ic_parameters(parameters, {'subsaturation': 0.0, 'q0': q0_default})
    check_subsaturation(values['subsaturation'])
    if is_number(values['q0']) and not values['q0'] > 0.0:
        raise ValueError('initial-conditions.q0 must be positive, got ' + repr(values['q0']))
    return values['subsaturation'], values['q0']


#: Default bounds of the shared IC parameters, for the ``ic-params`` target (plan §4a).
MOISTURE_PARAMETER_BOUNDS = {'subsaturation': (0.0, 1.0), 'q0': (0.0, math.inf)}


# --------------------------------------------------------------------------- moisture
def moist_fields(h, s, B, subsaturation, q0, H0, g):
    """Return the initial moisture fields at a given saturation.

    ``Qv = (1 - ζ) h qsat(h, s, B)``, with ``qsat`` from ``physics.qsat``, and no cloud or rain.
    ``physics.qsat`` is the saturation curve of the model's DIMSWE entropy, ``q0 H0 e^{20(1 − s/g)}/(h + 2B)``
    (``ϖ = h/2 + B``; ``α = 20``, the default of ``thermodynamics.alpha``), so ζ is the relative
    subsaturation with respect to the model's own curve. Without topography this is the former
    ``h + B`` curve; over topography the initial vapour of a lake at rest is no longer uniform
    (plan ``metriplectic-moist-tswe-plan.md`` section 4).

    Args:
        h: depth (UFL expression).
        s: buoyancy ``S/h`` (UFL expression or number).
        B: bottom topography (UFL expression or number).
        subsaturation: ζ (number or UFL value).
        q0: reference saturation humidity.
        H0: reference depth.
        g: gravitational acceleration.

    Returns:
        dict with keys ``'Qv'``, ``'Qc'``, ``'Qr'``.
    """
    from .physics import qsat  # imported here so this module imports without a Firedrake mesh
    return {'Qv': h * (1. - subsaturation) * qsat(h, s, B, q0, H0, g), 'Qc': 0.0, 'Qr': 0.0}


# --------------------------------------------------------------------------- periodic coordinates
def periodic_offset(x, c, L, periodic=True):
    """Signed offset of ``x`` from ``c`` that is ``L``-periodic: ``(L/2π) sin(2π(x - c)/L)``.

    It equals ``x - c`` near ``c`` and is smooth across the seam of a periodic mesh, where
    ``SpatialCoordinate`` jumps. Use it wherever the sign matters (velocity directions, angles).
    On a non-periodic direction it is the plain offset.

    Args:
        x: coordinate (UFL expression).
        c: centre.
        L: period (domain length).
        periodic: whether this direction is periodic.

    Returns:
        UFL expression.
    """
    if not periodic:
        return x - c
    return L / (2. * math.pi) * ufl.sin(2. * math.pi * (x - c) / L)


def periodic_offset2(x, c, L, periodic=True):
    """Squared ``L``-periodic offset ``((L/π) sin(π(x - c)/L))²``, equal to ``(x - c)²`` near ``c``.

    ``(L/π) sin(π(x - c)/L)`` changes sign over one period, so it is only ever used squared
    (Phase 0 finding). This is the distance ``DoubleVortex`` uses.

    Args:
        x: coordinate (UFL expression).
        c: centre.
        L: period.
        periodic: whether this direction is periodic.

    Returns:
        UFL expression.
    """
    if not periodic:
        return (x - c) * (x - c)
    d = L / math.pi * ufl.sin(math.pi * (x - c) / L)
    return d * d


def periodic_distance2(xs, centre, lengths, periodic=(True, True)):
    """Squared distance from ``centre`` on a (partly) periodic 2D domain.

    Meant for features much smaller than the domain (vortices, seamounts, pulses), where the
    distortion of the periodic distance is negligible.

    Args:
        xs: ``SpatialCoordinate``.
        centre: (xc, yc).
        lengths: (Lx, Ly).
        periodic: (x periodic, y periodic).

    Returns:
        UFL expression.
    """
    return (periodic_offset2(xs[0], centre[0], lengths[0], periodic[0])
            + periodic_offset2(xs[1], centre[1], lengths[1], periodic[1]))


def balanced_sum(terms):
    """Sum UFL terms pairwise, so the expression tree has depth log2(N) rather than N.

    Python's ``sum()`` nests N additions, and UFL's recursive algorithms then exceed Python's
    recursion limit at about 256 terms (Phase 0 finding).

    Args:
        terms: non-empty list of UFL expressions (or numbers).

    Returns:
        Their sum.

    Raises:
        ValueError: the list is empty.
    """
    terms = list(terms)
    if not terms:
        raise ValueError('balanced_sum needs at least one term')
    while len(terms) > 1:
        terms = [terms[i] + terms[i + 1] if i + 1 < len(terms) else terms[i]
                 for i in range(0, len(terms), 2)]
    return terms[0]


# --------------------------------------------------------------------------- balance
def _grad_or_none(e):
    """``ufl.grad(e)``, or None when ``e`` is constant: a plain number or a UFL value with no mesh.

    ``ufl.grad`` cannot take an expression that has no domain (Phase 0 finding), and its gradient
    is zero. Such values appear when a case folds to a constant, e.g. the flat depth ``h = H∞`` of a
    purely thermal vortex (``lambda: 0``), which UFL simplifies to a ``FloatValue``.
    """
    if is_number(e) or not extract_domains(ufl.as_ufl(e)):
        return None
    return ufl.grad(e)


def thermal_pressure_force(h, s, B=0.0):
    """Return ``G = s ∇(h + B) + (h/2) ∇s``, the TSWE pressure force (momentum tendency ``-G``).

    Terms whose gradient is zero because the field is constant (a number, or a UFL value with no
    mesh) are skipped; with both constant the force is the zero vector.

    Args:
        h: depth (UFL expression on a mesh).
        s: buoyancy ``S/h`` (UFL expression or number).
        B: bottom topography (UFL expression or number).

    Returns:
        UFL 2-vector.
    """
    surface = h if (is_number(B) and B == 0) else h + B
    terms = []
    grad_surface = _grad_or_none(surface)
    if grad_surface is not None:
        terms.append(s * grad_surface)
    grad_s = _grad_or_none(s)
    if grad_s is not None:
        terms.append(h / 2. * grad_s)
    if not terms:
        return ufl.as_vector([0., 0.])  # uniform depth and buoyancy: no force (UFL Zero)
    return terms[0] if len(terms) == 1 else terms[0] + terms[1]


def thermogeostrophic_velocity(h, s, B, f):
    """Velocity in exact thermo-geostrophic balance: ``u = (1/f) k×G``, so ``f k×u + G = 0``.

    Exact for any analytic ``h``, ``s``, ``B`` and constant or variable ``f``, because UFL
    differentiates the expressions themselves. It reproduces TC2's ``u0 cos(y/a)`` and gives
    ``u = 0`` for a lake at rest (``h + B`` and ``s`` uniform).

    Args:
        h: depth (UFL expression).
        s: buoyancy (UFL expression or number).
        B: bottom topography (UFL expression or number).
        f: Coriolis parameter (nonzero number or UFL expression).

    Returns:
        UFL 2-vector.
    """
    return ufl.perp(thermal_pressure_force(h, s, B)) / f


def vortex_phi(r2, R, V0, f):
    """``Φ(r) = ∫_r^∞ (f V + V²/r') dr'`` for ``V(r) = V0 (r/R) exp((1 - r²/R²)/2)``.

    Closed form: ``Φ = f V0 R e^{(1-ρ²)/2} + (V0²/2) e^{1-ρ²}``, with ``ρ = r/R``.

    Args:
        r2: squared distance from the vortex centre (UFL expression).
        R: radius of maximum wind.
        V0: maximum azimuthal speed (positive = counter-clockwise).
        f: Coriolis parameter.

    Returns:
        UFL expression.
    """
    e = ufl.exp((1. - r2 / (R * R)) / 2.)
    return f * V0 * R * e + V0 * V0 / 2. * e * e


def gaussian_mean(c, centre, bounds, periodic):
    """Domain mean of ``exp(-c r̃²)``, with ``r̃²`` the distance of ``periodic_distance2``.

    Exact on the domain, not just on the infinite plane: the squared distance separates by direction,
    and per direction

    - periodic: ``∫_0^L exp(-c (L/π)² sin²(π x/L)) dx = L i0e(β/2)``, ``β = c (L/π)²``, because
      ``∫_0^π e^{-β sin²θ} dθ = π e^{-β/2} I0(β/2)``;
    - bounded: ``∫_{x0}^{x1} exp(-c (x - xc)²) dx`` with ``erf``.

    With a symbolic ``c`` (an ``ic-params`` value) it falls back to the infinite-plane value
    ``π/(c Lx Ly)``, which is exact up to the Gaussian's tails at the domain edge.

    Args:
        c: the Gaussian's rate (number or UFL value).
        centre: (xc, yc).
        bounds: ((x0, x1), (y0, y1)).
        periodic: (x periodic, y periodic).

    Returns:
        number (or UFL value for a symbolic ``c``).
    """
    lengths = [b[1] - b[0] for b in bounds]
    if not is_number(c):
        return math.pi / (c * lengths[0] * lengths[1])
    from scipy.special import i0e  # scipy is a DIMSWE dependency
    mean = 1.0
    for (x0, x1), xc, per in zip(bounds, centre, periodic):
        length = x1 - x0
        if per:
            beta = c * (length / math.pi) ** 2
            mean *= float(i0e(beta / 2.))
        else:
            rc = math.sqrt(c)
            mean *= math.sqrt(math.pi) / (2. * rc) * (math.erf(rc * (x1 - xc)) - math.erf(rc * (x0 - xc))) / length
    return mean


def vortex_phi_mean(R, V0, f, centre, bounds, periodic):
    """Domain mean of the gradient-wind vortex's ``Φ`` (see ``vortex_phi``), via ``gaussian_mean``.

    ``Φ = f V0 R e^{1/2} e^{-r̃²/(2R²)} + (V0²/2) e e^{-r̃²/R²}``; this is exact on the periodic box,
    where ``vortex_phi_integral / (Lx Ly)`` (the infinite plane) is off by about 5e-5 of ``H0`` at
    the ``isolatedvortices`` defaults (Phase 2 finding).

    Args:
        R, V0, f: as for ``vortex_phi``.
        centre: vortex centre.
        bounds: ((x0, x1), (y0, y1)).
        periodic: (x periodic, y periodic).

    Returns:
        number or UFL value.
    """
    if not is_number(R):
        lx, ly = (b[1] - b[0] for b in bounds)
        return vortex_phi_integral(R, V0, f) / (lx * ly)
    return (f * V0 * R * math.exp(0.5) * gaussian_mean(1. / (2. * R * R), centre, bounds, periodic)
            + V0 * V0 / 2. * math.e * gaussian_mean(1. / (R * R), centre, bounds, periodic))


def vortex_phi_integral(R, V0, f):
    """``∫ Φ dA`` over the plane: ``2π R² e^{1/2} f V0 R + π R² e V0²/2``.

    Used to set the far-field depth so the domain-mean depth is unchanged (exact on the infinite
    plane; the periodic tails are negligible for vortices much smaller than the domain).

    Args:
        R: radius of maximum wind.
        V0: maximum azimuthal speed.
        f: Coriolis parameter.

    Returns:
        number or UFL expression.
    """
    return 2. * math.pi * R * R * math.exp(0.5) * f * V0 * R + math.pi * R * R * math.e * V0 * V0 / 2.


def gradient_wind_vortex(offsets, r2, R, V0, f, lam, H_inf, s_inf):
    """Closed-form vortex in exact gradient-wind balance, with a depth/buoyancy split ``λ``.

    For ``V(r) = V0 (r/R) exp((1 - r²/R²)/2)`` the radial balance ``V²/r + fV = (1/h) dP/dr`` with
    ``P = s h²/2`` integrates to

        h = H∞ - λ Φ / s∞,   P = s∞ H∞²/2 - H∞ Φ + λ Φ²/(2 s∞),   s = 2P / h².

    ``λ = 1`` is the ordinary vortex (uniform ``s``), ``λ = 0`` the purely thermal one (flat ``h``).
    The velocity is ``(V/r) k×d`` with ``d`` the signed offsets from the centre, and
    ``V/r = (V0/R) e^{(1-ρ²)/2}`` is smooth, so nothing is divided by ``r``.

    Args:
        offsets: (dx, dy) signed offsets from the centre (``periodic_offset``).
        r2: squared distance from the centre (``periodic_distance2``).
        R: radius of maximum wind.
        V0: maximum azimuthal speed; positive is counter-clockwise (a cyclone when f > 0).
        f: Coriolis parameter used in the balance.
        lam: depth/buoyancy split λ.
        H_inf: far-field depth.
        s_inf: far-field buoyancy.

    Returns:
        dict with keys ``'h'``, ``'s'``, ``'u'`` (UFL 2-vector) and ``'Phi'``.
    """
    phi = vortex_phi(r2, R, V0, f)
    h, s = lambda_split(phi, lam, H_inf, s_inf)
    return {'h': h, 's': s, 'u': vortex_velocity(offsets, r2, R, V0), 'Phi': phi}


def lambda_split(phi, lam, H_inf, s_inf):
    """Depth and buoyancy of a gradient-wind vortex from its ``Φ``, split by ``λ``.

    ``h = H∞ - λΦ/s∞``, ``P = s∞H∞²/2 - H∞Φ + λΦ²/(2s∞)``, ``s = 2P/h²``; see
    ``gradient_wind_vortex``. For several well-separated vortices, pass the sum of their ``Φ``: the
    cross terms ``Φ_i Φ_j`` are exponentially small where the vortices don't overlap.

    Args:
        phi: ``Φ`` (UFL expression).
        lam: depth/buoyancy split λ.
        H_inf: far-field depth.
        s_inf: far-field buoyancy.

    Returns:
        (h, s).
    """
    h = H_inf - lam * phi / s_inf
    P = s_inf * H_inf * H_inf / 2. - H_inf * phi + lam * phi * phi / (2. * s_inf)
    return h, 2. * P / (h * h)


def vortex_velocity(offsets, r2, R, V0):
    """Azimuthal velocity ``V(r)`` of the gradient-wind vortex, as ``(V/r) k×d``.

    ``V/r = (V0/R) e^{(1-ρ²)/2}`` is smooth, so nothing is divided by ``r`` (Phase 0 finding).

    Args:
        offsets: (dx, dy) signed offsets from the centre.
        r2: squared distance from the centre.
        R: radius of maximum wind.
        V0: maximum azimuthal speed (positive = counter-clockwise).

    Returns:
        UFL 2-vector.
    """
    v_over_r = V0 / R * ufl.exp((1. - r2 / (R * R)) / 2.)
    return v_over_r * ufl.perp(ufl.as_vector([offsets[0], offsets[1]]))


def log_cosh(a):
    """``ln(cosh(a))``: overflow-safe for numbers, ``ufl.ln(ufl.cosh(a))`` for UFL values.

    For numbers, ``ln cosh a = |a| + log1p(e^{-2|a|}) - ln 2``, which does not overflow for the
    large ``Ly/Lj`` ratios of the Galewsky jet.

    Args:
        a: number or UFL expression.

    Returns:
        number or UFL expression.
    """
    if is_number(a):
        a = abs(a)
        return a + math.log1p(math.exp(-2. * a)) - math.log(2.)
    return ufl.ln(ufl.cosh(a))


#: terms of the dilogarithm series in log_cosh_integral for UFL arguments: Li2(-x) to x^31/31², below
#: 1e-16 for x = e^{-2a} at a >= 0.6, i.e. for every channel with Ly/jet_width >= 1.2
_LI2_TERMS = 30


def log_cosh_integral(a):
    """``I(a) = ∫_0^a ln cosh z dz`` in closed form (for the mean depth of the β-plane Galewsky jet).

    With ``ln cosh z = z - ln 2 + ln(1 + e^{-2z})`` and ``∫_0^a ln(1 + e^{-2z}) dz =
    (π²/12 + Li2(-e^{-2a}))/2``:

    ``I(a) = a²/2 - a ln 2 + (π²/12 + Li2(-e^{-2a}))/2``, which is 0 at ``a = 0`` (``Li2(-1) = -π²/12``).

    For numbers ``Li2`` is ``scipy.special.spence(1 + x)``; for UFL values (``jet_width`` or ``Ly`` as
    ``ic-params``) it is the alternating series ``Σ_k (-x)^k / k²`` to ``_LI2_TERMS`` terms.

    Args:
        a: non-negative number or UFL expression.

    Returns:
        number or UFL expression.
    """
    if is_number(a):
        from scipy.special import spence
        x = math.exp(-2. * a)
        return 0.5 * a * a - a * math.log(2.) + 0.5 * (math.pi ** 2 / 12. + float(spence(1. + x)))
    x = ufl.exp(-2. * a)
    li2 = balanced_sum([(-1.) ** k * x ** k / float(k * k) for k in range(1, _LI2_TERMS + 1)])
    return 0.5 * a * a - a * math.log(2.) + 0.5 * (math.pi ** 2 / 12. + li2)


def check_vortex_positive(R, V0, f, lam, H_inf, s_inf, name='vortex'):
    """Check that a gradient-wind vortex has positive depth and buoyancy at its centre.

    Only runs when every argument is a plain number. A strong anticyclone with ``λ < 1`` can make
    ``P``, and so ``s``, negative at the centre.

    Args:
        R, V0, f, lam, H_inf, s_inf: as for ``gradient_wind_vortex``.
        name: label for the error message.

    Raises:
        ValueError: the centre depth or buoyancy is not positive.
    """
    if not all(is_number(v) for v in (R, V0, f, lam, H_inf, s_inf)):
        return
    phi0 = f * V0 * R * math.exp(0.5) + V0 * V0 / 2. * math.e
    h0 = H_inf - lam * phi0 / s_inf
    P0 = s_inf * H_inf * H_inf / 2. - H_inf * phi0 + lam * phi0 * phi0 / (2. * s_inf)
    if not (h0 > 0. and P0 > 0.):
        raise ValueError('%s: the centre depth (%g) or buoyancy (%g) is not positive; reduce Ro or '
                         'raise lambda' % (name, h0, 2. * P0 / (h0 * h0) if h0 != 0 else float('nan')))
