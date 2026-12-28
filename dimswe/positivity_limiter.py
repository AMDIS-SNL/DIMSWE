"""Differentiable positivity-preserving limiter for DG densities (plans/dg-positivity-limiter-plan.md).

The limiter is a smoothed Zhang-Shu scaling towards the cell mean,

    Lambda(q) = qbar + theta_K (q - qbar),   theta_K = qbar / (qbar + N_K),

where qbar is the cell mean and N_K a smooth upper bound of the largest negative part of a set of
"bound values" v_j of the cell:

- bound 'bernstein': the M Bernstein coefficients of q in reference coordinates (dimswe.bernstein),
  which bound q on the whole cell;
- bound 'zhang-shu': the values of q at the Zhang-Shu point set (dimswe.zhang_shu_points).

The smooth pieces (section 2.2 of the plan):

- smooth negative part n_d(x) = (sqrt(x^2 + d^2) - x) / 2 > max(0, -x), algebraic, with width d;
- exponent p(M) = ceil(ln M / ln(1 + eps)), so that the smooth max overestimates by at most 1 + eps;
- stable smooth max N = s (sum_j (n_j / s)^p + (eta / s)^p)^(1/p), with s = sum_j n_j (no overflow
  for large p) or s = 1, and the floor eta = 1e-12 d.

Properties (section 2.3): Lambda conserves the cell mean exactly; if qbar >= 0 then
qbar + theta (v_j - qbar) >= 0 for every bound value, so Lambda(q) >= 0 where the bound applies;
qbar + N_K > 0 always, so Lambda is smooth and defined everywhere; Lambda is the identity up to
O(d^2) where all bound values are well above d; and Lambda is positively homogeneous of degree 1 in
(q, d) jointly.

The functions of this module take an `ops` argument (UFL_OPS by default, NUMPY_OPS for numeric
checks), so the same code builds UFL expressions and evaluates numbers.
"""
from dataclasses import dataclass, field, replace
from functools import lru_cache
from math import ceil, log, log1p
from types import SimpleNamespace
from typing import Dict, List, Union

import numpy as np
import ufl

from .operators import ForcingBase

# Elementary operations used by the limiter, for UFL expressions and for numbers / numpy arrays.
# select_positive(x, a, b) is a where x > 0 and b elsewhere.
UFL_OPS = SimpleNamespace(sqrt=ufl.sqrt, exp=ufl.exp, min=ufl.min_value, max=ufl.max_value, abs=abs,
                          select_positive=lambda x, a, b: ufl.conditional(ufl.gt(x, 0), a, b))
NUMPY_OPS = SimpleNamespace(sqrt=np.sqrt, exp=np.exp, min=np.minimum, max=np.maximum, abs=np.abs,
                            select_positive=lambda x, a, b: np.where(x > 0, a, b))

# Defaults of spatial-discretization.positivity_limiter (plan section 5). The limiter is on by default:
# 'auto' limits every density the model can limit (today the advection model's; H1 and CF/LP follow
# with plan Phases 2 and 4). densities: [] switches it off.
DEFAULT_DENSITIES = 'auto'
DEFAULT_WIDTH = 1e-6
DEFAULT_BOUND_SLACK = 0.1
FLOOR_FACTOR = 1e-12          # eta = FLOOR_FACTOR * width (and tau of the exact variant)
MIN_EXPONENT, MAX_EXPONENT = 2, 64

BOUNDS = ('bernstein', 'zhang-shu')
KINDS = ('smooth', 'exact')
# 'auto' (the default) becomes 'consistent' on CF/LP where that is possible, and 'llf' elsewhere: resolve_flux.
FLUXES = ('auto', 'llf', 'sign', 'consistent')
ACTIVE_FLUXES = ('smooth', 'sign')
EXTRA_POINTS = ('volume',)
RATIO_BOUNDS = ('relaxed', 'strict', 'none')


# ---------------------------------------------------------------------------------------------
# Smooth building blocks
# ---------------------------------------------------------------------------------------------

def smooth_negative_part(x, width, ops=UFL_OPS):
    """n_d(x) = (sqrt(x^2 + d^2) - x) / 2: a smooth, strictly positive upper bound of max(0, -x).

    n_d(x) > max(0, -x) for every x, and n_d(x) ~ d^2 / (4 x) for x >> d. Its derivatives are finite
    everywhere (no exp, unlike a softplus).

    For x > 0 the difference cancels in floating point (it is exactly 0 once x^2 + d^2 rounds to x^2),
    so it is evaluated in the equal, rationalized form d^2 / (2 (r + x)) with r = sqrt(x^2 + d^2).
    The two forms are the same function, so the switch does not affect smoothness. The rationalized
    branch uses abs(x), so that it stays finite where it is not selected (x <= 0), and x = 0 takes the
    direct form, whose derivative there (-1/2) is exact.
    """
    r = ops.sqrt(x * x + width * width)
    rationalized = (width * width) / (2.0 * (r + ops.abs(x)))
    direct = 0.5 * (r - x)
    return ops.select_positive(x, rationalized, direct)


def exponent_for(size, slack=DEFAULT_BOUND_SLACK):
    """The exponent p(M) = ceil(ln M / ln(1 + slack)) of the smooth max over M values.

    Then M^(1/p) <= 1 + slack: the smooth max overestimates the largest value by at most that factor.
    p(1) = 1 (a single value needs no smoothing). The table of plan section 2.2 follows for
    slack = 0.1: p(2) = 8, p(4) = 15, p(8) = 22, p(27) = 35, p(64) = 44.
    """
    if size < 1:
        raise ValueError(f'the smooth max needs at least one value, got {size}')
    if not 0 < slack:
        raise ValueError(f'bound_slack must be positive, got {slack}')
    if size == 1:
        return 1
    # the small tolerance keeps exact ratios from rounding up to the next integer
    return max(1, ceil(log(size) / log1p(slack) - 1e-12))


def smooth_max(values, exponent, floor, scale=None, ops=UFL_OPS):
    """Stable smooth max of positive values: s (sum_j (v_j / s)^p + (floor / s)^p)^(1/p).

    Args:
        values: the positive values v_j (expressions or numbers).
        exponent: the integer p.
        floor: a small positive floor eta, which keeps the result differentiable when every v_j^p
            underflows.
        scale: the scale s; None means s = sum_j v_j + floor, which keeps every ratio <= 1 (so that
            large exponents cannot overflow) and is never zero.

    The result N satisfies max_j v_j < N <= M^(1/p) max_j v_j + floor (for positive v_j).
    """
    values = list(values)
    if scale is None:
        scale = floor
        for value in values:
            scale = scale + value
    total = (floor / scale)**exponent
    for value in values:
        total = total + (value / scale)**exponent
    return scale * total**(1.0 / exponent)


def scaling_factor(mean, bound):
    """theta = qbar / (qbar + N): smooth, and <= 1 whenever qbar >= 0 (N > 0)."""
    return mean / (mean + bound)


def exact_scaling_factor(mean, minimum, tau, ops=UFL_OPS):
    """The classical Zhang-Shu factor min(1, qbar / max(qbar - min_j v_j, tau)) (not differentiable)."""
    return ops.min(1.0, mean / ops.max(mean - minimum, tau))


def limited_value(q, mean, theta):
    """Lambda(q) = qbar + theta (q - qbar): the cell mean is unchanged, since theta is a cell constant."""
    return mean + theta * (q - mean)


def smooth_bound(values, width, exponent, scaled=True, ops=UFL_OPS):
    """N_K: the smooth max of the smooth negative parts of the bound values (plan section 2.2).

    N_K > max(0, -min_j v_j), and N_K <= M^(1/p) max_j n_d(v_j) + eta.
    """
    negative_parts = [smooth_negative_part(v, width, ops) for v in values]
    floor = FLOOR_FACTOR * width
    return smooth_max(negative_parts, exponent, floor, scale=None if scaled else 1.0, ops=ops)


def limiter_theta(mean, values, width, exponent, kind='smooth', scaled=True, ops=UFL_OPS):
    """The scaling factor theta_K of the bound values v_j with cell mean qbar.

    kind 'smooth' gives qbar / (qbar + N_K); kind 'exact' the classical (non-smooth) Zhang-Shu factor.
    """
    values = list(values)
    if kind == 'exact':
        minimum = values[0]
        for value in values[1:]:
            minimum = ops.min(minimum, value)
        return exact_scaling_factor(mean, minimum, FLOOR_FACTOR * width, ops)
    return scaling_factor(mean, smooth_bound(values, width, exponent, scaled=scaled, ops=ops))


# ---------------------------------------------------------------------------------------------
# Configuration (spatial-discretization.positivity_limiter, plan section 5)
# ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class LimiterConfig:
    """The settings of spatial-discretization.positivity_limiter.

    Attributes:
        densities: 'auto' (every eligible density of the model), or an explicit list of names; an
            empty list switches the limiter off (today's forms). Default: DEFAULT_DENSITIES.
        bound: 'bernstein' (whole cell) or 'zhang-shu' (point set).
        width: the width d of the smooth negative part, a pure number in model units, or a dict of
            per-density widths (missing names get DEFAULT_WIDTH).
        exponent: 'auto' (p(M) with bound_slack) or an integer in [2, 64].
        bound_slack: the overestimate allowed for the smooth max (exponent 'auto').
        kind: 'smooth' or 'exact'.
        flux: the flux of densities without a diamond term: 'llf', 'sign', or 'consistent' (CF/LP only): the depth's mass
            flux times the upwinded ratio to the depth, with a limited value in terms of that ratio (DepthRatioBound).
            'auto' (default): 'consistent' on CF/LP if h is limited with bound: bernstein and kind: smooth, else 'llf'
            (resolve_flux).
        active_flux: the flux of CF/LP active densities: 'smooth' or 'sign'.
        extra_points: zhang-shu only; ['volume'] adds the cell quadrature points to the bound.
        initial_condition: limit the projected initial state once (InitialStateLimiter), so that it is
            non-negative where the bound applies before the first step. Default True.
        ratio_bounds: entropy form of CF/LP only (dimswe.ratio_limiter): Eta and Qv are limited by local bounds
            of Eta/h and Qv/h: 'relaxed' (default, smooth extrema are kept), 'strict' or 'none' (Eta is
            not limited, and Qv by its positivity).
        ratio_limits: optional fixed limits of the ratios on top of the local bounds, {Eta: [lo, hi], Qv: [lo, hi]}.
            They need runs without entropy or moisture sources.
    """
    densities: Union[str, List[str]] = DEFAULT_DENSITIES
    bound: str = 'bernstein'
    width: Union[float, Dict[str, float]] = DEFAULT_WIDTH
    exponent: Union[str, int] = 'auto'
    bound_slack: float = DEFAULT_BOUND_SLACK
    kind: str = 'smooth'
    flux: str = 'auto'
    active_flux: str = 'smooth'
    extra_points: List[str] = field(default_factory=list)
    initial_condition: bool = True
    ratio_bounds: str = 'relaxed'
    ratio_limits: Dict[str, List[float]] = field(default_factory=dict)

    def __post_init__(self):
        """Validate every setting; errors name the key and the allowed values."""
        prefix = 'spatial-discretization.positivity_limiter.'
        if not (self.densities == 'auto' or (isinstance(self.densities, (list, tuple))
                                             and all(isinstance(d, str) for d in self.densities))):
            raise ValueError(prefix + "densities must be 'auto' or a list of density names, got " + repr(self.densities))
        for key, value, allowed in (('bound', self.bound, BOUNDS), ('kind', self.kind, KINDS),
                                    ('flux', self.flux, FLUXES), ('active_flux', self.active_flux, ACTIVE_FLUXES),
                                    ('ratio_bounds', self.ratio_bounds, RATIO_BOUNDS)):
            if value not in allowed:
                raise ValueError(prefix + f'{key} must be one of {list(allowed)}, got {value!r}')
        widths = self.width.values() if isinstance(self.width, dict) else [self.width]
        for width in widths:
            if isinstance(width, bool) or not isinstance(width, (int, float)) or not width > 0:
                raise ValueError(prefix + f'width must be a positive number (or a dict of them), got {self.width!r}')
        if self.exponent != 'auto':
            if isinstance(self.exponent, bool) or not isinstance(self.exponent, int) \
                    or not MIN_EXPONENT <= self.exponent <= MAX_EXPONENT:
                raise ValueError(prefix + f"exponent must be 'auto' or an integer in [{MIN_EXPONENT}, {MAX_EXPONENT}], "
                                 f'got {self.exponent!r}')
        if isinstance(self.bound_slack, bool) or not isinstance(self.bound_slack, (int, float)) \
                or not 0 < self.bound_slack <= 1:
            raise ValueError(prefix + f'bound_slack must be a number in (0, 1], got {self.bound_slack!r}')
        if not isinstance(self.extra_points, (list, tuple)) or any(p not in EXTRA_POINTS for p in self.extra_points):
            raise ValueError(prefix + f'extra_points must be a list of {list(EXTRA_POINTS)}, got {self.extra_points!r}')
        if not isinstance(self.initial_condition, bool):
            raise ValueError(prefix + f'initial_condition must be true or false, got {self.initial_condition!r}')
        if not isinstance(self.ratio_limits, dict) or not set(self.ratio_limits) <= {'Eta', 'Qv'} \
                or any(not isinstance(pair, (list, tuple)) or len(pair) != 2 or not pair[0] < pair[1]
                       for pair in self.ratio_limits.values()):
            raise ValueError(prefix + f'ratio_limits must map Eta or Qv to [lower, upper], got {self.ratio_limits!r}')
        if self.extra_points and self.bound != 'zhang-shu':
            raise ValueError(prefix + "extra_points only applies to bound: zhang-shu")
        if self.kind == 'exact' and self.bound != 'bernstein':
            raise ValueError(prefix + "kind: exact needs bound: bernstein (the point-set bound is a smooth sum)")
        if self.flux == 'consistent' and (self.bound != 'bernstein' or self.kind != 'smooth'):
            raise ValueError(prefix + "flux: consistent needs bound: bernstein and kind: smooth")

    @classmethod
    def from_parameters(cls, disc):
        """The config of a spatial-discretization cfg section (missing keys take their defaults)."""
        section = disc.get('positivity_limiter') if disc is not None else None
        if section is None:
            return cls()
        if not isinstance(section, dict):
            raise ValueError('spatial-discretization.positivity_limiter must be a mapping, got ' + repr(section))
        known = {f for f in cls.__dataclass_fields__}
        unknown = sorted(set(section) - known)
        if unknown:
            raise ValueError('unknown keys in spatial-discretization.positivity_limiter: ' + str(unknown)
                             + '; allowed: ' + str(sorted(known)))
        values = {key: value for key, value in section.items() if value is not None}
        if 'densities' in values and isinstance(values['densities'], tuple):
            values['densities'] = list(values['densities'])
        return cls(**values)

    def resolve_densities(self, eligible):
        """The limited densities, given the model's eligible densities (plan section 5).

        Args:
            eligible: the densities the model can limit, in model order.

        Raises:
            ValueError: for names that are not eligible.
        """
        eligible = list(eligible)
        if self.densities == 'auto':
            return eligible
        names = list(self.densities)
        unknown = [name for name in names if name not in eligible]
        if unknown:
            raise ValueError('spatial-discretization.positivity_limiter.densities: ' + str(unknown)
                             + ' cannot be limited; eligible densities: ' + str(eligible))
        return [name for name in eligible if name in names]

    def resolve_flux(self, depth_limited):
        """This config with ``flux: auto`` replaced by the flux it stands for; an explicit flux is kept.

        Args:
            depth_limited: whether the model limits the depth h in a bracket (CF/LP). False for H1 and advection.
        """
        if self.flux != 'auto':
            return self
        possible = depth_limited and self.bound == 'bernstein' and self.kind == 'smooth'
        return replace(self, flux='consistent' if possible else 'llf')

    def width_for(self, density):
        """The width d of a density (a dict entry, or the common value)."""
        if isinstance(self.width, dict):
            return float(self.width.get(density, DEFAULT_WIDTH))
        return float(self.width)

    def exponent_for_size(self, size):
        """The exponent p for M bound values: p(M) with bound_slack, or the explicit exponent."""
        if self.exponent == 'auto':
            return exponent_for(size, self.bound_slack)
        return int(self.exponent)


# ---------------------------------------------------------------------------------------------
# Bounds (Firedrake): aux variables, bound values and the limited state
# ---------------------------------------------------------------------------------------------

class BernsteinBound:
    """The whole-cell Bernstein bound of one density (plan section 2.1).

    The M Bernstein coefficients are M scalar DG0 aux variables <density>_bern<suffix><j>, each with a
    diagonal equation whose right-hand side depends only on the state. (A single DG0 vector aux space of
    dimension M is equivalent, but it fails to preallocate in the release Firedrake's mixed aux block.)

    Args:
        spaces: the DeRhamComplex.
        degree: the density's polynomial degree (an int, or a tuple on extruded meshes).
        density: the density's name.
        config: the LimiterConfig.
        suffix: inserted into the aux names, so that several terms can own aux variables of one density
            (the transport and the positivitylimiter forcing term).
    """
    # The stable scaling s = sum_j n_j is possible: the values are DG0 fields, not integrals.
    scaled = True

    def __init__(self, spaces, degree, density, config, suffix=''):
        from firedrake import FunctionSpace
        from .bernstein import BernsteinCoefficients
        self.density = density
        self.config = config
        self.coefficients = BernsteinCoefficients(spaces, degree)
        self.width = config.width_for(density)
        self.exponent = config.exponent_for_size(self.coefficients.ncoeff)
        self.names = [density + '_bern' + suffix + str(j) for j in range(self.coefficients.ncoeff)]
        self.space = FunctionSpace(spaces.mesh, 'DG', 0)

    @property
    def aux_names(self):
        """The names of the aux variables of this bound (one per Bernstein coefficient)."""
        return list(self.names)

    @property
    def aux_spaces(self):
        """The spaces of the aux variables, in aux_names order (all DG0)."""
        return [self.space] * len(self.names)

    def aux_expressions(self, q, hats, aux):
        """{aux name: [lhs, rhs]} of the aux equations; the right-hand sides depend only on the state q."""
        return {name: self.coefficients.component_expressions(q, hats[name], aux[name], j)
                for j, name in enumerate(self.names)}

    def values(self, aux):
        """The bound values v_j: the Bernstein coefficients."""
        return [aux[name] for name in self.names]

    def mean(self, aux):
        """The cell mean qbar (the model's discrete mean)."""
        return self.coefficients.mean_of(self.values(aux))

    def bound(self, aux):
        """N_K, the smooth upper bound of the largest negative part of the bound values."""
        return smooth_bound(self.values(aux), self.width, self.exponent, scaled=self.scaled)

    def theta(self, aux):
        """The scaling factor theta_K (smooth or exact, per the config)."""
        return limiter_theta(self.mean(aux), self.values(aux), self.width, self.exponent,
                             kind=self.config.kind, scaled=self.scaled)

    def limited(self, q, aux):
        """Lambda(q) = qbar + theta_K (q - qbar)."""
        mean = self.mean(aux)
        return limited_value(q, mean, self.theta(aux))


class DepthRatioBound(BernsteinBound):
    """The positivity bound of a tracer density A = h phi in terms of its ratio to the depth (``flux: consistent``).

    With the mean ratio phibar = Abar / hbar and the limited depth h_L, the limited value is

        A_L = phibar h_L + theta (A - phibar h),    theta = phibar / (phibar + N),    N = smooth max_j n_d(v_j) / c_j(h_L),

    where v_j = phibar c_j(h_L) + D_j are the Bernstein coefficients of A_L at theta = 1 and D = A - phibar h. So

    - A = c h gives A_L = c h_L exactly, for any c >= 0 and any width: the tracer sees the limited depth;
    - A_L keeps the cell mean of A, since D has none and h_L has that of h;
    - A_L >= 0 on the whole cell for phibar >= 0: theta times the size of D_j is at most phibar c_j(h_L) wherever v_j < 0;
    - phibar + N > 0 always: if phibar < 0 some v_j / c_j(h_L) is at most phibar.

    It is the ratio limiter (dimswe.ratio_limiter) with the lower bound 0 and no upper one, so it needs no step fields.

    Args:
        spaces, degree, density, config, suffix: see BernsteinBound.
        depth: the BernsteinBound of h. Its aux variables, and h itself, are read from the aux dict.
        depth_limited: A_L carries the limited depth h_L (the transport). False: h itself (the state, whose depth is not limited).
    """

    def __init__(self, spaces, degree, density, config, depth, suffix='', depth_limited=True):
        BernsteinBound.__init__(self, spaces, degree, density, config, suffix=suffix)
        self.degree = degree
        self.depth = depth
        self.depth_limited = depth_limited
        #: Name of the aux variable that may hold theta (see limited), and its space (cellwise constant).
        self.theta_name, self.theta_space = 'tracer_theta_' + density + suffix, self.aux_spaces[0]

    def _ratio(self, aux):
        """(phibar, hbar, theta_h), cellwise constant."""
        h_mean = self.depth.mean(aux)
        return self.mean(aux) / h_mean, h_mean, self.depth.theta(aux)

    def _factors(self, aux):
        """(phibar, hbar, theta_h, theta), cellwise constant."""
        ratio, h_mean, theta_h = self._ratio(aux)
        terms = []
        for value, depth in zip(self.values(aux), self.depth.values(aux)):
            limited_depth = h_mean + theta_h * (depth - h_mean)
            coefficient = ratio * limited_depth + value - ratio * depth
            terms.append(smooth_negative_part(coefficient, self.width) / (limited_depth + FLOOR_FACTOR))
        return ratio, h_mean, theta_h, scaling_factor(ratio, smooth_max(terms, self.exponent, FLOOR_FACTOR * self.width))

    def bound(self, aux):
        """Not available: the scaling is that of the ratio (theta)."""
        raise NotImplementedError('DepthRatioBound has no bound in units of the density')

    def theta(self, aux):
        """The scaling factor of A - phibar h."""
        return self._factors(aux)[3]

    def theta_expressions(self, aux, hats, dx):
        """[lhs, rhs] of the equation of the aux variable theta_name: theta, which is cellwise constant, so it is solved exactly."""
        hat = hats[self.theta_name]
        return [hat * aux[self.theta_name] * dx, hat * self.theta(aux) * dx]

    def limited(self, q, aux, theta=None):
        """A_L of the density q.

        theta: the solved scaling factor (the aux variable theta_name), or None: its expression. The expression is long, and the
        facet terms hold A_L and h_L on both sides, so their derivatives need the solved one: with the expression the generated
        code of the adjoint takes minutes and gigabytes to compile.
        """
        ratio, h_mean, theta_h = self._ratio(aux)
        theta = self.theta(aux) if theta is None else theta
        h = aux['h']
        carrier = h_mean + theta_h * (h - h_mean) if self.depth_limited else h
        return ratio * carrier + theta * (q - ratio * h)

    def limited_minimum(self, aux):
        """The whole-cell minimum of A_L: the smallest of its Bernstein coefficients (an expression, for diagnostics)."""
        from firedrake import min_value
        ratio, h_mean, theta_h, theta = self._factors(aux)
        smallest = None
        for value, depth in zip(self.values(aux), self.depth.values(aux)):
            carrier = h_mean + theta_h * (depth - h_mean) if self.depth_limited else depth
            coefficient = ratio * carrier + theta * (value - ratio * depth)
            smallest = coefficient if smallest is None else min_value(smallest, coefficient)
        return smallest


def make_bound(spaces, degree, density, config, suffix=''):
    """The bound object of a density for the configured bound type."""
    check_quadrature_weights(spaces)
    if config.bound == 'bernstein':
        return BernsteinBound(spaces, degree, density, config, suffix=suffix)
    from .zhang_shu_points import ZhangShuBound
    return ZhangShuBound(spaces, degree, density, config, suffix=suffix)


def density_degree(space):
    """The polynomial degree of a density's space: an int, or a (horizontal, vertical) tuple (extruded)."""
    from .ufl_helpers import ufl_attribute
    return ufl_attribute(space.ufl_element(), 'degree')


def check_ssp_integrators(parameters, transport_terms, densities):
    """Raise unless every integrator that advances a limited density is SSP (plan section 2.4).

    Args:
        parameters: the cfg dict (its timestepping section; skipped when there is none).
        transport_terms: the term names that transport the limited densities (for example ['model']
            for the advection model, ['dg1limiter'] for the H1 tracers).
        densities: the limited densities (nothing is checked when it is empty).

    For LieSplit, every sub-integrator whose term list contains one of transport_terms is checked.
    The message names the SSP method with the same stability polynomial where one exists
    (KGxx -> SSPKGxx), else SSPKG64, and how to switch the limiter off.
    """
    if not densities or 'timestepping' not in parameters:
        return
    from .rk_tableaux import EXPLICIT_TABLEAUX
    timestepping = parameters['timestepping']
    method = timestepping.get('method')
    if method == 'LieSplit':
        entries = []
        for name, terms in zip(timestepping.get('timestepper_list', []), timestepping.get('termlist', [])):
            terms = terms if isinstance(terms, (list, tuple)) else [terms]
            if 'all' in terms or any(term in terms for term in transport_terms):
                entries.append(name)
    else:
        entries = [method]
    for name in entries:
        tableau = EXPLICIT_TABLEAUX.get(name)
        if tableau is not None and tableau.ssp_coefficient > 0:
            continue
        suggestion = 'SSP' + name if name and name.startswith('KG') and 'SSP' + name in EXPLICIT_TABLEAUX else 'SSPKG64'
        raise ValueError(f'the positivity limiter needs an SSP time integrator for the limited densities {list(densities)}, '
                         f'but {name!r} is not SSP (plans/dg-positivity-limiter-plan.md 2.4). Use for example '
                         f'{suggestion!r}, or switch the limiter off with '
                         'spatial-discretization.positivity_limiter.densities: []')


@lru_cache(maxsize=None)
def _nonpositive_rule(factors, spec):
    """Description of a rule of the model with a weight <= 0, or None (cell factors, DeRhamComplex.quadrature_spec)."""
    from .zhang_shu_points import simplex_rule
    # a cell or facet rule is a product of rules on simplices of the factors' dimensions, or one less (the facets)
    for dim in sorted({d for factor in factors for d in (factor, factor - 1) if d > 0}):
        weights = simplex_rule(dim, spec)[1]
        if min(weights) <= 0:
            return f'the rule {spec} on the {dim}-simplex has the weight {min(weights)}'
    return None


def check_quadrature_weights(spaces):
    """Raise unless the model's cell and facet quadrature rules have positive weights (plan section 2.4).

    The CFL argument for the cell means needs them. FInAT's default rules have positive weights for the degrees in
    use; the check guards against a future rule without them.
    """
    spec = getattr(spaces, 'quadrature_spec', None)
    if spec is None:
        return
    from .bernstein_basis import cell_simplex_factors
    problem = _nonpositive_rule(tuple(cell_simplex_factors(spaces.mesh.ufl_cell())), tuple(spec))
    if problem is not None:
        raise ValueError('the positivity limiter needs quadrature rules with positive weights, but ' + problem
                         + '. Change spatial-discretization.quadrature_degree, or switch the limiter off with '
                         'spatial-discretization.positivity_limiter.densities: []')


def check_boundary_data(values, measure, tolerance=1e-12):
    """Raise unless the boundary data of the limited densities are non-negative (plan section 2.5).

    Inflow carries the data into the domain, so a negative value makes the cell means negative whatever the
    limiter does. The data are checked at the quadrature points of the boundary faces, at the time they are given
    for (the initial time; time-dependent data are not checked later).

    Args:
        values: {density: boundary value (a UFL expression or a number)}.
        measure: the facet measure of the natural faces.
        tolerance: negative values up to this fraction of the RMS value pass.
    """
    from firedrake import assemble, min_value
    from ufl.constantvalue import Zero
    from ufl.domain import extract_domains
    for name, value in values.items():
        value = ufl.as_ufl(value)
        if isinstance(value, Zero):
            continue
        if extract_domains(value):
            negative = float(assemble(min_value(value, 0.0)**2 * measure))
            total = float(assemble(value**2 * measure))
        else:
            # a constant without a mesh cannot be integrated
            negative, total = min(float(value), 0.0)**2, float(value)**2
        if negative > tolerance**2 * total:
            raise ValueError(f'the boundary data of the limited density {name!r} are negative somewhere on the natural '
                             'faces at the initial time: inflow would make its cell means negative. Use non-negative '
                             'data or boundary_data: homogeneous, or leave the density out of '
                             'spatial-discretization.positivity_limiter.densities')


def warn_small_densities(config, densities, state, factor=1e3):
    """Warn about limited densities whose largest value is not well above the limiter's width (plan section 4.10).

    The width is meant for densities of order 1. A density with 0 < max < factor * width is limited nearly
    everywhere, which flattens it. Densities that are zero (cloud and rain at the start) are fine.

    Args:
        config: the LimiterConfig.
        densities: the limited densities.
        state: dict of the state Functions.
        factor: the smallest accepted ratio of the maximum to the width.
    """
    import warnings
    from mpi4py import MPI
    for name in densities:
        values = np.abs(np.asarray(state[name].dat.data_ro))
        largest = state[name].comm.allreduce(float(values.max()) if values.size else 0.0, op=MPI.MAX)
        width = config.width_for(name)
        if 0.0 < largest < factor * width:
            warnings.warn(f'the limited density {name!r} has a maximum of {largest:.3g}, less than {factor:g} times the '
                          f'positivity limiter width {width:g}: it is limited nearly everywhere. Rescale it, or set '
                          'spatial-discretization.positivity_limiter.width: {' + name + ': ...}')


def limiter_report(config, limited, monotone=()):
    """One setup line that names the limited densities, so that the default-on limiter is visible in every run.

    monotone: the limited densities without a diamond term (tracers and water). The line names their flux, which
    ``flux: auto`` chooses.
    """
    if not limited:
        return 'positivity limiter: off'
    flux = f"; flux {config.flux} for {', '.join(monotone)}" if monotone else ''
    return 'positivity limiter: ' + ', '.join(limited) + ' (bound ' + config.bound + flux + ')'


def shallow_water_limiter(parameters, eligible):
    """The LimiterConfig and the limited densities of a thermal shallow-water model (H1, CF, LP).

    The limiter settings are pure numbers in model units (dimswe.nondimensional), so one default width serves
    every density.

    Args:
        parameters: the cfg dict.
        eligible: the densities the model can limit, in model order.

    Returns:
        (LimiterConfig, list of limited density names).
    """
    config = LimiterConfig.from_parameters(parameters.get('spatial-discretization'))
    return config, config.resolve_densities(eligible)


def limited_flux_switch(config, width):
    """The UpwindSwitch of limited densities without a diamond term: 'llf' (width; also for 'auto') or exact 'sign' upwinding."""
    from .dg_forms import UpwindSwitch
    config = config.resolve_flux(depth_limited=False)
    if config.flux == 'consistent':
        raise ValueError("spatial-discretization.positivity_limiter.flux: consistent is an option of the CF and LP brackets (it needs "
                         "the depth's flux and its positivity bound)")
    return UpwindSwitch(1.0, 'llf', width) if config.flux == 'llf' else UpwindSwitch(1.0, 'sign')


def check_active_densities(config, limited, active, ratio_limited=()):
    """Raise unless the active densities are limited together, with one width (plan sections 3.4, 4.10).

    The lake at rest stays exactly balanced only when h and S (or every active density) are limited
    together with equal widths (Lambda is homogeneous in (q, width), so S = s0 h gives Lambda(S) = s0 Lambda(h)
    for s0 = 1).

    Args:
        config: the LimiterConfig.
        limited: the limited densities.
        active: the eligible active densities of the model.
        ratio_limited: the active densities limited by their ratio to h (dimswe.ratio_limiter). They must be
            limited together with the others, but their widths are free: A = phi0 h gives A_L = phi0 h_L for any width.
    """
    chosen = [name for name in active if name in limited]
    if chosen and len(chosen) != len(active):
        raise ValueError('spatial-discretization.positivity_limiter.densities: the active densities ' + str(list(active))
                         + ' must be limited together (the lake at rest stays balanced only then); got ' + str(chosen))
    chosen = [name for name in chosen if name not in ratio_limited]
    widths = {config.width_for(name) for name in chosen}
    if len(widths) > 1:
        raise ValueError('spatial-discretization.positivity_limiter.width: the active densities ' + str(chosen)
                         + ' need one width (the lake at rest stays balanced only then); got '
                         + str({name: config.width_for(name) for name in chosen}))


class PositivityLimiter(ForcingBase):
    """The forcing term 'positivitylimiter': applies the limiter to the state (Part 2, plan section 4.5).

    rhs = -sum_dens (qhat, (Lambda(q) - q) / dt) dx, with the time steppers' convention M dx/dt = -rhs.
    Lambda(q) - q = (theta - 1)(q - qbar) lies in the density's DG space, so one Euler step with this
    term gives x_{n+1} = Lambda(x_n) to round-off. Its LieSplit entry must therefore be Euler with one
    substep (checked by check_positivity_limiter_entry). The term owns its own bound aux variables
    (suffix '_s'), so it does not share aux variables with the transport.

    Args:
        parameters: the cfg dict (spatial-discretization.positivity_limiter; timestepping.dt).
        spaces: the DeRhamComplex.
        densities: the densities to limit, with their spaces: a list of (name, space).
        config: the LimiterConfig. For CF/LP that of the bracket, which has resolved ``flux: auto``.
        depth_space: the space of h. With ``flux: consistent`` the densities are limited in terms of their ratios to h
            (DepthRatioBound), so a constant multiple of h does not change; h itself is never limited here.
    """
    name = 'positivitylimiter'

    def __init__(self, parameters, spaces, densities, config, depth_space=None):
        self.config = config = config.resolve_flux(depth_limited=False)
        self.densities = [name for name, _ in densities]
        self.dt = parameters.get('timestepping', {}).get('dt')
        self.bounds = {}
        self.depth = None
        self.dx = None
        if spaces is not None:
            self.dx = spaces.dx
            if config.flux == 'consistent':
                if depth_space is None:
                    raise ValueError("spatial-discretization.positivity_limiter.flux: consistent is an option of the CF and LP models")
                self.depth = make_bound(spaces, density_degree(depth_space), 'h', config, suffix='_s')
            for name, space in densities:
                self.bounds[name] = (make_bound(spaces, density_degree(space), name, config, suffix='_s') if self.depth is None else
                                     DepthRatioBound(spaces, density_degree(space), name, config, self.depth, suffix='_s', depth_limited=False))

    # -- ForcingBase interface ------------------------------------------------------------------

    def initialize(self, varexpr):
        """Nothing to initialize."""

    def set_timestep(self, dt):
        """Use the time step that is actually taken (run_model calls this for dt_type: cfl)."""
        self.dt = dt

    def _aux_bounds(self):
        """{density: bound} of every density with bound aux variables: the limited ones, and h with ``flux: consistent``."""
        return self.bounds if self.depth is None or not self.bounds else {'h': self.depth, **self.bounds}

    def get_aux_vars_list(self):
        """The bound aux variables of every limited density."""
        return [name for bound in self._aux_bounds().values() for name in bound.aux_names]

    def get_spacelist(self):
        """The spaces of the aux variables, in get_aux_vars_list order."""
        return [space for bound in self._aux_bounds().values() for space in bound.aux_spaces]

    def compute_aux_expressions(self, xvars, t, coeff, xhats, expressions):
        """Add the bound aux equations (their right-hand sides depend only on the state)."""
        for name, bound in self._aux_bounds().items():
            expressions.update(bound.aux_expressions(xvars[name], xhats, xvars))

    def has_coeff(self):
        """No coefficients."""
        return False

    def get_coeff(self):
        """No coefficients."""
        return []

    def get_network_weights(self):
        """No networks."""
        return []

    def rhs(self, xvars, t, coeff, xhats):
        """-sum_dens (qhat, (Lambda(q) - q) / dt) dx."""
        from firedrake import inner
        if not self.dt:
            raise ValueError('the positivitylimiter term needs timestepping.dt')
        expr = 0
        for name, bound in self.bounds.items():
            q = xvars[name]
            increment = (bound.limited(q, xvars) - q) / float(self.dt)
            term = -inner(xhats[name], increment) * self.dx
            expr = term if isinstance(expr, int) else expr + term
        return expr

    def linear_rhs(self, const_state, xvars, xhats):
        """Not implemented (as for the other forcing terms)."""
        raise NotImplementedError('positivitylimiter has no linear_rhs')


def _copy(target, source):
    """Copy the dof values of source into target (a sub-Function of a mixed Function, or a plain one)."""
    target.dat.data[:] = source.dat.data_ro
    return target


class InitialStateLimiter:
    """The limiter applied once to the projected initial state: x0 = Lambda(P e), with derivatives.

    Model.initialize applies it after projecting the initial condition (``initial_condition: true``,
    the default), so the initial state is non-negative where the bound applies, also before the first
    step. ParametricInitialCondition (the ``ic-params`` target) applies the same map and its first and
    second derivatives, so the map from the IC parameters to the initial state stays exact.

    Lambda(q) = Lambda(q, A(q)) depends on q directly and through the bound aux A(q) (the Bernstein
    coefficients, or the mean and point sum of the Zhang-Shu bound), each the solution of a diagonal
    DG0 equation lhs(W) = rhs(q). With D the derivative in (q, A) and A', A'' the derivatives of the aux
    (the same lhs with the derivatives of rhs):

    - first derivative: Lambda'[d] = D Lambda[(d, A' d)];
    - second derivative: Lambda''[d1, d2] = D^2 Lambda[(d1, A' d1), (d2, A' d2)] + D_A Lambda[A''[d1, d2]].

    Lambda(q) - q = (theta - 1)(q - qbar) and its derivatives are cellwise affine in q, so they lie in
    the density's DG space, and the L2 projection with the model's measure reproduces them exactly.

    Every state argument is a dict {density name: Function}; only the limited densities are read or
    written. ``set_point`` must be called with the unlimited state before ``tangent`` or ``second``.

    Args:
        bounds: {density name: bound}, the bounds of the transport (their aux are not shared: this map
            keeps its own Functions).
        spaces: {density name: the density's function space}.
        dx: the model's cell measure (spaces.dx).
    """

    _PROJECTION = {'ksp_type': 'preonly', 'pc_type': 'lu'}

    def __init__(self, bounds, spaces, dx):
        from firedrake import Function, TestFunction, TrialFunction
        self.bounds = dict(bounds)
        self.dx = dx
        self.spaces = {name: spaces[name] for name in self.bounds}
        self._solvers = {}
        self.q, self.d1, self.d2, self.s, self.out = {}, {}, {}, {}, {}
        # aux Functions: value A(q), first derivatives A' d1, A' d2, A' s, and A''[d1, d2]
        self.aux = {key: {} for key in ('value', 'd1', 'd2', 's', 'd12')}
        self._equations = {}
        for name, bound in self.bounds.items():
            V = self.spaces[name]
            for store in (self.q, self.d1, self.d2, self.s, self.out):
                store[name] = Function(V)
            hats = {n: TestFunction(W) for n, W in zip(bound.aux_names, bound.aux_spaces)}
            trials = {n: TrialFunction(W) for n, W in zip(bound.aux_names, bound.aux_spaces)}
            for key in self.aux:
                self.aux[key][name] = {n: Function(W) for n, W in zip(bound.aux_names, bound.aux_spaces)}
            self._equations[name] = bound.aux_expressions(self.q[name], hats, trials)

    # -- symbolic pieces ------------------------------------------------------------------------

    def _limited(self, name):
        """Lambda(q, A) with the value Functions."""
        return self.bounds[name].limited(self.q[name], self.aux['value'][name])

    def _first(self, name, direction, aux_key):
        """D Lambda[(direction, aux[aux_key])], without expanding derivatives."""
        import ufl
        limited = self._limited(name)
        expr = ufl.derivative(limited, self.q[name], direction)
        for aux_name, aux in self.aux['value'][name].items():
            expr = expr + ufl.derivative(limited, aux, self.aux[aux_key][name][aux_name])
        return expr

    def _second(self, name):
        """D^2 Lambda[(d1, A' d1), (d2, A' d2)] + D_A Lambda[A''[d1, d2]] + D Lambda[(s, A' s)]."""
        import ufl
        from ufl.algorithms import expand_derivatives
        first = expand_derivatives(self._first(name, self.d1[name], 'd1'))
        expr = ufl.derivative(first, self.q[name], self.d2[name])
        for aux_name, aux in self.aux['value'][name].items():
            expr = expr + ufl.derivative(first, aux, self.aux['d2'][name][aux_name])
        limited = self._limited(name)
        for aux_name, aux in self.aux['value'][name].items():
            expr = expr + ufl.derivative(limited, aux, self.aux['d12'][name][aux_name])
        return expr + self._first(name, self.s[name], 's')

    def _aux_rhs(self, name, aux_name, key):
        """The right-hand side of one aux equation for the value or a derivative (key)."""
        import ufl
        from ufl.algorithms import expand_derivatives
        rhs = self._equations[name][aux_name][1]
        q = self.q[name]
        if key == 'value':
            return rhs
        if key == 'd12':
            return expand_derivatives(ufl.derivative(ufl.derivative(rhs, q, self.d1[name]), q, self.d2[name]))
        return expand_derivatives(ufl.derivative(rhs, q, {'d1': self.d1, 'd2': self.d2, 's': self.s}[key][name]))

    # -- solves ---------------------------------------------------------------------------------

    def _solve_aux(self, name, key):
        """Solve every aux equation of a density for the value or a derivative (key)."""
        from firedrake import LinearVariationalProblem, LinearVariationalSolver
        for aux_name, target in self.aux[key][name].items():
            solver_key = ('aux', name, aux_name, key)
            if solver_key not in self._solvers:
                rhs = self._aux_rhs(name, aux_name, key)
                if rhs.empty():
                    # a right-hand side linear in q has no second derivative (the Bernstein coefficients)
                    self._solvers[solver_key] = None
                else:
                    lhs = self._equations[name][aux_name][0]
                    problem = LinearVariationalProblem(lhs, rhs, target, constant_jacobian=True)
                    self._solvers[solver_key] = LinearVariationalSolver(problem, solver_parameters=self._PROJECTION)
            solver = self._solvers[solver_key]
            if solver is None:
                target.assign(0)
            else:
                solver.solve()

    def _project(self, name, key, expr_builder):
        """L2-project the expression of key (built on first use, with its solver) into self.out[name]; return it."""
        from firedrake import (LinearVariationalProblem, LinearVariationalSolver, TestFunction, TrialFunction,
                               inner)
        from ufl.algorithms import expand_derivatives

        from ufl.constantvalue import Zero

        solver_key = ('project', name, key)
        if solver_key not in self._solvers:
            expr = expand_derivatives(expr_builder())
            if isinstance(expr, Zero):
                self._solvers[solver_key] = None
            else:
                V = self.spaces[name]
                u, v = TrialFunction(V), TestFunction(V)
                problem = LinearVariationalProblem(inner(u, v) * self.dx, inner(expr, v) * self.dx, self.out[name],
                                                   constant_jacobian=True)
                self._solvers[solver_key] = LinearVariationalSolver(problem, solver_parameters=self._PROJECTION)
        solver = self._solvers[solver_key]
        if solver is None:
            self.out[name].assign(0)
        else:
            solver.solve()
        return self.out[name]

    # -- public interface -----------------------------------------------------------------------

    def set_point(self, state):
        """Store the unlimited state (copied) and solve its bound aux."""
        for name in self.bounds:
            _copy(self.q[name], state[name])
            self._solve_aux(name, 'value')

    def apply(self, state):
        """Replace every limited density of state by Lambda(q), with q the current values; returns state."""
        self.set_point(state)
        for name in self.bounds:
            _copy(state[name], self._project(name, 'value', lambda name=name: self._limited(name)))
        return state

    def tangent(self, direction):
        """Replace every limited density of direction (a dict of Functions) by Lambda'(q)[direction].

        q is the state of the last set_point (or apply). Returns direction.
        """
        for name in self.bounds:
            _copy(self.d1[name], direction[name])
            self._solve_aux(name, 'd1')
            out = self._project(name, 'first', lambda name=name: self._first(name, self.d1[name], 'd1'))
            _copy(direction[name], out)
        return direction

    def second(self, d1, d2, second):
        """Replace every limited density of second by Lambda''(q)[d1, d2] + Lambda'(q)[second].

        d1, d2 are the unlimited first derivatives of the projected state (dicts of Functions) and
        second its unlimited second derivative, overwritten with the limited one. q is the state of
        the last set_point. Returns second.
        """
        for name in self.bounds:
            _copy(self.d1[name], d1[name])
            _copy(self.d2[name], d2[name])
            _copy(self.s[name], second[name])
            for key in ('d1', 'd2', 's', 'd12'):
                self._solve_aux(name, key)
            _copy(second[name], self._project(name, 'second', lambda name=name: self._second(name)))
        return second


def check_positivity_limiter_entry(parameters, term='positivitylimiter'):
    """Raise unless every LieSplit entry with 'positivitylimiter' is Euler with one substep, alone.

    With dt/s substeps or another method the update would not be x -> Lambda(x). term: another term that is
    a map of the state in the same way ('ratiolimiter').
    """
    timestepping = parameters.get('timestepping', {})
    if timestepping.get('method') != 'LieSplit':
        raise ValueError(f"the forcing term {term} needs timestepping.method: LieSplit, with its own "
                         f"entry: Euler, one substep, termlist [{term}]")
    subcycles = timestepping.get('subcycle_list') or [1] * len(timestepping.get('termlist', []))
    found = False
    for name, terms, subcycle in zip(timestepping.get('timestepper_list', []), timestepping.get('termlist', []), subcycles):
        terms = terms if isinstance(terms, (list, tuple)) else [terms]
        if term in terms:
            found = True
            if name != 'Euler' or int(subcycle) != 1 or len(terms) != 1:
                raise ValueError(f"the forcing term {term} must have its own LieSplit entry with Euler and "
                                 f"one substep (termlist [{term}]); got {name!r}, {terms}, {subcycle} substeps")
    if not found:
        raise ValueError(f"model.forcing_terms lists {term}, but no LieSplit entry advances it")
