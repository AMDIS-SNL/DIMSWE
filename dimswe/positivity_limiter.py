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
from dataclasses import dataclass, field
from math import ceil, log, log1p
from types import SimpleNamespace
from typing import Dict, List, Union

import numpy as np
import ufl

from .operators import ForcingBase

# Elementary operations used by the limiter, for UFL expressions and for numbers / numpy arrays.
# select_positive(x, a, b) is a where x > 0 and b elsewhere.
UFL_OPS = SimpleNamespace(sqrt=ufl.sqrt, min=ufl.min_value, max=ufl.max_value, abs=abs,
                          select_positive=lambda x, a, b: ufl.conditional(ufl.gt(x, 0), a, b))
NUMPY_OPS = SimpleNamespace(sqrt=np.sqrt, min=np.minimum, max=np.maximum, abs=np.abs,
                            select_positive=lambda x, a, b: np.where(x > 0, a, b))

# Defaults of spatial-discretization.positivity_limiter (plan section 5).
# The plan's default is 'auto' (on by default). It is switched together with the migration of the
# shipped cfgs to SSP integrators and the regenerated regression values (plan Phase 5); until then
# the limiter is off unless a cfg lists densities or sets 'auto'.
DEFAULT_DENSITIES = ()
DEFAULT_WIDTH = 1e-6
DEFAULT_BOUND_SLACK = 0.1
FLOOR_FACTOR = 1e-12          # eta = FLOOR_FACTOR * width (and tau of the exact variant)
MIN_EXPONENT, MAX_EXPONENT = 2, 64

BOUNDS = ('bernstein', 'zhang-shu')
KINDS = ('smooth', 'exact')
FLUXES = ('llf', 'sign')
ACTIVE_FLUXES = ('smooth', 'sign')
EXTRA_POINTS = ('volume',)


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
        flux: the flux of densities without a diamond term: 'llf' or 'sign'.
        active_flux: the flux of CF/LP active densities: 'smooth' or 'sign'.
        extra_points: zhang-shu only; ['volume'] adds the cell quadrature points to the bound.
    """
    densities: Union[str, List[str]] = field(default_factory=lambda: list(DEFAULT_DENSITIES))
    bound: str = 'bernstein'
    width: Union[float, Dict[str, float]] = DEFAULT_WIDTH
    exponent: Union[str, int] = 'auto'
    bound_slack: float = DEFAULT_BOUND_SLACK
    kind: str = 'smooth'
    flux: str = 'llf'
    active_flux: str = 'smooth'
    extra_points: List[str] = field(default_factory=list)

    def __post_init__(self):
        """Validate every setting; errors name the key and the allowed values."""
        prefix = 'spatial-discretization.positivity_limiter.'
        if not (self.densities == 'auto' or (isinstance(self.densities, (list, tuple))
                                             and all(isinstance(d, str) for d in self.densities))):
            raise ValueError(prefix + "densities must be 'auto' or a list of density names, got " + repr(self.densities))
        for key, value, allowed in (('bound', self.bound, BOUNDS), ('kind', self.kind, KINDS),
                                    ('flux', self.flux, FLUXES), ('active_flux', self.active_flux, ACTIVE_FLUXES)):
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
        if self.extra_points and self.bound != 'zhang-shu':
            raise ValueError(prefix + "extra_points only applies to bound: zhang-shu")
        if self.kind == 'exact' and self.bound != 'bernstein':
            raise ValueError(prefix + "kind: exact needs bound: bernstein (the point-set bound is a smooth sum)")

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

    def resolve_densities(self, eligible, dimensional=False):
        """The limited densities, given the model's eligible densities (plan section 5).

        Args:
            eligible: the densities the model can limit, in model order.
            dimensional: True on the dimensional tswe / mtswe path, where 'auto' resolves to [] and an
                explicit list is an error (the limiter settings are nondimensional).

        Raises:
            ValueError: for names that are not eligible, or an explicit list on the dimensional path.
        """
        eligible = list(eligible)
        if self.densities == 'auto':
            return [] if dimensional else eligible
        names = list(self.densities)
        if names and dimensional:
            raise ValueError('the positivity limiter needs the nondimensional model path: its settings are pure '
                             'numbers in model units (plans/nondimensional-tswe-plan.md); set '
                             'spatial-discretization.positivity_limiter.densities: [] or use the nondimensional path')
        unknown = [name for name in names if name not in eligible]
        if unknown:
            raise ValueError('spatial-discretization.positivity_limiter.densities: ' + str(unknown)
                             + ' cannot be limited; eligible densities: ' + str(eligible))
        return [name for name in eligible if name in names]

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


def make_bound(spaces, degree, density, config, suffix=''):
    """The bound object of a density for the configured bound type."""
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
        config: the LimiterConfig.
    """
    name = 'positivitylimiter'

    def __init__(self, parameters, spaces, densities, config):
        self.config = config
        self.densities = [name for name, _ in densities]
        self.dt = parameters.get('timestepping', {}).get('dt')
        self.bounds = {}
        self.dx = None
        if spaces is not None:
            self.dx = spaces.dx
            for name, space in densities:
                self.bounds[name] = make_bound(spaces, density_degree(space), name, config, suffix='_s')

    # -- ForcingBase interface ------------------------------------------------------------------

    def initialize(self, varexpr):
        """Nothing to initialize."""

    def set_timestep(self, dt):
        """Use the time step that is actually taken (run_model calls this for dt_type: cfl)."""
        self.dt = dt

    def get_aux_vars_list(self):
        """The bound aux variables of every limited density."""
        return [name for bound in self.bounds.values() for name in bound.aux_names]

    def get_spacelist(self):
        """The spaces of the aux variables, in get_aux_vars_list order."""
        return [space for bound in self.bounds.values() for space in bound.aux_spaces]

    def compute_aux_expressions(self, xvars, t, coeff, xhats, expressions):
        """Add the bound aux equations (their right-hand sides depend only on the state)."""
        for name, bound in self.bounds.items():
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


def check_positivity_limiter_entry(parameters):
    """Raise unless every LieSplit entry with 'positivitylimiter' is Euler with one substep, alone.

    With dt/s substeps or another method the update would not be x -> Lambda(x).
    """
    timestepping = parameters.get('timestepping', {})
    if timestepping.get('method') != 'LieSplit':
        raise ValueError("the forcing term positivitylimiter needs timestepping.method: LieSplit, with its own "
                         "entry: Euler, one substep, termlist [positivitylimiter]")
    subcycles = timestepping.get('subcycle_list') or [1] * len(timestepping.get('termlist', []))
    found = False
    for name, terms, subcycle in zip(timestepping.get('timestepper_list', []), timestepping.get('termlist', []), subcycles):
        terms = terms if isinstance(terms, (list, tuple)) else [terms]
        if 'positivitylimiter' in terms:
            found = True
            if name != 'Euler' or int(subcycle) != 1 or len(terms) != 1:
                raise ValueError("the forcing term positivitylimiter must have its own LieSplit entry with Euler and "
                                 f"one substep (termlist [positivitylimiter]); got {name!r}, {terms}, {subcycle} substeps")
    if not found:
        raise ValueError("model.forcing_terms lists positivitylimiter, but no LieSplit entry advances it")
