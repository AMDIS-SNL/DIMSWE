"""Bounds-preserving limiter for ratios to the depth: Eta/h and Qv/h in the CF/LP entropy form.

Plan: plans/entropy-bounds-limiter-plan.md; measurements: plans/entropy-bounds-relaxation-results.md.

The transport carries the specific entropy eta = Eta/h (and the vapour q_v = Qv/h) along with the flow, so it should not
create new extrema of them. For a density A = h phi with cell mean ratio phibar = Abar/hbar, the limited value is

    A_L = phibar h_L + theta (A - phibar h),    theta = 1 / (1 + N),    N = smooth max_j,+- n_d(a_j -+ D_j) / a_j,

where h_L is the positivity-limited depth, D = A - phibar h has zero cell mean, D_j are its Bernstein coefficients and
a_j = (phi_max - phibar) c_j(h_L) (or (phibar - phi_min) c_j(h_L)) is the room up to the bound. n_d of a_j - D_j is the smooth
VIOLATION of a bound, so theta is 1 up to O(d^2) in cells that satisfy their bounds. A_L keeps the cell mean of A, stays
within [phi_min h_L, phi_max h_L] on the whole cell, equals phi0 h_L for A = phi0 h (the lake at rest), and shifts with the
datum of phi.

Local bounds (LocalRatioBounds) come from the cell means at the start of the step: the extrema of phibar over the cells
within two facets, never overestimated. With ratio_bounds: relaxed (the default) they are widened by the local
curvature of phibar where its sign is the same within two facets, so smooth extrema are not clipped. That is not a strict
maximum principle: at jumps the means may overshoot by a few percent. ratio_bounds: strict has no widening.

The transport's bounds are step fields (dimswe.timestepping.StepFields): four levels of DG0 values, frozen over the
stages. RatioLimiter (the forcing term 'ratiolimiter') limits the state itself after the transport and returns the energy
that this mixing releases to the cell as heat.

The numeric functions take an ops argument like dimswe.positivity_limiter (UFL_OPS, NUMPY_OPS).
"""
import ufl

from .operators import ForcingBase
from .positivity_limiter import (FLOOR_FACTOR, UFL_OPS, check_positivity_limiter_entry, density_degree, exponent_for, make_bound,
                                 scaling_factor, smooth_bound, smooth_max, smooth_negative_part)

#: The densities limited by their ratio to h, in the entropy form.
RATIO_DENSITIES = ('Eta', 'Qv')
#: Floor of the power sums over the facets. The adjoints need the second derivative of the root, T^(1/p - 2), in range.
POWER_FLOOR = 1e-140
#: Factor of the curvature in the relaxed bounds (measured: 0.5 still clips smooth extrema, 1 does not).
RELAXATION = 1.0


# ---------------------------------------------------------------------------------------------
# Pointwise functions
# ---------------------------------------------------------------------------------------------

def smooth_positive_part(x, width, ops=UFL_OPS):
    """pos_d(x) = n_d(-x) > max(0, x)."""
    return smooth_negative_part(-x, width, ops)


def lower_positive_part(x, width, ops=UFL_OPS):
    """x^3 / (x^2 + d^2) for x > 0, else 0: twice differentiable, and never above max(0, x)."""
    return ops.select_positive(x, x * x * x / (x * x + width * width), 0.0 * x)


def lower_root(power_sum, count, exponent):
    """((P / M) + t)^(1/p) - t^(1/p), with P = sum_j v_j^p over M values: at most max_j v_j.

    At least max_j v_j / M^(1/p), up to the floor t = POWER_FLOOR.
    """
    return (power_sum / count + POWER_FLOOR)**(1.0 / exponent) - POWER_FLOOR**(1.0 / exponent)


def upper_root(power_sum, exponent):
    """(P + t)^(1/p) with P = sum_j v_j^p: at least max_j v_j, and at most M^(1/p) max_j v_j up to the floor."""
    return (power_sum + POWER_FLOOR)**(1.0 / exponent)


def capped(upper, cap, width, ops=UFL_OPS):
    """A smooth minimum of an upper bound and a number: at most both."""
    return upper - smooth_positive_part(upper - cap, width, ops)


def ratio_theta(ratio, deviations, depths, lower, upper, width, exponent, ops=UFL_OPS):
    """theta of the ratio limiter, from the cell's mean ratio and Bernstein coefficients.

    Args:
        ratio: the mean ratio phibar.
        deviations: the Bernstein coefficients D_j of A - phibar h.
        depths: the Bernstein coefficients c_j(h_L) >= 0 of the limited depth.
        lower, upper: the bounds. They are widened smoothly to contain phibar (a stage may move the mean out of them).
        width: the width d, in units of A.
        exponent: the exponent of the smooth max over the 2 M constraints.
    """
    upper = upper + smooth_positive_part(ratio - upper, width, ops)
    lower = lower - smooth_positive_part(lower - ratio, width, ops)
    floor = FLOOR_FACTOR * width
    violations = []
    for deviation, depth in zip(deviations, depths):
        for room, towards in (((upper - ratio) * depth, deviation), ((ratio - lower) * depth, -deviation)):
            violations.append(smooth_negative_part(room - towards, width, ops) / (room + floor))
    return 1.0 / (1.0 + smooth_max(violations, exponent, floor, ops=ops))


def safe_slope_ratio(ratio, ops=UFL_OPS):
    """The ratio itself from 1/2 up, and below it a twice differentiable continuation that decreases to 1/4.

    For the learned temperature over the analytic one, which a network can make zero or negative.
    """
    v = 4.0 * ops.select_positive(0.5 - ratio, ratio - 0.5, 0.0 * ratio)
    return ops.select_positive(ratio - 0.5, ratio, 0.25 + 0.25 * ops.exp(v - 0.5 * v * v))


def heat_increment(deficit, first, second, ops=UFL_OPS):
    """The c with c E' + c^2 E''/2 = deficit: the entropy per mass that returns an energy deficit to a cell.

    first must be positive. The root sqrt(1 + r), r = 2 E'' deficit / E'^2, is continued smoothly and positively below
    r = -1/2: only a learned energy that mixing increases strongly gets there, and the increment stays finite.
    """
    r = 2.0 * second * deficit / (first * first)
    w = ops.select_positive(-0.5 - r, r + 0.5, 0.0 * r)
    regular = ops.select_positive(r + 0.5, 1.0 + r, 0.5 + 0.0 * r)
    root = ops.select_positive(r + 0.5, ops.sqrt(regular), 0.5**0.5 * ops.exp(w - w * w))
    return 2.0 * deficit / (first * (1.0 + root))


# ---------------------------------------------------------------------------------------------
# Local bounds from neighbouring cell means, as step fields
# ---------------------------------------------------------------------------------------------

class FacetSums:
    """Sums over the facets of each cell, as right-hand sides of DG0 step fields.

    For a DG0 unknown P with (Phat, P) dx on the left, rhs(Phat, G) gives P_K = sum over the interior facets F of K of
    G(K, K'), with K' the cell across F and G a function of two restrictions.
    """

    def __init__(self, spaces):
        from firedrake import FacetArea, Function, FunctionSpace, TestFunction, assemble
        self.dS = spaces.dS
        self.area = FacetArea(spaces.mesh)
        space = FunctionSpace(spaces.mesh, 'DG', 0)
        self.volume = Function(space, name='cell_volume')
        self.volume.dat.data[:] = assemble(TestFunction(space) * spaces.dx).dat.data_ro
        # the number of neighbours; 1 for a cell without any, which then has zero sums
        count = assemble(self.rhs(TestFunction(space), lambda own, other: ufl.as_ufl(1.0)))
        self.neighbours = Function(space, name='neighbours')
        self.neighbours.dat.data[:] = (count.dat.data_ro / self.volume.dat.data_ro).round().clip(min=1.0)
        self.facets_per_cell = facet_count(spaces.mesh.ufl_cell())

    def rhs(self, hat, integrand):
        """The form over the interior facets of (hat V G)(+) + (hat V G)(-), divided by the facet's area."""
        total = 0
        for own, other in (('+', '-'), ('-', '+')):
            total = total + hat(own) * self.volume(own) * integrand(own, other)
        return total / ufl.avg(self.area) * self.dS

    def boundary_rhs(self, hat, integrand, measure):
        """The same for the natural boundary faces, with G(K) of the interior cell and the boundary data."""
        return hat * self.volume * integrand / self.area * measure


def facet_count(cell):
    """The number of facets of a UFL cell (a product of simplices)."""
    from .bernstein_basis import cell_simplex_factors
    return sum(2 if dim == 1 else dim + 1 for dim in cell_simplex_factors(cell))


class LocalRatioBounds:
    """The local bounds of the ratios phi = A/h, from the cell means of the state at the start of the step.

    With phibar the mean ratios and L = (mean of phibar over the facet neighbours) - phibar:

    - level 1: the excess e1 of the neighbours' phibar over the cell's own (up and down), and L;
    - level 2: the excess e2 of the neighbours' phibar + e1, which covers two facets; and for the relaxation, the smallest
      curvature -L (or L) among the cell and its neighbours;
    - level 3: the smallest curvature within two facets, r.

    Bounds: phibar + e2 + r and phibar - e2 - r. Each excess is a p-mean that never exceeds the true maximum
    (lower_root), so the strict bounds lie within the neighbours' range. A smooth max that overestimates it by 10% let the
    means overshoot by 1-2%, since the excess builds up over the steps. The lower bound of Qv is never negative.

    Args:
        sums: the FacetSums.
        names: the densities.
        config: the LimiterConfig (ratio_bounds, ratio_limits, width, bound_slack).
        suffix: appended to the names of the step fields.
        first_level: the level index of level 1.
    """

    def __init__(self, sums, names, config, suffix='', first_level=1):
        self.sums = sums
        self.names = list(names)
        self.config = config
        self.relaxed = config.ratio_bounds == 'relaxed'
        self.suffix = suffix
        self.first_level = first_level
        self.count = sums.facets_per_cell
        self.exponent = max(2, exponent_for(self.count, config.bound_slack))

    def _name(self, density, what):
        """The name of a step field of a density."""
        return density + '_' + what + self.suffix

    def levels(self):
        """The names of levels 1, 2 and (relaxed bounds) 3."""
        levels = [[self._name(d, w) for d in self.names for w in (('up1', 'down1') + (('laplacian',) if self.relaxed else ()))],
                  [self._name(d, w) for d in self.names for w in (('up2', 'down2') + (('curve_up1', 'curve_down1') if self.relaxed else ()))]]
        if self.relaxed:
            levels.append([self._name(d, w) for d in self.names for w in ('curve_up2', 'curve_down2')])
        return levels

    def expressions(self, level, ratios, x, hats, boundary=None):
        """{name: right-hand side} of a level.

        Args:
            level: the level's index among all step fields (first_level is level 1 here).
            ratios: {density: phibar, a DG0 expression}.
            x: the state dict with the step fields of the lower levels.
            hats: {name: test function}.
            boundary: optional (measure, {density: ratio of the boundary data}).
        """
        result = {}
        for density in self.names:
            build = (self._first, self._second, self._third)[level - self.first_level]
            result.update(build(density, ratios[density], x, hats, boundary))
        return result

    def _first(self, density, ratio, x, hats, boundary):
        """The power sums of the neighbours' excess, and the graph Laplacian."""
        d, p, sums = self.config.width_for(density), self.exponent, self.sums
        result = {}
        for what, sign in (('up1', 1.0), ('down1', -1.0)):
            name = self._name(density, what)
            result[name] = sums.rhs(hats[name], lambda own, other: lower_positive_part(sign * (ratio(other) - ratio(own)), d)**p)
            if boundary is not None:
                result[name] = result[name] + sums.boundary_rhs(
                    hats[name], lower_positive_part(sign * (boundary[1][density] - ratio), d)**p, boundary[0])
        if self.relaxed:
            name = self._name(density, 'laplacian')
            result[name] = sums.rhs(hats[name], lambda own, other: (ratio(other) - ratio(own)) / sums.neighbours(own))
        return result

    def _second(self, density, ratio, x, hats, boundary):
        """The power sums of the neighbours' (ratio + excess), and those of the curvature differences."""
        d, p, sums = self.config.width_for(density), self.exponent, self.sums
        result = {}
        for what, below, sign in (('up2', 'up1', 1.0), ('down2', 'down1', -1.0)):
            name = self._name(density, what)
            excess = lower_root(x[self._name(density, below)], self.count, p)
            result[name] = sums.rhs(hats[name], lambda own, other: lower_positive_part(
                sign * (ratio(other) - ratio(own)) + excess(other), d)**p)
            if boundary is not None:
                result[name] = result[name] + sums.boundary_rhs(
                    hats[name], lower_positive_part(sign * (boundary[1][density] - ratio), d)**p, boundary[0])
        if self.relaxed:
            for what, sign in (('curve_up1', -1.0), ('curve_down1', 1.0)):
                name = self._name(density, what)
                curvature = sign * x[self._name(density, 'laplacian')]
                result[name] = sums.rhs(hats[name], lambda own, other: smooth_positive_part(curvature(own) - curvature(other), d)**p)
        return result

    def _smallest(self, density, what, value, x):
        """value - (upper root of a power sum of differences): at most the smallest value among the neighbours."""
        return value - upper_root(x[self._name(density, what)], self.exponent)

    def _third(self, density, ratio, x, hats, boundary):
        """The power sums of the differences of the smallest curvatures of level 2."""
        d, p, sums = self.config.width_for(density), self.exponent, self.sums
        result = {}
        for what, below, sign in (('curve_up2', 'curve_up1', -1.0), ('curve_down2', 'curve_down1', 1.0)):
            name = self._name(density, what)
            smallest = self._smallest(density, below, sign * x[self._name(density, 'laplacian')], x)
            result[name] = sums.rhs(hats[name], lambda own, other: smooth_positive_part(smallest(own) - smallest(other), d)**p)
        return result

    def bounds(self, density, ratio, x):
        """(phi_min, phi_max) of a density as DG0 expressions of the step fields; ratio is phibar at the step start."""
        d, p = self.config.width_for(density), self.exponent
        widths = []
        for up, curve, sign in (('up2', 'curve_up', -1.0), ('down2', 'curve_down', 1.0)):
            excess = lower_root(x[self._name(density, up)], self.count, p)
            if self.relaxed:
                smallest = self._smallest(density, curve + '1', sign * x[self._name(density, 'laplacian')], x)
                smallest = self._smallest(density, curve + '2', smallest, x)
                excess = excess + RELAXATION * lower_positive_part(smallest, d)
            widths.append(excess)
        upper, lower = ratio + widths[0], ratio - widths[1]
        limits = self.config.ratio_limits.get(density)
        if limits is not None:
            upper = capped(upper, limits[1], d)
            lower = -capped(-lower, -limits[0], d)
        if density == 'Qv':
            lower = lower_positive_part(lower, d)
        return lower, upper


# ---------------------------------------------------------------------------------------------
# The limited values in the transport
# ---------------------------------------------------------------------------------------------

def bernstein_ratio_factors(depth_bound, density_bound, x, lower, upper, width, slack):
    """What the limited value is built from: (ratio, theta_h, theta, limited depths, deviations).

    The mean ratio phibar, the scaling factors of h and of the density, and the Bernstein coefficients of h_L and of
    D = A - phibar h. Arguments as for bernstein_ratio_limited. All of them are constant in a cell.
    """
    depths, values = depth_bound.values(x), density_bound.values(x)
    h_mean, mean = depth_bound.mean(x), density_bound.mean(x)
    ratio = mean / h_mean
    theta_h = scaling_factor(h_mean, smooth_bound(depths, depth_bound.width, depth_bound.exponent))
    limited_depths = [h_mean + theta_h * (c - h_mean) for c in depths]
    deviations = [a - ratio * c for a, c in zip(values, depths)]
    theta = ratio_theta(ratio, deviations, limited_depths, lower, upper, width, max(2, exponent_for(2 * len(values), slack)))
    return ratio, theta_h, theta, limited_depths, deviations


def bernstein_ratio_limited(name, depth_bound, density_bound, x, lower, upper, width, slack, depth_limited=True):
    """The limited value of a density from the Bernstein coefficients of h and of the density (aux or step fields).

    Args:
        name: the density.
        depth_bound, density_bound: the BernsteinBounds of h and of the density.
        x: the state dict, with the coefficients.
        lower, upper: the bounds of the ratio.
        width: the limiter's width.
        slack: bound_slack (the exponent of the smooth max).
        depth_limited: multiply by the limited depth h_L (the transport), or by h itself (the state). The room to the
            bounds uses the limited depth in both cases.
    """
    ratio, theta_h, theta, _, _ = bernstein_ratio_factors(depth_bound, density_bound, x, lower, upper, width, slack)
    h, h_mean = x['h'], depth_bound.mean(x)
    carrier = h_mean + theta_h * (h - h_mean) if depth_limited else h
    return ratio * carrier + theta * (x[name] - ratio * h)


class TransportRatioLimiter:
    """The ratio limiter inside the CF/LP bracket: aux variables of the stages, and the bounds as step fields.

    Args:
        spaces: the DeRhamComplex.
        variables: {name: FormVariable} of the limited densities (Eta, Qv).
        config: the LimiterConfig.
        depth_bound: the bracket's BernsteinBound of h.
    """

    def __init__(self, spaces, variables, config, depth_bound):
        self.config = config
        self.names = list(variables)
        self.dx = spaces.dx
        self.depth_bound = depth_bound
        # Bernstein coefficients of the stage values (aux variables, like those of h)
        self.density_bounds = {name: make_bound(spaces, density_degree(var.space(spaces)), name, config)
                               for name, var in variables.items()}
        self.local = LocalRatioBounds(FacetSums(spaces), self.names, config)

    def aux_bounds(self):
        """The BernsteinBounds whose aux variables the stages need besides those of h."""
        return self.density_bounds

    def step_field_levels(self):
        """Level 0: the cell means of h and the densities; then the levels of the local bounds."""
        return [[name + '_mean0' for name in ['h'] + self.names]] + self.local.levels()

    def _ratios(self, x):
        """{density: mean ratio at the start of the step}."""
        return {name: x[name + '_mean0'] / x['h_mean0'] for name in self.names}

    def step_field_expressions(self, level, x, hats, boundary=None):
        """{name: right-hand side} of a level (boundary: see LocalRatioBounds.expressions)."""
        if level == 0:
            return {name + '_mean0': hats[name + '_mean0'] * x[name] * self.dx for name in ['h'] + self.names}
        return self.local.expressions(level, self._ratios(x), x, hats, boundary)

    def limited(self, name, x):
        """A_L of a density, at the stage values and the step's bounds."""
        lower, upper = self.local.bounds(name, self._ratios(x)[name], x)
        return bernstein_ratio_limited(name, self.depth_bound, self.density_bounds[name], x, lower, upper,
                                       self.config.width_for(name), self.config.bound_slack)

    def activity(self, name, x):
        """(ratio, theta, excess) of a density, DG0 expressions for the diagnostics.

        excess is the largest amount by which a Bernstein coefficient of phibar h_L + D leaves the bounds, in units of the
        density. It is negative where all of them are within the bounds, and there theta is 1 up to O(d^2).
        """
        lower, upper = self.local.bounds(name, self._ratios(x)[name], x)
        ratio, _, theta, depths, deviations = bernstein_ratio_factors(
            self.depth_bound, self.density_bounds[name], x, lower, upper, self.config.width_for(name), self.config.bound_slack)
        excess = None
        for depth, deviation in zip(depths, deviations):
            for value in (deviation - (upper - ratio) * depth, -deviation - (ratio - lower) * depth):
                excess = value if excess is None else ufl.max_value(excess, value)
        return ratio, theta, excess


# ---------------------------------------------------------------------------------------------
# The limiter on the state
# ---------------------------------------------------------------------------------------------

class RatioLimiter(ForcingBase):
    """The forcing term 'ratiolimiter': limits Eta and Qv of the state after the transport, at constant energy.

    The transport sees the limited values, so nothing controls the structure of the state within a cell; at jumps its point
    values drift far from the bounds. This term replaces A by phibar h + theta (A - phibar h), with local bounds of
    the current state. That mixes phi within each cell. The energy per mass is convex in (eta, q_v), so mixing releases
    energy, which is returned as heat: Eta -> Eta + c h, with c constant in the cell. c solves E(c) = E_before by two
    second-order Newton steps, so the energy of every cell is kept to round-off for all but very strong jumps. The cell means
    of h and Qv are unchanged, and that of Eta grows by the entropy of mixing (where h varies within a cell, single cells
    may lose a very small amount).

    With a learned Hamiltonian the energy is the learned one, with the network's part on its own points. The network's
    weights get their gradient through this term as well (the step fields are part of the step map). The slope of a Newton
    step is the learned temperature. An untrained network can make it zero or negative; below half of the analytic one it is
    continued to a quarter of it (safe_slope_ratio), so the heat stays finite, but the energy is then not kept. The
    curvature is the analytic one, which only slows the convergence.

    Its LieSplit entry must be Euler with one substep, after the model's. All its intermediate values are step fields.

    Args:
        parameters: the cfg dict.
        spaces: the DeRhamComplex.
        variables: {name: FormVariable} of the ratio-limited densities, and 'h'.
        config: the LimiterConfig.
        hamiltonian: the entropy-form Hamiltonian (its thermodynamic energy), or None to leave the energy as it is.
    """
    name = 'ratiolimiter'

    def __init__(self, parameters, spaces, variables, config, hamiltonian=None):
        self.config = config
        self.names = [name for name in variables if name != 'h']
        self.dt = parameters.get('timestepping', {}).get('dt')
        self.hamiltonian = hamiltonian
        self.dx = spaces.dx
        self.density_bounds = {name: make_bound(spaces, density_degree(var.space(spaces)), name, config, suffix='_r')
                               for name, var in variables.items()}
        self.sums = FacetSums(spaces)
        self.local = LocalRatioBounds(self.sums, self.names, config, suffix='_r')

    def initialize(self, varexpr):
        """Nothing to initialize."""

    def set_timestep(self, dt):
        """Use the time step that is actually taken (dt_type: cfl)."""
        self.dt = dt

    def get_aux_vars_list(self):
        """No aux variables (the intermediate values are step fields)."""
        return []

    def get_spacelist(self):
        """No aux variables."""
        return []

    def compute_aux_expressions(self, xvars, t, coeff, xhats, expressions):
        """No aux variables."""

    def has_coeff(self):
        """No coefficients."""
        return False

    def get_coeff(self):
        """No coefficients."""
        return []

    def get_network_weights(self):
        """No networks."""
        return []

    # -- step fields ----------------------------------------------------------------------------

    def step_field_levels(self):
        """The Bernstein coefficients, the levels of the local bounds, and two levels of cell energies."""
        levels = [[name for bound in self.density_bounds.values() for name in bound.aux_names]] + self.local.levels()
        if self.hamiltonian is not None:
            levels += [['heat_' + what + str(k) for what in self._heat_quantities()] for k in (1, 2)]
        return levels

    def _ratios(self, x):
        """{density: mean ratio of the state}."""
        h_mean = self.density_bounds['h'].mean(x)
        return {name: self.density_bounds[name].mean(x) / h_mean for name in self.names}

    def step_field_expressions(self, level, x, t, coeff, hats):
        """{name: right-hand side} of a level."""
        nbounds = len(self.local.levels())
        if level == 0:
            result = {}
            for name, bound in self.density_bounds.items():
                for j, aux in enumerate(bound.names):
                    # the coefficient's equation reads hat c = rhs(hat), the step field's hat c V = ... : scale the hat by V
                    hat = hats[aux] * self.sums.volume
                    result[aux] = bound.coefficients.component_expressions(x[name], hat, ufl.as_ufl(0.0), j)[1]
            return result
        if level <= nbounds:
            return self.local.expressions(level, self._ratios(x), x, hats)
        return self._energy_expressions(level - nbounds, x, coeff, hats)

    def mixed(self, x):
        """{density: phibar h + theta (A - phibar h)}: the limited densities, before the heat."""
        ratios = self._ratios(x)
        result = {}
        for name in self.names:
            lower, upper = self.local.bounds(name, ratios[name], x)
            result[name] = bernstein_ratio_limited(name, self.density_bounds['h'], self.density_bounds[name], x, lower, upper,
                                                   self.config.width_for(name), self.config.bound_slack, depth_limited=False)
        return result

    def _is_learned(self):
        """True if the Hamiltonian's thermodynamic energy has a learned part."""
        return hasattr(self.hamiltonian, 'learned_density')

    def _heat_quantities(self):
        """The cell values of a Newton step; a learned energy adds its own slope to the analytic one."""
        return ('deficit', 'first', 'second') + (('learned_first',) if self._is_learned() else ())

    def _heat(self, x, steps):
        """The entropy per mass c returned to each cell, after a number of Newton steps."""
        total = 0
        for k in range(1, steps + 1):
            deficit, first, second = (x['heat_' + what + str(k)] for what in ('deficit', 'first', 'second'))
            if self._is_learned():
                first = first * safe_slope_ratio(x['heat_learned_first' + str(k)] / first)
            total = total + heat_increment(deficit, first, second)
        return total

    def _energies(self, state, coeff):
        """{'energy', 'first', 'second'[, 'learned_first']} at a state, each a list of (density, measure).

        The thermodynamic energy and its derivatives in c for Eta -> Eta + c h: varpi h theta on the model's measure, and the
        learned part on its points. first and second are always the analytic derivatives; learned_first is the learned energy's.
        """
        entropy, h, varpi, _, _, theta = self.hamiltonian._thermo_state(state, coeff)
        eta_theta = entropy.eta_theta(theta)
        result = {'energy': [(varpi * h * theta, self.dx)], 'first': [(varpi * h / eta_theta, self.dx)],
                  'second': [(-varpi * h * entropy.eta_thetatheta(theta) / eta_theta**3, self.dx)]}
        if self._is_learned():
            points = self.hamiltonian.point_space.measure
            # residual: the network corrects the analytic energy; mlp, icnn: it replaces it
            kept = self.hamiltonian.config.is_residual
            learned_slope = (self.hamiltonian.learned_derivatives(state, coeff)['B_Eta'] * h, points)
            result['learned_first'] = (result['first'] if kept else []) + [learned_slope]
            result['energy'] = (result['energy'] if kept else []) + [(self.hamiltonian.learned_density(state, coeff), points)]
        return result

    def _energy_expressions(self, k, x, coeff, hats):
        """The energy deficit of a cell after k - 1 Newton steps, and the derivatives of its energy."""
        state = {**x, **self.mixed(x)}
        if k > 1:
            state['Eta'] = state['Eta'] + self._heat(x, k - 1) * x['h']
        before, values = self._energies(x, coeff)['energy'], self._energies(state, coeff)
        values['deficit'] = [(old - new, measure) for (old, measure), (new, _) in zip(before, values['energy'])]
        result = {}
        for what in self._heat_quantities():
            name = 'heat_' + what + str(k)
            result[name] = sum(hats[name] * density * measure for density, measure in values[what])
        return result

    def rhs(self, xvars, t, coeff, xhats):
        """-sum (Ahat, (A_new - A) / dt) dx, so that one Euler step gives A_new."""
        if not self.dt:
            raise ValueError('the ratiolimiter term needs timestepping.dt')
        new = self.mixed(xvars)
        if self.hamiltonian is not None:
            new['Eta'] = new['Eta'] + self._heat(xvars, 2) * xvars['h']
        expr = 0
        for name, value in new.items():
            expr = expr - ufl.inner(xhats[name], (value - xvars[name]) / float(self.dt)) * self.dx
        return expr

    def linear_rhs(self, const_state, xvars, xhats):
        """Not implemented (as for the other forcing terms)."""
        raise NotImplementedError('ratiolimiter has no linear_rhs')

    def setup_report(self):
        """One line for the setup log."""
        heat = 'the released energy returned as heat' if self.hamiltonian is not None else 'the released energy not returned'
        return ['ratiolimiter: ' + ', '.join(self.names) + ' of the state, ' + heat]


def check_ratio_limiter_config(config):
    """Raise for limiter settings the ratio limiter does not support."""
    prefix = 'spatial-discretization.positivity_limiter.'
    if config.bound != 'bernstein' or config.kind != 'smooth':
        raise ValueError(prefix + 'ratio_bounds: the bounds of Eta/h and Qv/h need bound: bernstein and kind: smooth; '
                         'set ratio_bounds: none for the other choices')


def check_ratio_limiter_entry(parameters):
    """Raise unless 'ratiolimiter' has its own LieSplit entry, Euler with one substep."""
    check_positivity_limiter_entry(parameters, 'ratiolimiter')
