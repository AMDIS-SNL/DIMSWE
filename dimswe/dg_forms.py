"""Cellwise (broken) weak forms of the exterior derivative and codifferential, with upwinded traces.

These are the building blocks of the weak Lie derivatives in dimswe.transport_operators and of the
upwinded vorticity term of the curl-form bracket (TODO-diff-forms §1.3). They work on the form
proxies of dimswe.differential_forms, for every dimension and complex, through boundary_pairing.

For a j-form w that is discontinuous across facets, the cellwise identity
(d w, z)_K = (w, delta z)_K + int_{dK} B_j(w, z) ds, summed over cells, gives::

    sum_K (d w, z)_K = sum_K (w, delta z)_K + sum_F sum_{+-} int_F B_j(w^{+-}, z^{+-}) dS

with the outward normal n^{+-} of each side. Replacing the two-valued trace w^{+-} by a single
facet value w~ (for example the upwind trace) gives the weak exterior derivative of
cellwise_weak_d. The codifferential version (cellwise_weak_codifferential) follows from
(delta z, phi)_K = (z, d phi)_K - int_{dK} B_{j-1}(phi, z) ds.

Exterior facets of non-periodic meshes (natural boundary conditions, TODO-diff-forms §1.6) use the
same pairing on one side only, with the outward normal n, and with the trace taken between the
interior value and an exterior value from the boundary data (exterior_upwind_trace,
exterior_facet_pairing, BoundaryTrace). On extruded meshes the interior-facet measure must be
dS_h + dS_v; callers pass the measures they want.

Smooth local Lax-Friedrichs flux ('llf', plans/dg-positivity-limiter-plan.md 2.5): for densities whose
trace only enters through their flux, the facet flux u_n {a} + lambda (a^+ - a^-) / 2 with
lambda = sqrt(u_n^2 + delta^2) >= abs(u_n) is monotone and smooth (llf_facet_flux, exterior_llf_flux).
It is not a trace weight (it would be alpha = lambda / u_n), so 'llf' cannot be used where a trace is
needed (UpwindSwitch.switch and weight raise for it).

Upwind switch: every upwinded trace is ((1 + alpha) a^+ + (1 - alpha) a^-) / 2 with an upwind weight
alpha = alpha_s s(v . n). The switch s is sign (the classical, non-differentiable upwinding) or a
smooth approximation of it (UpwindSwitch: tanh(x / delta) or x / sqrt(x^2 + delta^2), with a fixed
velocity scale delta), which makes the discrete operators differentiable where v . n changes sign
or vanishes. Mass and energy conservation hold for any alpha; the dissipation alpha (v . n) [a]^2
stays non-negative, and is weaker only where abs(v . n) < delta. The functions below take either a
plain number alpha_s (sign switch, as before) or an UpwindSwitch.

Immersed surfaces: the tangent planes of two neighbouring cells differ, so their outward normals are not
opposite, n^- != -n^+. A single facet vector w then gives two cells fluxes w . n^+ and w . n^- that do not
cancel, unless it is built for that. facet_velocity and facet_normal_vector are: their products with n^+
and n^- are exactly opposite. On flat meshes they are avg(w) and n^+.
"""
from dataclasses import dataclass, replace
from typing import Any, Optional

from firedrake import FacetNormal, dot, inner, max_value, min_value, sign, sqrt, tanh
from ufl import as_ufl, avg

from .differential_forms import boundary_pairing, codifferential, exterior_derivative, immersed_domain, interior_product


def normal_component(w, n):
    """w . n, for a vector w or (in 1D) a scalar w, with n the FacetNormal (shape (1,) in 1D)."""
    w = as_ufl(w)
    if len(w.ufl_shape) == 0:
        return w * n[0]
    return dot(w, n)


def facet_normal_vector(n):
    """The single-valued unit flux direction on interior facets, oriented from the '+' to the '-' side.

    n^+ on a flat mesh. On an immersed surface m = (n^+ - n^-) / (1 - n^+ . n^-), for which m . n^+ = 1 and
    m . n^- = -1 exactly, so a flux along m takes from one cell what it gives to the other (n^+ . n^- is only
    close to -1 there). m reduces to n^+ for n^- = -n^+.

    Args:
        n: the FacetNormal.
    """
    if immersed_domain(n) is None:
        return n('+')
    return (n('+') - n('-')) / (1. - dot(n('+'), n('-')))


def facet_velocity(w):
    """The single-valued facet value of a velocity-like field w for the flux between two cells.

    avg(w) on a flat mesh. On an immersed surface it is w_n m + avg(w - (w . n) n), with the normal flux
    w_n = (w^+ . n^+ - w^- . n^-) / 2, which both sides share for w in H(div), the direction m of facet_normal_vector, and
    the part of w along the facet. Its fluxes through n^+ and n^- are exactly w_n and -w_n. (avg(w) gives
    opposite fluxes too for w in H(div), but smaller ones: w_n (1 - n^+ . n^-) / 2, which is not the flux of w.)
    It is linear in w, so a bracket that uses it in the transport and the diamond terms stays antisymmetric.

    Args:
        w: a two-valued field: a vector, or a scalar in 1D.
    """
    domain = immersed_domain(w)
    if domain is None:
        return avg(w)
    n = FacetNormal(domain)
    flux = 0.5 * (dot(w('+'), n('+')) - dot(w('-'), n('-')))
    return flux * facet_normal_vector(n) + avg(w - dot(w, n) * n)


def continuous_normal_velocity(v, n):
    """The normal velocity on interior facets, oriented from '+' to '-', of a continuous velocity (H1).

    v . n^+ on a flat mesh. On an immersed surface it is v . (n^+ - n^-) / 2, the normal flux of facet_velocity: the two cells
    have different tangent planes, so v . n^+ and -v . n^- differ, and a flux built from both would not conserve mass.

    Args:
        v: the velocity, a vector expression that both cells share.
        n: FacetNormal.
    """
    if immersed_domain(v) is None:
        return normal_component(v('+'), n('+'))
    return 0.5 * dot(v('+'), n('+') - n('-'))


# Allowed values of spatial-discretization.upwind_switch, and the default velocity scale delta of
# the smooth switches (spatial-discretization.upwind_width). delta is a velocity: it is compared
# with the normal velocity v . n, in the units of the model.
UPWIND_SWITCHES = ('tanh', 'algebraic', 'sign', 'llf')
DEFAULT_UPWIND_SWITCH = 'tanh'
DEFAULT_UPWIND_WIDTH = 1e-2
#: the default of the shallow-water models, in units of the gravity-wave speed (dimswe.nondimensional)
SHALLOW_WATER_UPWIND_WIDTH = 1e-4

# The tanh switch's argument v . n / delta is clamped to [-TANH_CLAMP, TANH_CLAMP]. In double precision
# tanh(x) is exactly +-1 for |x| > 19.1, so the switch is bit-identical. But UFL differentiates tanh as
# sech(x)**2 with sech(x) = 2 cosh(x) / (cosh(2x) + 1), which is 0 for 355 < |x| < 710 and inf/inf = NaN
# beyond: with delta = 1e-2 every facet with |v . n| > 7.1 made the adjoint and HVP NaN (found by the
# TSWE ic-params Taylor tests, TODO-thermal-sw-initial-conditions.md Phase 3). Clamped, the derivative
# is the exact one inside the clamp (cosh(60) ~ 6e25 is finite) and 0 outside, where the true value,
# about 4 exp(-2|x|) < 1e-25, is below round-off.
TANH_CLAMP = 30.0


@dataclass(frozen=True)
class UpwindSwitch:
    """Upwind weight alpha = alpha_s s(v . n) with a sign or smooth switch s.

    Attributes:
        alpha_s: upwinding strength (1 = full upwinding, 0 = centred).
        kind: 'tanh' (s(x) = tanh(x / width)), 'algebraic' (s(x) = x / sqrt(x^2 + width^2)),
            'sign' (s(x) = sign(x), not differentiable at x = 0), or 'llf' (the smooth local
            Lax-Friedrichs flux of densities, with lambda = sqrt(x^2 + width^2); flux form only, see
            llf_facet_flux).
        width: the velocity scale delta of the smooth switches (> 0; unused for 'sign'). For
            abs(v . n) >> delta the smooth switches equal sign up to exponentially (tanh) or
            algebraically small terms.
    """
    alpha_s: float
    kind: str = DEFAULT_UPWIND_SWITCH
    width: float = DEFAULT_UPWIND_WIDTH

    def __post_init__(self):
        """Validate the switch kind and width."""
        if self.kind not in UPWIND_SWITCHES:
            raise ValueError("spatial-discretization.upwind_switch must be one of " + str(list(UPWIND_SWITCHES))
                             + ", got " + repr(self.kind))
        if self.kind != 'sign':
            width = self.width
            if isinstance(width, bool) or not isinstance(width, (int, float)) or not width > 0:
                raise ValueError("spatial-discretization.upwind_width must be a positive number, got " + repr(width))

    @classmethod
    def from_parameters(cls, disc, default_width=DEFAULT_UPWIND_WIDTH):
        """The switch of a spatial-discretization cfg section (alpha_s, upwind_switch, upwind_width).

        Args:
            disc: the section.
            default_width: the width when the section has none, in the model's velocity unit.
        """
        kind = disc.get('upwind_switch', DEFAULT_UPWIND_SWITCH) or DEFAULT_UPWIND_SWITCH
        width = disc.get('upwind_width')
        if width is None:
            width = default_width
        return cls(disc['alpha_s'], kind, width)

    @property
    def is_flux_form(self):
        """True for 'llf', which defines a facet flux rather than a trace weight."""
        return self.kind == 'llf'

    def _require_trace_form(self):
        """Raise for 'llf': it has no trace weight, only a facet flux (llf_facet_flux)."""
        if self.is_flux_form:
            raise ValueError("upwind switch 'llf' is a facet flux for densities and has no trace weight; it "
                             "cannot be used for lower-degree forms, the momentum or the diamond terms")

    def switch(self, un):
        """s(un) for the normal velocity un (a UFL expression)."""
        self._require_trace_form()
        if self.kind == 'sign':
            return sign(un)
        delta = float(self.width)
        if self.kind == 'tanh':
            # clamped so the UFL derivative stays finite (see TANH_CLAMP); the values are unchanged
            return tanh(max_value(min_value(un / delta, TANH_CLAMP), -TANH_CLAMP))
        return un / sqrt(un * un + delta * delta)

    def weight(self, un):
        """alpha = alpha_s s(un); exactly 0 (a centred trace, no switch in the kernels) for alpha_s = 0."""
        self._require_trace_form()
        if isinstance(self.alpha_s, (int, float)) and self.alpha_s == 0:
            return 0.0
        return self.alpha_s * self.switch(un)


def shallow_water_upwind_switch(parameters, weight='alpha_s'):
    """The UpwindSwitch of a shallow-water cfg, with the default width of these models.

    Args:
        parameters: the full cfg dict.
        weight: the key of the upwinding strength. ``alpha_density`` (the advected quantities) and
            ``alpha_velocity`` (the velocity in the vorticity term of CF and in the momentum of LP) default to ``alpha_s``,
            and so does ``alpha_m`` (the momentum of LP as a whole). The caller handles ``alpha_depth`` (the depth of CF in variance
            form), whose default is ``alpha_density``.
    """
    switch = UpwindSwitch.from_parameters(parameters['spatial-discretization'], SHALLOW_WATER_UPWIND_WIDTH)
    value = parameters['spatial-discretization'].get(weight)
    if value is None or weight == 'alpha_s':
        return switch
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ValueError("spatial-discretization." + weight + " must be a number between 0 (central) and 1 (upwind), got " + repr(value))
    return replace(switch, alpha_s=float(value))


def upwind_alpha(alpha_s, un):
    """Upwind weight for the normal velocity un: alpha_s may be an UpwindSwitch or a number (sign switch)."""
    if isinstance(alpha_s, UpwindSwitch):
        return alpha_s.weight(un)
    return alpha_s * sign(un)


def upwind_weight(v, n, alpha_s, facet_normal_velocity=None):
    """alpha = alpha_s s(v^+ . n^+): +alpha_s where v flows from + to -, -alpha_s the other way.

    v is the velocity that decides the upwind side; alpha_s = 1 is full upwinding and 0 is centred.
    alpha_s is a number (s = sign; sign(0) = 0, so the trace is centred where v . n vanishes) or an
    UpwindSwitch (sign or a smooth switch, see the module doc).

    facet_normal_velocity, if given, is the single-valued normal velocity on the facet (oriented with
    n^+) that decides the upwind side instead of v^+ . n^+; for example avg(u) . n^+ for a DG velocity,
    so that the upwind decision and the flux use the same velocity (plan section 3.3). v is then not used.
    """
    un = normal_component(v('+'), n('+')) if facet_normal_velocity is None else facet_normal_velocity
    return upwind_alpha(alpha_s, un)


def upwind_trace(a, v, n, alpha_s, facet_normal_velocity=None):
    """Upwind facet value a~ = ((1 + alpha) a^+ + (1 - alpha) a^-) / 2 with alpha = upwind_weight.

    For alpha_s = 1 (sign switch) this is the value on the side the velocity v comes from; for
    alpha_s = 0 it is the average. alpha_s may be a number or an UpwindSwitch. a may be a scalar,
    vector or tensor expression. facet_normal_velocity: see upwind_weight.
    """
    alpha = upwind_weight(v, n, alpha_s, facet_normal_velocity)
    return 0.5 * ((1. + alpha) * a('+') + (1. - alpha) * a('-'))


def product_trace(a, scale, alpha_scale, alpha_ratio):
    """Facet value of a = scale (a / scale) with separate upwind weights for scale and for the ratio r = a / scale.

    {a} + (alpha_scale {r} [scale] + alpha_ratio {scale} [r]) / 2, with [x] = x^+ - x^-. Since [a] = {r} [scale] +
    {scale} [r] exactly, equal weights give the upwind trace of a, and a constant r gives r times the trace of scale
    for any weights. The Lie-Poisson momentum m = rho u uses it (scale = rho), so that uniform velocities stay uniform.

    Args:
        a: the two-valued field (scalar or vector); scale: a positive scalar field.
        alpha_scale, alpha_ratio: the weights (upwind_weight).
    """
    ratio = a / scale
    return (0.5 * (a('+') + a('-')) + 0.25 * alpha_scale * (scale('+') - scale('-')) * (ratio('+') + ratio('-'))
            + 0.25 * alpha_ratio * (scale('+') + scale('-')) * (ratio('+') - ratio('-')))


def exterior_product_trace(a, a_exterior, scale, scale_exterior, alpha_scale, alpha_ratio):
    """Boundary counterpart of product_trace: the interior value is the '+' side, the data the '-' side."""
    ratio, ratio_exterior = a / scale, a_exterior / scale_exterior
    return (0.5 * (a + a_exterior) + 0.25 * alpha_scale * (scale - scale_exterior) * (ratio + ratio_exterior)
            + 0.25 * alpha_ratio * (scale + scale_exterior) * (ratio - ratio_exterior))


def llf_speed(un, width):
    """The LLF dissipation speed lambda = sqrt(un^2 + width^2) >= abs(un) (smooth in un)."""
    return sqrt(un * un + width * width)


def llf_facet_flux(a, u_facet, n, width, dim, complex, facet_normal_velocity=None):
    """The smooth local Lax-Friedrichs facet value of the flux i_u a of a density a (degree dim).

    i_{u_f}({a}) + i_{n^+}(lambda (a^+ - a^-) / 2), so that its pairing with n^+ is
    u_n {a} + lambda (a^+ - a^-) / 2 with u_n = u_f . n^+ and lambda = sqrt(u_n^2 + width^2).
    (On immersed surfaces facet_normal_vector takes the place of n^+ in i_{n^+}, so that the mass is conserved.)
    Built with interior_product, which is linear in both slots, so it is the facet value of the same
    (dim - 1)-form proxy as the trace-based flux in every complex. It is single valued, monotone
    (lambda >= abs(u_n)) and smooth in u_n, and it equals upwinding up to a relative width^2 / (2 abs(u_n)).

    Args:
        a: the density (DG top form) whose flux is built.
        u_facet: the single-valued facet velocity (for example facet_velocity(u) or facet_velocity(F) / avg(rho)).
        n: the FacetNormal; width: the velocity scale delta of lambda.
        dim, complex: the dimension and the complex of the density's form type.
        facet_normal_velocity: u_n if already available (else u_facet . n^+).
    """
    un = normal_component(u_facet, n('+')) if facet_normal_velocity is None else facet_normal_velocity
    lam = llf_speed(un, width)
    central = interior_product(u_facet, 0.5 * (a('+') + a('-')), dim, dim, complex)
    dissipation = interior_product(facet_normal_vector(n), 0.5 * lam * (a('+') - a('-')), dim, dim, complex)
    return central + dissipation


def exterior_llf_flux(a, a_exterior, u_boundary, n, width, dim, complex):
    """The LLF boundary value of the flux of a density a on exterior facets (n the outward normal).

    Its pairing with n is u_n (a + a_ext) / 2 + lambda (a - a_ext) / 2: the interior value on outflow
    (u_n >> width), the exterior data on inflow. With a_exterior None (no data, free outflow) the
    flux is i_u a. Positivity needs a_exterior >= 0.
    """
    if a_exterior is None:
        return interior_product(u_boundary, a, dim, dim, complex)
    un = normal_component(u_boundary, n)
    lam = llf_speed(un, width)
    central = interior_product(u_boundary, 0.5 * (a + a_exterior), dim, dim, complex)
    dissipation = interior_product(n, 0.5 * lam * (a - a_exterior), dim, dim, complex)
    return central + dissipation


def consistent_facet_flux(a, depth, depth_trace, u_facet, n, width, dim, complex, facet_normal_velocity=None):
    """Facet value of the flux i_u a of a tracer density a, consistent with the depth: depth_trace times the LLF flux of a / depth.

    Its pairing with n^+ is h~ (u_n {r} + lambda [r] / 2) with r = a / h and h~ the facet value of the depth in the depth's
    own flux h~ u_n. So a constant ratio c gives exactly c times the flux of the depth, for any h~ (any upwinding weight
    of the depth). The flux is monotone in r since h~ > 0 for a positive depth, so non-negative ratios keep the cell means
    non-negative under a CFL condition: that of llf_facet_flux times h~ / h on the outflow side, which is 1 for a fully
    upwinded depth.

    Args:
        a: the transported tracer density; depth: the transported depth (positive).
        depth_trace: the facet value h~ of the depth.
        u_facet, n, width, dim, complex, facet_normal_velocity: see llf_facet_flux.
    """
    return depth_trace * llf_facet_flux(a / depth, u_facet, n, width, dim, complex, facet_normal_velocity)


def exterior_consistent_flux(a, depth, a_exterior, depth_exterior, u_boundary, n, depth_switch, width, dim, complex):
    """Boundary counterpart of consistent_facet_flux: the boundary value of the depth times the LLF boundary flux of the ratio.

    Args:
        a, depth: the interior values.
        a_exterior, depth_exterior: the boundary data (positive depth), or None twice: free outflow, the flux i_u a.
        u_boundary: the boundary velocity; n: the outward normal.
        depth_switch: the UpwindSwitch of the depth's boundary trace; width: that of the LLF flux.
        dim, complex: see llf_facet_flux.
    """
    if a_exterior is None:
        return interior_product(u_boundary, a, dim, dim, complex)
    depth_trace = exterior_upwind_trace(depth, depth_exterior, u_boundary, n, depth_switch)
    return depth_trace * exterior_llf_flux(a / depth, a_exterior / depth_exterior, u_boundary, n, width, dim, complex)


def facet_pairing(w_trace, z, j, dim, complex, n):
    """Interior-facet integrand sum_{+-} B_j(w~, z^{+-}) with the normals n^{+-} (multiply by dS).

    w_trace is a single-valued j-form proxy on the facet (already restricted or upwinded), z a
    two-valued (j+1)-form proxy. This is the facet part of the cellwise integration by parts of
    (d w, z) (see the module docstring).
    """
    return (boundary_pairing(w_trace, z('+'), j, dim, complex, n('+'))
            + boundary_pairing(w_trace, z('-'), j, dim, complex, n('-')))


def cellwise_weak_d(w, w_trace, z, j, dim, complex, n, dx, dS, skip_cell_term=False):
    """Weak exterior derivative sum_K (w, delta z)_K + sum_F sum_{+-} B_j(w~, z^{+-}) of a j-form w.

    This is (d w, z) with the cellwise derivative of w and its facet trace replaced by w_trace, for
    a (j+1)-form proxy z (typically a test function). With w_trace = w('+') for a w that is
    continuous across facets (and a periodic mesh), it equals int (d w, z) dx exactly.

    Args:
        w: the j-form proxy in cell interiors.
        w_trace: its single-valued facet value (for example upwind_trace(...)).
        z: the (j+1)-form proxy it is paired with.
        j, dim, complex: degree of w, dimension and 2D complex.
        n: FacetNormal.
        dx, dS: cell and interior-facet measures.
        skip_cell_term: leave out (w, delta z)_K, for z that is piecewise constant (delta z = 0).

    Returns:
        A UFL form.
    """
    form = facet_pairing(w_trace, z, j, dim, complex, n) * dS
    if not skip_cell_term:
        form = form + inner(w, codifferential(z, j + 1, dim, complex)) * dx
    return form


def cellwise_weak_codifferential(z, z_trace, phi, j, dim, complex, n, dx, dS, skip_cell_term=False):
    """Weak codifferential sum_K (z, d phi)_K - sum_F sum_{+-} B_{j-1}(phi^{+-}, z~) of a j-form z.

    This is (delta z, phi) with the cellwise derivative and the facet trace of z replaced by
    z_trace, for a (j-1)-form proxy phi. With z_trace = z('+') for a z that is continuous across
    facets (and a periodic mesh), it equals int (delta z, phi) dx exactly.

    The upwinded vorticity term of the curl-form bracket is of this form: in 2D (curl-div),
    int curl2D(v) phi = -(delta_1 v, phi), whose facet part is the hand-written
    phi^{+-} cross2d(n^{+-}, v~) term of the current bracket (TODO-diff-forms §1.3).

    Args:
        z: the j-form proxy in cell interiors (j >= 1).
        z_trace: its single-valued facet value.
        phi: the (j-1)-form proxy it is paired with.
        j, dim, complex: degree of z, dimension and 2D complex.
        n: FacetNormal.
        dx, dS: cell and interior-facet measures.
        skip_cell_term: leave out (z, d phi)_K, for phi that is piecewise constant (d phi = 0).

    Returns:
        A UFL form.
    """
    if j < 1:
        raise ValueError("the codifferential needs a form of degree >= 1, got " + str(j))
    facet = (boundary_pairing(phi('+'), z_trace, j - 1, dim, complex, n('+'))
             + boundary_pairing(phi('-'), z_trace, j - 1, dim, complex, n('-')))
    form = -facet * dS
    if not skip_cell_term:
        form = form + inner(z, exterior_derivative(phi, j - 1, dim, complex)) * dx
    return form


# ---------------------------------------------------------------------------------------------
# Exterior facets (natural boundary conditions, TODO-diff-forms §1.6)
# ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class BoundaryTrace:
    """Exterior-facet data of one transported quantity for the weak transport terms.

    Attributes:
        measure: facet measure of the natural boundary faces (a UFL measure or a sum of them,
            for example ds(1) + ds(2) or ds_v + ds_t + ds_b).
        velocity: transport velocity on the boundary; its normal component carries the flux and
            decides the upwind side (the exterior value is used on inflow facets).
        exterior: exterior value of the transported quantity (from the boundary data), or None to
            use the interior value (free outflow / extrapolation).
    """
    measure: Any
    velocity: Any
    exterior: Optional[Any] = None


def exterior_upwind_trace(a, a_exterior, v, n, alpha_s):
    """Boundary value of a: ((1 + alpha) a + (1 - alpha) a_ext) / 2, alpha = alpha_s s(v . n).

    a is the interior value (exterior facets have one side), a_exterior the boundary data (None:
    the interior value itself) and n the outward normal. For alpha_s = 1 (sign switch) this is a on
    outflow facets (v . n > 0) and a_ext on inflow facets. alpha_s may be a number (sign switch) or
    an UpwindSwitch.
    """
    if a_exterior is None:
        return a
    alpha = upwind_alpha(alpha_s, normal_component(v, n))
    return 0.5 * ((1. + alpha) * a + (1. - alpha) * a_exterior)


def exterior_facet_pairing(w_trace, z, j, dim, complex, n):
    """Exterior-facet integrand B_j(w~, z) with the outward normal n (multiply by the boundary measure).

    The one-sided counterpart of facet_pairing: the boundary part of the cellwise integration by
    parts of (d w, z), with the trace of the j-form w replaced by w_trace.
    """
    return boundary_pairing(w_trace, z, j, dim, complex, n)
