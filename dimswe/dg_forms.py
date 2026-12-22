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

Upwind switch: every upwinded trace is ((1 + alpha) a^+ + (1 - alpha) a^-) / 2 with an upwind weight
alpha = alpha_s s(v . n). The switch s is sign (the classical, non-differentiable upwinding) or a
smooth approximation of it (UpwindSwitch: tanh(x / delta) or x / sqrt(x^2 + delta^2), with a fixed
velocity scale delta), which makes the discrete operators differentiable where v . n changes sign
or vanishes. Mass and energy conservation hold for any alpha; the dissipation alpha (v . n) [a]^2
stays non-negative, and is weaker only where abs(v . n) < delta. The functions below take either a
plain number alpha_s (sign switch, as before) or an UpwindSwitch.
"""
from dataclasses import dataclass
from typing import Any, Optional

from firedrake import dot, inner, max_value, min_value, sign, sqrt, tanh
from ufl import as_ufl

from .differential_forms import boundary_pairing, codifferential, exterior_derivative
from .nondimensional import is_nondimensional


def normal_component(w, n):
    """w . n, for a vector w or (in 1D) a scalar w, with n the FacetNormal (shape (1,) in 1D)."""
    w = as_ufl(w)
    if len(w.ufl_shape) == 0:
        return w * n[0]
    return dot(w, n)


# Allowed values of spatial-discretization.upwind_switch, and the default velocity scale delta of
# the smooth switches (spatial-discretization.upwind_width). delta is dimensional: it is compared
# with the normal velocity v . n, in the units of the model.
UPWIND_SWITCHES = ('tanh', 'algebraic', 'sign')
DEFAULT_UPWIND_SWITCH = 'tanh'
DEFAULT_UPWIND_WIDTH = 1e-2
#: the default of the nondimensional shallow-water models, in units of the gravity-wave speed (dimswe.nondimensional);
#: the double vortex's 1e-2 m/s is 1.2e-4
NONDIMENSIONAL_UPWIND_WIDTH = 1e-4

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
        kind: 'tanh' (s(x) = tanh(x / width)), 'algebraic' (s(x) = x / sqrt(x^2 + width^2)) or
            'sign' (s(x) = sign(x), not differentiable at x = 0).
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

    def switch(self, un):
        """s(un) for the normal velocity un (a UFL expression)."""
        if self.kind == 'sign':
            return sign(un)
        delta = float(self.width)
        if self.kind == 'tanh':
            # clamped so the UFL derivative stays finite (see TANH_CLAMP); the values are unchanged
            return tanh(max_value(min_value(un / delta, TANH_CLAMP), -TANH_CLAMP))
        return un / sqrt(un * un + delta * delta)

    def weight(self, un):
        """alpha = alpha_s s(un); exactly 0 (a centred trace, no switch in the kernels) for alpha_s = 0."""
        if isinstance(self.alpha_s, (int, float)) and self.alpha_s == 0:
            return 0.0
        return self.alpha_s * self.switch(un)


def shallow_water_upwind_switch(parameters):
    """The UpwindSwitch of a shallow-water cfg, with the default width of its form (dimensional or not).

    Args:
        parameters: the full cfg dict.
    """
    default_width = NONDIMENSIONAL_UPWIND_WIDTH if is_nondimensional(parameters) else DEFAULT_UPWIND_WIDTH
    return UpwindSwitch.from_parameters(parameters['spatial-discretization'], default_width)


def upwind_alpha(alpha_s, un):
    """Upwind weight for the normal velocity un: alpha_s may be an UpwindSwitch or a number (sign switch)."""
    if isinstance(alpha_s, UpwindSwitch):
        return alpha_s.weight(un)
    return alpha_s * sign(un)


def upwind_weight(v, n, alpha_s):
    """alpha = alpha_s s(v^+ . n^+): +alpha_s where v flows from + to -, -alpha_s the other way.

    v is the velocity that decides the upwind side; alpha_s = 1 is full upwinding and 0 is centred.
    alpha_s is a number (s = sign; sign(0) = 0, so the trace is centred where v . n vanishes) or an
    UpwindSwitch (sign or a smooth switch, see the module doc).
    """
    return upwind_alpha(alpha_s, normal_component(v('+'), n('+')))


def upwind_trace(a, v, n, alpha_s):
    """Upwind facet value a~ = ((1 + alpha) a^+ + (1 - alpha) a^-) / 2 with alpha = upwind_weight.

    For alpha_s = 1 (sign switch) this is the value on the side the velocity v comes from; for
    alpha_s = 0 it is the average. alpha_s may be a number or an UpwindSwitch. a may be a scalar,
    vector or tensor expression.
    """
    alpha = upwind_weight(v, n, alpha_s)
    return 0.5 * ((1. + alpha) * a('+') + (1. - alpha) * a('-'))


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
