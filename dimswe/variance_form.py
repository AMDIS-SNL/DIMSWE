"""Variance form of the density transport of the curl-form (CF) bracket (plans/pv-and-variance-transport-plan.md, section 2).

With ``spatial-discretization.variance_form: true`` the depth h is transported by a mass flux, and every other density a (S,
tracers, water) by that same flux times its ratio b to the depth. The form controls the variance (h b, b) / 2: upwinding can
only reduce it, and without upwinding it is conserved. So the buoyancy can be upwinded while the depth is centred
(``alpha_depth: 0``), as the common mass flux of h and the potential vorticity needs (dimswe.pv_stabilization).

**The ratio** b, in the space of a, solves (phi, h b) = (phi, a) for all phi. For a = c h it is the constant c, exactly.

**The mass flux** is w in the cells and w_n on the facets (oriented from '+' to '-'), with w = F for the transport of the state:

    (phi, dh/dt) = M(w; phi) = sum_K (w, grad phi)_K - sum_F (w_n, [phi]),    [x] = x^+ - x^-,  {x} = (x^+ + x^-) / 2

**The transport of a**, with b^ the upwinded facet value of b:

    (phi, da/dt) = sum_K [(b w, grad phi)_K - (phi, w . grad b)_K] / 2 + (phi b, dh/dt) / 2
                   - sum_F (w_n, b^ [phi] - {b} [phi] / 2 - {phi} [b] / 2)

It is the average of the conservative and the advective form. The momentum equation gets the same terms with the momentum test
function in w and the functional derivative B_a for phi. There (B_a b, dh/dt) becomes M(w; Y), with Y = P(b B_a) the projection
into the space of h. The properties hold with any quadrature rule and on curved cells:

- **Variance:** phi = b gives d/dt (h b, b) / 2 = (b, da/dt) - (b^2, dh/dt) / 2 = - sum_F (w_n, (b^ - {b}) [b]). With
  b^ = {b} + alpha [b] / 2 and the upwind weight alpha, which has the sign of w_n, this is <= 0.
- **Mass:** phi = 1 gives 0, since b is a test function of the depth equation.
- **Energy:** the terms are linear in w and in phi, so the bracket stays antisymmetric.
- **Constant ratios:** b = c gives da/dt = c dh/dt for any mass flux. So uniform mixing ratios stay uniform, and a lake at rest
  with uniform buoyancy stays balanced.

Runge-Kutta methods keep the variance to their truncation error only.

b depends on the state alone, so it is an ordinary aux variable, with a cellwise mass matrix that depends on h. dh/dt and Y
depend on F and B_a, so they are dependent aux variables (dimswe.timestepping.DependentAux).
"""
from firedrake import inner

from .dg_forms import normal_component, upwind_weight
from .differential_forms import codifferential, interior_product

#: Name of the dependent aux variable dh/dt (its projection into the space of h).
DEPTH_TENDENCY = 'h_dot'


def uses_variance_form(parameters):
    """The validated ``spatial-discretization.variance_form`` (absent and null: False)."""
    value = parameters['spatial-discretization'].get('variance_form')
    if value is None:
        return False
    if not isinstance(value, bool):
        raise ValueError("spatial-discretization.variance_form must be true or false, got " + repr(value))
    return value


def ratio_to_depth_name(name):
    """Name of the ratio b of the density name to the depth (an aux variable), for example S_b."""
    return name + '_b'


def weighted_potential_name(name):
    """Name of Y = P(b B_a) of the active density name (a dependent aux variable), for example S_Y."""
    return name + '_Y'


def ratio_equation(a, h, b, bhat, dx):
    """[lhs, rhs] of the ratio b of the density a to the depth h: (bhat, h b) = (bhat, a)."""
    return [inner(bhat, h * b) * dx, inner(bhat, a) * dx]


def advective_terms(form, field, facet_flux, side_velocity, b, ahat, switch, n, dx, dS, skip_cell_terms=False):
    """The terms of -(ahat, da/dt) without the one with dh/dt (module docstring), in the sign convention of ``lie_derivative``.

    They are linear in the mass flux (field, facet_flux) and in ahat.

    Args:
        form: FormType of the density (degree = dim).
        field: the mass flux w in the cells: F, or the momentum test function.
        facet_flux: its normal flux w_n on interior facets, oriented with n^+.
        side_velocity: the single-valued normal velocity of the state's mass flux on the facets, oriented with n^+. It decides the
            upwind side, in the transport and in the momentum terms. It has the sign of the state's w_n, which the variance needs.
        b: the ratio of the density to the depth.
        ahat: a test function, or the functional derivative B_a.
        switch: UpwindSwitch of b.
        n: FacetNormal; dx, dS: cell and interior-facet measures.
        skip_cell_terms: leave out the cell terms, which vanish for cellwise constant b and ahat (order 1).

    Returns:
        A UFL form.
    """
    k, dim, cx = form.degree, form.dim, form.complex
    jump_b, jump_a = b('+') - b('-'), ahat('+') - ahat('-')
    mean_b, mean_a = 0.5 * (b('+') + b('-')), 0.5 * (ahat('+') + ahat('-'))
    alpha = upwind_weight(None, n, switch, side_velocity)
    # b^ [ahat] - {b} [ahat] / 2 - {ahat} [b] / 2 with b^ = {b} + alpha [b] / 2
    terms = 0.5 * facet_flux * (mean_b * jump_a - mean_a * jump_b + alpha * jump_b * jump_a) * dS
    if not skip_cell_terms:
        # the codifferential of a top form is minus its gradient
        terms = terms + 0.5 * (inner(interior_product(field, b, k, dim, cx), codifferential(ahat, k, dim, cx))
                               - inner(interior_product(field, ahat, k, dim, cx), codifferential(b, k, dim, cx))) * dx
    return terms


def variance_dissipation(facet_flux, side_velocity, b, switch, n, dS):
    """The rate at which upwinding removes the variance (h b, b) / 2, as a form: sum_F (w_n alpha [b]^2) / 2 >= 0."""
    alpha = upwind_weight(None, n, switch, side_velocity)
    return 0.5 * facet_flux * alpha * (b('+') - b('-')) ** 2 * dS


def facet_mass_flux(velocity, depth_trace, n):
    """w_n = h~ (u . n^+) for a TransportVelocity (its facet value is w / {h}) and the facet value h~ of the depth."""
    return depth_trace * normal_component(velocity.facet, n('+'))
