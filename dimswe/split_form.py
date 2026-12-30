"""Split form of the density transport, for every model.

The cell term of the weak transport of a density a integrates the flux by parts, (flux, delta ahat)_K, that is
-(a u, grad ahat). The split form averages this conservative form with the advective one, (d flux, ahat)_K, that is
(ahat, a div u + u . grad a), with the facet terms of the flux's own trace taken back out (split_cell_terms). The facet
fluxes between the cells, with their upwinding and the positivity limiter, are those of the plain form.

The two halves differ by the defect of the cellwise integration by parts, which vanishes when the quadrature is exact. So
the split form differs from the plain one where the quadrature is not exact, for example with lumped mass at order >= 3.

- **Energy.** The terms are linear in the velocity and in ahat. The brackets use the same form in the density equation
  (velocity: the transport velocity, ahat: the test function) and in the momentum equation (velocity: the momentum test
  function, ahat: the functional derivative B_a), so the bracket stays antisymmetric for any quadrature rule.
- **Mass.** With ahat = 1 the terms are half the defect of the divergence theorem in a cell, which vanishes when the flux is
  a polynomial. It is one for a flux a u with a discrete velocity u. When a is transported by the mass flux F (the F form of
  CF, and H1), the flux (a / h) F is not a polynomial for the pointwise ratio. There the split form uses the discrete ratio
  s = P(a / h), the projection into the space of a (ratio_name, ratio_expressions): s F is a polynomial, and the mass of
  every cell changes only through the facet fluxes. For a = c h it is c, exactly.
- **Curved cells.** For the Cartesian velocities of H1 and LP on a sphere the flux is not a polynomial in the reference cell, so
  the defect does not vanish. There the cell mean of ahat is taken out of the split terms (T is split_cell_terms, bar the cell mean):

      T(u, a, ahat) - T(u, a, bar ahat),

  which vanishes for ahat = 1. In the momentum equation bar B_a is a cellwise constant field (potential_mean_name). In the density
  equation the cell mean of a test function is not available in a form, but T(u, a, bar ahat) = (ahat, D) with the cellwise
  constant defect D, (phi, D) = T(u, a, phi) for all cellwise constant phi (defect_name). With the same measure in both solves,
  (B_a, D) = (bar B_a, D) = T(u, a, bar B_a), so the energy still cancels exactly. A constant B_a now exerts no force either.
  D and bar B_a depend on the projected derivatives, so they are dependent aux variables (cell_mean_fields, cell_mean_expressions).
"""
from firedrake import FunctionSpace, inner
from ufl import as_ufl
from ufl.checks import is_cellwise_constant

from .dg_forms import exterior_facet_pairing
from .differential_forms import boundary_pairing, codifferential, exterior_derivative, interior_product


def split_form_densities(parameters, density_names):
    """The densities that use the split form, from ``spatial-discretization.use_split_form``.

    Args:
        parameters: the cfg dict.
        density_names: names of the model's DG densities, in state order.

    Returns:
        A list of names. Absent, ``null`` or ``false``: none; ``true``: all; a mapping: those set to true
        (densities without an entry use the plain form).

    Raises:
        ValueError: names that are not densities of the model, or values that are not booleans.
    """
    value = parameters['spatial-discretization'].get('use_split_form')
    if value is None or value is False:
        return []
    if value is True:
        return list(density_names)
    if not isinstance(value, dict):
        raise ValueError("spatial-discretization.use_split_form must be true, false or a mapping "
                         "{density: true | false}, got " + repr(value))
    unknown = [name for name in value if name not in density_names]
    if unknown:
        raise ValueError("spatial-discretization.use_split_form: " + str(unknown) + " are not densities of this model "
                         "(it has " + str(list(density_names)) + ")")
    wrong = [name for name, flag in value.items() if not isinstance(flag, bool)]
    if wrong:
        raise ValueError("spatial-discretization.use_split_form needs true or false for " + str(wrong))
    return [name for name in density_names if value.get(name, False)]


def split_cell_terms(form, velocity, a, ahat, n, dx, dS=None, ds=None, divergence=None):
    """The split cell terms of the weak d(i_u a) of a density, tested with ahat (module docstring).

    sum_K [(flux, delta ahat)_K + (d flux, ahat)_K - int_dK B(flux, ahat) ds] / 2 with flux = i_u a. They replace the
    cell term (flux, delta ahat)_K of ``lie_derivative``, which then only gives the facet fluxes
    (``skip_cell_terms=True``).

    Args:
        form: FormType of the density (degree = dim).
        velocity: the velocity in the cells (F, with the discrete ratio as a).
        a: the density, or its discrete ratio s.
        ahat: a test function, or the functional derivative B_a.
        n: FacetNormal.
        dx: cell measure.
        dS: interior-facet measure, or None when velocity . n, a and ahat are continuous, so that the facet terms of the
            two sides cancel (H1).
        ds: measure of all exterior facets, or None on a mesh without them or with velocity . n = 0 there.
        divergence: function that returns d flux, or None for the exterior derivative. The H1 velocity on a sphere needs
            dimswe.tangency.surface_divergence.

    Returns:
        A UFL form.
    """
    k, dim, cx = form.degree, form.dim, form.complex
    flux = interior_product(velocity, a, k, dim, cx)
    cell = inner(exterior_derivative(flux, k - 1, dim, cx) if divergence is None else divergence(flux), ahat)
    if not is_cellwise_constant(as_ufl(ahat)):
        cell = cell + inner(flux, codifferential(ahat, k, dim, cx))
    terms = 0.5 * cell * dx
    if dS is not None:
        terms = terms - 0.5 * (boundary_pairing(flux('+'), ahat('+'), k - 1, dim, cx, n('+'))
                               + boundary_pairing(flux('-'), ahat('-'), k - 1, dim, cx, n('-'))) * dS
    if ds is not None:
        terms = terms - 0.5 * exterior_facet_pairing(flux, ahat, k - 1, dim, cx, n) * ds
    return terms


def ratio_name(name):
    """Name of the discrete ratio s = P(a / h) of the density name (a dependent aux variable)."""
    return name + '_ratio'


def ratio_expressions(name, a, total_density, xvars, hats, dx):
    """The [lhs, rhs] pair of the discrete ratio of density name: (shat, s) = (shat, a / h).

    Args:
        name: the density.
        a: its transported value (the limited value of a limited density).
        total_density: h.
        xvars, hats: dicts with the ratio and its test function.
        dx: the model's cell measure.
    """
    shat = hats[ratio_name(name)]
    return [inner(shat, xvars[ratio_name(name)]) * dx, inner(shat, a / total_density) * dx]


def defect_name(name):
    """Name of the cellwise constant defect D of the split form of the density name (module docstring, curved cells)."""
    return name + '_split_defect'


def potential_mean_name(derivative_name):
    """Name of the cell mean of a functional derivative B_a, which is called derivative_name."""
    return derivative_name + '_cell_mean'


def cell_mean_fields(spaces, name, derivative_name=None):
    """The [(name, space)] of the dependent aux variables that keep the mass of a split density exact in curved cells.

    Args:
        spaces: the model's spaces (their mesh).
        name: the density.
        derivative_name: the name of its functional derivative, or None for a density without a momentum term.
    """
    constants = FunctionSpace(spaces.mesh, 'DG', 0)
    return [(field, constants) for field in [defect_name(name)] + ([] if derivative_name is None else [potential_mean_name(derivative_name)])]


def cell_mean_expressions(name, split_terms, xvars, hats, dx, derivative_name=None, potential=None):
    """The {name: [lhs, rhs]} of cell_mean_fields: (phi, D) = T(u, a, phi) and (phi, bar B_a) = (phi, B_a).

    Args:
        name: the density.
        split_terms: function phi -> T(u, a, phi), the split cell terms of its transport.
        xvars, hats: dicts with the fields and their test functions.
        dx: the model's cell measure (the one of the pairing with D in the density equation).
        derivative_name, potential: name and value of B_a, or None.
    """
    phi = hats[defect_name(name)]
    expressions = {defect_name(name): [inner(phi, xvars[defect_name(name)]) * dx, split_terms(phi)]}
    if derivative_name is not None:
        mean = potential_mean_name(derivative_name)
        expressions[mean] = [inner(hats[mean], xvars[mean]) * dx, inner(hats[mean], potential) * dx]
    return expressions
