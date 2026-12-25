"""Split form of the density transport, for every model with DG densities.

The weak transport of a density a by a velocity u integrates its cell term by parts, (flux, delta ahat)_K with
flux = i_u a (that is -(a u, grad ahat)). The split form averages this conservative form with the strong (advective)
one, which has (d flux, ahat)_K (that is (ahat, a div u + u . grad a)) and takes the facet terms of the flux's own
trace back out. The two differ by the defect of the cellwise integration by parts,

    D(u, a, ahat) = sum_K [(d flux, ahat)_K - (flux, delta ahat)_K - int_dK B(flux, ahat) ds],

so that split(u, a, ahat) = weak(u, a, ahat) + D(u, a, ahat) / 2, for any facet flux. D is zero when the quadrature
integrates the products exactly, and removes part of the aliasing error when it does not (lumped mass at order >= 3,
or the rational transport velocity F / h of the CF model).

- **Energy.** D is linear in u and in ahat. The brackets use the same form in the density equation (velocity slot:
  the transport velocity, ahat: the test function) and in the momentum equation (velocity slot: the momentum test
  function, ahat: the functional derivative B_a), so the bracket stays antisymmetric and the energy is conserved for
  any quadrature rule.
- **Mass.** D(u, a, 1) is the defect of the divergence theorem. It vanishes for an H(div) velocity (a u is polynomial
  on the reference cell, by the Piola transform), but not for F / h or, on non-affine cells, a DG or CG velocity. There
  the correction is tested with ahat minus its cell mean, D(u, a, ahat - mean(ahat)), which keeps the mass of every
  cell equal to that of the weak form. It is still linear in ahat, so the energy argument is unchanged. The cell means
  need two DG0 fields per density (SplitForm.get_dependent_aux): kappa_a, with D(u, a, mean(ahat)) = (kappa_a, ahat), and
  the cell mean of B_a.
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


def integration_by_parts_defect(form, velocity, a, ahat, n, dx, dS, ds=None):
    """The defect D(u, a, ahat) of the cellwise integration by parts of (d(i_u a), ahat) (module docstring).

    Zero in exact arithmetic with exact quadrature. Linear in velocity.cell and in ahat.

    Args:
        form: FormType of the density a.
        velocity: TransportVelocity; only its cell value is used (restricted to the facets from each side).
        a: the density.
        ahat: a test function, or the functional derivative B_a.
        n: FacetNormal.
        dx, dS: cell and interior-facet measures.
        ds: measure of all exterior facets, or None on a mesh without them. The defect needs every facet of every
            cell, whatever its boundary condition.

    Returns:
        A UFL form.
    """
    k, dim, cx = form.degree, form.dim, form.complex
    flux = interior_product(velocity.cell, a, k, dim, cx)
    cell = inner(exterior_derivative(flux, k - 1, dim, cx), ahat)
    if not is_cellwise_constant(as_ufl(ahat)):
        cell = cell - inner(flux, codifferential(ahat, k, dim, cx))
    facet = (boundary_pairing(flux('+'), ahat('+'), k - 1, dim, cx, n('+'))
             + boundary_pairing(flux('-'), ahat('-'), k - 1, dim, cx, n('-')))
    defect = cell * dx - facet * dS
    if ds is not None:
        defect = defect - exterior_facet_pairing(flux, ahat, k - 1, dim, cx, n) * ds
    return defect


class SplitForm:
    """The split-form corrections of a model's densities, and the DG0 fields they need.

    Args:
        spaces: the DeRhamComplex.
        forms: {density: FormType} of the densities that use the split form, in state order.
        dfdx_names: {density: name of B_a} of the active ones (those with a diamond term).
        conservative: test the correction with ahat minus its cell mean (needed unless the transport velocity is a
            polynomial H(div) field, see the module docstring).
        ds: the exterior-facet measure, or None on a mesh without exterior facets.
    """

    def __init__(self, spaces, forms, dfdx_names=None, conservative=True, ds=None):
        """Store the densities; the DG0 space is only built when fields are needed."""
        self.forms = dict(forms)
        self.dfdx_names = {name: dfdx for name, dfdx in (dfdx_names or {}).items() if name in self.forms}
        self.conservative = conservative and bool(self.forms)
        self.n, self.dx, self.dS, self.ds = spaces.n, spaces.dx, spaces.dS, ds
        self.space = FunctionSpace(spaces.mesh, 'DG', 0) if self.conservative else None

    def __contains__(self, name):
        """True if the density name uses the split form."""
        return name in self.forms

    @staticmethod
    def flux_name(name):
        """Name of kappa_a, the cell mean of the uncorrected split term of density name."""
        return name + '_splitmean'

    @staticmethod
    def mean_name(dfdx_name):
        """Name of the cell mean of the functional derivative dfdx_name."""
        return dfdx_name + '_cellmean'

    def get_dependent_aux(self):
        """[(name, space)] of the DG0 fields (dimswe.timestepping.DependentAux); none if not conservative."""
        if not self.conservative:
            return []
        names = [self.flux_name(name) for name in self.forms]
        names += [self.mean_name(dfdx) for dfdx in self.dfdx_names.values()]
        return [(name, self.space) for name in names]

    def _half_defect(self, name, velocity, a, ahat):
        """D(u, a, ahat) / 2 of density name."""
        return 0.5 * integration_by_parts_defect(self.forms[name], velocity, a, ahat, self.n, self.dx, self.dS, self.ds)

    def add_expressions(self, name, velocity, a, xvars, hats, expressions):
        """Add the [lhs, rhs] pairs of the DG0 fields of density name (a: the transported value) to expressions."""
        if not self.conservative:
            return
        flux_name = self.flux_name(name)
        hat = hats[flux_name]
        expressions[flux_name] = [inner(hat, xvars[flux_name]) * self.dx, self._half_defect(name, velocity, a, hat)]
        if name in self.dfdx_names:
            dfdx_name = self.dfdx_names[name]
            mean_name = self.mean_name(dfdx_name)
            hat = hats[mean_name]
            expressions[mean_name] = [inner(hat, xvars[mean_name]) * self.dx, inner(hat, xvars[dfdx_name]) * self.dx]

    def transport(self, name, velocity, a, ahat, xvars):
        """The correction of the density equation of name, tested with ahat."""
        correction = self._half_defect(name, velocity, a, ahat)
        if self.conservative:
            correction = correction - inner(xvars[self.flux_name(name)], ahat) * self.dx
        return correction

    def diamond(self, name, test_velocity, a, xvars):
        """The correction of the diamond term of name (without its minus sign), with test_velocity in the velocity slot."""
        dfdx_name = self.dfdx_names[name]
        B = xvars[dfdx_name]
        if self.conservative:
            B = B - xvars[self.mean_name(dfdx_name)]
        return self._half_defect(name, test_velocity, a, B)
