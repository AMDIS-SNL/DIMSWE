"""Configuration of the advection model (``model.type: advection``, TODO-advection-model §2).

The advection model solves d a/dt + L_u a = 0 for a list of advected quantities with a prescribed
velocity u. This module validates the ``model`` section of its cfg and describes each quantity as
a ``QuantitySpec``: a name, a ``dimswe.differential_forms.FormType`` and the data that shape its
initial value (the index set of a constant k-form, or the direction of a covector-valued form).

It is pure Python apart from the form types, so it can be shared by the model
(``dimswe.advection``) and its initial conditions (``dimswe.advection_initial_conditions``)
without a circular import.

Quantity entries (``model.quantities``, a list of mappings)::

    {name: rho}                                   # density (degree = dim)
    {name: phi, degree: 0}                        # 0-form (CG)
    {name: w, degree: 1, complex: grad-curl, index_set: [y]}   # 2D 1-form in Hcurl, w = f dy
    {name: m, bundle: CV, direction: [1, 0]}      # covector-valued top form (DGV)

Proxy kinds (``QuantitySpec.proxy_kind``) classify how a quantity transforms under a flow map,
which fixes its exact solutions for affine flows (TODO-advection-model §1.5): 'scalar' (0-forms),
'density' (scalar top forms), 'covector' (Hcurl 1-forms: 2D grad-curl and 3D), 'flux' (Hdiv
(n-1)-forms: 2D curl-div 1-forms and 3D 2-forms) and 'cv' (covector-valued top forms).
"""
from dataclasses import dataclass, field
from typing import Optional, Tuple

from .differential_forms import COMPLEXES, FormType, constant_form_values, normalize_index_set
from .transport_operators import check_implemented

# Allowed values of model.velocity_space: the H(div) (n-1)-forms or vector-valued DG.
VELOCITY_SPACES = ('hdiv', 'dgv')
# Allowed values of model.velocity_mode: detect from the initial condition, an aux variable
# (time-dependent velocities, exact stage times), or one Function projected once.
VELOCITY_MODES = ('auto', 'aux', 'fixed')
# Allowed values of model.boundary_data (as for the CF/LP models).
BOUNDARY_DATA_MODES = ('initial-condition', 'homogeneous')
# Names the model uses itself (the aux velocity and the velocity diagnostics), so a quantity may not
# take them.
RESERVED_NAMES = ('u', 'velocity', 'div_velocity', 't')
# Bundles a quantity may have (VV forms are rejected by the transport operators).
QUANTITY_BUNDLES = ('S', 'CV', 'VV')
# Keys of a quantity entry.
QUANTITY_KEYS = ('name', 'degree', 'complex', 'bundle', 'index_set', 'direction')
# 2D complex of quantities whose complex does not matter or is not given (as for the CF/LP tracers).
DEFAULT_QUANTITY_COMPLEX = 'curl-div'
# Proxy kinds, see the module docstring.
PROXY_KINDS = ('scalar', 'density', 'covector', 'flux', 'cv')


def _is_integer(value):
    """True for an int that is not a bool."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value):
    """True for an int or float that is not a bool."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


@dataclass(frozen=True)
class QuantitySpec:
    """One advected quantity of the advection model.

    Attributes:
        name: the variable name.
        form: its FormType (degree, dim, bundle, complex).
        index_set: for a scalar k-form with 0 < k < dim, the directions of the constant form dx^I
            that shapes its initial value (canonical, see normalize_index_set); None otherwise.
        direction: for a covector-valued form in 2D/3D, the constant covector that shapes its
            initial value (a tuple of dim floats); None otherwise.
    """
    name: str
    form: FormType
    index_set: Optional[Tuple[str, ...]] = None
    direction: Optional[Tuple[float, ...]] = None

    @property
    def degree(self):
        """Form degree k."""
        return self.form.degree

    @property
    def dim(self):
        """Spatial dimension."""
        return self.form.dim

    @property
    def proxy_kind(self):
        """How the proxy transforms under a flow map: 'scalar', 'density', 'covector', 'flux' or 'cv'."""
        k, dim = self.form.degree, self.form.dim
        if self.form.bundle == 'CV':
            return 'cv'
        if k == 0:
            return 'scalar'
        if k == dim:
            return 'density'
        if dim == 2:
            return 'flux' if self.form.complex == 'curl-div' else 'covector'
        return 'covector' if k == 1 else 'flux'

    @property
    def is_scalar_valued(self):
        """True for 0-forms and densities, which have totals and min/max statistics."""
        return self.proxy_kind in ('scalar', 'density')

    @property
    def has_vector_proxy(self):
        """True if the proxy is a vector field (intermediate-degree forms and CV forms in 2D/3D)."""
        return self.dim >= 2 and self.proxy_kind in ('covector', 'flux', 'cv')

    def base_proxy(self):
        """Proxy of the constant form that shapes the initial value: a float, or a tuple of floats.

        1 for 0-forms and densities, the proxy of dx^I for intermediate degrees
        (constant_form_values) and the direction for covector-valued forms (1 in 1D).
        """
        kind = self.proxy_kind
        if kind in ('scalar', 'density'):
            return 1.0
        if kind == 'cv':
            return 1.0 if self.dim == 1 else tuple(self.direction)
        return constant_form_values(self.index_set, self.degree, self.dim, self.form.complex)


def _quantity_spec(entry, dim, index):
    """Validate one model.quantities entry and return its QuantitySpec."""
    where = "model.quantities[" + str(index) + "]"
    if isinstance(entry, str):
        entry = {'name': entry}
    if not isinstance(entry, dict):
        raise ValueError(where + " must be a mapping with at least a name, got " + repr(entry))
    unknown = [key for key in entry if key not in QUANTITY_KEYS]
    if unknown:
        raise ValueError(where + ": unknown keys " + str(unknown) + " (allowed: " + str(list(QUANTITY_KEYS)) + ")")
    name = entry.get('name')
    if not isinstance(name, str) or not name.isidentifier():
        raise ValueError(where + ": name must be an identifier, got " + repr(name))
    if name in RESERVED_NAMES:
        raise ValueError(where + ": the name " + repr(name) + " is reserved (" + str(list(RESERVED_NAMES)) + ")")
    where = where + " (" + name + ")"
    bundle = entry.get('bundle', 'S')
    if bundle not in QUANTITY_BUNDLES:
        raise ValueError(where + ": bundle must be one of " + str(list(QUANTITY_BUNDLES)) + ", got " + repr(bundle))
    degree = entry.get('degree', dim)
    if not _is_integer(degree) or not 0 <= degree <= dim:
        raise ValueError(where + ": degree must be an integer in 0.." + str(dim) + ", got " + repr(degree))
    complex = entry.get('complex')
    if complex is not None:
        if dim != 2 or degree != 1 or bundle != 'S':
            raise ValueError(where + ": complex only applies to scalar-valued 2D 1-forms")
        if complex not in COMPLEXES:
            raise ValueError(where + ": complex must be one of " + str(list(COMPLEXES)) + ", got " + repr(complex))
    form = FormType(degree, dim, bundle, complex or DEFAULT_QUANTITY_COMPLEX)
    # VV forms and CV forms below top degree: the transport operators' own message
    check_implemented(form)
    index_set = entry.get('index_set')
    if index_set is not None:
        if bundle != 'S' or not 0 < degree < dim:
            raise ValueError(where + ": index_set only applies to scalar-valued k-forms with 0 < k < dim")
        if isinstance(index_set, str) or not isinstance(index_set, (list, tuple)):
            raise ValueError(where + ": index_set must be a list of directions, got " + repr(index_set))
        try:
            index_set = normalize_index_set(tuple(index_set), degree, dim)
        except ValueError as error:
            raise ValueError(where + ": " + str(error)) from error
    elif bundle == 'S' and 0 < degree < dim:
        # the first k directions, as for the CF/LP k-form tracers
        index_set = normalize_index_set(tuple(range(degree)), degree, dim)
    direction = entry.get('direction')
    if direction is not None:
        if bundle != 'CV':
            raise ValueError(where + ": direction only applies to covector-valued (CV) quantities")
        if (not isinstance(direction, (list, tuple)) or len(direction) != dim
                or not all(_is_number(value) for value in direction) or not any(value != 0 for value in direction)):
            raise ValueError(where + ": direction must be a nonzero list of " + str(dim) + " numbers, got "
                             + repr(direction))
        direction = tuple(float(value) for value in direction)
    elif bundle == 'CV' and dim >= 2:
        direction = tuple(1.0 if i == 0 else 0.0 for i in range(dim))
    return QuantitySpec(name, form, index_set, direction)


@dataclass(frozen=True)
class AdvectionConfig:
    """Validated ``model`` section of an advection cfg.

    Attributes:
        dim: spatial dimension.
        quantities: the QuantitySpecs, in state order.
        velocity_space: 'hdiv' or 'dgv'.
        velocity_mode: 'auto', 'aux' or 'fixed'.
        boundary_conditions: the raw face -> type mapping (natural faces only; the faces themselves
            are checked against the mesh's face registry when the model is built).
        boundary_data: 'initial-condition' or 'homogeneous'.
    """
    dim: int
    quantities: Tuple[QuantitySpec, ...]
    velocity_space: str = 'hdiv'
    velocity_mode: str = 'auto'
    boundary_conditions: dict = field(default_factory=dict)
    boundary_data: str = 'initial-condition'

    @classmethod
    def from_parameters(cls, parameters, dim):
        """Validate parameters['model'] for a mesh of dimension dim.

        Raises:
            ValueError: no or invalid quantities (names, degrees, complexes, index sets,
                directions), unknown velocity space or mode, forcing terms, essential faces, or an
                unknown boundary-data mode.
            NotImplementedError: vector-valued quantities, or covector-valued ones below top
                degree (not implemented by the transport operators).
        """
        if dim not in (1, 2, 3):
            raise ValueError("the advection model needs a 1D, 2D or 3D mesh, got dimension " + repr(dim))
        model = parameters['model']
        entries = model.get('quantities')
        if not entries or not isinstance(entries, (list, tuple)):
            raise ValueError("model.quantities must be a non-empty list of advected quantities")
        quantities = tuple(_quantity_spec(entry, dim, i) for i, entry in enumerate(entries))
        names = [spec.name for spec in quantities]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError("model.quantities: duplicate names " + str(duplicates))
        velocity_space = model.get('velocity_space', 'hdiv') or 'hdiv'
        if velocity_space not in VELOCITY_SPACES:
            raise ValueError("model.velocity_space must be one of " + str(list(VELOCITY_SPACES)) + ", got "
                             + repr(velocity_space))
        velocity_mode = model.get('velocity_mode', 'auto') or 'auto'
        if velocity_mode not in VELOCITY_MODES:
            raise ValueError("model.velocity_mode must be one of " + str(list(VELOCITY_MODES)) + ", got "
                             + repr(velocity_mode))
        forcing_terms = model.get('forcing_terms') or []
        unknown_terms = [term for term in forcing_terms if term != 'positivitylimiter']
        if unknown_terms:
            raise ValueError("the advection model's only forcing term is positivitylimiter "
                             "(plans/dg-positivity-limiter-plan.md); model.forcing_terms has " + repr(unknown_terms))
        boundary_conditions = model.get('boundary_conditions') or {}
        if not isinstance(boundary_conditions, dict):
            raise ValueError("model.boundary_conditions must be a mapping face -> type")
        essential = sorted(face for face, kind in boundary_conditions.items() if kind == 'essential')
        if essential:
            raise ValueError("the advection model supports natural faces only (inflow data from the initial "
                             "condition); essential faces " + str(essential) + " are not supported")
        boundary_data = model.get('boundary_data', 'initial-condition') or 'initial-condition'
        if boundary_data not in BOUNDARY_DATA_MODES:
            raise ValueError("model.boundary_data must be one of " + str(list(BOUNDARY_DATA_MODES)) + ", got "
                             + repr(boundary_data))
        return cls(dim, quantities, velocity_space, velocity_mode, dict(boundary_conditions), boundary_data)

    @property
    def names(self):
        """The quantity names, in state order."""
        return [spec.name for spec in self.quantities]

    def get(self, name):
        """The QuantitySpec of name (KeyError if there is none)."""
        for spec in self.quantities:
            if spec.name == name:
                return spec
        raise KeyError(name)

    def velocity_function_space(self, spaces):
        """The space of the velocity in a DeRhamComplex: Hdiv ('hdiv') or DGV ('dgv').

        In 1D these are the CG and DG scalar spaces.
        """
        return spaces.Hdiv if self.velocity_space == 'hdiv' else spaces.DGV


def mesh_dimension(parameters, mesh=None):
    """Spatial dimension of the cfg's mesh: from the mesh, parameters['mesh']['dim'] or the mesh type.

    Returns None if it cannot be determined yet (a 'file' mesh that has not been loaded).
    """
    if mesh is not None:
        # a method in older UFL versions, an attribute in newer ones (dimswe.ufl_helpers.ufl_attribute)
        from .ufl_helpers import ufl_attribute
        return ufl_attribute(mesh, 'topological_dimension')
    dim = parameters['mesh'].get('dim')
    if dim is not None:
        return dim
    from .meshes import get_mesh_type_dimension
    return get_mesh_type_dimension(parameters['mesh']['type'])
