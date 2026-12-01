"""Boundary conditions of the metriplectic (CF and LP) models (TODO-diff-forms §1.6, §3, §4.7).

The faces of a non-periodic mesh come from the elliptic face registry
(dimswe.boundary_conditions.get_boundary_registry) and get one type each from
``model.boundary_conditions`` ('essential' | 'natural', the same parser as the elliptic problems).
Fully periodic meshes have no faces and need no entry.

Natural faces get weak (exterior-facet) transport terms: the exterior state comes from the initial
condition, evaluated at the current (stage) time, and the transport velocity on the boundary is the
exterior one. Inflow faces therefore take their values from the initial condition, outflow faces
the interior values, and faces where the initial condition has no normal velocity are walls (no
mass, tracer or energy flux). With ``model.boundary_data: homogeneous`` the interior state and
velocity are used instead (extrapolation: free outflow, and inflow of the interior values).

Essential faces constrain the traces of the variables that have one. The densities and the LP
momentum are n-forms (DG) without a trace, so an LP model rejects essential faces; for CF they
constrain the normal velocity, which needs DirichletBC support in the time steppers (step 8 of the
plan) and raises NotImplementedError until then.

The boundary data are frozen at the model's own initial condition: they are not rebuilt when the
initial condition is changed for optimization (TODO-diff-forms §4.8).
"""
from dataclasses import dataclass, field

from .boundary_conditions import faces_of_type, get_boundary_registry, measure_for, parse_boundary_conditions
from .dg_forms import BoundaryTrace
from .meshes import get_mesh_type_dimension

# Allowed values of model.boundary_data.
BOUNDARY_DATA_MODES = ('initial-condition', 'homogeneous')


@dataclass
class MetriplecticBCConfig:
    """Validated boundary-condition cfg of a metriplectic model.

    Attributes:
        registry: face registry of the mesh (dict name -> BoundaryFace; empty when fully periodic).
        face_bcs: dict face name -> 'essential' | 'natural'.
        boundary_data: 'initial-condition' | 'homogeneous'.
        quadrature_degree: explicit quadrature degree of the natural-face measure
            (spatial-discretization.boundary_quadrature_degree, default 2 * order + 2). UFL sums
            all integrals over one measure before estimating their degree, so without a fixed
            degree a boundary term would be integrated differently inside a bracket than on its own
            (for example in the boundary-flux statistics).
    """
    registry: dict = field(default_factory=dict)
    face_bcs: dict = field(default_factory=dict)
    boundary_data: str = 'initial-condition'
    quadrature_degree: int = None

    @classmethod
    def from_parameters(cls, parameters, mesh, variables):
        """Parse and validate model.boundary_conditions and model.boundary_data for a mesh.

        Raises:
            ValueError: unknown or missing faces, invalid BC types or data modes, and essential
                faces on a model whose momentum variable has no trace (LP: all its variables are
                n-forms).
            NotImplementedError: essential faces on a CF model (step 8 of the plan).
        """
        model = parameters['model']
        mode = model.get('boundary_data', 'initial-condition') or 'initial-condition'
        if mode not in BOUNDARY_DATA_MODES:
            raise ValueError("model.boundary_data must be one of " + str(list(BOUNDARY_DATA_MODES)) + ", got " + repr(mode))
        disc = parameters['spatial-discretization']
        degree = disc.get('boundary_quadrature_degree')
        if degree is None:
            degree = 2 * disc['order'] + 2
        if not isinstance(degree, int) or isinstance(degree, bool) or degree < 0:
            raise ValueError("spatial-discretization.boundary_quadrature_degree must be a non-negative integer, got "
                             + repr(degree))
        bc_cfg = model.get('boundary_conditions') or {}
        if get_mesh_type_dimension(parameters['mesh']['type']) is None:
            # 'file' meshes have no logical faces (get_boundary_registry does not support them).
            if bc_cfg:
                raise NotImplementedError("model.boundary_conditions on 'file' meshes is not supported")
            return cls({}, {}, mode, degree)
        registry = get_boundary_registry(mesh, parameters['mesh']['type'])
        if not registry:
            if bc_cfg:
                raise ValueError("model.boundary_conditions is given, but the mesh has no boundary faces "
                                 "(it is fully periodic)")
            return cls({}, {}, mode, degree)
        face_bcs = parse_boundary_conditions(bc_cfg, registry)
        essential = [name for name, bc in face_bcs.items() if bc == 'essential']
        if essential:
            if not variables.momentum.has_trace:
                raise ValueError("essential boundary conditions on " + str(essential) + ": the variables of this model "
                                 "are n-forms (DG) without a trace; use natural faces")
            raise NotImplementedError("essential boundary conditions (faces " + str(essential) + ") need DirichletBC "
                                      "support in the time steppers (step 8, see TODO-diff-forms.md)")
        return cls(registry, face_bcs, mode, degree)

    @property
    def natural_faces(self):
        """The natural BoundaryFaces, in registry order."""
        return faces_of_type(self.registry, self.face_bcs, 'natural') if self.registry else []

    def natural_measure(self):
        """Sum of the facet measures of the natural faces (with quadrature_degree), or None if there are none."""
        measure = None
        for face in self.natural_faces:
            face_measure = measure_for(face, degree=self.quadrature_degree)
            measure = face_measure if measure is None else measure + face_measure
        return measure


@dataclass
class BoundaryState:
    """Boundary data at one time: exterior state, boundary velocities and the natural-face measure.

    Attributes:
        measure: facet measure of the natural faces.
        state: exterior value of every state variable (dict name -> expression); in the
            'homogeneous' mode the interior values.
        transport_velocity: velocity that carries the advected quantities through the boundary
            (u for LP, F / rho for CF), from the exterior state (or the interior one).
        velocity: the physical velocity of the exterior state (u = m / rho for LP, v for CF).
        homogeneous: True in the 'homogeneous' mode (exterior values are the interior ones).
    """
    measure: object
    state: dict
    transport_velocity: object
    velocity: object
    homogeneous: bool

    def trace(self, name):
        """BoundaryTrace of the state variable name for lie_derivative (exterior None if homogeneous)."""
        return BoundaryTrace(self.measure, self.transport_velocity, None if self.homogeneous else self.state[name])


class BoundaryData:
    """Boundary data of a metriplectic model, from its initial condition (or the interior state).

    Args:
        config: MetriplecticBCConfig.
        initcond: the model's initial condition (provides get_value(mesh, t)).
        mesh: the mesh.
        variables: the FormVariableSet of the model.
        hamiltonian: the Hamiltonian (its raw functional derivatives give the boundary velocity).

    Raises:
        ValueError: in the 'initial-condition' mode, if the initial condition does not provide
            every state variable.
    """

    def __init__(self, config, initcond, mesh, variables, hamiltonian):
        self.config = config
        self.initcond = initcond
        self.mesh = mesh
        self.variables = variables
        self.hamiltonian = hamiltonian
        self.measure = config.natural_measure()
        self.homogeneous = config.boundary_data == 'homogeneous'
        if not self.homogeneous:
            from firedrake import Constant
            provided = initcond.get_value(mesh, Constant(0.0))
            missing = [name for name in variables.varlist if name not in provided]
            if missing:
                raise ValueError("model.boundary_data: initial-condition needs the initial condition to provide "
                                 + str(missing) + " (" + type(initcond).__name__ + " does not)")

    def _velocities(self, state, dfdx):
        """(transport velocity, physical velocity) of a state with functional derivatives dfdx."""
        momentum = self.variables.momentum
        total_density = self.variables.get_total_density_expr(state)
        flux = dfdx[momentum.dfdx_name]
        if momentum.bundle == 'CV':
            # LP: u = dH/dm is both the transport and the physical velocity.
            return flux, flux
        # CF: F = dH/dv is the mass flux; the transport velocity is F / rho, the velocity v itself.
        return flux / total_density, state[momentum.name]

    def evaluate(self, xvars, t):
        """BoundaryState at time t (a Constant, possibly stage-substituted by the time steppers).

        xvars are the interior fields (state and, when available, functional derivatives); they
        are used in the 'homogeneous' mode, where the interior functional derivatives are taken from
        xvars or, when absent (diagnostics, statistics), computed from the interior state.
        """
        names = self.variables.varlist
        if self.homogeneous:
            state = {name: xvars[name] for name in names}
            dfdx_name = self.variables.momentum.dfdx_name
            dfdx = xvars if dfdx_name in xvars else self._raw_dfdx(state)
        else:
            values = self.initcond.get_value(self.mesh, t)
            state = {name: values[name] for name in names}
            dfdx = self._raw_dfdx(state)
        transport_velocity, velocity = self._velocities(state, dfdx)
        return BoundaryState(self.measure, state, transport_velocity, velocity, self.homogeneous)

    def _raw_dfdx(self, state):
        """Pointwise functional derivatives of the Hamiltonian at state (no projection)."""
        expressions = {}
        self.hamiltonian.compute_raw_dfdx_expressions(state, None, None, expressions)
        return expressions


def build_boundary_data(parameters, mesh, initcond, variables, hamiltonian):
    """BoundaryData of a metriplectic model, or None when it has no natural faces (periodic mesh)."""
    config = MetriplecticBCConfig.from_parameters(parameters, mesh, variables)
    if not config.natural_faces:
        return None
    return BoundaryData(config, initcond, mesh, variables, hamiltonian)
