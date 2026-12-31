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

Essential faces are **walls only** for now (TODO-diff-forms step 8):

- CF: v . n = 0 and F . n = 0 for the mass flux F = dH/dv, both imposed strongly with homogeneous DirichletBCs (v in the
  stage solves, F in the aux solves of the time steppers);
- LP: its variables are n-forms (DG) without a trace. The transport terms have no boundary term, so nothing crosses the wall, and
  the diamond terms, which are their transposes, have none either. This is the weak form of u . n = 0: mass and energy are
  conserved exactly, and u . n vanishes at the walls with the discretization error only;
- H1 (H1Walls): the component of the CG velocity normal to the wall is 0, strongly, and so are those of the aux variables that
  stand for a velocity or its Laplacian. Walls only, no natural faces.

The initial condition must have no normal velocity on the essential faces at any time (check_walls); open or time-dependent
essential faces (v . n = g . n != 0) are future work and raise NotImplementedError.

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

        variables is the model's FormVariableSet, or None for models without a momentum variable
        (the advection model), which allow natural faces only.

        Raises:
            ValueError: unknown or missing faces, and invalid BC types or data modes.
            NotImplementedError: model.boundary_conditions on 'file' meshes.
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
        if essential and variables is None:
            raise ValueError("essential boundary conditions on " + str(essential) + " are not supported by this "
                             "model; use natural faces")
        return cls(registry, face_bcs, mode, degree)

    @property
    def natural_faces(self):
        """The natural BoundaryFaces, in registry order."""
        return faces_of_type(self.registry, self.face_bcs, 'natural') if self.registry else []

    @property
    def essential_faces(self):
        """The essential BoundaryFaces (walls), in registry order."""
        return faces_of_type(self.registry, self.face_bcs, 'essential') if self.registry else []

    def _measure(self, faces):
        """Sum of the facet measures of faces (with quadrature_degree), or None if there are none."""
        measure = None
        for face in faces:
            face_measure = measure_for(face, degree=self.quadrature_degree)
            measure = face_measure if measure is None else measure + face_measure
        return measure

    def natural_measure(self):
        """Sum of the facet measures of the natural faces (with quadrature_degree), or None if there are none."""
        return self._measure(self.natural_faces)

    def essential_measure(self):
        """Sum of the facet measures of the essential faces (with quadrature_degree), or None if there are none."""
        return self._measure(self.essential_faces)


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
        complete_values: optional map of the initial condition's value dict (thermal shallow water: adds the
            missing one of ``S`` and ``Eta``), applied wherever the data are read (initial_values).

    Attributes:
        measure: facet measure of the natural faces (None without them).
        essential_measure: facet measure of the essential faces (walls; None without them).
        essential_faces: the essential BoundaryFaces.

    Raises:
        ValueError: in the 'initial-condition' mode, if the initial condition does not provide
            every state variable.
        NotImplementedError: if the initial condition has a normal velocity on an essential face
            (check_walls; essential faces are walls only).
    """

    def __init__(self, config, initcond, mesh, variables, hamiltonian, complete_values=None):
        self.config = config
        self.initcond = initcond
        # completes the initial condition's values (both thermodynamic densities; see initial_values)
        self.complete_values = complete_values
        self.mesh = mesh
        self.variables = variables
        self.hamiltonian = hamiltonian
        self.measure = config.natural_measure()
        self.essential_measure = config.essential_measure()
        self.essential_faces = config.essential_faces
        self.homogeneous = config.boundary_data == 'homogeneous'
        if not self.homogeneous:
            from firedrake import Constant
            provided = self.initial_values(Constant(0.0))
            missing = [name for name in variables.varlist if name not in provided]
            if missing:
                raise ValueError("model.boundary_data: initial-condition needs the initial condition to provide "
                                 + str(missing) + " (" + type(initcond).__name__ + " does not)")
        # The initial condition must satisfy the walls (in the 'homogeneous' mode only if it provides
        # every state variable; initialize zeroes the wall values of the initial state anyway).
        self.check_walls()

    @property
    def has_natural(self):
        """True if the model has natural faces (with exterior-facet transport terms)."""
        return self.measure is not None

    @property
    def has_essential(self):
        """True if the model has essential faces (walls)."""
        return bool(self.essential_faces)

    @property
    def constrained_names(self):
        """(state variable, aux variables) whose normal traces are 0 on the walls: v and F for CF, none for LP."""
        momentum = self.variables.momentum
        if not self.has_essential or not momentum.has_trace:
            return None, ()
        return momentum.name, (momentum.dfdx_name,)

    def check_walls(self, tolerance=1e-20):
        """Require that the initial condition has no normal velocity on the essential faces, at any time.

        Essential faces are walls only for now (TODO-diff-forms step 8): the normal velocity of the
        initial condition and its time derivative (ufl.diff with respect to t) must vanish there,
        relative to the squared velocity on the walls (or 1). Raises NotImplementedError otherwise
        (open or time-dependent essential faces are future work), and also when the data cannot
        be differentiated in t.
        """
        if not self.has_essential:
            return
        import ufl
        from firedrake import Constant, FacetNormal, assemble, inner
        from ufl.algorithms import expand_derivatives
        from ufl.classes import Zero
        from ufl.domain import extract_domains
        from .dg_forms import normal_component
        t0 = Constant(0.0)
        t = ufl.variable(t0)
        name = type(self.initcond).__name__
        if self.homogeneous:
            provided = self.initial_values(Constant(0.0))
            if any(key not in provided for key in self.variables.varlist):
                return
        try:
            values = self.initial_values(t)
            state = {key: values[key] for key in self.variables.varlist}
            velocity = self._velocities(state, self._raw_dfdx(state))[1]
            normal = expand_derivatives(ufl.as_ufl(normal_component(velocity, FacetNormal(self.mesh))))
            # the derivative must be expanded: an unexpanded VariableDerivative cannot be assembled
            rate = expand_derivatives(ufl.diff(normal, t))
        except Exception as error:
            raise NotImplementedError("essential faces: the normal velocity of the initial condition " + name
                                      + " cannot be differentiated in time (" + repr(error) + ")") from error
        # the time variable is only needed for ufl.diff; the checks assemble at t = 0 (t0)
        normal = ufl.replace(normal, {t: t0})
        rate = ufl.replace(rate, {t: t0})
        speed = ufl.replace(expand_derivatives(ufl.as_ufl(inner(velocity, velocity))), {t: t0})
        scale = 1.0
        if not isinstance(speed, Zero) and extract_domains(speed):
            # (a domain-free speed, for example a constant velocity, keeps the unit scale)
            scale = max(1.0, abs(assemble(speed * self.essential_measure)))
        for label, value in (('normal velocity', normal), ('time derivative of the normal velocity', rate)):
            # zero data (for example a wall velocity given as 0) have no domain and nothing to check
            if isinstance(value, Zero):
                continue
            size = assemble(value * value * self.essential_measure)
            if size > tolerance * scale:
                raise NotImplementedError("essential faces are walls only (v . n = 0 at all times); the "
                                          + label + " of the initial condition " + name + " is not zero on them "
                                          "(integral of its square: " + repr(size) + "). Open or time-dependent "
                                          "essential faces are future work (todo/TODO-diff-forms.md)")

    def essential_bcs(self, space, index):
        """Homogeneous DirichletBCs (zero normal trace) on the essential faces, on block index of space.

        Used for the CF velocity v (x space) and the mass flux F (aux space): both are H(div)
        (n-1)-forms, whose DirichletBC constrains the normal trace. The value is a UFL zero, which
        DirichletBC assigns directly (no interpolation, which the Q-family elements lack).
        """
        from firedrake import DirichletBC
        from ufl import zero
        block = space.sub(index) if len(space) > 1 else space
        return [DirichletBC(block, zero(), face.dirichlet_subdomain) for face in self.essential_faces]

    def essential_components(self):
        """The component each condition of essential_bcs acts on: None (the degrees of freedom are normal traces)."""
        return [None] * len(self.essential_faces)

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

    def initial_values(self, t):
        """The initial condition's expressions at time t, completed by ``complete_values`` when set.

        Thermal shallow-water models pass ``complete_values`` (dimswe.moist_thermodynamics), so in entropy form
        an initial condition that supplies the buoyancy density ``S`` also gives the boundary data of the
        prognostic entropy density ``Eta``.
        """
        values = self.initcond.get_value(self.mesh, t)
        return self.complete_values(values) if self.complete_values is not None else values

    def evaluate(self, xvars, t):
        """BoundaryState at time t (a Constant, possibly stage-substituted by the time steppers).

        Only meaningful with natural faces (has_natural): the measure of the state is that of
        the natural faces.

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
            values = self.initial_values(t)
            state = {name: values[name] for name in names}
            dfdx = self._raw_dfdx(state)
        transport_velocity, velocity = self._velocities(state, dfdx)
        return BoundaryState(self.measure, state, transport_velocity, velocity, self.homogeneous)

    def _raw_dfdx(self, state):
        """Pointwise functional derivatives of the Hamiltonian at state (no projection)."""
        expressions = {}
        self.hamiltonian.compute_raw_dfdx_expressions(state, None, None, expressions)
        return expressions


class H1Walls:
    """The walls of the H1 model (``advdens-cf-h1``): v . n = 0, strongly, on every face of a non-periodic box.

    The velocity is a CG vector field, so on a face normal to a coordinate direction one of its components is 0. The densities
    are transported by F = P(h v), whose normal component is constrained as well, and need no boundary term. The aux variables that
    stand for a velocity (F, and F_v = P(h v) of thermoviscousmetric) or its Laplacian (Q_v of hyperviscosity) get the same condition. The
    tangential velocity has the natural condition of each term: free slip.

    It has the part of BoundaryData's interface that the models, the brackets and the statistics use for walls.

    Args:
        config: MetriplecticBCConfig, all of whose faces are essential.
        initcond: the model's initial condition.
        mesh: the mesh.

    Raises:
        ValueError: natural faces, or faces that are not normal to a coordinate direction.
        NotImplementedError: the initial condition has a normal velocity on a wall.
    """

    has_natural = False
    has_essential = True
    measure = None
    #: (state variable, aux variables) with the condition
    constrained_names = ('v', ('F', 'F_v', 'Q_v'))

    def __init__(self, config, initcond, mesh):
        """Check the faces and the initial velocity."""
        natural = [face.name for face in config.natural_faces]
        if natural:
            raise ValueError("model.boundary_conditions: advdens-cf-h1 has walls only, so every face must be essential; got natural for "
                             + str(natural))
        self.essential_faces = config.essential_faces
        if any(face.direction not in ('x', 'y') for face in self.essential_faces):
            raise ValueError("advdens-cf-h1 supports walls on the faces left, right, bottom and top of a box only")
        self.essential_measure = config.essential_measure()
        self.mesh = mesh
        self._check_initial_velocity(initcond)

    def _check_initial_velocity(self, initcond, tolerance=1e-20):
        """Require v . n = 0 on the walls initially, relative to the squared velocity there (or 1)."""
        from firedrake import Constant, FacetNormal, assemble, inner
        velocity = initcond.get_value(self.mesh, Constant(0.0))['v']
        normal = inner(velocity, FacetNormal(self.mesh))
        size = assemble(normal ** 2 * self.essential_measure)
        if size > tolerance * max(1.0, assemble(inner(velocity, velocity) * self.essential_measure)):
            raise NotImplementedError("essential faces are walls only (v . n = 0); the normal velocity of the initial condition "
                                      + type(initcond).__name__ + " is not zero on them (integral of its square: " + repr(size) + ")")

    def essential_components(self):
        """The component each condition of essential_bcs acts on."""
        return [('x', 'y').index(face.direction) for face in self.essential_faces]

    def essential_bcs(self, space, index):
        """Homogeneous DirichletBCs on the normal component of block index (a CG vector) of space, one per face."""
        from firedrake import DirichletBC
        from ufl import zero
        block = space.sub(index) if len(space) > 1 else space
        return [DirichletBC(block.sub(component), zero(), face.dirichlet_subdomain)
                for component, face in zip(self.essential_components(), self.essential_faces)]


def build_h1_walls(parameters, mesh, initcond, variables):
    """The H1Walls of the H1 model, or None on a mesh without boundary faces."""
    config = MetriplecticBCConfig.from_parameters(parameters, mesh, variables)
    if not config.natural_faces and not config.essential_faces:
        return None
    return H1Walls(config, initcond, mesh)


def build_boundary_data(parameters, mesh, initcond, variables, hamiltonian, complete_values=None):
    """BoundaryData of a metriplectic model, or None when it has no boundary faces (periodic mesh)."""
    config = MetriplecticBCConfig.from_parameters(parameters, mesh, variables)
    if not config.natural_faces and not config.essential_faces:
        return None
    return BoundaryData(config, initcond, mesh, variables, hamiltonian, complete_values=complete_values)
