"""Boundary conditions of the shallow-water models CF, LP and H1 (TODO-diff-forms §1.6, §3, §4.7).

The faces of a non-periodic mesh come from the elliptic face registry
(dimswe.boundary_conditions.get_boundary_registry) and get one type each from
``model.boundary_conditions`` ('essential' | 'natural', the same parser as the elliptic problems).
Fully periodic meshes have no faces and need no entry.

Natural faces (CF, LP) get weak (exterior-facet) transport terms: the exterior state comes from the initial
condition, evaluated at the current (stage) time, and the transport velocity on the boundary is the
exterior one. Inflow faces therefore take their values from the initial condition, outflow faces
the interior values, and faces where the initial condition has no normal velocity are walls (no
mass, tracer or energy flux). With ``model.boundary_data: homogeneous`` the interior state and
velocity are used instead (extrapolation: free outflow, and inflow of the interior values).

Essential faces prescribe the normal velocity g . n of the initial condition, at all times. A face is a **wall** if g . n
vanishes on it, and **open** otherwise (split_essential_faces).

Walls (v . n = 0):

- CF: v . n = 0 and F . n = 0 for the mass flux F = dH/dv, both imposed strongly with homogeneous DirichletBCs (v in the
  stage solves, F in the aux solves of the time steppers);
- LP: its variables are n-forms (DG) without a trace. The transport terms have no boundary term, so nothing crosses the wall, and
  the diamond terms, which are their transposes, have none either. This is the weak form of u . n = 0: mass and energy are
  conserved exactly, and u . n vanishes at the walls with the discretization error only;
- H1 (H1Boundary): the component of the CG velocity normal to the wall is 0, strongly, and so are those of the aux variables that
  stand for a velocity or its Laplacian. The tangential velocity has the natural condition of each term: free slip.

Open essential faces (v . n = g . n):

- The densities and the tangential velocity get the terms of a natural face with data: they enter with the upwinded flux of g . n.
- CF and H1: v . n = g . n strongly. The degrees of freedom of v on these faces are the L2(face) projection of g . n
  (NormalVelocityData), so every facet carries the flux of the data, and a uniform state stays uniform to round-off. They belong
  to the state: the stage increments hold their time derivative. F has no condition there. It is the projection of h v, as on natural
  faces, and the boundary fluxes use the data and not F.
- LP: no trace, so the condition is weak and these faces are natural faces.

With ``model.boundary_data: homogeneous`` there are no data, so essential faces can only be walls.

The boundary data are frozen at the model's own initial condition: they are not rebuilt when the
initial condition is changed for optimization (TODO-diff-forms §4.8).
"""
from dataclasses import dataclass, field

import numpy as np

from .boundary_conditions import faces_of_type, get_boundary_registry, measure_for, parse_boundary_conditions
from .dg_forms import BoundaryTrace
from .meshes import get_mesh_type_dimension

# Allowed values of model.boundary_data.
BOUNDARY_DATA_MODES = ('initial-condition', 'homogeneous')

# Times (from the start of the run) at which a time-dependent normal velocity is evaluated to tell walls from open faces: its
# expression need not vanish symbolically on a wall. Irregular, so that they are not zeros of a periodic function.
WALL_CHECK_TIMES = (0.0, 0.3719, 1.1347, 4.7193)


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
        """The essential BoundaryFaces (walls and open faces), in registry order."""
        return faces_of_type(self.registry, self.face_bcs, 'essential') if self.registry else []

    def measure_of(self, faces):
        """Sum of the facet measures of faces (with quadrature_degree), or None if there are none."""
        measure = None
        for face in faces:
            face_measure = measure_for(face, degree=self.quadrature_degree)
            measure = face_measure if measure is None else measure + face_measure
        return measure

    def natural_measure(self):
        """Sum of the facet measures of the natural faces (with quadrature_degree), or None if there are none."""
        return self.measure_of(self.natural_faces)

    def essential_measure(self):
        """Sum of the facet measures of the essential faces (with quadrature_degree), or None if there are none."""
        return self.measure_of(self.essential_faces)


@dataclass
class BoundaryState:
    """Boundary data at one time: exterior state, boundary velocities and the measure of the faces with data.

    Attributes:
        measure: facet measure of the natural and the open essential faces.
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


def time_derivative_of_data(normal_velocity, name):
    """The normal velocity of the data and its time derivative, as functions of a time Constant.

    Args:
        normal_velocity: function t -> UFL expression of g . n (t may be a ufl.variable).
        name: the initial condition's name, for the error message.

    Returns:
        (function t -> g . n, function t -> d(g . n)/dt); the expressions are UFL Zeros where the data vanish symbolically.

    Raises:
        NotImplementedError: the data cannot be differentiated in t.
    """
    import ufl
    from firedrake import Constant
    from ufl.algorithms import expand_derivatives
    t0 = Constant(0.0)
    t = ufl.variable(t0)
    try:
        normal = expand_derivatives(ufl.as_ufl(normal_velocity(t)))
        # the derivative must be expanded: an unexpanded VariableDerivative cannot be assembled
        rate = expand_derivatives(ufl.diff(normal, t))
    except Exception as error:
        raise NotImplementedError("essential faces: the normal velocity of the initial condition " + name
                                  + " cannot be differentiated in time (" + repr(error) + ")") from error
    # the variable is only needed for ufl.diff
    return tuple(lambda time, expression=expression: ufl.replace(ufl.replace(expression, {t: t0}), {t0: time}) for expression in (normal, rate))


class NormalVelocityData:
    """The degrees of freedom of the velocity on the open essential faces, from the data g . n (CF and H1).

    They are the L2 projection of g . n on the faces: with the test functions w of the velocity space and the quadrature of the
    boundary terms,

        int_faces (v . n) (w . n) ds = int_faces (g . n) (w . n) ds.

    So the flux of v through every facet is that of the data, and also its moments with the traces of the densities: the cell
    terms of the transport (with v) and its boundary terms (with g) match. Only the degrees of freedom with a normal trace on
    these faces enter; the matrix is small and factored once.

    Args:
        space: the velocity space (H(div) or CG vectors; CG scalars in 1D).
        normal, rate: functions of a time Constant, g . n and its time derivative (time_derivative_of_data).
        measure: facet measure of the open faces.
        n: the FacetNormal.

    Attributes:
        steady: True if the data do not depend on time (their derivative is a UFL Zero).
    """

    def __init__(self, space, normal, rate, measure, n):
        """Assemble and factor the facet mass matrix."""
        from firedrake import Constant, TestFunction, TrialFunction, assemble
        from firedrake.petsc import PETSc
        from ufl.classes import Zero
        from .dg_forms import normal_component
        self.space = space
        self.time = Constant(0.0)
        test, trial = TestFunction(space), TrialFunction(space)
        self.steady = isinstance(rate(self.time), Zero)
        self._forms = {'value': normal(self.time) * normal_component(test, n) * measure}
        if not self.steady:
            self._forms['rate'] = rate(self.time) * normal_component(test, n) * measure
        self._assemblers = {}
        matrix = assemble(normal_component(trial, n) * normal_component(test, n) * measure, mat_type='aij').petscmat
        diagonal = matrix.getDiagonal()
        first, _ = matrix.getOwnershipRange()
        # the degrees of freedom with a normal trace on the faces have a positive diagonal entry, all others an empty row
        rows = first + np.flatnonzero(diagonal.array_r > 1e-12 * diagonal.max()[1])
        self._rows = PETSc.IS().createGeneral(rows.astype(PETSc.IntType), comm=matrix.getComm())
        block = matrix.createSubMatrix(self._rows, self._rows)
        self._solver = PETSc.KSP().create(comm=matrix.getComm())
        self._solver.setOperators(block)
        self._solver.setType('preonly')
        self._solver.getPC().setType('lu')
        self._solver.getPC().setFactorSolverType('mumps')
        self._solver.setUp()
        self._solution = block.createVecRight()

    def _evaluate(self, kind, time):
        """A Function with the projection of the data ('value') or their derivative ('rate') at a time, and 0 in the other degrees of freedom."""
        from firedrake import Function
        from .assembly import PersistentAssembler
        self.time.assign(float(time))
        if kind not in self._assemblers:
            self._assemblers[kind] = PersistentAssembler(self._forms[kind])
        assembler = self._assemblers[kind]
        assembler.assemble_flat()
        result = Function(self.space)
        with assembler.tensor.dat.vec as rhs, result.dat.vec_wo as values:
            part = rhs.getSubVector(self._rows)
            self._solver.solve(part, self._solution)
            rhs.restoreSubVector(self._rows, part)
            values.set(0.0)
            part = values.getSubVector(self._rows)
            self._solution.copy(part)
            values.restoreSubVector(self._rows, part)
        return result

    def value(self, time):
        """The velocity's degrees of freedom on the open faces at a time, as a Function that is 0 elsewhere."""
        return self._evaluate('value', time)

    def rate(self, time):
        """Their time derivative at a time."""
        return self._evaluate('rate', time)

    def stage_rates(self, time, dt, b, c):
        """The stage increments of these degrees of freedom in a Runge-Kutta step, as a list of numpy arrays, and the sum of the step.

        They are the derivatives g'(t + c_i dt) plus one correction for all stages, the difference between the exact change of the
        data over dt and the quadrature sum_i b_i g'(t + c_i dt). It is of the order of the method, so the order of the scheme
        does not change, and the step ends with the data of its end time exactly. No value has to be reset after the step, which the
        adjoint would have to know about.

        Args:
            time, dt: start and length of the step (floats).
            b, c: weights and abscissas of the method.

        Returns:
            ([array per stage], array): the owned values of the increments, and dt sum_i b_i times them.
        """
        change = self.value(time + dt).dat.data_ro - self.value(time).dat.data_ro
        derivatives = {float(ci): self.rate(time + float(ci) * dt).dat.data_ro.copy() for ci in set(map(float, c))}
        correction = change / dt - sum(float(bi) * derivatives[float(ci)] for bi, ci in zip(b, c))
        return [derivatives[float(ci)] + correction for ci in c], change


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
        essential_faces, essential_measure: the essential BoundaryFaces and their facet measure (None without them).
        wall_faces, wall_measure: those with no normal velocity in the data.
        open_faces: the other essential faces.
        measure: facet measure of the faces with data, natural and open essential (None without them).

    Raises:
        ValueError: in the 'initial-condition' mode, if the initial condition does not provide
            every state variable.
        NotImplementedError: if the normal velocity on the essential faces cannot be differentiated in time.
    """

    #: the model's aux variables with a condition on their normal trace: {name: 'walls' | 'all' (essential faces)}
    CONSTRAINED_AUX = {'F': 'walls'}
    #: whether the data must hold every state variable even if all faces are walls
    NEEDS_STATE = True

    def __init__(self, config, initcond, mesh, variables, hamiltonian, complete_values=None):
        self.config = config
        self.initcond = initcond
        # completes the initial condition's values (both thermodynamic densities; see initial_values)
        self.complete_values = complete_values
        self.mesh = mesh
        self.variables = variables
        self.hamiltonian = hamiltonian
        self.essential_measure = config.essential_measure()
        self.essential_faces = config.essential_faces
        self.homogeneous = config.boundary_data == 'homogeneous'
        if not self.homogeneous:
            from firedrake import Constant
            provided = self.initial_values(Constant(0.0))
            self._require(self._varlist() if self.NEEDS_STATE else ['v'], provided)
        self.wall_faces, self.open_faces = self.split_essential_faces()
        self.wall_measure = config.measure_of(self.wall_faces)
        self.measure = config.measure_of(config.natural_faces + self.open_faces)

    def _varlist(self):
        """The names of the state variables."""
        return self.variables.varlist

    def _require(self, names, provided):
        """Raise ValueError unless the initial condition's values contain the names."""
        missing = [name for name in names if name not in provided]
        if missing:
            raise ValueError("model.boundary_data: initial-condition needs the initial condition to provide "
                             + str(missing) + " (" + type(self.initcond).__name__ + " does not)")

    @property
    def has_natural(self):
        """True if the model has natural faces."""
        return bool(self.config.natural_faces)

    @property
    def has_data_faces(self):
        """True if there are faces with exterior-facet transport terms: natural or open essential ones."""
        return self.measure is not None

    @property
    def has_essential(self):
        """True if the model has essential faces (walls or open ones)."""
        return bool(self.essential_faces)

    @property
    def has_walls(self):
        """True if the model has walls: essential faces without normal velocity."""
        return bool(self.wall_faces)

    @property
    def constrained_variable(self):
        """The state variable whose normal trace is prescribed on the essential faces: v for CF, None for LP or without such faces."""
        momentum = self.variables.momentum
        return momentum.name if self.has_essential and momentum.has_trace else None

    def constrained_aux_faces(self, name):
        """The essential faces on which the normal trace of an aux variable is 0 (CONSTRAINED_AUX).

        F = P(h v) vanishes with v on the walls only. On open faces it is not constrained.
        """
        if self.constrained_variable is None or name not in self.CONSTRAINED_AUX:
            return []
        return self.wall_faces if self.CONSTRAINED_AUX[name] == 'walls' else self.essential_faces

    def report(self):
        """One line for the setup log: which essential faces are walls and which are open (None without essential faces)."""
        if not self.has_essential:
            return None
        parts = [label + ' ' + ', '.join(face.name for face in faces) for label, faces in (('walls', self.wall_faces), ('open', self.open_faces)) if faces]
        return 'essential faces: ' + '; '.join(parts)

    def _data_velocity(self, t):
        """The velocity of the initial condition at time t."""
        values = self.initial_values(t)
        state = {key: values[key] for key in self._varlist()}
        return self._velocities(state, self._raw_dfdx(state))[1]

    def _normal_velocity(self, t):
        """The normal velocity of the initial condition at time t."""
        from firedrake import FacetNormal
        from .dg_forms import normal_component
        return normal_component(self._data_velocity(t), FacetNormal(self.mesh))

    def split_essential_faces(self, tolerance=1e-20):
        """(walls, open faces): the essential faces without and with a normal velocity in the initial condition.

        On a wall the normal velocity and, if it depends on time, its time derivative (ufl.diff) vanish at the WALL_CHECK_TIMES,
        relative to the squared velocity on the essential faces (or 1).

        Raises:
            NotImplementedError: the data cannot be differentiated in t.
            ValueError: an open face with ``boundary_data: homogeneous``.
        """
        from firedrake import Constant, assemble, inner
        from ufl import as_ufl
        from ufl.algorithms import expand_derivatives
        from ufl.classes import Zero
        from ufl.domain import extract_domains
        self._normal_data = None
        if not self.has_essential:
            return [], []
        name = type(self.initcond).__name__
        if self.homogeneous and any(key not in self.initial_values(Constant(0.0)) for key in (self._varlist() if self.NEEDS_STATE else ['v'])):
            return self.essential_faces, []
        self._normal_data = normal, rate = time_derivative_of_data(self._normal_velocity, name)
        t = Constant(0.0)
        velocity = self._data_velocity(t)
        speed = expand_derivatives(as_ufl(inner(velocity, velocity)))
        # (a domain-free speed, for example a constant velocity, keeps the unit scale)
        has_scale = not isinstance(speed, Zero) and bool(extract_domains(speed))
        steady = isinstance(rate(t), Zero)
        measures = {face.name: self.config.measure_of([face]) for face in self.essential_faces}
        is_open = dict.fromkeys(measures, False)
        start = float(getattr(self.initcond, 'get_t0', lambda: 0.0)())
        for time in WALL_CHECK_TIMES[:1] if steady else WALL_CHECK_TIMES:
            t.assign(start + time)
            scale = max(1.0, abs(assemble(speed * self.essential_measure))) if has_scale else 1.0
            for value in (normal(t), rate(t)):
                # zero data (for example a wall velocity given as 0) have no domain and nothing to check
                if isinstance(value, Zero):
                    continue
                for face, measure in measures.items():
                    is_open[face] = is_open[face] or assemble(value * value * measure) > tolerance * scale
        walls = [face for face in self.essential_faces if not is_open[face.name]]
        open_faces = [face for face in self.essential_faces if is_open[face.name]]
        if open_faces and self.homogeneous:
            raise ValueError("essential faces " + str([face.name for face in open_faces]) + ": the normal velocity of the initial condition "
                             + name + " is not zero on them, and model.boundary_data: homogeneous gives them none. Use "
                             "boundary_data: initial-condition, or natural faces")
        return walls, open_faces

    def normal_velocity_data(self, space):
        """The NormalVelocityData of the open essential faces in the velocity space, or None without such faces or without a trace (LP).

        Args:
            space: the space of the velocity, or its block of the state space.
        """
        from firedrake import FacetNormal
        if not self.open_faces or self.constrained_variable is None:
            return None
        return NormalVelocityData(space, *self._normal_data, self.config.measure_of(self.open_faces), FacetNormal(self.mesh))

    def essential_bcs(self, space, index, faces=None):
        """Homogeneous DirichletBCs (zero normal trace) on essential faces, on block index of space.

        Used for the CF velocity v (x space) and the mass flux F (aux space): both are H(div)
        (n-1)-forms, whose DirichletBC constrains the normal trace. The value is a UFL zero, which
        DirichletBC assigns directly (no interpolation, which the Q-family elements lack). On open faces they hold for
        the part of the velocity's increments that the stages solve for; the data are added to it (dimswe.timestepping).

        faces: some of the essential faces (default: all).
        """
        from firedrake import DirichletBC
        from ufl import zero
        block = space.sub(index) if len(space) > 1 else space
        return [DirichletBC(block, zero(), face.dirichlet_subdomain) for face in (self.essential_faces if faces is None else faces)]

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

        Only meaningful with faces that have data (has_data_faces): the measure of the state is that of
        the natural and the open essential faces.

        xvars are the interior fields (state and, when available, functional derivatives); they
        are used in the 'homogeneous' mode, where the interior functional derivatives are taken from
        xvars or, when absent (diagnostics, statistics), computed from the interior state.
        """
        names = self._varlist()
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


class H1Boundary(BoundaryData):
    """The boundary of the H1 model (``advdens-cf-h1``) on a non-periodic box: essential faces only, walls or open ones.

    The velocity is a CG vector field, so on a face normal to a coordinate direction one of its components is prescribed, strongly.

    - Walls: it is 0. The densities are transported by F = P(h v), whose normal component is 0 as well, so no equation needs a boundary
      term. F_v = P(h v) of thermoviscousmetric gets the same condition. The tangential velocity has the natural condition of each
      term: free slip.
    - Open faces: it is that of the data. The densities, the DG tracers and the tangential velocity get boundary terms with the data
      (AdvDensCF_H1_Dynamics, DG1LimiterTransport). F and F_v are not constrained.
    - The Laplacian Q_v of the hyperviscosity has no normal component on either: the second condition that a fourth-order term needs
      besides the one on v. It holds for data with a vanishing Laplacian.

    Args:
        config: MetriplecticBCConfig, all of whose faces are essential.
        initcond, mesh, variables, complete_values: as for BoundaryData.

    Raises:
        ValueError: natural faces, or faces that are not normal to a coordinate direction.
    """

    CONSTRAINED_AUX = {'F': 'walls', 'F_v': 'walls', 'Q_v': 'all'}
    NEEDS_STATE = False

    def __init__(self, config, initcond, mesh, variables, complete_values=None):
        """Check the faces, then set up the data."""
        natural = [face.name for face in config.natural_faces]
        if natural:
            raise ValueError("model.boundary_conditions: advdens-cf-h1 has essential faces only (walls, or open faces where the initial "
                             "condition has a normal velocity); got natural for " + str(natural))
        if any(face.direction not in ('x', 'y') for face in config.essential_faces):
            raise ValueError("advdens-cf-h1 supports boundary conditions on the faces left, right, bottom and top of a box only")
        BoundaryData.__init__(self, config, initcond, mesh, variables, None, complete_values=complete_values)
        if self.open_faces:
            from firedrake import Constant
            self._require(self._varlist(), self.initial_values(Constant(0.0)))

    def _varlist(self):
        """The names of the state variables."""
        return self.variables.get_varlist()

    @property
    def constrained_variable(self):
        """The velocity."""
        return 'v'

    def _data_velocity(self, t):
        """The velocity of the initial condition at time t (walls need no other variable)."""
        return self.initial_values(t)['v']

    def _raw_dfdx(self, state):
        """Nothing: the velocity is a state variable."""
        return {}

    def _velocities(self, state, dfdx):
        """(transport velocity, physical velocity): both are v."""
        return state['v'], state['v']

    def essential_components(self):
        """The component each condition of essential_bcs acts on."""
        return [self._component(face) for face in self.essential_faces]

    @staticmethod
    def _component(face):
        """The component of a vector normal to a face."""
        return ('x', 'y').index(face.direction)

    def essential_bcs(self, space, index, faces=None):
        """Homogeneous DirichletBCs on the normal component of block index (a CG vector) of space, one per face (default: all essential ones)."""
        from firedrake import DirichletBC
        from ufl import zero
        block = space.sub(index) if len(space) > 1 else space
        return [DirichletBC(block.sub(self._component(face)), zero(), face.dirichlet_subdomain)
                for face in (self.essential_faces if faces is None else faces)]


def build_h1_boundary(parameters, mesh, initcond, variables, complete_values=None):
    """The H1Boundary of the H1 model, or None on a mesh without boundary faces."""
    config = MetriplecticBCConfig.from_parameters(parameters, mesh, variables)
    if not config.natural_faces and not config.essential_faces:
        return None
    return H1Boundary(config, initcond, mesh, variables, complete_values=complete_values)


def build_boundary_data(parameters, mesh, initcond, variables, hamiltonian, complete_values=None):
    """BoundaryData of a metriplectic model, or None when it has no boundary faces (periodic mesh)."""
    config = MetriplecticBCConfig.from_parameters(parameters, mesh, variables)
    if not config.natural_faces and not config.essential_faces:
        return None
    return BoundaryData(config, initcond, mesh, variables, hamiltonian, complete_values=complete_values)
