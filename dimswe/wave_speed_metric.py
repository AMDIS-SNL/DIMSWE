"""The metric bracket ``wavespeedmetric``: characteristic (wave-speed) penalties of the LP model that conserve the total energy.

In LP the depth, the buoyancy and the momentum are all discontinuous, so gravity waves couple the cells only through the facet terms. The Poisson
bracket upwinds those by the flow velocity, which is far below the wave speed ``c``: for a wave the facet values are averages, and DG with averaged facet
values loses an order for odd polynomial degrees (order 2: linear densities). The usual remedy, the penalties of a Riemann solver, dissipates energy.
Here they are the two facet terms of a metric bracket, so the kinetic and potential energy that they take from the jumps returns as heat (buoyancy
or entropy), the total energy is exact before time discretization and the entropy grows.
"""
import dataclasses
import math
import warnings

from .dg_forms import llf_speed, normal_component, upwind_alpha
from .operators import BracketBase
from .rk_tableaux import EXPLICIT_TABLEAUX
from .tangency import tangential
from .thermoviscous import DiffusiveTimeStep, lie_split_stage
from .ufl_helpers import ufl_attribute

WAVESPEEDMETRIC = 'wavespeedmetric'


@dataclasses.dataclass(frozen=True)
class WaveSpeedConfig:
    """The parsed ``wavespeedmetric`` block.

    Attributes:
        alpha_depth: weight of the mass flux driven by the jump of the pressure (1: that of an upwind flux for gravity waves, 0: none).
        alpha_velocity: weight of the pressure driven by the jump of the normal velocity (the same scale).
    """

    alpha_depth: float = 1.0
    alpha_velocity: float = 1.0


def parse_wave_speed_config(parameters):
    """Parse and check the ``wavespeedmetric`` block (absent: both weights 1).

    Raises:
        ValueError: unknown keys, a weight that is not a finite number ``>= 0``, or both weights 0.
    """
    block = dict(parameters.get(WAVESPEEDMETRIC) or {})
    names = tuple(field.name for field in dataclasses.fields(WaveSpeedConfig))
    unknown = sorted(set(block) - set(names))
    if unknown:
        raise ValueError("unknown " + WAVESPEEDMETRIC + " keys " + str(unknown) + "; allowed: " + str(list(names)))
    for name, value in block.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not (math.isfinite(value) and value >= 0):
            raise ValueError(WAVESPEEDMETRIC + "." + name + " must be a number >= 0, got " + repr(value))
    config = WaveSpeedConfig(**{name: float(value) for name, value in block.items()})
    if config.alpha_depth == 0 and config.alpha_velocity == 0:
        raise ValueError(WAVESPEEDMETRIC + ": both weights are 0; remove it from model.metric_bracket instead")
    return config


def check_wave_speed_formulation(names, formulation):
    """Require the LP model for ``wavespeedmetric``.

    Args:
        names: the metric brackets of the model.
        formulation: ``'cf'``, ``'lp'`` or ``'h1'``.

    Raises:
        ValueError: for CF and H1, whose normal velocity does not jump between cells.
    """
    if WAVESPEEDMETRIC in names and formulation != 'lp':
        raise ValueError("model.metric_bracket " + WAVESPEEDMETRIC + " is for the LP model (poisson_bracket: lp). The normal velocity of "
                         + formulation.upper() + " is continuous, and its gravity waves have the full order without it")


def penalty_time_step(parameters, config, dim, triangles, cell_size, wave_speed, dt):
    """The explicit stability rule of the penalties: ``dt_sub · λ_max ≤ β_R``, with β_R the method's limit on the negative real axis.

    ``λ_max = max(α_h, α_u) d (k + 1)(k + 2) c/Δx`` with ``k = order − 1`` is the largest eigenvalue on squares or cubes with ``d`` dimensions, and on
    triangles, with their shorter leg as Δx, it is at most 1.2 times that (measured for k = 1, 2). The Poisson bracket's eigenvalues are
    imaginary and about half as large, so with weights of 1 the penalties decide, and the largest step is about half of that without them.

    Args:
        parameters: the full cfg dict.
        config: WaveSpeedConfig.
        dim: spatial dimension.
        triangles: whether the cells are triangles.
        cell_size: Δx, the smallest cell.
        wave_speed: c.
        dt: the full time step.

    Returns:
        DiffusiveTimeStep, or None when the rule is not known: a method without tableau, no numeric ``dt``, or no stage that advances the bracket.
    """
    method = parameters['timestepping'].get('method')
    stage = lie_split_stage(parameters, WAVESPEEDMETRIC) if method == 'LieSplit' else (method, 1)
    if stage is None or stage[0] not in EXPLICIT_TABLEAUX or isinstance(dt, bool) or not isinstance(dt, (int, float)):
        return None
    degree = parameters['spatial-discretization']['order'] - 1
    constant = (1.2 if triangles else 1.0) * dim * (degree + 1) * (degree + 2)
    rate = max(config.alpha_depth, config.alpha_velocity) * constant * wave_speed / cell_size
    return DiffusiveTimeStep(stage[0], stage[1], dt / stage[1] * rate, EXPLICIT_TABLEAUX[stage[0]].real_limit)


def _restricted_jump(value):
    """``a⁺ − a⁻``, or None for a derivative that is zero or constant in space (None or a number)."""
    return None if value is None or isinstance(value, (int, float)) else value('+') - value('-')


def _average(value):
    """``(a⁺ + a⁻)/2`` (a plain number is its own average)."""
    return value if isinstance(value, (int, float)) else 0.5 * (value('+') + value('-'))


class WaveSpeedMetricBracket(BracketBase):
    """Wave-speed penalties on the facets of LP as a metric bracket (``wavespeedmetric``).

    With ``[a] = a⁺ − a⁻``, ``{a}`` the average, ``R[F] = {F_S}/{H_S}`` (in entropy form ``Eta`` in place of ``S``) and the ratios ``r_a = a/h`` of
    the transported densities, the bracket is

        (F, G) = ∫ α_h {h} T/(2c) X[F] X[G] + α_u {h} c T/2 Y[F] Y[G] dS,        T = 1/R[S],   c = √{S},

        X[F] = x[F] − R[F] x[H],   x[F] = [F_h] + {u}·[F_m] + Σ_a r̄_a [F_a],
        Y[F] = y[F] − R[F] y[H],   y[F] = [F_m · n].

    - ``x[F]`` is the change of F when a unit of mass moves from the '-' to the '+' side, with the velocity ``{u}`` and the ratios ``r̄_a``. For the energy the
      kinetic parts cancel, and ``x[H]`` is the jump of the Bernoulli function, ``[p]/h`` for the thermal pressure ``p = h S/2``. So the
      first term is the mass flux ``α_h {h}/(2c) x[H]`` from high to low pressure. Uniform velocities, buoyancies and tracers stay uniform.
    - The second term is the pressure ``α_u {h} c/2 [u · n]`` where the cells collide.

    These are the fluxes of an upwind scheme for gravity waves. Both forces annihilate the energy, so the work of the two fluxes is returned as buoyancy (or
    entropy), half to each side. Before time discretization energy, mass, tracers and on flat meshes momentum are conserved to round-off, and the entropy
    production is non-negative. For small waves the heat is of second order in the amplitude.

    A lake at rest over topography stays at rest: there ``x[H] = s₀ [P(h/2 + b)] + [P(S/2)]``, which is 0 because ``P(h + b)`` is constant.

    On walls, where LP has ``u · n = 0`` only weakly, the penalty is that of the mirrored state: the pressure ``α_u h c (u · n)``, with its work returned as heat.

    Entropy: in buoyancy form ``x[S]`` is not exactly 0. It is of third order in the jumps for the averages ``r̄_a = {r_a}`` used there. It is kept (with the
    projected derivative ``dSdh``), so that the sign of the entropy production does not depend on the resolution. In entropy form ``x[S] = 0`` exactly
    for any ratio, and the ratios are upwinded in the direction of the mass flux, which the local bounds of the ratio limiter need.

    The inactive densities (tracers, and the water of the buoyancy form) are carried by the mass flux with an upwinded ratio: ``j {r} + λ [r]/2`` with
    ``λ = √(j² + (δ{h})²) ≥ |j|``, so the cell means of the limited ones stay non-negative. The part with λ is mixing at fixed energy, outside the bracket.

    Args:
        parameters: the configuration (``wavespeedmetric`` block, ``timestepping``).
        spaces: the model's spaces (None during symbolic tracing).
        vars: the LP variable set (buoyancy or entropy form).
        hamiltonian: the model's Hamiltonian (its derivatives ``u``, ``B_h``, ``B_S`` or ``B_Eta``, ``B_Qv`` are read).
        thermodynamics: the model's ModelThermodynamics.
        entropy_functional: the model's MoistEntropy, in buoyancy form with ``depth_derivative``.
        initcond: the initial condition (``g`` and ``H0`` give the wave speed of the time-step check).
        bracket: the model's LiePoisson_AdvectedQuantities_Bracket: its limited values, upwind switches and walls.

    Raises:
        ValueError: an invalid block, or a ``LieSplit`` without an entry for the bracket.
    """

    name = WAVESPEEDMETRIC

    def __init__(self, parameters, spaces, vars, hamiltonian, thermodynamics, entropy_functional, initcond, bracket):
        """Parse the block and collect the densities that the mass flux carries."""
        self.config = parse_wave_speed_config(parameters)
        if parameters['timestepping']['method'] == 'LieSplit' and lie_split_stage(parameters, self.name) is None:
            raise ValueError('model.metric_bracket lists ' + self.name + ', but no entry of timestepping.termlist advances it; list it with the '
                             'model: [model, ' + self.name + ']')
        self.spaces = spaces
        self.vars = vars
        self.hamiltonian = hamiltonian
        self.thermodynamics = thermodynamics
        self.entropy_functional = entropy_functional
        self.bracket = bracket
        self.momentum = vars.momentum
        self.thermo_variable = vars.entropy_name
        self.depth = vars.get_variable('h')
        self.carried = [var for var in bracket.active if var.is_density and var.name != 'h']
        self.tracers = [var for var in bracket.inactive if var.is_density]
        self.parameters = parameters
        self.rest_speed = math.sqrt(float(initcond.g) * float(initcond.H0))
        self.time_step = None
        if spaces is not None:
            from .metric_brackets import smallest_cell_size
            self.cell_size = smallest_cell_size(spaces.mesh)
            if parameters['timestepping'].get('dt_type', 'direct') == 'direct':
                self.set_timestep(parameters['timestepping'].get('dt'))

    def set_timestep(self, dt):
        """Check the time step against the stability limit of the penalties, with the wave speed at rest (a warning beyond it).

        The model calls it again when ``dt_type: cfl`` has computed the step.
        """
        cell = self.spaces.mesh.ufl_cell()
        self.time_step = penalty_time_step(self.parameters, self.config, ufl_attribute(self.spaces.mesh, 'topological_dimension'),
                                           ufl_attribute(cell, 'cellname') == 'triangle', self.cell_size, self.rest_speed, dt)
        if self.time_step is not None and self.time_step.ratio > 1:
            warnings.warn(self.name + ': the time step is too large for the penalties: ' + str(self.time_step) + '; reduce dt (or cfl_const) by the '
                          'factor ' + format(self.time_step.ratio, '.3g'), stacklevel=2)

    def setup_report(self):
        """Lines for the setup log: the weights and the time-step ratio."""
        lines = [self.name + ': alpha_depth = ' + format(self.config.alpha_depth, 'g') + ', alpha_velocity = ' + format(self.config.alpha_velocity, 'g')]
        return lines if self.time_step is None else lines + [self.name + ': ' + str(self.time_step)]

    # --- derivatives it reads -------------------------------------------------------------

    def hamiltonian_aux_names(self):
        """The energy derivatives read: ``u``, and those of the active densities."""
        return [self.momentum.dfdx_name, self.depth.dfdx_name] + [var.dfdx_name for var in self.carried]

    def entropy_aux_names(self):
        """The entropy derivatives read: ``dSdh``, ``dSdS`` and with moisture ``dSdQv`` (none in entropy form)."""
        return list(self.entropy_functional.get_aux_vars_list())

    def derivative_sources(self):
        """[(functional, aux names)]: the projected derivatives the bracket reads, for the statistics."""
        return [(self.hamiltonian, self.hamiltonian_aux_names()), (self.entropy_functional, self.entropy_aux_names())]

    def _energy_slot(self, xvars):
        """The energy's derivatives by state variable. Those of the inactive water (``−L``) are constant and left out."""
        return {var.name: xvars[var.dfdx_name] for var in [self.momentum, self.depth] + self.carried}

    def _entropy_slot(self, xvars):
        """The entropy's derivatives by state variable: ``dSdh``, ``dSdS``, ``dSdQv``, or 1 for ``Eta``."""
        if self.thermo_variable == 'Eta':
            return {'Eta': 1.0}
        return {name[len('dSd'):]: xvars[name] for name in self.entropy_aux_names()}

    # --- the bracket ----------------------------------------------------------------------

    def _ratio(self, var, xvars, limited=True):
        """``a/h`` of a density, of the transported (limited) values or of the state itself."""
        if not limited:
            return xvars[var.name] / xvars['h']
        return self.bracket.transported_value(var, xvars) / self.bracket.transported_value(self.depth, xvars)

    def _heating(self, slot, energy):
        """``R[F]``."""
        return _average(slot.get(self.thermo_variable, 0.0)) / _average(energy[self.thermo_variable])

    def _mass_jump(self, slot, velocity, ratios):
        """``x[F]`` (the class docstring), or 0."""
        total = 0
        depth, momentum = _restricted_jump(slot.get('h')), slot.get(self.momentum.name)
        if depth is not None:
            total = total + depth
        if momentum is not None:
            from firedrake import inner
            total = total + inner(_average(velocity), _restricted_jump(tangential(momentum)))
        for name, ratio in ratios.items():
            jump = _restricted_jump(slot.get(name))
            if jump is not None:
                total = total + ratio * jump
        return total

    def _velocity_jump(self, slot):
        """``y[F]``, or 0: the sum of the normal components out of the two cells, which on a sphere have different normals."""
        momentum = slot.get(self.momentum.name)
        if momentum is None:
            return 0
        normal, momentum = self.spaces.n, tangential(momentum)
        return normal_component(momentum('+'), normal('+')) + normal_component(momentum('-'), normal('-'))

    def _squared_speed(self, xvars, coeff):
        """``S`` of a state, the square of the wave speed."""
        if self.thermo_variable == 'S':
            return xvars['S']
        h = xvars['h']
        return h * self.thermodynamics.entropy_for(coeff).vartheta(xvars['Eta'] / h, xvars['Qv'] / h if self.thermodynamics.moist else None)

    def _facet_ratios(self, xvars, speed, energy, velocity, limited):
        """``{density: r̄}`` of the carried and the inactive densities: averages, in entropy form upwinded for the active ones (the class docstring)."""
        ratios = {var.name: self._ratio(var, xvars, limited) for var in self.carried + self.tracers}
        means = {name: _average(ratio) for name, ratio in ratios.items()}
        if self.thermo_variable == 'S':
            return means
        # the velocity of the mass flux, with averaged ratios: it only decides the upwind side
        flow = self._mass_jump(energy, velocity, means) / (2.0 * speed)
        for var in self.carried:
            means[var.name] = means[var.name] + 0.5 * upwind_alpha(self.bracket.limited_flux(var), flow) * _restricted_jump(ratios[var.name])
        return means

    def channels(self, xvars, coeff, limited=True):
        """The interior-facet squares at a state: a list of ``(weight, force)``, with force a function of a slot that gives ``X[F]`` or ``Y[F]``.

        limited: take the ratios from the limited values, which need the aux variables of the limiter (a time stage), or from the state.
        """
        from firedrake import sqrt
        energy, entropy = self._energy_slot(xvars), self._entropy_slot(xvars)
        velocity = tangential(energy[self.momentum.name])
        speed = sqrt(_average(self._squared_speed(xvars, coeff)))
        temperature, depth = 1.0 / self._heating(entropy, energy), _average(xvars['h'])
        channels = []
        if self.config.alpha_depth > 0:
            ratios = self._facet_ratios(xvars, speed, energy, velocity, limited)
            work = self._mass_jump(energy, velocity, ratios)
            channels.append((self.config.alpha_depth * depth * temperature / (2.0 * speed),
                             lambda F: self._mass_jump(F, velocity, ratios) - self._heating(F, energy) * work))
        if self.config.alpha_velocity > 0:
            collision = self._velocity_jump(energy)
            channels.append((self.config.alpha_velocity * depth * speed * temperature / 2.0,
                             lambda F: self._velocity_jump(F) - self._heating(F, energy) * collision))
        return channels

    def _wall_channel(self, xvars, coeff):
        """The square of the walls, ``(weight, force)`` as in channels, or None without walls or velocity penalty."""
        if self.bracket.wall_measure is None or self.config.alpha_velocity == 0:
            return None
        from firedrake import sqrt
        energy, entropy = self._energy_slot(xvars), self._entropy_slot(xvars)
        thermal, normal = self.thermo_variable, self.spaces.n
        collision = normal_component(energy[self.momentum.name], normal)
        temperature = energy[thermal] / entropy[thermal]

        def force(slot):
            """``F_m · n − (F_S/H_S) u · n``."""
            momentum = slot.get(self.momentum.name)
            own = 0 if momentum is None else normal_component(momentum, normal)
            return own - slot.get(thermal, 0.0) / energy[thermal] * collision

        return self.config.alpha_velocity * xvars['h'] * sqrt(self._squared_speed(xvars, coeff)) * temperature, force

    def _bracket(self, F, G, xvars, coeff, limited=True):
        """``(F, G)`` for two slots, as a UFL form (limited: see channels)."""
        terms = [weight * force(F) * force(G) * self.spaces.dS for weight, force in self.channels(xvars, coeff, limited)]
        wall = self._wall_channel(xvars, coeff)
        if wall is not None:
            weight, force = wall
            terms.append(weight * force(F) * force(G) * self.bracket.wall_measure)
        return sum(terms[1:], terms[0])

    def _tracer_mixing(self, xvars, coeff, xhats):
        """The part ``λ [r]/2`` of the fluxes of the inactive densities (class docstring), as a form with the sign of ``rhs``; 0 without them."""
        if self.config.alpha_depth == 0:
            return 0
        form = 0
        weight, force = self.channels(xvars, coeff)[0]
        for var in self.tracers:
            strength = 1.0 if var.name in self.bracket.bounds else self.bracket.alpha_s.alpha_s
            if strength == 0:
                continue
            speed = llf_speed(weight * force(self._entropy_slot(xvars)), self.bracket.alpha_s.width * _average(xvars['h']))
            form = form + 0.5 * strength * speed * _restricted_jump(self._ratio(var, xvars)) * _restricted_jump(xhats[var.name]) * self.spaces.dS
        return form

    def rhs(self, xvars, t, coeff, xhats):
        """``−(x̂, S)`` plus the mixing of the inactive densities (``M ẋ + rhs = 0``)."""
        tests = {var.name: xhats[var.name] for var in [self.momentum, self.depth] + self.carried + self.tracers}
        return self._tracer_mixing(xvars, coeff, xhats) - self._bracket(tests, self._entropy_slot(xvars), xvars, coeff)

    # --- statistics -----------------------------------------------------------------------

    def production_processes(self):
        """``('waves',)``."""
        return ('waves',)

    def entropy_production_forms(self, xvars, coeff):
        """``{'waves': (S, S)}``, each term of which is non-negative, for the ratios of the state itself: the statistics have no limited values."""
        entropy = self._entropy_slot(xvars)
        return {'waves': self._bracket(entropy, entropy, xvars, coeff, limited=False)}
