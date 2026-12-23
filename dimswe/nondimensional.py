"""Units and flow numbers of the nondimensional thermal shallow-water models.

Plan: ``plans/nondimensional-tswe-plan.md``. The models (``tswe``, ``mtswe``; CF, LP, H1) are written
in gravity-wave units: the domain length ``L``, the gravity-wave speed ``c = sqrt(g H0)``, the mean
depth ``H0`` and the reference saturation humidity ``q0``. The time unit is then ``L/c`` and the unit
of buoyancy is ``c²/H0 = g``, so the equations keep exactly the form they have in SI units, with
``g = H0 = q0 = 1``. The only number left in the dry equations is the Coriolis parameter.

A run is specified by two of three flow numbers, built from the case's velocity scale ``V`` and flow
length ``ℓ`` (for example a vortex radius):

    Ro = V/(f ℓ),     Fr = V/c,     Bu = (c/(f ℓ))²,     Ro = Fr sqrt(Bu).

In model units, with ``ℓ* = ℓ/L``, the velocity scale is ``Fr``, the Coriolis parameter is
``1/(sqrt(Bu) ℓ*)``, and a depth anomaly in geostrophic balance with the flow is of order ``Ro/Bu``.

This module is pure Python (no Firedrake or UFL), so cfg tools and tests can use it anywhere:

- ``Units``: the unit of every state variable, to relate model units and SI units;
- ``FlowNumbers`` and ``read_flow_numbers``: the flow numbers of an ``initial-conditions`` section;
- ``read_transport_numbers`` and ``transport_report``: viscosity and diffusivities from ``Re``, ``Pr`` and ``Sc``;
- ``is_shallow_water``: whether a cfg is one of these models, whose units are the ones above;
- ``check_model_units``: refuses a cfg that is still in SI units.
"""
import dataclasses
import math
import numbers
from typing import Any

#: The flow-number keys of the ``initial-conditions`` section.
FLOW_NUMBER_KEYS = ('Bu', 'Ro', 'Fr')

#: Unit of each state variable as exponents of (velocity, depth, humidity). ``S`` and the DIMSWE
#: entropy's ``Eta`` are depth times buoyancy, ``H0 g = c²``.
STATE_UNIT_EXPONENTS = {
    'h': (0, 1, 0),
    'v': (1, 0, 0),
    'm': (1, 1, 0),
    'S': (2, 0, 0),
    'Eta': (2, 0, 0),
    'Qv': (0, 1, 1),
    'Qc': (0, 1, 1),
    'Qr': (0, 1, 1),
}


def _is_number(value):
    """True for a plain real number (not a bool, not a symbolic value)."""
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


# ------------------------------------------------------------------------------------------ units
@dataclasses.dataclass(frozen=True)
class Units:
    """The gravity-wave units of a thermal shallow-water setup, in SI units.

    A value in SI units divided by its unit is the value in model units.

    Attributes:
        length: domain length ``L`` (m).
        depth: mean depth ``H0`` (m).
        gravity: gravitational acceleration ``g`` (m/s²), also the unit of buoyancy.
        humidity: reference saturation humidity ``q0``.
    """

    length: float
    depth: float
    gravity: float
    humidity: float = 1.0

    def __post_init__(self):
        """Check that every unit is a positive, finite number."""
        for field in dataclasses.fields(self):
            value = getattr(self, field.name)
            if not (_is_number(value) and math.isfinite(value) and value > 0):
                raise ValueError('the unit ' + field.name + ' must be a positive number, got ' + repr(value))

    @property
    def velocity(self):
        """The gravity-wave speed ``c = sqrt(g H0)``."""
        return math.sqrt(self.gravity * self.depth)

    @property
    def time(self):
        """``L/c``, the time a gravity wave takes to cross the domain."""
        return self.length / self.velocity

    @property
    def coriolis(self):
        """``c/L``, the unit of the Coriolis parameter."""
        return self.velocity / self.length

    @property
    def beta(self):
        """``c/L²``, the unit of the β-plane parameter."""
        return self.velocity / self.length ** 2

    @property
    def latent_energy(self):
        """``g H0/q0``, the unit of ``thermodynamics.L`` (the energy unit per unit humidity)."""
        return self.gravity * self.depth / self.humidity

    def state(self, name):
        """The unit of a state variable of the shallow-water models.

        ``Eta`` has this unit for the DIMSWE entropy only: the ideal-gas entropy ``c ln θ`` also shifts
        by a constant when the unit of ``θ`` changes. Tracers are not listed (their unit depends on
        their form degree).

        Args:
            name: one of ``STATE_UNIT_EXPONENTS``.

        Raises:
            KeyError: a variable without a known unit.
        """
        if name not in STATE_UNIT_EXPONENTS:
            raise KeyError('no unit is known for the variable ' + repr(name))
        velocity, depth, humidity = STATE_UNIT_EXPONENTS[name]
        return self.velocity ** velocity * self.depth ** depth * self.humidity ** humidity


# ----------------------------------------------------------------------------------- flow numbers
@dataclasses.dataclass(frozen=True)
class FlowNumbers:
    """The flow numbers of a run (see the module docstring), as ``read_flow_numbers`` returns them.

    Attributes:
        Bu: Burger number (> 0), ``math.inf`` without rotation, or None for a case with no rotation at
            all (1D).
        Ro: Rossby number, or None for a case without a velocity scale. Infinite without rotation.
        Fr: Froude number, or None for a case without a velocity scale.
        flow_length: the case's flow length ``ℓ*`` as a fraction of the domain length.
    """

    Bu: Any
    Ro: Any
    Fr: Any
    flow_length: float

    @property
    def coriolis(self):
        """The Coriolis parameter in model units, ``1/(sqrt(Bu) ℓ*)`` (0 without rotation)."""
        if self.Bu is None or math.isinf(self.Bu):
            return 0.0
        return 1.0 / (math.sqrt(self.Bu) * self.flow_length)

    @property
    def depth_anomaly(self):
        """``Ro/Bu``: the size, relative to ``H0``, of a depth anomaly in geostrophic balance with the flow.

        None without rotation or without a velocity scale.
        """
        if self.Ro is None or self.Bu is None or math.isinf(self.Bu):
            return None
        return self.Ro / self.Bu


def _flow_number(name, value, where):
    """Check one flow number and return it (a float, or a symbolic value unchanged).

    Strings such as ``inf`` or ``1e-3``, which YAML does not read as numbers, are converted.

    Args:
        name: ``'Bu'``, ``'Ro'`` or ``'Fr'``.
        value: the cfg value.
        where: the case's name, for the messages.

    Raises:
        ValueError: not a number, or out of range (``Bu > 0``, possibly infinite; ``Ro, Fr >= 0`` and finite).
    """
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            raise ValueError(where + ': initial-conditions.' + name + ' must be a number, got ' + repr(value)) from None
    if isinstance(value, (bool, list, tuple, dict)):
        raise ValueError(where + ': initial-conditions.' + name + ' must be a number, got ' + repr(value))
    if not _is_number(value):
        if name == 'Bu':
            raise ValueError(where + ': initial-conditions.Bu sets the Coriolis parameter, which is fixed when the model '
                             'is built, so it must be a plain number (it cannot be optimized)')
        return value
    value = float(value)
    if name == 'Bu':
        if not value > 0:
            raise ValueError(where + ': initial-conditions.Bu must be positive (.inf: no rotation), got ' + repr(value))
    elif not (value >= 0 and math.isfinite(value)):
        raise ValueError(where + ': initial-conditions.' + name + ' must be non-negative and finite, got ' + repr(value))
    return value


def read_flow_numbers(section, flow_length, defaults, name='initial condition'):
    """Resolve ``Bu``, ``Ro`` and ``Fr`` of an ``initial-conditions`` section.

    Two of the three are independent. The rules, for a case with a velocity scale:

    - ``Bu`` and ``Ro``, ``Bu`` and ``Fr``, or ``Ro`` and ``Fr``: the third is derived;
    - ``Ro`` or ``Fr`` alone: with the case's default ``Bu``;
    - ``Bu`` alone: with the case's default ``Ro``;
    - none: the case's defaults;
    - all three: an error, even when they agree, so it is always clear which two a sweep varies.

    ``Bu: .inf`` is a flow without rotation; its strength can only be given by ``Fr``. A case without a
    velocity scale (it starts from rest) takes only ``Bu``, and a case without rotation (1D) none.

    ``Ro`` or ``Fr`` may be symbolic (``ParametricInitialCondition``) when ``Bu`` is a number. The pair
    (``Ro``, ``Fr``) must be numbers, because it determines the Coriolis parameter.

    Args:
        section: the ``initial-conditions`` dict. A value of None means "not given".
        flow_length: the case's flow length ``ℓ*`` as a fraction of the domain length (a number).
        defaults: ``{'Bu': ..., 'Ro': ...}``, ``{'Bu': ...}`` for a case without a velocity scale, or
            ``{}`` for a case without rotation.
        name: the case's name, for the messages.

    Returns:
        FlowNumbers.

    Raises:
        ValueError: a number the case does not take, all three, a value out of range, or a combination
            that does not determine the flow.
    """
    if not (_is_number(flow_length) and flow_length > 0):
        raise ValueError(name + ': the flow length (radius, jet_width, width or k0) sets the Coriolis parameter, which is '
                         'fixed when the model is built, so it must be a positive number (it cannot be optimized), got '
                         + repr(flow_length))
    given = {key: _flow_number(key, section[key], name) for key in FLOW_NUMBER_KEYS if section.get(key) is not None}
    allowed = FLOW_NUMBER_KEYS if 'Ro' in defaults else tuple(defaults)
    unsupported = [key for key in given if key not in allowed]
    if unsupported:
        reason = 'it starts from rest' if 'Bu' in defaults else 'it has no rotation and starts from rest'
        raise ValueError(name + ' does not take initial-conditions.' + ', '.join(unsupported) + ' (' + reason + ')')
    if len(given) == 3:
        raise ValueError(name + ': give two of initial-conditions.Bu, Ro and Fr; the third follows from Ro = Fr sqrt(Bu)')
    if 'Bu' not in defaults:
        return FlowNumbers(None, None, None, flow_length)
    if 'Ro' not in defaults:
        return FlowNumbers(given.get('Bu', float(defaults['Bu'])), None, None, flow_length)

    if 'Ro' in given and 'Fr' in given:
        Ro, Fr = given['Ro'], given['Fr']
        if not (_is_number(Ro) and _is_number(Fr) and Ro > 0 and Fr > 0):
            raise ValueError(name + ': initial-conditions.Ro and Fr together determine the Coriolis parameter, so both '
                             'must be positive plain numbers; to optimize one of them, give it with Bu')
        return FlowNumbers((Ro / Fr) ** 2, Ro, Fr, flow_length)
    Bu = given.get('Bu', float(defaults['Bu']))
    if math.isinf(Bu):
        if 'Fr' not in given:
            raise ValueError(name + ': without rotation (Bu infinite) the strength of the flow must be given by '
                             'initial-conditions.Fr')
        return FlowNumbers(Bu, math.inf, given['Fr'], flow_length)
    if 'Fr' in given:
        return FlowNumbers(Bu, given['Fr'] * math.sqrt(Bu), given['Fr'], flow_length)
    Ro = given.get('Ro', float(defaults['Ro']))
    return FlowNumbers(Bu, Ro, Ro / math.sqrt(Bu), flow_length)


#: dimensional ``initial-conditions`` keys that have no meaning in model units, and what replaces them
REMOVED_KEYS = {
    'q0': 'humidities are in units of q0; a different q0 is a different thermodynamics.L = L_v q0/(g H0)',
    'H0': 'depths are in units of H0',
    'Lx': 'lengths are in units of Lx',
    'f0': 'give the Burger number Bu instead (.inf: no rotation)',
    'u0': 'give the Rossby number Ro or the Froude number Fr instead',
    'U_rms': 'give the Rossby number Ro or the Froude number Fr instead',
}


def check_removed_keys(section, name='initial condition'):
    """Raise for an ``initial-conditions`` key that belongs to SI units, naming its replacement.

    Args:
        section: the ``initial-conditions`` dict (a value of None counts as absent).
        name: the case's name, for the message.

    Raises:
        ValueError: one of ``REMOVED_KEYS`` is set.
    """
    for key, replacement in REMOVED_KEYS.items():
        if section.get(key) is not None:
            raise ValueError(name + ': initial-conditions.' + key + ' does not exist: the shallow-water models are '
                             'nondimensional; ' + replacement)


def check_positive_depth(flow, minimum_depth, name='initial condition'):
    """Raise when the balanced flow would empty the layer.

    Args:
        flow: FlowNumbers.
        minimum_depth: the smallest depth of the initial state in units of ``H0``, or a symbolic value (not checked).
        name: the case's name, for the message.

    Raises:
        ValueError: ``minimum_depth`` is a number and not positive.
    """
    if _is_number(minimum_depth) and not minimum_depth > 0:
        raise ValueError(name + ': the depth is not positive everywhere (minimum ' + format(minimum_depth, '.3g')
                         + ' H0). Depth anomalies scale as Ro/Bu = ' + format(flow.depth_anomaly, '.3g')
                         + '; use a smaller Ro (or Fr) or a larger Bu')


def require_rotation(flow, name='initial condition'):
    """Raise for a case whose flow is geostrophic, so it does not exist without rotation (``Bu`` infinite)."""
    if flow.coriolis == 0:
        raise ValueError(name + ' is in geostrophic balance, so it needs rotation: initial-conditions.Bu must be finite')


def setup_report(flow, dt=None):
    """Lines describing a run's flow numbers and time scales, for the log.

    The times are in model units (``L/c``), and in steps when dt is given: they are what ``dt`` and
    ``num_steps`` should be compared with.

    Args:
        flow: FlowNumbers.
        dt: the time step in model units, or None.

    Returns:
        list of str.
    """
    def show(value):
        """A number with 4 digits; symbolic values by name only."""
        return format(value, '.4g') if _is_number(value) else 'symbolic'

    lines = []
    named = [key + ' = ' + show(getattr(flow, key)) for key in ('Ro', 'Fr', 'Bu') if getattr(flow, key) is not None]
    lines.append('flow numbers: ' + ', '.join(named + ['flow length = ' + show(flow.flow_length) + ' L']))
    if flow.depth_anomaly is not None:
        lines.append('balanced depth anomaly Ro/Bu = ' + show(flow.depth_anomaly) + ' H0')
    times = [('gravity-wave crossing time', 1.0)]
    if flow.coriolis > 0:
        lines.append('Coriolis parameter f = ' + show(flow.coriolis) + ' c/L')
        times.append(('inertial period', 2. * math.pi / flow.coriolis))
    if _is_number(flow.Fr) and flow.Fr > 0:
        times.append(('turnover time', flow.flow_length / flow.Fr))
    for label, time in times:
        lines.append(label + ' = ' + show(time) + ' L/c' + ('' if dt is None else ' = ' + show(time / dt) + ' steps'))
    return lines


# ------------------------------------------------------------------------------ transport numbers
#: flow number → the coefficient it determines (see read_transport_numbers)
TRANSPORT_NUMBERS = {'Re': 'nu', 'Pr': 'kappa', 'Sc': 'D_v'}


def read_transport_numbers(section, flow, name='thermoviscousmetric'):
    """The viscosity and diffusivities of a cfg block, from the coefficients or from ``Re``, ``Pr`` and ``Sc``.

    With the case's velocity scale ``Fr`` and flow length ``ℓ*`` (model units, diffusivities in units of ``c L``):

        Re = Fr ℓ*/ν,     Pr = ν/κ,     Sc = ν/D_v.

    Each coefficient is given either directly (``nu``, ``kappa``, ``D_v``) or by its number; absent ones are 0.

    Args:
        section: dict with any of ``nu``, ``kappa``, ``D_v``, ``Re``, ``Pr``, ``Sc`` (None counts as absent).
        flow: the case's FlowNumbers.
        name: the block's name, for the messages.

    Returns:
        ``{'nu': ν, 'kappa': κ, 'D_v': D_v}`` (floats).

    Raises:
        ValueError: a coefficient given together with its number, a value out of range, ``Re`` for a case without a
            velocity scale, or ``Pr`` or ``Sc`` without a viscosity.
    """
    values = {}
    for key in tuple(TRANSPORT_NUMBERS) + tuple(TRANSPORT_NUMBERS.values()):
        value = section.get(key)
        if value is None:
            continue
        try:
            if isinstance(value, bool):  # float(True) is 1
                raise TypeError
            value = float(value)
        except (TypeError, ValueError):
            raise ValueError(name + '.' + key + ' must be a number, got ' + repr(value)) from None
        if key in TRANSPORT_NUMBERS and not (value > 0 and math.isfinite(value)):
            raise ValueError(name + '.' + key + ' must be positive and finite, got ' + repr(value))
        if not (value >= 0 and math.isfinite(value)):
            raise ValueError(name + '.' + key + ' must be >= 0 and finite, got ' + repr(value))
        values[key] = value
    for number, coefficient in TRANSPORT_NUMBERS.items():
        if number in values and coefficient in values:
            raise ValueError(name + ': give either ' + number + ' or ' + coefficient + ', not both')
    if 'Re' in values:
        if not (_is_number(flow.Fr) and flow.Fr > 0):
            raise ValueError(name + '.Re needs a flow with a velocity scale (Fr > 0, a plain number); give nu instead')
        values['nu'] = flow.Fr * flow.flow_length / values['Re']
    viscosity = values.get('nu', 0.0)
    for number in ('Pr', 'Sc'):
        if number in values:
            if not viscosity > 0:
                raise ValueError(name + '.' + number + ' is relative to the viscosity: give Re or nu > 0, or '
                                 + TRANSPORT_NUMBERS[number] + ' directly')
            values[TRANSPORT_NUMBERS[number]] = viscosity / values[number]
    return {coefficient: values.get(coefficient, 0.0) for coefficient in TRANSPORT_NUMBERS.values()}


def transport_report(flow, coefficients, cell_size=None):
    """Lines with the dimensionless numbers of the viscosity and diffusivities, for the setup log.

    Args:
        flow: FlowNumbers.
        coefficients: ``{'nu': ..., 'kappa': ..., 'D_v': ...}`` in units of ``c L``.
        cell_size: cell size as a fraction of the domain length, for the grid Reynolds number (optional).

    Returns:
        list of str (one line with the coefficients, one with the numbers that are defined).
    """
    viscosity = coefficients.get('nu', 0.0)
    numbers_line = []
    moving = _is_number(flow.Fr) and flow.Fr > 0
    if viscosity > 0:
        if moving:
            numbers_line.append(('Re', flow.Fr * flow.flow_length / viscosity))
        if flow.coriolis > 0:
            numbers_line.append(('Ek', viscosity / (flow.coriolis * flow.flow_length ** 2)))
        numbers_line += [(number, viscosity / coefficients[key]) for number, key in (('Pr', 'kappa'), ('Sc', 'D_v'))
                         if coefficients.get(key, 0.0) > 0]
        if moving and cell_size is not None:
            numbers_line.append(('grid Re', flow.Fr * cell_size / viscosity))
    lines = ['transport coefficients (c L): ' + ', '.join(key + ' = ' + format(value, '.4g')
                                                           for key, value in coefficients.items())]
    if numbers_line:
        lines.append('transport numbers: ' + ', '.join(key + ' = ' + format(value, '.4g') for key, value in numbers_line))
    return lines


# ----------------------------------------------------------------------------------------- the models
#: model.type values of the thermal shallow-water models, which run in these units
SHALLOW_WATER_MODEL_TYPES = ('advdens-cf-h1', 'metriplectic')
#: ``thermodynamics.L`` above this cannot be in model units: L_v q0/(g H0) is below 10 for any atmosphere
_LARGEST_LATENT_ENERGY = 100.0


def is_shallow_water(parameters):
    """True for a cfg of a thermal shallow-water model: its values and outputs are in the units of this module.

    Args:
        parameters: the full cfg dict.
    """
    return (parameters.get('model') or {}).get('type') in SHALLOW_WATER_MODEL_TYPES


def check_model_units(parameters):
    """Refuse a shallow-water cfg that was written for the former dimensional models.

    Most of its values would be accepted as they are, and give a run that means something else. The former key
    ``nondimensional`` is refused for every model, because nothing reads it.

    Args:
        parameters: the full cfg dict.

    Raises:
        ValueError: the cfg has the key ``nondimensional``, or its time step or latent energy is clearly in SI units.
    """
    if 'nondimensional' in parameters:
        raise ValueError('the key nondimensional was removed: the shallow-water models are always nondimensional. '
                         'Delete it (after nondimensional: false, also convert the cfg with '
                         'workflows/nondimensionalize_cfg.py)')
    if not is_shallow_water(parameters):
        return
    stepping, thermodynamics = parameters.get('timestepping') or {}, parameters.get('thermodynamics') or {}
    dt, latent = stepping.get('dt'), thermodynamics.get('L')
    found = []
    if stepping.get('dt_type') != 'cfl' and _is_number(dt) and dt >= 1.0:
        found.append('timestepping.dt = ' + format(dt, 'g') + ' is at least the time a gravity wave takes to cross the domain')
    if _is_number(latent) and latent > _LARGEST_LATENT_ENERGY:
        found.append('thermodynamics.L = ' + format(latent, 'g') + ' is not L_v q0/(g H0)')
    if found:
        raise ValueError('the cfg seems to be in SI units: ' + ', and '.join(found) + '. The shallow-water models are '
                         'nondimensional (units Lx, sqrt(g H0), H0, g and q0); convert the cfg with '
                         'workflows/nondimensionalize_cfg.py')
