"""Units of the outputs of a shallow-water run, for plots in physical units.

A shallow-water run (:mod:`dimswe.nondimensional`) computes and writes everything in model units. The
optional top-level cfg block

.. code-block:: yaml

    physical_scales: {length: 5.0e6, depth: 750., gravity: 9.80616, humidity: 0.002}

says what one model unit is in SI units. It never affects the run or its files: only the plots read it.

- :func:`read_physical_scales`: the checked block, as :class:`dimswe.nondimensional.Units`;
- :class:`OutputUnits`: factor and label of every state variable, auxiliary variable, diagnostic and statistic;
- :class:`PlotUnits`: what a plot of one run needs (values, times, axes): physical units with
  the block, model units without it, and plots without units for the other models;
- :func:`write_run_metadata`, :func:`read_run_metadata`: the flow numbers in a checkpoint;
- :func:`write_time_step`, :func:`read_time_step`: the time step in a checkpoint, for every time-dependent run.

The module needs neither Firedrake nor UFL. Matplotlib is only imported when axes are labelled.
"""
import dataclasses
import math
import os

from .nondimensional import Units, is_shallow_water

BLOCK_NAME = 'physical_scales'
SCALE_KEYS = ('length', 'depth', 'gravity', 'humidity')
MOIST_HAMILTONIANS = ('mtswe', 'mtswe-nn')

#: HDF5 group of a checkpoint whose attributes hold a shallow-water run's flow numbers
METADATA_GROUP = 'nondimensional'
#: HDF5 group whose attribute dt is the time step that the run took
TIME_STEP_GROUP = 'timestepping'


# ------------------------------------------------------------------------------------- the block
def read_physical_scales(parameters):
    """Read and check the ``physical_scales`` block of a cfg.

    Args:
        parameters: the full cfg dict.

    Returns:
        Units, or None without the block.

    Raises:
        ValueError: another model, an unknown or missing key (``humidity`` is only needed by moist
            models), or a value that is not a positive number.
    """
    block = parameters.get(BLOCK_NAME)
    if block is None:
        return None
    if not is_shallow_water(parameters):
        raise ValueError(BLOCK_NAME + ' applies to the shallow-water models, whose units it gives')
    if not isinstance(block, dict):
        raise ValueError(BLOCK_NAME + ' must be a mapping of ' + str(list(SCALE_KEYS)) + ', got ' + repr(block))
    unknown = sorted(set(block) - set(SCALE_KEYS))
    if unknown:
        raise ValueError('unknown ' + BLOCK_NAME + ' keys ' + str(unknown) + '; allowed: ' + str(list(SCALE_KEYS)))
    moist = (parameters.get('model') or {}).get('hamiltonian') in MOIST_HAMILTONIANS
    required = SCALE_KEYS if moist else SCALE_KEYS[:3]
    missing = [key for key in required if block.get(key) is None]
    if missing:
        raise ValueError(BLOCK_NAME + ' needs ' + str(missing))
    try:
        values = {key: float(value) for key, value in block.items() if value is not None}
    except (TypeError, ValueError) as error:
        raise ValueError(BLOCK_NAME + ' values must be numbers, got ' + repr(block)) from error
    return Units(**values)


# ---------------------------------------------------------------------------------- the unit table
# Every unit is a product of powers of (length L, depth H0, gravity g, humidity q0). The label follows from the
# same exponents (L and H0 are metres, g is m/s²), so a factor and its label cannot disagree.
_VELOCITY = (0, 0.5, 0.5, 0)
_TIME = (1, -0.5, -0.5, 0)
_DEPTH = (0, 1, 0, 0)
_BUOYANCY = (0, 0, 1, 0)
_HUMIDITY = (0, 0, 0, 1)
_ONE = (0, 0, 0, 0)


def _product(*factors):
    """The exponents of a product of units; a factor may be (exponents, power)."""
    total = [0.0] * 4
    for factor in factors:
        exponents, power = factor if len(factor) == 2 else (factor, 1)
        total = [t + power * e for t, e in zip(total, exponents)]
    return tuple(total)


def _power(base, exponent):
    """A factor of a unit label, '' for exponent 0."""
    if exponent == 0:
        return ''
    superscripts = str.maketrans('0123456789-.', '⁰¹²³⁴⁵⁶⁷⁸⁹⁻·')
    return base if exponent == 1 else base + format(exponent, 'g').translate(superscripts)


@dataclasses.dataclass(frozen=True)
class OutputUnits:
    """The physical unit of every output of a shallow-water run.

    The unit of the entropy depends on the entropy function: ``g`` for ``dimswe``; none for ``idealgas``, whose
    ``c ln θ`` also shifts by a constant when the unit of θ changes, so its ``Eta`` stays relative to θ = g.

    Attributes:
        scales: Units.
        entropy: ``model.entropy``.
        dim: spatial dimension (the statistics are integrals over the domain).
    """

    scales: Units
    entropy: str = 'dimswe'
    dim: int = 2

    def exponents(self, name, statistic=False):
        """Exponents of (L, H0, g, q0) in the unit of an output.

        Args:
            name: a name of the model's state variables, auxiliary variables, diagnostics or (statistic=True)
                statistics.
            statistic: True for a statistic.

        Raises:
            KeyError: a name without a known unit (for example a tracer, whose unit is the user's).
        """
        eta = _BUOYANCY if self.entropy == 'dimswe' else _ONE
        temperature = _product(_DEPTH, _BUOYANCY, (eta, -1))
        energy = _product(_DEPTH, _BUOYANCY)
        state = {'h': _DEPTH, 'v': _VELOCITY, 'm': _product(_DEPTH, _VELOCITY), 'S': _product(_DEPTH, _BUOYANCY),
                 'Eta': _product(_DEPTH, eta), **{q: _product(_DEPTH, _HUMIDITY) for q in ('Qv', 'Qc', 'Qr')}}
        for measure in ('_cellmean', '_cellmin'):
            if measure in name:
                return state[name.split(measure)[0]]
        # the limiters (dimswe.limiter_diagnostics): pure numbers, a density's minimum, and the extrema of its ratio to h
        if name.endswith(('_theta', '_theta_min', '_limited_fraction')) or name == 'positivity_courant':
            return _ONE
        if name.endswith('_limited_min'):
            return state[name[:-len('_limited_min')]]
        if name.endswith(('_ratio_min', '_ratio_max')):
            return _product(state[name[:-len('_ratio_min')]], (_DEPTH, -1))
        if statistic:
            area = ((1, 0, 0, 0), self.dim)
            if name.startswith('entropy_production'):  # the total and its parts by process
                return _product(state['Eta'], area, (_TIME, -1))
            if name == 'eddy_viscosity_max':
                return _product(_VELOCITY, ((1, 0, 0, 0), 1))
            if name == 'dSdS_min':
                return _product(eta, (_BUOYANCY, -1))
            if name.endswith('_energy'):
                return _product(_DEPTH, energy, area)
            if name.startswith('boundary_flux_'):
                # a normal flux integrated over the boundary
                return _product(state[name[len('boundary_flux_'):]], _VELOCITY, ((1, 0, 0, 0), self.dim - 1))
            if name == 'potential_enstrophy':  # h q^2 with q = vorticity / h
                return _product((_TIME, -2), (_DEPTH, -1), area)
            if name == 'buoyancy_variance':  # h b^2 with the buoyancy b = S / h
                return _product(state['S'], state['S'], (_DEPTH, -1), area)
            if name == 'buoyancy_min':
                return _product(state['S'], (_DEPTH, -1))
            totals = {'total_density': _DEPTH, 'total_water': state['Qv'], 'total_entropy': state['Eta']}
            return _product(totals[name] if name in totals else state[name.removeprefix('total_')], area)
        rate = (_TIME, -1)
        others = {
            # diagnostics
            'q': _product(rate, (_DEPTH, -1)), 'eta': _product(rate), 'zeta': _product(rate), 'coriolis': _product(rate),
            'bottom_topography': _DEPTH, 'entropy_density': state['Eta'], 'buoyancy_density': state['S'],
            'temperature': temperature, 'affinity_cv': _product(eta, (_HUMIDITY, -1)), 'rh': _ONE, 'qsat': _HUMIDITY,
            # auxiliary variables: the derivatives of the energy and of the entropy
            'F': _product(_DEPTH, _VELOCITY), 'F_v': _product(_DEPTH, _VELOCITY), 'u': _VELOCITY, 'B_h': energy, 'B_S': _DEPTH, 'B_Eta': temperature,
            'dSdS': _product(eta, (_BUOYANCY, -1)), 'dSdQv': _product(eta, (_HUMIDITY, -1)),
            'dB_h': energy, 'dB_S': _DEPTH, **{'B_' + q: _product(energy, (_HUMIDITY, -1)) for q in ('Qv', 'Qc', 'Qr')}}
        if name in others:
            return others[name]
        if name in ('v_dot', 'v_dot_resolved'):  # those of its anticipated mass flux
            return _product(_VELOCITY, rate)
        if name == 'anticipated_flux':
            return _product(_DEPTH, _VELOCITY)
        if name == 'h_dot_anticipated':
            return _product(_DEPTH, rate)
        if name == 'div_F_resolved':  # the part of div F that depthdamping leaves alone
            return _product(_DEPTH, rate)
        if name == 'h_dot':  # the variance form: dh/dt, the ratios to the depth and the weighted potentials (ratio times B_a)
            return _product(_DEPTH, rate)
        if name.endswith('_Y'):
            return _product(state[name[:-2]], (_DEPTH, -1), others['B_' + name[:-2]])
        if name.endswith(('_l', '_b')):  # per unit mass
            return _product(state[name[:-2]], (_DEPTH, -1))
        if name.startswith('Q_'):  # the Laplacians of the hyperviscosity
            return _product(state[name[2:]], ((1, 0, 0, 0), -2))
        return state[name]

    def factor(self, name, statistic=False):
        """The unit of an output in SI units: physical value = factor * model value (see ``exponents``)."""
        scales = self.scales
        values = (scales.length, scales.depth, scales.gravity, scales.humidity)
        return math.prod(value ** exponent for value, exponent in zip(values, self.exponents(name, statistic)))

    def label(self, name, statistic=False):
        """The SI unit as text, for example ``m²/s²``: '%' for the relative humidity, '' for pure numbers."""
        if name == 'rh':
            return '%'
        length, depth, gravity, _ = self.exponents(name, statistic)
        metres, seconds = length + depth + gravity, -2 * gravity
        powers = (('m', metres), ('s', seconds))
        above = ' '.join(_power(base, exponent) for base, exponent in powers if exponent > 0)
        below = ' '.join(_power(base, -exponent) for base, exponent in powers if exponent < 0)
        if not below:
            return above
        return (above or '1') + '/' + (below if ' ' not in below else '(' + below + ')')


# ------------------------------------------------------------------------------------------- plots
def _time_unit(seconds):
    """(length in seconds, name) of a readable unit for a time span."""
    for size, name in ((86400.0, 'days'), (3600.0, 'h')):
        if seconds >= 2.0 * size:
            return size, name
    return 1.0, 's'


@dataclasses.dataclass(frozen=True)
class PlotUnits:
    """How the plots of one run show values, times and lengths.

    - a run of another model: nothing is known about its units (factors 1, no labels, no times);
    - shallow-water run: model units, labelled ``L`` and ``L/c`` on the axes;
    - with ``physical_scales``: SI units (km and hours or days where that reads better).

    Build it with :meth:`from_parameters`.

    Attributes:
        labelled: whether the units are known, so that the axes are labelled (the shallow-water models).
        outputs: OutputUnits, or None without ``physical_scales``.
        dt: the time step of the run.
        time_factor, time_label: model time to the shown time, and its unit.
        length_factor, length_label: the same for lengths.
    """

    labelled: bool = False
    outputs: object = None
    dt: float = None
    time_factor: float = 1.0
    time_label: str = 's'
    length_factor: float = 1.0
    length_label: str = 'm'

    @classmethod
    def from_parameters(cls, parameters, dt=None):
        """The PlotUnits of a run.

        Args:
            parameters: the run's cfg dict.
            dt: the time step that the run took (``read_time_step``); None: ``timestepping.dt``, which is not
                the step of a run with ``dt_type: cfl``.
        """
        stepping = parameters.get('timestepping') or {}
        dt = stepping.get('dt') if dt is None else dt
        scales = read_physical_scales(parameters)
        if not is_shallow_water(parameters):
            return cls(dt=dt)
        if scales is None:
            return cls(True, None, dt, 1.0, 'L/c', 1.0, 'L')
        mesh_type = str((parameters.get('mesh') or {}).get('type', ''))
        outputs = OutputUnits(scales, (parameters.get('model') or {}).get('entropy', 'dimswe'),
                              1 if mesh_type.startswith('line') else 2)
        size, time_label = _time_unit(scales.time * float(dt or 0.0) * float(stepping.get('num_steps') or 0))
        metres, length_label = (1000.0, 'km') if scales.length >= 1.0e4 else (1.0, 'm')
        return cls(True, outputs, dt, scales.time / size, time_label, scales.length / metres, length_label)

    @classmethod
    def from_checkpoint(cls, parameters, checkpoint):
        """The PlotUnits of a run, with the time step from its checkpoint (the cfg's when there is no such file).

        Args:
            parameters: the run's cfg dict.
            checkpoint: path of its ``.h5`` file.
        """
        dt = None
        if os.path.exists(checkpoint):
            import h5py
            with h5py.File(checkpoint, 'r') as h5file:
                dt = read_time_step(h5file)
        return cls.from_parameters(parameters, dt)

    def factor(self, name, statistic=False):
        """Shown value = factor * stored value; 1 in model units and for unknown units."""
        if self.outputs is None:
            return 1.0
        try:
            return self.outputs.factor(name, statistic)
        except KeyError:
            return 1.0

    def quantity_label(self, name, statistic=False):
        """The name with its unit, for example ``h (m)``; the name alone in model units.

        With ``physical_scales``, an output whose unit is not known (a tracer) says that it is in model units.
        """
        if self.outputs is None:
            return name
        try:
            unit = self.outputs.label(name, statistic)
        except KeyError:
            unit = 'model units'
        return name + (' (' + unit + ')' if unit else '')

    def scale_function(self, function, name):
        """Multiply a loaded field by its factor, in place, and return it.

        Only the values change. The mesh stays in model units (``label_axes`` relabels the axes), because
        moving it would change the values of the Piola-mapped fields.
        """
        factor = self.factor(name)
        if factor != 1.0:
            function.dat.data[:] *= factor
        return function

    def times(self, steps):
        """Times of the given step numbers (a number or an array), from the start of the run, in ``time_label``."""
        return steps * (self.dt * self.time_factor)

    def frame_text(self, step, output_index):
        """The time shown in a frame of a movie; the output index without known units."""
        if not self.labelled:
            return 't=' + str(output_index)
        return 't = ' + format(self.times(step), '.3g') + ' ' + self.time_label

    def label_axes(self, axes, dim=2):
        """Label the space axes of a finished plot with lengths in ``length_label`` (only with known units).

        Args:
            axes: matplotlib axes drawn in model units.
            dim: 2 for a map, 1 for a line plot (only x is a length).
        """
        if not self.labelled:
            return
        from matplotlib.ticker import MaxNLocator
        sides = [(axes.xaxis, axes.get_xlim(), axes.set_xlabel, 'x')]
        if dim == 2:
            sides.append((axes.yaxis, axes.get_ylim(), axes.set_ylabel, 'y'))
        for axis, (low, high), set_label, letter in sides:
            set_label(letter + ' (' + self.length_label + ')')
            if self.length_factor == 1.0:
                continue
            low, high = low * self.length_factor, high * self.length_factor
            ticks = [tick for tick in MaxNLocator(5).tick_values(low, high) if low <= tick <= high]
            axis.set_ticks([tick / self.length_factor for tick in ticks], labels=[format(tick, 'g') for tick in ticks])


# ------------------------------------------------------------------------------------- checkpoints
def write_time_step(h5file, dt):
    """Store the time step that a run took, as the attribute ``dt`` of the group ``timestepping`` of its checkpoint.

    With ``dt_type: cfl`` the cfg does not have it: run_model computes it from the initial condition, and the cfg's
    own ``dt`` is not used.

    Args:
        h5file: the open h5py file (collective in parallel).
        dt: the time step, in the run's units.
    """
    h5file.require_group(TIME_STEP_GROUP).attrs['dt'] = float(dt)


def read_time_step(h5file):
    """The time step written by ``write_time_step``; None for a checkpoint without it (older or steady runs)."""
    if TIME_STEP_GROUP not in h5file:
        return None
    return float(h5file[TIME_STEP_GROUP].attrs['dt'])


def write_run_metadata(h5file, flow):
    """Store a shallow-water run's flow numbers as attributes of a checkpoint.

    The group ``nondimensional`` gets ``Ro``, ``Fr``, ``Bu`` (those the case has), ``flow_length`` and ``coriolis``.

    Args:
        h5file: the open h5py file (collective in parallel).
        flow: FlowNumbers.
    """
    group = h5file.require_group(METADATA_GROUP)
    for key in ('Ro', 'Fr', 'Bu', 'flow_length', 'coriolis'):
        value = getattr(flow, key)
        if value is not None:
            group.attrs[key] = float(value)


def read_run_metadata(h5file):
    """The attributes written by ``write_run_metadata`` as a dict of floats; {} for other checkpoints."""
    if METADATA_GROUP not in h5file:
        return {}
    return {key: float(value) for key, value in h5file[METADATA_GROUP].attrs.items()}
