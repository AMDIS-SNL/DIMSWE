"""The ``thermoviscousmetric`` cfg block: viscosity, conduction, diffusion and their cross effects
(plans/thermoviscous-metric-plan.md, sections 5 to 7).

The metric bracket of the thermal shallow-water models (``tswe``, ``mtswe``; CF, LP, H1) that is not microphysics. This
module holds its configuration and the checks that need no Firedrake:

- the coefficients, all optimizable: ``nu``, ``lam`` (viscosities), ``kappa``, ``D_v`` (diffusivities of buoyancy and
  vapour), ``D_c``, ``D_r`` (neutral diffusion of cloud and rain), ``s_a_b`` and ``o_a_b`` (even and rotation-odd slopes
  of the flux of a on channel b, dimswe.onsager), ``a_cv``, ``a_rv``, ``a_cr`` (reactions driven by the viscous pressure), and
  ``C_s``, ``Pr_t``, ``Sc_t`` (a viscosity that grows with the strain rate, eddy_viscosity, and the diffusivities that go with it);
- which of them have an effect, so that a coefficient with an identically zero gradient is an error, not a surprise.

Every coefficient is an entry of the block under its own name (``s_v_theta: 0.3``), which is how the optimization workflows
address and store them.

Every diagonal coefficient may take any value ``>= 0``, at each point another one, and every slope or coupling any real value:
the bracket is then symmetric, positive semidefinite and conserves energy and water (dimswe.dissipative_forms).

The bracket itself is ``dimswe.metric_brackets.ThermoViscousMetricBracket`` (CF and LP; ``model.metric_bracket:
thermoviscousmetric``), on H1 ``ThermoViscousMetricPhysics``. ``diffusive_time_step`` is the stability rule of its explicit
time stepping.
"""
import dataclasses
import math
import warnings

import numpy as np

from .network_config import PointwiseNetworkConfig, parse_network_config
from .nondimensional import TRANSPORT_NUMBERS, read_transport_numbers
from .onsager import BULK_REACTIONS, CHANNELS, SLOPES, transport_matrix
from .rk_tableaux import EXPLICIT_TABLEAUX

THERMOVISCOUSMETRIC = 'thermoviscousmetric'

#: non-negative coefficients
DIAGONAL_COEFFS = ('nu', 'lam', 'kappa', 'D_v', 'D_c', 'D_r')
#: slopes with an effect (the diagonal channels of cloud and rain have no force, because no entropy depends on them,
#: plan section 2.4, so ``r_c``, the slope of rain on the cloud channel, is inert)
ACTIVE_SLOPES = tuple(name for name, _, channel in SLOPES if channel in ('theta', 'v'))
SLOPE_COEFFS = tuple('s_' + name for name in ACTIVE_SLOPES)
ODD_SLOPE_COEFFS = tuple('o_' + name for name in ACTIVE_SLOPES)
BULK_COEFFS = tuple('a_' + name for name in BULK_REACTIONS)
#: the Smagorinsky constant and the turbulent Prandtl and Schmidt numbers (0 stands for "not given": no eddy diffusivity)
EDDY_COEFFS = ('C_s', 'Pr_t', 'Sc_t')
#: coefficients a network multiplies by a positive factor (it adds to the others)
POSITIVE_COEFFS = DIAGONAL_COEFFS + EDDY_COEFFS
#: every optimizable coefficient, in parameter order
THERMOVISCOUS_COEFFS = DIAGONAL_COEFFS + SLOPE_COEFFS + ODD_SLOPE_COEFFS + BULK_COEFFS + EDDY_COEFFS
#: the diffusivities that follow the eddy viscosity, by the number that gives them
EDDY_DIFFUSIVITIES = {'Pr_t': ('kappa',), 'Sc_t': ('D_v', 'D_c', 'D_r')}
#: lower bound of an optimized turbulent Prandtl or Schmidt number, which the eddy viscosity is divided by
SMALLEST_TURBULENT_NUMBER = 0.05
#: the strain rate (c/L) below which the eddy viscosity vanishes quadratically instead of linearly (eddy_viscosity)
SMOOTH_STRAIN = 1e-3

#: coefficients of the dry model
_DRY_COEFFS = ('nu', 'lam', 'kappa', 'C_s', 'Pr_t')
#: the diagonal coefficient of the channel each slope or coupling acts through (no effect when it is zero)
_CHANNEL_DIAGONAL = {'theta': 'kappa', 'v': 'D_v'}
_CARRIER = {**{'s_' + name: _CHANNEL_DIAGONAL[channel] for name, _, channel in SLOPES if name in ACTIVE_SLOPES},
            **{'o_' + name: _CHANNEL_DIAGONAL[channel] for name, _, channel in SLOPES if name in ACTIVE_SLOPES},
            **{name: 'lam' for name in BULK_COEFFS}}
_BLOCK_KEYS = (DIAGONAL_COEFFS + tuple(TRANSPORT_NUMBERS)
               + SLOPE_COEFFS + ODD_SLOPE_COEFFS + BULK_COEFFS + EDDY_COEFFS + ('walls', 'velocity', 'coupling_scale', 'penalty', 'treat_as_coeffs', 'coeffs', 'networks'))
#: values of ``walls``: what the viscous stress does at the walls (essential faces)
WALLS = ('free-slip', 'no-slip')
#: values of ``velocity``: what the viscous stress of CF is made from, ``F/h`` or the velocity ``v`` itself
VELOCITIES = ('F', 'U')
#: slopes the closure has but no entropy of DIMSWE acts through
_INERT_COEFFS = tuple(prefix + name for prefix in ('s_', 'o_') for name, _, _ in SLOPES if name not in ACTIVE_SLOPES)


@dataclasses.dataclass(frozen=True)
class TransportNetworkConfig(PointwiseNetworkConfig):
    """``thermoviscousmetric.networks.transport``: coefficients learned as functions of the state (dimswe.ml.transport_coefficients).

    It has the entries of PointwiseNetworkConfig and these.

    Attributes:
        outputs: the coefficients the network changes, in parameter order (cfg: absent or empty: every coefficient that is on).
        strain_features: the invariants of the strain rate are features too.
        max_factor: r > 1; in residual mode the factors stay between 1/r and r, so that a trial step of an optimizer cannot raise a
            viscosity beyond the stability limit of the explicit time stepping.
    """

    outputs: tuple = ()
    strain_features: bool = False
    max_factor: float = 10.0

    @property
    def bounded(self):
        """True when the factors are bounded (``max_factor``)."""
        return self.mode == 'residual'

    @property
    def power(self):
        """The power of a factor that a viscosity may change by: 2 when ``C_s``, which enters squared, is learned."""
        return 2 if 'C_s' in self.outputs else 1


@dataclasses.dataclass(frozen=True)
class ThermoviscousConfig:
    """The parsed ``thermoviscousmetric`` block, in model units.

    Attributes:
        values: ``{coefficient: value}`` for every name of THERMOVISCOUS_COEFFS (``lam`` resolved to ``2 nu`` when tied;
            ``Pr_t``, ``Sc_t``: 0 when not given).
        bulk_tied: ``lam`` was not given: ``λ = 2 ν`` (an isotropic three-dimensional parent), also while ``nu`` is
            optimized, and with the eddy viscosity in ν.
        coupling_scale: ``q_s`` of the factors ``q/(q + q_s)`` that switch couplings off with the water they act on.
        penalty: ``C >= 1`` of the interior-penalty form.
        coeffs: the optimizable coefficients, in parameter order (empty: none).
        reynolds: ``Re`` when it gives the viscosity, else None. Then ``ν = Fr ℓ*/Re`` depends on the initial condition.
        network: TransportNetworkConfig with its outputs resolved, or None.
        no_slip: the velocity vanishes at the walls (``walls: no-slip``); otherwise they carry no stress.
        velocity: ``'F'``, ``'U'`` or None when not given (resolve_velocity).
    """

    values: dict
    bulk_tied: bool = True
    coupling_scale: float = 0.01
    penalty: float = 1.0
    coeffs: tuple = ()
    reynolds: float | None = None
    network: TransportNetworkConfig | None = None
    no_slip: bool = False
    velocity: str | None = None

    def flow_viscosity(self, flow):
        """The viscosity that ``Re`` gives for a flow (FlowNumbers; ``Fr`` may be symbolic), or None without ``Re``."""
        return None if self.reynolds is None else flow.Fr * flow.flow_length / self.reynolds

    def _given(self, name):
        """True when a coefficient is nonzero, optimizable or changed by the network."""
        return self.values[name] != 0 or name in self.coeffs or (self.network is not None and name in self.network.outputs)

    @property
    def eddy(self):
        """True with an eddy viscosity (``C_s``)."""
        return self._given('C_s')

    def active(self, name):
        """True when a coefficient, or the process it belongs to, takes part in the forms.

        That is when it is nonzero, optimizable or changed by the network, and for a viscosity or diffusivity also when it has
        an eddy part.
        """
        if name == 'lam' and self.bulk_tied:
            return self.active('nu')
        if self.eddy and (name == 'nu' or any(name in names and self._given(number) for number, names in EDDY_DIFFUSIVITIES.items())):
            return True
        return self._given(name)

    def with_eddy_viscosity(self, viscosity):
        """The config with a constant eddy viscosity added to ``ν`` and its shares to the diffusivities (for estimates)."""
        values = dict(self.values)
        values['nu'] += viscosity
        for number, names in EDDY_DIFFUSIVITIES.items():
            if values[number]:
                values.update({name: values[name] + viscosity / values[number] for name in names})
        if self.bulk_tied:
            values['lam'] = 2.0 * values['nu']
        return dataclasses.replace(self, values=values)

    def couplings(self, prefix):
        """The names (without prefix) of the active couplings of a kind (``'s_'``, ``'o_'``, ``'a_'``) whose channel is on."""
        return tuple(name[len(prefix):] for name, carrier in _CARRIER.items()
                     if name.startswith(prefix) and self.active(name) and self.active(carrier))

    @property
    def coupled(self):
        """True when any cross effect acts."""
        return any(self.couplings(prefix) for prefix in ('s_', 'o_', 'a_'))

    @property
    def reads_vapour(self):
        """True when the vapour force or affinity enters: diffusion of vapour, a slope of its flux, or a reaction with it."""
        return self.active('D_v') or 'v_theta' in self.couplings('s_') + self.couplings('o_') or \
            any('v' in BULK_REACTIONS[name] for name in self.couplings('a_'))

    @property
    def dissipates(self):
        """True when any process is on."""
        return any(self.active(name) for name in DIAGONAL_COEFFS)

    def bounds(self):
        """(lower, upper) bounds of ``coeffs``: ``[0, ∞)`` for the diagonal ones and ``C_s``, ``[0.05, ∞)`` for the turbulent
        numbers, none for the others."""
        lowest = {**dict.fromkeys(DIAGONAL_COEFFS + ('C_s',), 0.0), **dict.fromkeys(EDDY_DIFFUSIVITIES, SMALLEST_TURBULENT_NUMBER)}
        lower = np.array([lowest.get(name, -np.inf) for name in self.coeffs])
        return lower, np.full(len(self.coeffs), np.inf)


def eddy_viscosity(constant, width_squared, strain_squared, sqrt=math.sqrt):
    """Smagorinsky's viscosity ``ν_t = (C_s Δ)² S``, smooth at rest.

    ``S² = 2 D:D − (tr D)²``. In two dimensions this is ``2 |D'|²`` of the traceless strain rate, the squared deformation rate
    ``(∂_x u − ∂_y v)² + (∂_y u + ∂_x v)²``, so pure convergence has no eddy viscosity. In one dimension ``S = |∂_x u|``.
    The square root is not differentiable at rest, so ``S`` is replaced by ``√(S² + s0²) − s0`` with s0 = SMOOTH_STRAIN, which
    is smaller by at most s0.

    Args:
        constant: ``C_s``.
        width_squared: ``Δ²``, the squared spacing of the nodes.
        strain_squared: ``S²``.
        sqrt: the square root for the type of the arguments (ufl.sqrt for expressions).
    """
    # x/(√(x + s²) + s) = √(x + s²) − s, without the cancellation
    return constant ** 2 * width_squared * strain_squared / (sqrt(strain_squared + SMOOTH_STRAIN ** 2) + SMOOTH_STRAIN)


def _number(block, key, default, where=THERMOVISCOUSMETRIC):
    """A finite number of the block (default when absent)."""
    value = block.get(key)
    if value is None:
        return default
    try:
        if isinstance(value, bool):  # float(True) is 1
            raise TypeError
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError(where + '.' + key + ' must be a number, got ' + repr(value)) from None
    if not math.isfinite(value):
        raise ValueError(where + '.' + key + ' must be finite, got ' + repr(value))
    return value


def _select_coeffs(block, values, bulk_tied):
    """The optimizable coefficients: the block's ``coeffs``, or the nonzero ones when it is empty."""
    requested = block.get('coeffs') or ()
    if not isinstance(requested, (list, tuple)):
        raise ValueError(THERMOVISCOUSMETRIC + '.coeffs must be a list of coefficient names, got ' + repr(requested))
    requested = tuple(requested)
    treat_as_coeffs = block.get('treat_as_coeffs', False)
    if not isinstance(treat_as_coeffs, bool):
        raise ValueError(THERMOVISCOUSMETRIC + '.treat_as_coeffs must be true or false, got ' + repr(treat_as_coeffs))
    unknown = [name for name in requested if name not in THERMOVISCOUS_COEFFS]
    if unknown:
        raise ValueError(THERMOVISCOUSMETRIC + '.coeffs may contain ' + str(list(THERMOVISCOUS_COEFFS)) + ', got ' + str(unknown))
    if not treat_as_coeffs:
        return ()
    if not requested:
        # a tied λ is not a coefficient of its own
        requested = tuple(name for name in THERMOVISCOUS_COEFFS if values[name] != 0 and not (name == 'lam' and bulk_tied))
        if not requested:
            raise ValueError(THERMOVISCOUSMETRIC + '.treat_as_coeffs: every coefficient is 0, so list the ones to optimize in coeffs')
    return tuple(name for name in THERMOVISCOUS_COEFFS if name in requested)


def _resolve_network(network, values, bulk_tied):
    """Check a TransportNetworkConfig (or None) against the scalar coefficients and list its outputs.

    Raises:
        ValueError: unknown outputs, a viscosity or diffusivity of 0 (the network multiplies it), nothing to learn, or strain
            features without viscosity.
    """
    if network is None:
        return None
    where = THERMOVISCOUSMETRIC + '.networks.transport'
    outputs = network.outputs or ()
    if not isinstance(outputs, (list, tuple)):
        raise ValueError(where + '.outputs must be a list of coefficient names, got ' + repr(outputs))
    unknown = [name for name in outputs if name not in THERMOVISCOUS_COEFFS]
    if unknown:
        raise ValueError(where + '.outputs may contain ' + str(list(THERMOVISCOUS_COEFFS)) + ', got ' + str(unknown))
    # a tied λ follows ν, so it is an output of its own only when it is listed
    outputs = tuple(name for name in THERMOVISCOUS_COEFFS
                    if (name in outputs if outputs else values[name] != 0 and not (name == 'lam' and bulk_tied)))
    zero = [name for name in outputs if name in POSITIVE_COEFFS and values[name] == 0]
    if zero:
        raise ValueError(where + ' multiplies ' + ', '.join(zero) + ', so the value in the cfg must be positive')
    if not outputs:
        raise ValueError(where + ': every coefficient is 0, so there is nothing to learn')
    if not isinstance(network.strain_features, bool):
        raise ValueError(where + '.strain_features must be true or false, got ' + repr(network.strain_features))
    if network.strain_features and values['nu'] == 0 and values['lam'] == 0 and values['C_s'] == 0:
        raise ValueError(where + '.strain_features need viscosity (nu, lam or C_s), without which the bracket does not read the velocity')
    max_factor = _number({'max_factor': network.max_factor}, 'max_factor', None, where)
    if not max_factor > 1:
        raise ValueError(where + '.max_factor must be > 1, got ' + repr(max_factor))
    return dataclasses.replace(network, outputs=outputs, max_factor=max_factor)


def parse_thermoviscous_config(parameters, flow):
    """Parse and check the ``thermoviscousmetric`` block.

    Args:
        parameters: the full cfg dict.
        flow: the initial condition's FlowNumbers (for ``Re``).

    Returns:
        ThermoviscousConfig.

    Raises:
        ValueError: unknown or inert entries, values out of range, a coefficient given twice, an
            optimized coupling whose channel is switched off, or an optimized ``nu`` with ``Pr`` or ``Sc`` (relative to it).
    """
    block = parameters.get(THERMOVISCOUSMETRIC) or {}
    if not isinstance(block, dict):
        raise ValueError(THERMOVISCOUSMETRIC + ' must be a mapping, got ' + repr(block))
    inert = sorted(set(block) & set(_INERT_COEFFS))
    if inert:
        raise ValueError(THERMOVISCOUSMETRIC + '.' + inert[0] + ' has no effect: the entropy does not depend on cloud and rain, so '
                         'their gradients drive no flux (use D_c and D_r for their diffusion)')
    unknown = sorted(set(block) - set(_BLOCK_KEYS))
    if unknown:
        raise ValueError('unknown ' + THERMOVISCOUSMETRIC + ' keys ' + str(unknown) + '; allowed: ' + str(list(_BLOCK_KEYS)))
    network = parse_network_config(THERMOVISCOUSMETRIC, 'transport', block.get('networks'), TransportNetworkConfig)

    values = read_transport_numbers(block, flow, THERMOVISCOUSMETRIC)
    bulk_tied = block.get('lam') is None
    values['lam'] = 2.0 * values['nu'] if bulk_tied else _number(block, 'lam', 0.0)
    values.update({name: _number(block, name, 0.0) for name in ('D_c', 'D_r')})
    negative = [name for name in DIAGONAL_COEFFS if values[name] < 0]
    if negative:
        raise ValueError(THERMOVISCOUSMETRIC + ': ' + ', '.join(negative) + ' must be >= 0')
    values.update({name: _number(block, name, 0.0) for name in SLOPE_COEFFS + ODD_SLOPE_COEFFS + BULK_COEFFS + EDDY_COEFFS})
    if values['C_s'] < 0:
        raise ValueError(THERMOVISCOUSMETRIC + '.C_s must be >= 0, got ' + repr(values['C_s']))
    for name in EDDY_DIFFUSIVITIES:
        if block.get(name) is not None and not values[name] > 0:
            raise ValueError(THERMOVISCOUSMETRIC + '.' + name + ' must be positive (leave it out for no eddy diffusivity), got '
                             + repr(values[name]))

    coupling_scale = _number(block, 'coupling_scale', 0.01)
    if not coupling_scale > 0:
        raise ValueError(THERMOVISCOUSMETRIC + '.coupling_scale must be positive, got ' + repr(coupling_scale))
    penalty = _number(block, 'penalty', 1.0)
    if penalty < 1:
        raise ValueError(THERMOVISCOUSMETRIC + '.penalty must be >= 1, or entropy production can become negative; got ' + repr(penalty))

    walls = block.get('walls') or WALLS[0]
    if walls not in WALLS:
        raise ValueError(THERMOVISCOUSMETRIC + '.walls must be one of ' + str(list(WALLS)) + ', got ' + repr(walls))

    velocity = block.get('velocity')
    if velocity not in VELOCITIES + (None,):
        raise ValueError(THERMOVISCOUSMETRIC + '.velocity must be one of ' + str(list(VELOCITIES)) + ', got ' + repr(velocity))

    coeffs = _select_coeffs(block, values, bulk_tied)
    missing = [name for name in EDDY_DIFFUSIVITIES if name in coeffs and not values[name]]
    if missing:
        raise ValueError(THERMOVISCOUSMETRIC + ': ' + ', '.join(missing) + ' cannot be optimized without a value to start from')
    network = _resolve_network(network, values, bulk_tied)
    if 'lam' in coeffs or (network is not None and 'lam' in network.outputs):
        bulk_tied = False  # optimized on its own, starting from 2 ν unless given
    relative = [number for number in ('Pr', 'Sc') if block.get(number) is not None]
    if 'nu' in coeffs and relative:
        # κ and D_v keep their values while ν is optimized, but a cfg with the optimal ν would derive new ones from it
        raise ValueError(THERMOVISCOUSMETRIC + ': nu is optimized, so ' + ' and '.join(relative) + ' cannot give '
                         + ' and '.join(TRANSPORT_NUMBERS[number] for number in relative) + ' relative to it; give '
                         + ' and '.join(TRANSPORT_NUMBERS[number] + ' = ' + format(values[TRANSPORT_NUMBERS[number]], '.6g')
                                        for number in relative) + ' instead')
    config = ThermoviscousConfig(values, bulk_tied, coupling_scale, penalty, coeffs,
                                 None if block.get('Re') is None else float(block['Re']), network, walls == 'no-slip', velocity)
    if config.no_slip and not config.active('nu'):
        # not an error, as for the couplings below
        warnings.warn(THERMOVISCOUSMETRIC + ': walls: no-slip has no effect without shear viscosity (nu or C_s)', stacklevel=2)
    if 'C_s' in coeffs and values['C_s'] == 0:
        # not an error: an optimization may end there, and its result must run
        warnings.warn(THERMOVISCOUSMETRIC + ': the eddy viscosity is proportional to the square of C_s, so its gradient is 0 at C_s = 0; '
                      'start an optimization from a positive value', stacklevel=2)
    for name, carrier in {**_CARRIER, **dict.fromkeys(EDDY_DIFFUSIVITIES, 'C_s')}.items():
        if config.active(name) and not config.active(carrier):
            message = (THERMOVISCOUSMETRIC + ': ' + name + ' has no effect while ' + carrier + ' = 0, because it acts through '
                       'that process')
            if name in coeffs or (network is not None and name in network.outputs):
                raise ValueError(message + '; set ' + carrier + ' or optimize it too')
            # not an error: an optimization may end with the process switched off, and its result must run
            warnings.warn(message, stacklevel=2)
    return config


def check_thermoviscous_setup(config, moist, dim, rotation, formulation, order, family='Q', walls=False):
    """Check the block against the model it is used in.

    Args:
        config: ThermoviscousConfig.
        moist: True for ``mtswe``.
        dim: spatial dimension of the mesh.
        rotation: True when the Coriolis parameter is not zero.
        formulation: ``'cf'``, ``'lp'`` or ``'h1'``.
        order: ``spatial-discretization.order``.
        family: ``spatial-discretization.family``.
        walls: True when the model has walls (essential faces).

    Raises:
        ValueError: with the reason and the way out.
    """
    active = [name for name in THERMOVISCOUS_COEFFS if config.active(name)]
    if not moist:
        wet = [name for name in active if name not in _DRY_COEFFS]
        if wet:
            raise ValueError(THERMOVISCOUSMETRIC + ': ' + ', '.join(wet) + ' need a moist model (hamiltonian mtswe)')
    odd = [name for name in active if name in ODD_SLOPE_COEFFS]
    if odd and dim != 2:
        raise ValueError(THERMOVISCOUSMETRIC + ': ' + ', '.join(odd) + ' need a two-dimensional model')
    if odd and not rotation:
        raise ValueError(THERMOVISCOUSMETRIC + ': ' + ', '.join(odd) + ' need rotation (finite Bu): odd transport is proportional to the '
                         'Coriolis parameter')
    if config.no_slip and not (walls and dim == 2):
        raise ValueError(THERMOVISCOUSMETRIC + '.walls: no-slip needs walls: a two-dimensional mesh with essential faces '
                         '(model.boundary_conditions)')
    if family not in ('Q', 'P-', 'P+'):
        raise ValueError(THERMOVISCOUSMETRIC + ' supports the families Q, P- and P+, not ' + str(family))
    if formulation in ('cf', 'lp') and rule_degree(formulation, order, family) < 2:
        raise ValueError(THERMOVISCOUSMETRIC + ' needs order >= ' + ('3' if family == 'P+' else '2') + ' on CF and LP with family ' + family
                         + ': below that the densities are constant in each cell, so their gradients vanish and the diffusivity '
                         'would be set by the penalty')


def resolve_velocity(config, formulation, surface):
    """What the viscous stress is made from: ``'F'`` (the derivative ``F/h`` or ``u`` of the energy) or ``'U'`` (the velocity ``v``; CF, and H1 on surfaces).

    ``F`` is the projection of ``h v``, so where the depth varies ``F/h`` is not ``v``, and a uniform flow or a solid-body rotation has some friction.
    On surfaces ``'U'`` is therefore the only choice for CF and H1, on flat meshes ``'F'`` is the default. LP reads its velocity ``u`` everywhere.

    Args:
        config: ThermoviscousConfig.
        formulation: ``'cf'``, ``'lp'`` or ``'h1'``.
        surface: True on an immersed surface.

    Raises:
        ValueError: ``'U'`` on LP or on H1 on a flat mesh, or ``'F'`` with CF or H1 on a surface.
    """
    if config.velocity == 'U' and formulation != 'cf' and not (formulation == 'h1' and surface):
        raise ValueError(THERMOVISCOUSMETRIC + '.velocity: U is for the CF model (LP reads its velocity u already), and for H1 on surfaces')
    if formulation == 'lp':
        return 'F'
    if config.velocity == 'F' and surface:
        raise ValueError(THERMOVISCOUSMETRIC + '.velocity: F is not available on surfaces: solid-body rotation would have friction where the depth varies')
    return 'U' if surface else config.velocity or 'F'


def rule_degree(formulation, order, family):
    """The polynomial degree the bracket's quadrature is made for.

    It is the order, except for the full polynomials ``P+`` on CF and LP, whose velocities have degree ``order − 1`` and densities
    ``order − 2``: those of family ``P-`` (or, on CF, BDM instead of RT) at one order less.
    """
    return order - 1 if family == 'P+' and formulation in ('cf', 'lp') else order


# --------------------------------------------------------------------------------- explicit time stepping
#: largest eigenvalue of the discrete operators times (cell size)²/coefficient on uniform square meshes, for penalty 1:
#: (formulation, order) → (shear viscosity ν, bulk viscosity λ, conduction κ, water diffusion D). The viscous operator
#: with both is bounded by the sum of its parts. On H1 the mass matrix matters: ``'h1-lumped'`` is ``lump_mass: true``.
#: On triangles (``-triangle``: family P-; ``cf-bdm``: the BDM velocity of family P+; H1 the same for both) the order is the
#: ``rule_degree`` and the cell size the leg of a right isosceles triangle of the cell's area. They are the largest values over squares cut
#: along one and along both diagonals, which differ by up to 30 %.
#: Walls do not raise them, except for shear with no slip (NO_SLIP_SHEAR).
#: Checked in tests/unit/test_thermoviscous_metric.py; measured by spikes/thermoviscous_metric/stiffness.py.
STIFFNESS_CONSTANTS = {('lp', 2): (180.0, 72.0, 120.0, 120.0), ('lp', 3): (655.0, 288.0, 437.0, 437.0),
                       ('cf', 2): (274.0, 120.0, 120.0, 120.0), ('cf', 3): (875.0, 341.0, 437.0, 437.0),
                       ('h1-lumped', 2): (72.0, 26.1, 48.0, 120.0), ('h1-lumped', 3): (223.0, 90.0, 149.0, 264.0),
                       ('h1', 2): (450.0, 150.0, 300.0, 120.0), ('h1', 3): (1186.0, 397.0, 791.0, 264.0),
                       ('lp-triangle', 2): (365.0, 173.0, 202.0, 202.0), ('lp-triangle', 3): (1309.0, 655.0, 755.0, 755.0),
                       ('cf-triangle', 2): (539.0, 129.0, 202.0, 202.0), ('cf-triangle', 3): (1507.0, 338.0, 755.0, 755.0),
                       ('cf-bdm', 2): (540.0, 169.0, 202.0, 202.0), ('cf-bdm', 3): (1508.0, 423.0, 755.0, 755.0),
                       ('h1-triangle', 2): (242.0, 120.0, 158.0, 202.0), ('h1-triangle', 3): (681.0, 341.0, 401.0, 415.0)}

#: the constant of the shear viscosity with no-slip walls where it is larger than on periodic meshes: on H1, whose velocity has no
#: interior facet terms, and slightly on LP (measured by spikes/thermoviscous_metric/stiffness.py --walls)
NO_SLIP_SHEAR = {('h1-lumped', 2): 98.5, ('h1-lumped', 3): 348.0, ('h1-triangle', 2): 290.0, ('h1-triangle', 3): 825.0,
                 ('lp', 2): 182.0, ('lp', 3): 666.0, ('lp-triangle', 3): 1360.0}


def surface_stiffness_factors(formulation, cell_size, quadrilaterals, coordinate_degree):
    """The factors by which the constants of flat meshes are raised on spheres, in the order of STIFFNESS_CONSTANTS (Δx in units of the radius).

    On the icosahedral sphere every constant is below the flat one. On the cubed sphere two things raise them: coarse curved or flat cells, whose effect
    vanishes with Δx, and the skewed cells at the eight corners of the cube (angles of 120 degrees), whose effect does not. H1 with a lumped mass feels both most:
    on 24 cells of order 3 the eigenvalues of shear and conduction are 2.2 times those of squares, on 1536 cells 1.3 times. The factors bound the measured
    eigenvalues from 6 to 1536 cells (spikes/embedded_surfaces/stiffness_sphere.py).

    Args:
        formulation: the key in STIFFNESS_CONSTANTS.
        cell_size: Δx.
        quadrilaterals: True for quadrilateral cells.
        coordinate_degree: the polynomial degree of the mesh's coordinates (it matters for CF; H1 and LP need that of their velocity).
    """
    if not quadrilaterals:
        return 1.0, 1.0, 1.0, 1.0
    squared = cell_size ** 2
    # conduction and water in DG densities (LP, CF)
    diffusion = 1.05 + 0.15 * squared
    if formulation.startswith('cf'):
        return 1.02 + (1.0 if coordinate_degree >= 2 else 4.0) * squared, 1.05, diffusion, diffusion
    if formulation == 'h1-lumped':
        lumped = max(1.35, 1.2 + 1.5 * cell_size)
        return lumped, lumped, lumped, diffusion
    if formulation == 'h1':
        return 1.15, 1.25, 1.05 + 0.6 * squared, diffusion
    return 1.2, 1.3, diffusion, diffusion


def lie_split_stage(parameters, name):
    """The time integrator that advances a term, and its number of substeps.

    Args:
        parameters: the full cfg dict.
        name: a term name (as in ``timestepping.termlist``).

    Returns:
        (method, substeps) of the first ``LieSplit`` entry that lists the term or is ``all`` (every term), or None when no
        entry does or the method is not ``LieSplit``.
    """
    stepping = parameters.get('timestepping') or {}
    if stepping.get('method') != 'LieSplit':
        return None
    termlist = stepping.get('termlist') or []
    for k, terms in enumerate(termlist):
        if terms == 'all' or name in (terms if isinstance(terms, (list, tuple)) else [terms]):
            return stepping['timestepper_list'][k], (stepping.get('subcycle_list') or [1] * len(termlist))[k]
    return None


def water_limiter_advice(parameters, config, entropy_form):
    """What the time stepping is missing to keep diffusing water non-negative at sharp edges (plans/thermoviscous-metric-plan.md).

    Interior-penalty diffusion has no maximum principle: a jump makes the cell means undershoot by about 1.5 % of its height and
    single points by 12 %. The limiter of the state repairs this after the stage: ``positivitylimiter`` the inactive water densities,
    and ``ratiolimiter`` the vapour of entropy form, which is active. When the stage is one ``Euler`` step, it starts from
    a limited state, and then the cell means stay non-negative too (measured up to 0.8 of the stability limit on LP and H1 at orders 2 and 3 and on
    CF at order 2). The stages of a higher-order method are not limited one by one, and can leave a small undershoot.

    Args:
        parameters: the full cfg dict.
        config: ThermoviscousConfig.
        entropy_form: True when the vapour is an active density.

    Returns:
        list of lines for the setup log (empty: nothing is missing, or no water diffuses).
    """
    stepping = parameters.get('timestepping') or {}
    stage = lie_split_stage(parameters, THERMOVISCOUSMETRIC)
    diffusing = {name: config.active(name) for name in ('D_v', 'D_c', 'D_r')}
    if stage is None or not any(diffusing.values()):
        return []
    entries = [terms if isinstance(terms, (list, tuple)) else [terms] for terms in stepping['termlist']]
    position = next(k for k, terms in enumerate(entries) if THERMOVISCOUSMETRIC in terms or 'all' in terms)
    after = [term for terms in entries[position + 1:] for term in terms]
    needed = (['ratiolimiter'] if entropy_form and diffusing['D_v'] else [])
    if diffusing['D_c'] or diffusing['D_r'] or not entropy_form:
        needed.append('positivitylimiter')
    missing = [term for term in needed if term not in after]
    if missing:
        return [THERMOVISCOUSMETRIC + ': diffusing water can fall below 0 at sharp edges; an Euler entry [' + '], ['.join(missing)
                + '] after this stage prevents it']
    if stage[0] != 'Euler' or stage[1] != 1:
        return [THERMOVISCOUSMETRIC + ': small undershoots of the cell means of water can remain at sharp edges; one Euler step for this stage '
                'keeps them non-negative']
    return []


@dataclasses.dataclass(frozen=True)
class DiffusiveTimeStep:
    """How close an explicit stage is to the stability limit of the diffusive terms.

    Attributes:
        method: the Runge–Kutta method of the stage.
        substeps: its number of substeps.
        product: ``dt_sub · λ_max``, with the estimated largest eigenvalue of the diffusive operators.
        limit: the method's stability limit on the negative real axis.
    """

    method: str
    substeps: int
    product: float
    limit: float

    @property
    def ratio(self):
        """``product/limit``: unstable above 1."""
        return self.product / self.limit

    @property
    def needed_substeps(self):
        """The smallest number of substeps that is stable."""
        return max(1, math.ceil(self.substeps * self.ratio))

    def __str__(self):
        """One line for the setup log and the warning."""
        return ('dt_sub lambda_max = ' + format(self.product, '.3g') + ', limit ' + format(self.limit, '.3g') + ' of '
                + self.method + ' (' + str(self.substeps) + ' substeps)')


def transport_stiffness(config, entropy, heat, water):
    """The largest eigenvalue times Δx² of conduction and vapour diffusion with their cross effects.

    Around rest (θ = 1, h = 1) the fluxes of heat and vapour are ``−𝔻 (∇θ, ∇q_v)`` with ``𝔻 = (K + iK') diag(−η_θθ, −η_vv)/h``.
    Cloud and rain are carried along but drive nothing. With the constants ``c_κ`` and ``c_D`` of the two spaces the
    operator is bounded by the largest eigenvalue of ``N^½ (K + iK') N^½``, ``N = diag(c_κ (−η_θθ), c_D (−η_vv))``. The
    vapour content, which enters through ``η_vv`` and the species factor, is scanned up to 1.2 (in units of q0).

    Args:
        config: ThermoviscousConfig.
        entropy: a MoistEntropy with numeric parameters (None: without cross effects).
        heat, water: the constants of STIFFNESS_CONSTANTS.
    """
    values = config.values
    slopes = {name: values['s_' + name] for name in config.couplings('s_')}
    odd_slopes = {name: values['o_' + name] for name in config.couplings('o_')}
    if entropy is None or not entropy.moist or not (slopes or odd_slopes):
        return max(heat * values['kappa'], water * values['D_v'])
    largest = 0.0
    for qv in np.linspace(0.05, 1.2, 24):
        curvature = -float(entropy.eta_thetatheta(1.0)), -float(entropy.eta_moist_qvqv(qv))
        factor = {'v': qv / (qv + config.coupling_scale), 'c': 1.0, 'r': 1.0}
        K, K_odd = transport_matrix({'theta': values['kappa'] / curvature[0], 'v': values['D_v'] / curvature[1]},
                                    {name: value * factor[name[0]] for name, value in slopes.items()},
                                    {name: value * factor[name[0]] for name, value in odd_slopes.items()})
        root = np.sqrt([heat * curvature[0], water * curvature[1]])
        largest = max(largest, np.linalg.eigvalsh(root[:, None] * (K + 1j * K_odd)[:2, :2] * root[None, :])[-1])
    return float(largest)


def bulk_stiffness(config, entropy, bulk, cell_size):
    """The largest eigenvalue times Δx² of the bulk channel with the reactions coupled to it.

    The channel is one square, ``λ h T (tr D + Σ a_ρ N_ρ)²``, so its norm is at most the sum of the parts:
    ``(√(c_λ λ) + Δx √(λ T) Σ |a_ρ| √n_ρ)²``. Here ``n_ρ = −η_vv + (L/ϖ)² (−η_θθ)`` is the change of the affinity with
    the water and the heat it converts (0 for ``cr``, whose affinity is 0), at rest (θ = h = 1, ϖ = 1/2), scanned over
    the vapour content.

    Args:
        config, entropy: as transport_stiffness.
        bulk: the constant ``c_λ``.
        cell_size: Δx in model units.
    """
    lam = config.values['lam']
    names = [name for name in config.couplings('a_') if 'v' in BULK_REACTIONS[name]]
    if entropy is None or not entropy.moist or not names:
        return bulk * lam
    total, varpi, temperature = sum(abs(config.values['a_' + name]) for name in names), 0.5, float(entropy.temperature(0.5, 1.0))
    affinity = max(qv / (qv + config.coupling_scale)
                   * math.sqrt(-float(entropy.eta_moist_qvqv(qv)) - (float(entropy.L) / varpi) ** 2 * float(entropy.eta_thetatheta(1.0)))
                   for qv in np.linspace(0.05, 1.2, 24))
    return (math.sqrt(bulk * lam) + cell_size * math.sqrt(lam * temperature) * total * affinity) ** 2


def coupling_report(config, entropy):
    """Lines with the full matrices of the cross effects, for the setup log.

    The coefficients are triangular factors, so a slope also adds to the diagonal: ``D_v`` is the diffusivity of vapour at
    uniform temperature only when ``s_v_theta = 0``. The report gives what acts: the diffusivities ``𝔻`` in
    ``J_a = −h Σ_b 𝔻_ab ∇b`` for ``b = θ, q_v`` at rest and saturation (θ = 1, q_v = 1), with the species present, and
    ``a_ρ λ``, the rate of reaction ρ per unit of convergence ``−∇·u`` (negative ``a_cv``: convergence condenses).

    Args:
        config: ThermoviscousConfig.
        entropy: a MoistEntropy with numeric parameters.
    """
    lines, values = [], config.values
    slopes, odd_slopes = ({name: values[prefix + name] for name in config.couplings(prefix)} for prefix in ('s_', 'o_'))
    if slopes or odd_slopes:
        curvature = -float(entropy.eta_thetatheta(1.0)), -float(entropy.eta_moist_qvqv(1.0))
        diagonal = {'theta': values['kappa'] / curvature[0], 'v': values['D_v'] / curvature[1]}
        for label, matrix in zip(('diffusivities', 'rotation-odd diffusivities'), transport_matrix(diagonal, slopes, odd_slopes)):
            if np.any(matrix):
                rows = [a + ': ' + ', '.join(format(matrix[i, j] * curvature[j], '.3g') for j in range(2)) for i, a in enumerate(CHANNELS)]
                lines.append(label + ' (c L; flux of each row down grad theta, grad q_v): ' + '; '.join(rows))
    bulk = config.couplings('a_')
    if bulk:
        lines.append('reaction rates per unit of convergence (q0; cv: cloud to vapour, rv: rain to vapour, cr: cloud to rain): '
                     + ', '.join(name + ' = ' + format(values['a_' + name] * values['lam'], '.3g') for name in bulk))
    return lines


def diffusive_time_step(parameters, config, formulation, order, cell_size, dt, entropy=None, factors=(1.0, 1.0, 1.0, 1.0)):
    """The explicit stability rule of the ``thermoviscousmetric`` stage (plan section 6).

    ``dt_sub · λ_max ≤ β_R(method)`` with ``λ_max = C max(c_ν ν + c_λ λ, c_κ κ, c_D max(D_v, D_c, D_r))/Δx²``, the constants
    of STIFFNESS_CONSTANTS and β_R the method's limit on the negative real axis. The processes act on different
    variables at rest, so the largest one decides. The constants are those of squares (or their
    halves, on triangles); Δx is the smallest cell.

    Cross effects raise the eigenvalues (transport_stiffness, bulk_stiffness). Reactions coupled to the bulk viscosity act
    on heat and water as well, so then the viscous and the diffusive parts are added.

    Args:
        parameters: the full cfg dict (its ``timestepping`` section).
        config: ThermoviscousConfig.
        formulation, order: the key in STIFFNESS_CONSTANTS (``'h1-lumped'`` is H1 with ``lump_mass: true``).
        cell_size: Δx in model units.
        dt: the full time step.
        entropy: the model's MoistEntropy with numeric parameters (needed with cross effects only).
        factors: factors of the four constants (surface_stiffness_factors).

    Returns:
        DiffusiveTimeStep, or None when the rule is not known: a method without tableau, an order without constants, no
        numeric ``dt``, or no stage that advances the bracket.
    """
    method = (parameters.get('timestepping') or {}).get('method')
    stage = lie_split_stage(parameters, THERMOVISCOUSMETRIC) if method == 'LieSplit' else (method, 1)
    constants = STIFFNESS_CONSTANTS.get((formulation, order))
    if stage is None or stage[0] not in EXPLICIT_TABLEAUX or constants is None or isinstance(dt, bool) \
            or not isinstance(dt, (int, float)):
        return None
    shear, bulk, heat, water = constants
    if config.no_slip:
        shear = max(shear, NO_SLIP_SHEAR.get((formulation, order), 0.0))
    shear, bulk, heat, water = (constant * factor for constant, factor in zip((shear, bulk, heat, water), factors))
    values = config.values
    viscous = shear * values['nu'] + bulk_stiffness(config, entropy, bulk, cell_size)
    diffusive = max(transport_stiffness(config, entropy, heat, water), water * max(values['D_c'], values['D_r']))
    total = viscous + diffusive if config.couplings('a_') else max(viscous, diffusive)
    rate = config.penalty * total / cell_size ** 2
    return DiffusiveTimeStep(stage[0], stage[1], dt / stage[1] * rate, EXPLICIT_TABLEAUX[stage[0]].real_limit)


def warn_if_unstable(step, max_factor=None, power=1):
    """Warn when a DiffusiveTimeStep (or None) exceeds its limit, naming the substeps needed.

    Args:
        step: the DiffusiveTimeStep of the scalar coefficients.
        max_factor: the largest factor a network may multiply them by (None: no network, or an unbounded one).
        power: the power of that factor in the viscosity (TransportNetworkConfig.power).
    """
    if step is not None and step.ratio > 1:
        warnings.warn(THERMOVISCOUSMETRIC + ': the time step is too large for the diffusive terms: ' + str(step)
                      + '; use at least ' + str(step.needed_substeps) + ' substeps', stacklevel=2)
    elif step is not None and max_factor is not None and step.ratio * max_factor ** power > 1:
        warnings.warn(THERMOVISCOUSMETRIC + ': the time step is stable for the coefficients of the cfg, but not for all that the '
                      'network can make of them: ' + str(step) + '; use networks.transport.max_factor <= '
                      + format(math.floor(10.0 * step.ratio ** (-1.0 / power)) / 10.0, '.3g') + ' or at least '
                      + str(math.ceil(step.substeps * step.ratio * max_factor ** power)) + ' substeps', stacklevel=2)
