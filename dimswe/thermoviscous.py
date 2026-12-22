"""The ``thermoviscousmetric`` cfg block: viscosity, conduction, diffusion and their cross effects
(plans/thermoviscous-metric-plan.md, sections 5 to 7).

The metric bracket of the thermal shallow-water models (``tswe``, ``mtswe``; CF, LP, H1) that is not microphysics. This
module holds its configuration and the checks that need no Firedrake:

- the coefficients, all optimizable: ``nu``, ``lam`` (viscosities), ``kappa``, ``D_v`` (diffusivities of buoyancy and
  vapour), ``D_c``, ``D_r`` (neutral diffusion of cloud and rain), ``s_a_b`` and ``o_a_b`` (even and rotation-odd slopes
  of the flux of a on channel b, dimswe.onsager) and ``a_cv``, ``a_rv``, ``a_cr`` (reactions driven by the viscous pressure);
- which of them have an effect, so that a coefficient with an identically zero gradient is an error, not a surprise.

Every diagonal coefficient may take any value ``>= 0`` and every other one any real value: the bracket is then symmetric,
positive semidefinite and conserves energy and water (dimswe.dissipative_forms).

The bracket classes themselves follow in Phase 2 of the plan; ``model.metric_bracket`` does not accept the name yet.
"""
import dataclasses
import math

import numpy as np

from .nondimensional import TRANSPORT_NUMBERS, is_nondimensional, read_transport_numbers
from .onsager import BULK_REACTIONS, SLOPES

THERMOVISCOUSMETRIC = 'thermoviscousmetric'

#: non-negative coefficients
DIAGONAL_COEFFS = ('nu', 'lam', 'kappa', 'D_v', 'D_c', 'D_r')
#: slopes with an effect: the diagonal channels of cloud and rain have no force, because no entropy depends on them
#: (plan section 2.4), so ``r_c``, the slope of rain on the cloud channel, is inert
ACTIVE_SLOPES = tuple(name for name, _, channel in SLOPES if channel in ('theta', 'v'))
SLOPE_COEFFS = tuple('s_' + name for name in ACTIVE_SLOPES)
ODD_SLOPE_COEFFS = tuple('o_' + name for name in ACTIVE_SLOPES)
BULK_COEFFS = tuple('a_' + name for name in BULK_REACTIONS)
#: every optimizable coefficient, in parameter order
THERMOVISCOUS_COEFFS = DIAGONAL_COEFFS + SLOPE_COEFFS + ODD_SLOPE_COEFFS + BULK_COEFFS

#: coefficients of the dry model
_DRY_COEFFS = ('nu', 'lam', 'kappa')
#: the diagonal coefficient of the channel each slope or coupling acts through: with a zero diagonal it has no effect
_CHANNEL_DIAGONAL = {'theta': 'kappa', 'v': 'D_v'}
_CARRIER = {**{'s_' + name: _CHANNEL_DIAGONAL[channel] for name, _, channel in SLOPES if name in ACTIVE_SLOPES},
            **{'o_' + name: _CHANNEL_DIAGONAL[channel] for name, _, channel in SLOPES if name in ACTIVE_SLOPES},
            **{name: 'lam' for name in BULK_COEFFS}}
_BLOCK_KEYS = (DIAGONAL_COEFFS + tuple(TRANSPORT_NUMBERS)
               + ('slopes', 'odd_slopes', 'bulk_coupling', 'coupling_scale', 'penalty', 'treat_as_coeffs', 'coeffs', 'networks'))


@dataclasses.dataclass(frozen=True)
class ThermoviscousConfig:
    """The parsed ``thermoviscousmetric`` block, in model units.

    Attributes:
        values: ``{coefficient: value}`` for every name of THERMOVISCOUS_COEFFS (``lam`` resolved to ``2 nu`` when tied).
        bulk_tied: ``lam`` was not given: ``λ = 2 ν`` (an isotropic three-dimensional parent), also while ``nu`` is
            optimized.
        coupling_scale: ``q_s`` of the factors ``q/(q + q_s)`` that switch couplings off with the water they act on.
        penalty: ``C >= 1`` of the interior-penalty form.
        coeffs: the optimizable coefficients, in parameter order (empty: none).
    """

    values: dict
    bulk_tied: bool = True
    coupling_scale: float = 0.01
    penalty: float = 1.0
    coeffs: tuple = ()

    def active(self, name):
        """True when a coefficient takes part in the forms: it is nonzero or optimizable."""
        if name == 'lam' and self.bulk_tied:
            return self.active('nu')
        return self.values[name] != 0 or name in self.coeffs

    @property
    def dissipates(self):
        """True when any process is on."""
        return any(self.active(name) for name in DIAGONAL_COEFFS)

    def bounds(self):
        """(lower, upper) bounds of ``coeffs``: ``[0, ∞)`` for the diagonal ones, none for the others."""
        lower = np.array([0.0 if name in DIAGONAL_COEFFS else -np.inf for name in self.coeffs])
        return lower, np.full(len(self.coeffs), np.inf)


def _number(block, key, default, where=THERMOVISCOUSMETRIC):
    """A finite number of the block (default when absent)."""
    value = block.get(key)
    if value is None:
        return default
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError(where + '.' + key + ' must be a number, got ' + repr(value)) from None
    if not math.isfinite(value):
        raise ValueError(where + '.' + key + ' must be finite, got ' + repr(value))
    return value


def _coupling_values(block, key, prefix, allowed, inert=()):
    """The entries of a mapping such as ``slopes``, as ``{prefix + name: value}``.

    Raises:
        ValueError: not a mapping, an unknown name, or an inert one (with the reason).
    """
    entries = block.get(key) or {}
    if not isinstance(entries, dict):
        raise ValueError(THERMOVISCOUSMETRIC + '.' + key + ' must be a mapping, got ' + repr(entries))
    for name in entries:
        if name in inert:
            raise ValueError(THERMOVISCOUSMETRIC + '.' + key + '.' + name + ' has no effect: the entropy does not depend on '
                             'cloud and rain, so their gradients drive no flux (use D_c and D_r for their diffusion)')
        if name not in allowed:
            raise ValueError('unknown ' + THERMOVISCOUSMETRIC + '.' + key + ' entry ' + repr(name) + '; allowed: '
                             + str(list(allowed)))
    return {prefix + name: _number(entries, name, 0.0, THERMOVISCOUSMETRIC + '.' + key) for name in allowed}


def _select_coeffs(block, values, bulk_tied):
    """The optimizable coefficients: the block's ``coeffs``, or the nonzero ones when it is empty."""
    requested = tuple(block.get('coeffs') or ())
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


def parse_thermoviscous_config(parameters, flow):
    """Parse and check the ``thermoviscousmetric`` block.

    Args:
        parameters: the full cfg dict.
        flow: the initial condition's FlowNumbers (for ``Re``).

    Returns:
        ThermoviscousConfig.

    Raises:
        ValueError: a dimensional run, unknown or inert entries, values out of range, a coefficient given twice, or a
            coupling whose channel is switched off.
    """
    if not is_nondimensional(parameters):
        raise ValueError(THERMOVISCOUSMETRIC + ' runs only in nondimensional models (nondimensional: true)')
    block = dict(parameters.get(THERMOVISCOUSMETRIC) or {})
    unknown = sorted(set(block) - set(_BLOCK_KEYS))
    if unknown:
        raise ValueError('unknown ' + THERMOVISCOUSMETRIC + ' keys ' + str(unknown) + '; allowed: ' + str(list(_BLOCK_KEYS)))
    if any((block.get('networks') or {}).values()):
        raise ValueError(THERMOVISCOUSMETRIC + '.networks is not implemented yet (Phase 5 of plans/thermoviscous-metric-plan.md)')

    values = read_transport_numbers(block, flow, THERMOVISCOUSMETRIC)
    bulk_tied = block.get('lam') is None
    values['lam'] = 2.0 * values['nu'] if bulk_tied else _number(block, 'lam', 0.0)
    values.update({name: _number(block, name, 0.0) for name in ('D_c', 'D_r')})
    negative = [name for name in DIAGONAL_COEFFS if values[name] < 0]
    if negative:
        raise ValueError(THERMOVISCOUSMETRIC + ': ' + ', '.join(negative) + ' must be >= 0')
    inert = tuple(name for name, _, _ in SLOPES if name not in ACTIVE_SLOPES)
    values.update(_coupling_values(block, 'slopes', 's_', ACTIVE_SLOPES, inert))
    values.update(_coupling_values(block, 'odd_slopes', 'o_', ACTIVE_SLOPES, inert))
    values.update(_coupling_values(block, 'bulk_coupling', 'a_', tuple(BULK_REACTIONS)))

    coupling_scale = _number(block, 'coupling_scale', 0.01)
    if not coupling_scale > 0:
        raise ValueError(THERMOVISCOUSMETRIC + '.coupling_scale must be positive, got ' + repr(coupling_scale))
    penalty = _number(block, 'penalty', 1.0)
    if penalty < 1:
        raise ValueError(THERMOVISCOUSMETRIC + '.penalty must be >= 1, or entropy production can become negative; got ' + repr(penalty))

    coeffs = _select_coeffs(block, values, bulk_tied)
    if 'lam' in coeffs:
        bulk_tied = False  # optimized on its own, starting from 2 ν unless given
    config = ThermoviscousConfig(values, bulk_tied, coupling_scale, penalty, coeffs)
    for name, carrier in _CARRIER.items():
        if config.active(name) and not config.active(carrier):
            raise ValueError(THERMOVISCOUSMETRIC + ': ' + name + ' has no effect while ' + carrier + ' = 0, because it acts '
                             'through that process; set ' + carrier + ' or optimize it too')
    return config


def check_thermoviscous_setup(config, moist, dim, rotation, formulation, order, family='Q'):
    """Check the block against the model it is used in.

    Args:
        config: ThermoviscousConfig.
        moist: True for ``mtswe``.
        dim: spatial dimension of the mesh.
        rotation: True when the Coriolis parameter is not zero.
        formulation: ``'cf'``, ``'lp'`` or ``'h1'``.
        order: ``spatial-discretization.order``.
        family: ``spatial-discretization.family``.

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
        raise ValueError(THERMOVISCOUSMETRIC + '.odd_slopes need a two-dimensional model')
    if odd and not rotation:
        raise ValueError(THERMOVISCOUSMETRIC + '.odd_slopes are proportional to the Coriolis parameter, so they need rotation (finite Bu)')
    if family != 'Q':
        raise ValueError(THERMOVISCOUSMETRIC + ' supports family Q (intervals and quadrilaterals), not ' + str(family))
    if formulation in ('cf', 'lp') and order < 2:
        raise ValueError(THERMOVISCOUSMETRIC + ' needs order >= 2 on CF and LP: at order 1 the densities are constant in each '
                         'cell, so their gradients vanish and the diffusivity would be set by the penalty')
