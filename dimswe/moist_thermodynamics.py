"""The thermodynamics of a thermal shallow-water model: its entropy, its learnable constants, and the
completion of initial conditions that supply the buoyancy or the entropy density.

Plan: project doc ``plans/metriplectic-moist-tswe-plan.md`` sections 2–4 and 9.1. The pointwise
formulas live in :mod:`dimswe.thermodynamics` (pure numpy/UFL); this module ties them to a model:

- :class:`ModelThermodynamics` is the parameter owner of the ``thermodynamics`` block. It builds the
  model's entropy (``model.entropy``: ``dimswe`` or ``idealgas``) and, with ``treat_as_coeffs``, makes
  the latent energy ``L`` and the saturation exponent ``alpha`` optimizable coefficients (R-space
  scalars). Every component that needs the thermodynamics (the Hamiltonians, ``threewayphysics``,
  ``neuralthreewayphysics``, the diagnostics) asks it for the entropy with :meth:`entropy_for`, so a
  coefficient enters all of them consistently.
- :func:`thermo_variable_name` reads ``model.thermo_variable`` (``buoyancy`` -> ``'S'``, ``entropy`` ->
  ``'Eta'``).
- :func:`complete_thermo_expressions` gives an initial condition both thermodynamic densities, computing
  the missing one with the entropy's closed forms, so a case may supply ``S``, ``Eta`` or both.
"""

import numpy as np

from .operators import OperatorBase
from .thermodynamics import (BLOCK_NAME, build_entropy, buoyancy_density, entropy_density,
                             parse_thermodynamics_config)

#: model.thermo_variable values and the state variable each one makes prognostic
THERMO_VARIABLES = {'buoyancy': 'S', 'entropy': 'Eta'}

#: lower bound of the optimizable constants (they must stay positive: L and alpha scale the entropy)
_COEFF_LOWER = 1e-6


def thermo_variable_name(parameters):
    """The prognostic thermodynamic density selected by ``model.thermo_variable``.

    Args:
        parameters: the nested configuration dict.

    Returns:
        ``'S'`` (buoyancy density, the default) or ``'Eta'`` (entropy density).

    Raises:
        ValueError: an unknown value.
    """
    value = (parameters.get('model') or {}).get('thermo_variable', 'buoyancy')
    if value not in THERMO_VARIABLES:
        raise ValueError("model.thermo_variable must be one of " + str(list(THERMO_VARIABLES)) + ", got " + repr(value))
    return THERMO_VARIABLES[value]


def default_coefficients(config, moist):
    """The constants a ``thermodynamics`` block can optimize, for its entropy and moisture.

    ``L`` only matters for moist models; ``alpha`` only for the DIMSWE entropy.
    """
    names = []
    if moist:
        names.append('L')
    if config.entropy == 'dimswe':
        names.append('alpha')
    return tuple(names)


class ModelThermodynamics(OperatorBase):
    """The ``thermodynamics`` block of a thermal shallow-water model (parameter owner ``thermodynamics``).

    Args:
        parameters: the nested configuration dict (``model.entropy`` and the ``thermodynamics`` block).
        initcond: the model's initial condition; gives ``g`` and, for moist models, ``q0`` and ``H0``.
        spaces: the model's spaces, or None during symbolic tracing (no coefficient spaces then).
        moist: True for ``mtswe`` (needs ``L``), False for ``tswe``.

    Attributes:
        config: the parsed ThermodynamicsConfig.
        entropy: the entropy with the block's (numeric) constants.
        coeff_names: the optimizable constants (empty unless ``treat_as_coeffs``).
    """

    name = BLOCK_NAME

    def __init__(self, parameters, initcond, spaces, moist):
        """Parse the block and build the entropy (and, with spaces, the coefficient spaces)."""
        self.config = parse_thermodynamics_config(parameters, moist=moist)
        self.moist = moist
        self.g = float(initcond.g)
        self.q0 = getattr(initcond, 'q0', None) if moist else None
        self.H0 = getattr(initcond, 'H0', None) if moist else None
        self.entropy = build_entropy(self.config, self.g, self.q0, self.H0, moist=moist)
        allowed = default_coefficients(self.config, moist)
        requested = self.config.coeffs or allowed
        unknown = [name for name in requested if name not in allowed]
        if unknown:
            raise ValueError(BLOCK_NAME + ".coeffs: " + str(unknown) + " are not constants of this model "
                             "(allowed: " + str(list(allowed)) + ")")
        self.treat_as_coeffs = self.config.treat_as_coeffs and bool(requested)
        self.coeff_names = tuple(requested) if self.treat_as_coeffs else ()
        self.coeff_spaces = {}
        if spaces is not None and self.treat_as_coeffs:
            from firedrake import FunctionSpace
            self.coeff_spaces = {name: FunctionSpace(spaces.mesh, 'R', 0) for name in self.coeff_names}

    # --- the entropy ----------------------------------------------------------------------

    def entropy_for(self, coeff=None):
        """The model's entropy, with the optimizable constants taken from ``coeff`` when there are any.

        Args:
            coeff: the coefficient dict of the dynamics, or None (numeric constants).

        Returns:
            A MoistEntropy whose ``L``/``alpha`` are coefficient Functions when optimizable.
        """
        if not self.coeff_names or not coeff:
            return self.entropy
        overrides = {name: coeff[name] for name in self.coeff_names if name in coeff}
        if not overrides:
            return self.entropy
        return build_entropy(self.config, self.g, self.q0, self.H0, moist=self.moist,
                             L=overrides.get('L'), alpha=overrides.get('alpha'))

    def latent_energy(self, coeff=None):
        """The latent energy ``L`` (``L_v = −L``; a coefficient Function when optimizable)."""
        if not self.moist:
            return 0.0
        return self.entropy_for(coeff).L

    def buoyancy(self, state, coeff=None):
        """The buoyancy density ``S`` of a state in either form: its ``S``, or ``h ϑ(Eta/h, Q_v/h)``."""
        if 'S' in state:
            return state['S']
        return buoyancy_density(self.entropy_for(coeff), state['h'], state['Eta'], state['Qv'] if self.moist else None)

    # --- the parameter-owner protocol -----------------------------------------------------

    def has_coeff(self):
        """True when some constants are optimizable (``treat_as_coeffs``)."""
        return bool(self.coeff_names)

    def get_coeff(self):
        """[name, R space] for each optimizable constant, in ``coeffs`` order."""
        return [[name, self.coeff_spaces[name]] for name in self.coeff_names]

    def set_coeffs(self, parameters, coeff):
        """Assign the optimizable constants from the ``thermodynamics`` block.

        Args:
            parameters: the block (a dict).
            coeff: dict of coefficient Functions, keyed by name.
        """
        for name in self.coeff_names:
            coeff[name].assign(float(parameters[name]))

    def get_coeff_bounds(self):
        """Bounds ``[1e-6, inf)``: both constants must stay positive."""
        n = len(self.coeff_names)
        return np.full(n, _COEFF_LOWER), np.full(n, np.inf)

    def get_coeff_scaling_factors(self):
        """The configured values, as scales for the optimizer."""
        return np.array([float(getattr(self.config, name)) for name in self.coeff_names])


def _is_absent(value):
    """True for a missing initial-condition entry."""
    return value is None


def complete_thermo_expressions(varexpr, entropy, prognostic, moist):
    """Give an initial condition both thermodynamic densities (plan section 4).

    An initial condition supplies the buoyancy density ``S``, the entropy density ``Eta``, or both. The
    missing one is computed with the entropy's closed forms, ``Eta = h η(S/h, Q_v/h)`` and
    ``S = h ϑ(Eta/h, Q_v/h)``. When both are given, both are kept as supplied (the prognostic one is
    used; consistency of UFL expressions is not checked). The result always has both keys, so the
    wave speed, the diagnostics and the statistics can read either.

    Pure UFL (or numbers), so the ic-params map can differentiate it.

    Args:
        varexpr: dict of initial-condition expressions; reads ``h``, ``S`` and/or ``Eta``, and ``Qv``
            for moist models.
        entropy: the model's entropy with numeric constants (the initial state is fixed data).
        prognostic: ``'S'`` or ``'Eta'``.
        moist: True when the entropy depends on the vapour.

    Returns:
        A new dict (or varexpr itself when nothing is missing).

    Raises:
        ValueError: neither density is supplied, or the prognostic name is unknown.
    """
    if prognostic not in THERMO_VARIABLES.values():
        raise ValueError("prognostic thermodynamic density must be 'S' or 'Eta', got " + repr(prognostic))
    S, Eta = varexpr.get('S'), varexpr.get('Eta')
    if _is_absent(S) and _is_absent(Eta):
        raise ValueError("the initial condition supplies neither the buoyancy density S nor the entropy density Eta")
    if not (_is_absent(S) or _is_absent(Eta)):
        return varexpr
    h = varexpr['h']
    Qv = varexpr.get('Qv') if moist else None
    if moist and _is_absent(Qv):
        raise ValueError("a moist initial condition must supply Qv to convert between S and Eta")
    completed = dict(varexpr)
    if _is_absent(Eta):
        completed['Eta'] = entropy_density(entropy, h, S, Qv)
    else:
        completed['S'] = buoyancy_density(entropy, h, Eta, Qv)
    return completed

