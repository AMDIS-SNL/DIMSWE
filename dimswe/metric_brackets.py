"""Metric (symmetric) bracket operators for thermodynamically compatible dissipation.

This module provides the metric bracket classes used in the metriplectic framework,
where dissipation is modeled by a symmetric positive-semi-definite bracket that
satisfies a degeneracy condition with respect to the entropy functional.

The main base class is ``ThermodynamicallyCompatibleViscousRegularization_Base``,
with LP and CF specializations.  ``DissipativeMaxwell`` is a stub for future use.
These classes are passed as ``metric_brackets`` to ``MetriplecticDynamics``.
"""
from .parameters import overall_solver_parameters
from .operators import BracketBase

class ThermodynamicallyCompatibleViscousRegularization_Base(BracketBase):
    """Base class for thermodynamically compatible viscous regularization brackets.

    Provides the shared initialization logic for metric brackets that are
    compatible with the second law of thermodynamics: the bracket is symmetric
    and degenerates on the entropy functional so that entropy is non-decreasing.

    Args:
        spaces: Firedrake spaces object (or ``None`` during symbolic tracing).
        vars: variable-set object; reads ``vars.density_names`` and
            ``vars.entropy_name`` to identify the relevant fields.
        regularization_type: string controlling the regularization variant;
            currently only ``'const'`` (constant coefficient) is used.
    """

    def __init__(self, spaces, vars, regularization_type='const'):
        self.spaces = spaces
        self.vars = vars
        self.density_names = vars.density_names
        self.entropy_name = vars.entropy_name
        self.regularization_type = regularization_type

class ThermodynamicallyCompatibleViscousRegularization_LP(ThermodynamicallyCompatibleViscousRegularization_Base):
    """Lie-Poisson (LP) variant of the thermodynamically compatible viscous regularization.

    Inherits all behavior from ``ThermodynamicallyCompatibleViscousRegularization_Base``.
    Not yet implemented; ``rhs`` returns ``0.0`` via the base-class default.
    """
    pass

class ThermodynamicallyCompatibleViscousRegularization_CF(ThermodynamicallyCompatibleViscousRegularization_Base):
    """Curl-form (CF) variant of the thermodynamically compatible viscous regularization.

    Inherits all behavior from ``ThermodynamicallyCompatibleViscousRegularization_Base``.
    Not yet implemented; ``rhs`` returns ``0.0`` via the base-class default.
    """
    pass

class DissipativeMaxwell(BracketBase):
    """Metric bracket stub for dissipative Maxwell (electromagnetic) systems.

    Not yet implemented; all methods inherit the no-op defaults from ``BracketBase``.
    """
    pass
