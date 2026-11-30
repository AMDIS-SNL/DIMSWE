"""Entropy functional classes for the metriplectic framework.

In a metriplectic system the entropy functional plays a dual role: it enters the
metric (symmetric) bracket as a degeneracy condition, and its functional derivatives
are needed alongside those of the Hamiltonian when assembling the right-hand side.

Currently only ``EmptyEntropy`` is implemented; it is a no-op placeholder used when
no explicit entropy functional is required (e.g. in purely Hamiltonian runs or while
the entropy coupling is under development).
"""

from .operators import FunctionalBase

class EmptyEntropy(FunctionalBase):
    """Placeholder entropy functional that contributes nothing to the dynamics.

    ``compute_total_entropy`` is a stub (missing ``self`` parameter, so it cannot
    be called on an instance).  ``compute_dfdx_expressions`` and
    ``get_aux_vars_list`` inherit the no-op defaults from ``FunctionalBase``.
    """

    # def __init__(self, spaces, vars):
    #     self.spaces = spaces
    #     self.vars = vars
    #     self.entropy_name = vars.entropy_name
    def __init__(self):
        pass

    def compute_total_entropy():
        """Stub: does not return a total entropy value (not yet implemented)."""
        pass
