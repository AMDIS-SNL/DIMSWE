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

    The entropy is identically zero: ``compute_total_entropy`` returns a zero entropy
    density, and ``compute_dfdx_expressions`` and ``get_aux_vars_list`` inherit the
    no-op defaults from ``FunctionalBase`` (no derivatives, no auxiliary variables).
    """

    # def __init__(self, spaces, vars):
    #     self.spaces = spaces
    #     self.vars = vars
    #     self.entropy_name = vars.entropy_name
    def __init__(self):
        pass

    def compute_total_entropy(self, state=None):
        """Return the pointwise entropy density of the empty entropy, which is zero.

        Mirrors ``compute_total_energy(state)`` of the Hamiltonians, whose result the
        statistics integrate over the domain.

        Args:
            state: dict of state UFL functions (unused; the empty entropy depends on nothing).

        Returns:
            ``0.0``. It is a plain number, not a UFL expression with a domain, so callers that
            integrate it must handle the zero (or simply record a total entropy of 0).
        """
        return 0.0
