"""Unit tests of the placeholder entropy functional EmptyEntropy.

compute_total_entropy used to be defined without ``self`` (TypeError on an instance). It now
returns the zero entropy density, with the same call signature as the Hamiltonians'
compute_total_energy(state), and the functional still has no derivatives.
"""
from dimswe.entropies import EmptyEntropy


def test_total_entropy_is_zero():
    """compute_total_entropy can be called on an instance, with or without a state, and is 0."""
    entropy = EmptyEntropy()
    assert entropy.compute_total_entropy() == 0.0
    assert entropy.compute_total_entropy({'h': 1.0, 'S': 2.0}) == 0.0


def test_empty_entropy_adds_no_derivatives():
    """compute_dfdx_expressions leaves the expressions untouched (no auxiliary variables)."""
    expressions = {}
    EmptyEntropy().compute_dfdx_expressions(None, None, None, None, expressions)
    assert expressions == {}
