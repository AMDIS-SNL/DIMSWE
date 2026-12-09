"""Unit tests of the forcing-term factory dimswe.models.get_forcing_terms.

The cgtransport forcing term referred to a commented-out class (NameError). It is removed: the
H1 dynamics transport the CG tracers themselves, and selecting it raises a ValueError that says
so. The factory needs no Firedrake objects to reject names, so none are built.
"""
import pytest

from dimswe.models import get_forcing_terms


def forcing_parameters(names):
    """The part of a cfg that get_forcing_terms reads before building any term."""
    return {'model': {'forcing_terms': names}}


def test_no_forcing_terms():
    """An empty list gives no forcing terms."""
    assert get_forcing_terms(forcing_parameters([]), None, None, None) == []


def test_cgtransport_is_removed():
    """cgtransport raises ValueError explaining that the model transports the CG tracers."""
    with pytest.raises(ValueError, match='cgtransport has been removed'):
        get_forcing_terms(forcing_parameters(['cgtransport']), None, None, None)


def test_unknown_forcing_term():
    """Any other unknown name still raises the generic ValueError."""
    with pytest.raises(ValueError, match='forcing term nosuchterm is unknown'):
        get_forcing_terms(forcing_parameters(['nosuchterm']), None, None, None)
