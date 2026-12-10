"""Tests of the method-name lookup of dimswe.timestepping (get_time_integrator and INTEGRATORS).

These need no model: they check that every tableau of dimswe.rk_tableaux has exactly one integrator
class, that the classes carry the registered coefficients unchanged, and the errors for unknown,
renamed and removed names.
"""
import numpy as np
import pytest

import dimswe.timestepping as timestepping
from dimswe.rk_tableaux import EXPLICIT_TABLEAUX
from dimswe.timestepping import INTEGRATORS, RENAMED_METHODS, TableauRK, get_time_integrator


def test_every_tableau_has_one_integrator_class():
    """INTEGRATORS and EXPLICIT_TABLEAUX have the same names, and each class is a TableauRK of its name."""
    assert set(INTEGRATORS) == set(EXPLICIT_TABLEAUX)
    for name, cls in INTEGRATORS.items():
        assert issubclass(cls, TableauRK)
        assert cls.tableau_name == name
        assert cls.__name__ == name
        assert cls.__doc__


@pytest.mark.parametrize('name', sorted(EXPLICIT_TABLEAUX))
def test_get_time_integrator_returns_the_class_of_each_name(name):
    """Every registered name resolves to its class (also as a LieSplit stage, parameters=None)."""
    assert get_time_integrator(name, None, {}) is INTEGRATORS[name]


def test_renamed_ssprk3_raises_with_the_new_name():
    """SSPRK3 is an error that names SSPRK33, and no class of the old name remains."""
    assert RENAMED_METHODS == {'SSPRK3': 'SSPRK33'}
    with pytest.raises(ValueError, match="'SSPRK3' was renamed 'SSPRK33'"):
        get_time_integrator('SSPRK3', None, {})
    assert not hasattr(timestepping, 'SSPRK3')


@pytest.mark.parametrize('name', ['SOMEDIRK', 'SOMEIMPLICITRK', 'KGRK2', 'KGRK3', 'foo'])
def test_unknown_and_removed_names_list_the_valid_methods(name):
    """Unknown names (including the removed placeholders) raise a ValueError listing the valid names."""
    with pytest.raises(ValueError, match='valid methods are') as info:
        get_time_integrator(name, None, {})
    assert 'SSPRK33' in str(info.value) and 'KG53' in str(info.value)
    assert not hasattr(timestepping, name)


def test_liesplit_cannot_be_a_liesplit_stage():
    """'LieSplit' inside timestepper_list (parameters=None) is a clear error."""
    with pytest.raises(ValueError, match='cannot be an entry of timestepping.timestepper_list'):
        get_time_integrator('LieSplit', None, {})


def test_tableau_rk_base_class_cannot_be_built():
    """TableauRK itself has no tableau."""
    with pytest.raises(TypeError, match='base class'):
        TableauRK(None, None, {})


def test_abscissas_passed_to_generalrk_are_the_row_sums():
    """The c of every method (used for t_n + c_i dt) equals A e of its tableau."""
    for name in INTEGRATORS:
        tableau = EXPLICIT_TABLEAUX[name]
        np.testing.assert_allclose(tableau.c, tableau.A.sum(axis=1), rtol=0, atol=1e-15)
