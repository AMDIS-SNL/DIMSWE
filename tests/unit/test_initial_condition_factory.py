"""Unit tests of the initial-condition factories get_advdens_initcond and get_maxwell_initcond.

The factories used to pass the undefined name ``params`` for eleven Riemann problems (NameError),
and their unknown-name error read ``parameters['initial-condition']`` (KeyError instead of
ValueError). They now look the name up in a name -> class table:

- every name of ADVDENS_INITCONDS constructs an instance of its class;
- the Riemann problems formerly failing with NameError construct RiemannProblem subclasses;
- an unknown name raises ValueError listing the known names, for both factories.
"""
import pytest

from dimswe.initial_conditions import (
    ADVDENS_INITCONDS,
    MAXWELL_INITCONDS,
    PlaneWave,
    RiemannProblem,
    get_advdens_initcond,
    get_maxwell_initcond,
)
from dimswe.parameters import get_parameters

# a cfg with every key an IC constructor reads (the double vortex offsets ox, oy)
CFG = 'tests/mtswe-h1.cfg'

# the names that raised NameError (undefined params) before the factory became a table
FORMERLY_BROKEN = ['ModifiedSod', 'ToroTest3', 'ToroTest4', 'StationaryContact', 'SlowShock',
                   'PeakProblem', 'LeBlanc', 'StreamCollision', 'RCVCR', 'VaccumExpansionLeft',
                   'VaccumExpansionRight']
# 2D thermal shallow-water cases built on ThermalShallowWaterIC (tswe_initial_conditions)
TSWE_2D = {'galewsky', 'isolatedvortices', 'geostrophicturbulence', 'gravitywave', 'vortexovertopography'}


def parameters_with_name(name):
    """The test cfg with initial-conditions.name set to name, and without flow numbers (not every case takes them)."""
    parameters = get_parameters(CFG)
    for key in ('Bu', 'Ro'):
        del parameters['initial-conditions'][key]
    parameters['initial-conditions']['name'] = name
    if name.startswith('sphere-'):
        parameters['mesh'] = {'type': 'cubed-sphere'}
    return parameters


@pytest.mark.parametrize('name', sorted(ADVDENS_INITCONDS))
def test_every_advdens_name_constructs_its_class(name):
    """Each table entry builds an instance of exactly its class, with t0 = 0."""
    initcond = get_advdens_initcond(parameters_with_name(name))
    assert type(initcond) is ADVDENS_INITCONDS[name]
    assert initcond.get_t0() == 0.0


@pytest.mark.parametrize('name', sorted(TSWE_2D))
def test_tswe_cases_expose_physics_constants(name):
    """The 2D TSWE cases expose g, H0, q0 (read by ThreeWayPhysics and the moist diagnostics)."""
    from dimswe.tswe_initial_conditions import ThermalShallowWaterIC
    initcond = get_advdens_initcond(parameters_with_name(name))
    assert isinstance(initcond, ThermalShallowWaterIC)
    assert initcond.g > 0 and initcond.H0 > 0 and initcond.q0 > 0


@pytest.mark.parametrize('name', FORMERLY_BROKEN)
def test_formerly_broken_riemann_problems_construct(name):
    """The eleven Riemann problems that raised NameError are constructed RiemannProblem states."""
    initcond = get_advdens_initcond(parameters_with_name(name))
    assert isinstance(initcond, RiemannProblem)
    # the left/right states every RiemannProblem.get_value needs are set
    for attribute in ('xc_discont', 'rhol', 'ul', 'pl', 'rhor', 'ur', 'pr'):
        assert hasattr(initcond, attribute), attribute


def test_unknown_advdens_name_raises_value_error():
    """An unknown name raises ValueError (not KeyError) naming it and the known names."""
    with pytest.raises(ValueError, match="unknown initial condition 'nosuchcase'") as error:
        get_advdens_initcond(parameters_with_name('nosuchcase'))
    assert 'doublevortex' in str(error.value)
    assert 'ModifiedSod' in str(error.value)


def test_maxwell_factory():
    """planewave builds a PlaneWave; an unknown name raises ValueError listing planewave."""
    assert isinstance(get_maxwell_initcond(parameters_with_name('planewave')), PlaneWave)
    assert set(MAXWELL_INITCONDS) == {'planewave'}
    with pytest.raises(ValueError, match='planewave'):
        get_maxwell_initcond(parameters_with_name('doublevortex'))
