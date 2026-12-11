"""Unit tests of dimswe.wavespeeds, the CFL wave speed of the thermal shallow-water models.

The fastest characteristic speed is |v| + sqrt(S) (S = h s, the depth-weighted buoyancy), sampled
at the nodes of a DG space and reduced over the MPI ranks. The tests use states with known
maxima: constant fields in 1D and 2D, the velocity from the momentum (m / h), a linearly varying
S whose maximum lies on a mesh vertex, and a negative S (clipped to 0). Missing fields and a zero
speed raise ValueError, and the CFL spacing is the node spacing cell spacing / order.
"""
import pytest
from firedrake import Constant, SpatialCoordinate, UnitIntervalMesh, UnitSquareMesh, as_vector

from dimswe.wavespeeds import max_thermal_shallow_water_wavespeed, node_spacing


def square():
    """A small quadrilateral mesh of the unit square."""
    return UnitSquareMesh(3, 3, quadrilateral=True)


def test_constant_state_2d():
    """|(3, 4)| + sqrt(16) = 9."""
    state = {'v': as_vector([Constant(3.0), Constant(4.0)]), 'S': Constant(16.0)}
    assert max_thermal_shallow_water_wavespeed(state, square(), 2, 2) == pytest.approx(9.0, rel=1e-12)


def test_constant_state_1d():
    """In 1D the velocity is a scalar: |-2| + sqrt(9) = 5."""
    state = {'v': Constant(-2.0), 'S': Constant(9.0)}
    assert max_thermal_shallow_water_wavespeed(state, UnitIntervalMesh(4), 1, 1) == pytest.approx(5.0, rel=1e-12)


def test_velocity_from_momentum():
    """Without 'v' the velocity is m / h: |(6, 8)| / 2 + sqrt(1) = 6."""
    state = {'m': as_vector([Constant(6.0), Constant(8.0)]), 'h': Constant(2.0), 'S': Constant(1.0)}
    assert max_thermal_shallow_water_wavespeed(state, square(), 2, 1) == pytest.approx(6.0, rel=1e-12)


def test_varying_buoyancy_takes_the_maximum():
    """S = 1 + 3x at rest: the maximum sqrt(4) = 2 is at the vertices x = 1."""
    mesh = square()
    X = SpatialCoordinate(mesh)
    state = {'v': as_vector([Constant(0.0), Constant(0.0)]), 'S': 1.0 + 3.0 * X[0]}
    assert max_thermal_shallow_water_wavespeed(state, mesh, 2, 1) == pytest.approx(2.0, rel=1e-12)


def test_negative_buoyancy_is_clipped():
    """A negative S contributes no gravity-wave speed (and no NaN)."""
    state = {'v': as_vector([Constant(3.0), Constant(4.0)]), 'S': Constant(-4.0)}
    assert max_thermal_shallow_water_wavespeed(state, square(), 2, 1) == pytest.approx(5.0, rel=1e-12)


def test_missing_fields_raise():
    """A state without S, or without a velocity (a compressible-Euler state), raises ValueError."""
    with pytest.raises(ValueError, match="'S'"):
        max_thermal_shallow_water_wavespeed({'v': Constant(1.0)}, UnitIntervalMesh(2), 1, 1)
    with pytest.raises(ValueError, match="velocity"):
        max_thermal_shallow_water_wavespeed({'rho': Constant(1.0), 'S': Constant(1.0)}, UnitIntervalMesh(2), 1, 1)


def test_zero_speed_raises():
    """A fluid at rest with S = 0 has no CFL time step."""
    state = {'v': as_vector([Constant(0.0), Constant(0.0)]), 'S': Constant(0.0)}
    with pytest.raises(ValueError, match='positive'):
        max_thermal_shallow_water_wavespeed(state, square(), 2, 1)


def test_node_spacing():
    """The node spacing is the cell spacing over the order (order 0 counts as 1)."""
    assert node_spacing(0.3, 3) == pytest.approx(0.1)
    assert node_spacing(0.3, 1) == pytest.approx(0.3)
    assert node_spacing(0.3, 0) == pytest.approx(0.3)
