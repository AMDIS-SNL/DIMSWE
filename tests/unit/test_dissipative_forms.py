"""Tests of dimswe.dissipative_forms on LP, CF and H1 spaces (plans/thermoviscous-metric-plan.md, sections 3, 4 and 9).

The bracket is assembled as a matrix between two copies of the model's mixed space, with random discontinuous states,
strongly varying weights, every cross effect on and non-affine quadrilaterals or triangles. Its structure is then linear algebra:

- symmetric;
- the discrete energy derivative is in its null space (energy conservation), and so are total water and, on LP, uniform
  momentum;
- positive semidefinite (the second law), which must fail when the penalty is too small.
"""
import dataclasses

import numpy as np
import pytest
from firedrake import (FacetNormal, Function, FunctionSpace, SpatialCoordinate, TestFunction, TrialFunction, assemble, cos,
                       div, dx, errornorm, grad, inner, pi, sin, solve)

from dimswe.dissipative_forms import (FunctionalDerivatives, ThermoviscousForces, bracket_measures, dissipative_form,
                                      neutral_diffusion_form)
from tests.dissipative_helpers import BracketSetup, distorted_mesh, flat, walled_mesh

#: (formulation, order, entropy form); compiling the matrix of all channels takes most of a test's time
CASES = [('lp', 2, True), ('cf', 2, False), ('h1', 2, False)]
SLOW_CASES = [('lp', 2, False), ('lp', 3, False), ('cf', 2, True), ('h1', 3, False)]
TRIANGLES = [('lp', 2, True), pytest.param('cf', 2, False, marks=pytest.mark.slow), ('cf-bdm', 2, False), ('h1', 2, False),
             pytest.param('lp', 3, False, marks=pytest.mark.slow)]


def dense(setup, penalty=1.0):
    """The bracket's matrix ``A_ij = (φ_i, φ_j)``."""
    form = dissipative_form(setup.channels, setup.derivatives(TestFunction(setup.space)),
                            setup.derivatives(TrialFunction(setup.space)), setup.measures, penalty)
    return np.array(assemble(form, mat_type='aij').petscmat.convert('dense').getDenseArray())


@pytest.mark.parametrize('kind, order, entropy_form', CASES + [pytest.param(*case, marks=pytest.mark.slow) for case in SLOW_CASES])
def test_bracket_structure(kind, order, entropy_form):
    check_structure(kind, order, entropy_form, distorted_mesh(3))


@pytest.mark.parametrize('kind, order, entropy_form', TRIANGLES)
def test_bracket_structure_on_triangles(kind, order, entropy_form):
    """The same with the rules of dimswe.simplex_rules, for the velocity spaces of the families P- and P+."""
    check_structure(kind, order, entropy_form, distorted_mesh(3, triangles=True))


@pytest.mark.parametrize('kind, order, entropy_form, triangles, walls', [
    ('cf', 2, False, False, 'tangential'), ('cf-bdm', 2, True, True, 'tangential'), ('lp', 2, False, False, 'full'), ('lp', 2, True, True, 'normal'),
    ('h1', 2, False, False, 'tangential'), pytest.param('cf', 3, True, False, 'tangential', marks=pytest.mark.slow)])
def test_bracket_structure_with_walls(kind, order, entropy_form, triangles, walls):
    """The wall terms keep symmetry, energy, water and the sign; they are there, and a small penalty breaks the sign."""
    mesh = walled_mesh(3, triangles=triangles)
    check_structure(kind, order, entropy_form, mesh, walls)
    if order > 2:
        return
    closed, free = (dense(BracketSetup(kind, order, entropy_form=entropy_form, seed=order, mesh=mesh, walls=part)) for part in (walls, None))
    assert np.abs(closed - free).max() > 1e-3 * np.abs(free).max()


def check_structure(kind, order, entropy_form, mesh, walls=None):
    """Symmetry, invariants and the sign of a random bracket on a mesh."""
    setup = BracketSetup(kind, order, entropy_form=entropy_form, seed=order, mesh=mesh, walls=walls)
    matrix = dense(setup)
    scale = np.abs(matrix).max()
    np.testing.assert_allclose(matrix, matrix.T, rtol=0, atol=1e-13 * scale)
    invariants = {'energy': setup.energy_function, 'water': setup.indicator('v', 'c', 'r')}
    if kind == 'lp' and walls is None:
        invariants['momentum'] = setup.indicator('velocity', component=0)
    for name, function in invariants.items():
        residual = np.abs(matrix @ flat(function)).max() / scale
        assert residual < 1e-12, name + ' is not conserved: ' + format(residual, '.1e')
    eigenvalues = np.linalg.eigvalsh((matrix + matrix.T) / 2)
    assert eigenvalues[0] > -1e-12 * eigenvalues[-1]
    # the test is not vacuous: the bracket has full rank up to a few invariants
    assert np.sum(eigenvalues > 1e-10 * eigenvalues[-1]) > 0.8 * len(eigenvalues)


@pytest.mark.parametrize('kind, triangles', [('lp', False), ('cf', False), ('h1', False), ('lp', True)])
def test_too_small_a_penalty_breaks_the_second_law(kind, triangles):
    eigenvalues = np.linalg.eigvalsh(dense(BracketSetup(kind, 2, seed=1, couplings=False, mesh=distorted_mesh(3, triangles=triangles)), penalty=0.05))
    assert eigenvalues[0] < -1e-6 * eigenvalues[-1]


def test_too_small_a_penalty_at_the_walls_breaks_the_second_law():
    """The control at walls, with the interior facets at the full penalty."""
    setup = BracketSetup('cf', 2, seed=1, couplings=False, mesh=walled_mesh(3), walls='tangential')
    slots = [setup.derivatives(function(setup.space)) for function in (TestFunction, TrialFunction)]
    without = dataclasses.replace(setup.measures, walls=None)
    for penalty, fine in ((1.0, True), (0.05, False)):
        # the wall terms at this penalty: the difference of the forms with walls and without
        form = (dissipative_form(setup.channels, *slots, without) + dissipative_form(setup.channels, *slots, setup.measures, penalty)
                - dissipative_form(setup.channels, *slots, without, penalty))
        matrix = np.array(assemble(form, mat_type='aij').petscmat.convert('dense').getDenseArray())
        eigenvalues = np.linalg.eigvalsh((matrix + matrix.T) / 2)
        assert (eigenvalues[0] > -1e-12 * eigenvalues[-1]) == fine, (penalty, eigenvalues[0] / eigenvalues[-1])


def test_a_velocity_outside_the_test_space_breaks_energy_conservation():
    """On H1 the strain must be that of ``F_v/h`` with ``F_v`` in the velocity space (plan section 3.4)."""
    setup = BracketSetup('h1', 2, seed=1, couplings=False, pointwise_velocity=True)
    matrix = dense(setup)
    assert np.abs(matrix @ flat(setup.energy_function)).max() > 1e-6 * np.abs(matrix).max()


def test_absent_derivatives_are_zero():
    """A slot with missing entries gives the same form as one with explicit zeros."""
    setup = BracketSetup('lp', 2, seed=2, couplings=False)
    test, zero = setup.derivatives(TestFunction(setup.space)), Function(setup.space)
    zero.subfunctions[1].assign(1.7)
    explicit = assemble(dissipative_form(setup.channels, test, setup.derivatives(zero), setup.measures))
    partial = FunctionalDerivatives(thermal=zero.subfunctions[1])
    implicit = assemble(dissipative_form(setup.channels, test, partial, setup.measures))
    reference = flat(explicit)
    np.testing.assert_allclose(flat(implicit), reference, rtol=0, atol=1e-12 * np.abs(reference).max())
    # the other slot, too: (F, G) = (G, F)
    swapped = assemble(dissipative_form(setup.channels, partial, test, setup.measures))
    np.testing.assert_allclose(flat(swapped), reference, rtol=0, atol=1e-12 * np.abs(reference).max())


@pytest.mark.parametrize('n_coarse, order, triangles', [(8, 2, False), (8, 3, False), (8, 2, True), (6, 3, True)])
def test_diffusion_converges_at_the_optimal_order(n_coarse, order, triangles):
    """``u − ∇·(d ∇u) = f`` with the vapour channel on DG(order − 1), and with the neutral diffusion form."""
    errors = {'bracket': [], 'neutral': []}
    for n in (n_coarse, 2 * n_coarse):
        mesh = distorted_mesh(n, triangles=triangles)
        space, (x, y), normal = FunctionSpace(mesh, 'DG', order - 1), SpatialCoordinate(mesh), FacetNormal(mesh)
        measures, u, v = bracket_measures(mesh, order), TrialFunction(space), TestFunction(space)
        exact, weight = sin(2 * pi * x) * cos(2 * pi * y), 0.1 * (1 + 0.3 * sin(2 * pi * (x + y)))
        source = exact - div(weight * grad(exact))
        forces = ThermoviscousForces(FunctionalDerivatives(thermal=Function(space).assign(1.0)), normal)
        bracket = dissipative_form(forces.transport_channels({'v': weight}), FunctionalDerivatives(species={'v': v}),
                                   FunctionalDerivatives(species={'v': u}), measures)
        neutral = neutral_diffusion_form(v, u, Function(space).assign(1.0), weight, normal, measures)
        for name, form in (('bracket', bracket), ('neutral', neutral)):
            solution = Function(space)
            solve(inner(u, v) * dx(degree=3 * order) + form == inner(source, v) * dx(degree=3 * order + 4), solution,
                  solver_parameters={'ksp_type': 'preonly', 'pc_type': 'lu'})
            errors[name].append(errornorm(exact, solution))
    for name, (coarse, fine) in errors.items():
        assert np.log2(coarse / fine) > order - 0.3, name + ': ' + str((coarse, fine))


def test_neutral_diffusion_conserves_and_smooths():
    """Cloud diffusion conserves total cloud and makes ``∫ Q²/h`` decrease."""
    mesh = distorted_mesh(4)
    space = FunctionSpace(mesh, 'DG', 1)
    rng = np.random.default_rng(3)
    h, density = Function(space), Function(space)
    h.dat.data[...] = 1 + 0.3 * rng.uniform(-1, 1, h.dat.data.shape)
    density.dat.data[...] = rng.uniform(0, 1, density.dat.data.shape)
    normal, measures = FacetNormal(mesh), bracket_measures(mesh, 2)
    constant = Function(space).assign(1.0)
    assert abs(assemble(neutral_diffusion_form(constant, density, h, 0.2, normal, measures))) < 1e-12
    assert assemble(neutral_diffusion_form(density / h, density, h, 0.2, normal, measures)) > 1e-2


def test_unsupported_cells_and_degrees_are_rejected():
    from firedrake import UnitCubeMesh
    with pytest.raises(ValueError, match='quadrilateral or triangle'):
        bracket_measures(UnitCubeMesh(1, 1, 1), 2)
    with pytest.raises(ValueError, match='degree'):
        bracket_measures(distorted_mesh(3), 0)


def test_one_dimensional_bracket():
    """On an interval (scalar CG velocity, DG densities): symmetric, conservative, positive semidefinite."""
    from firedrake import MixedFunctionSpace, PeriodicIntervalMesh, split
    mesh = PeriodicIntervalMesh(5, 1.0)
    space = MixedFunctionSpace([FunctionSpace(mesh, 'CG', 2), FunctionSpace(mesh, 'DG', 1)])
    rng, energy = np.random.default_rng(5), Function(space)
    energy.subfunctions[0].dat.data[...] = rng.uniform(-1, 1, energy.subfunctions[0].dat.data.shape)
    energy.subfunctions[1].dat.data[...] = rng.uniform(0.4, 0.6, energy.subfunctions[1].dat.data.shape)
    h = Function(FunctionSpace(mesh, 'DG', 1))
    h.dat.data[...] = rng.uniform(0.7, 1.3, h.dat.data.shape)

    def slot(function):
        """(δF/δv)/h and δF/δS."""
        velocity, thermal = split(function)
        return FunctionalDerivatives(velocity / h, thermal)

    forces = ThermoviscousForces(slot(energy), FacetNormal(mesh))
    channels = forces.viscous_channels(0.3, 0.2) + forces.transport_channels({'theta': 0.1})
    form = dissipative_form(channels, slot(TestFunction(space)), slot(TrialFunction(space)), bracket_measures(mesh, 2))
    matrix = np.array(assemble(form, mat_type='aij').petscmat.convert('dense').getDenseArray())
    scale, eigenvalues = np.abs(matrix).max(), np.linalg.eigvalsh((matrix + matrix.T) / 2)
    np.testing.assert_allclose(matrix, matrix.T, rtol=0, atol=1e-13 * scale)
    assert np.abs(matrix @ flat(energy)).max() < 1e-12 * scale
    assert eigenvalues[0] > -1e-12 * eigenvalues[-1]
