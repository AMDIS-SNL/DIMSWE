"""The variance form of the CF density transport (``spatial-discretization.variance_form``, dimswe.variance_form).

- Configuration: wrong values, models and options it does not work with, and its aux variables.
- Variance (h b, b) / 2 of the buoyancy and of a tracer, for rough states: it falls at exactly the rate of variance_dissipation, which is
  positive, and is conserved without upwinding. Squares, triangles, a line, inexact quadrature and spheres. Control: the plain form does not conserve it.
- A uniform buoyancy stays uniform for every weight of the depth, and a tracer a S + b h stays one.
- With a centred depth the potential enstrophy is conserved while the buoyancy is upwinded. Control: not with an upwinded depth.
- Energy and mass on a line and on spheres (tests/unit/test_density_advection.py has the plane, the walls and the derivatives).
- The dynamics agree with the plain form up to the discretization error, a lake stays at rest, and a run records the statistics.
"""
import numpy as np
import pytest

pytest.importorskip("firedrake")

from firedrake import (Function, FunctionSpace, SpatialCoordinate, TestFunction, TrialFunction, as_vector, assemble, cos,  # noqa: E402
                       inner, pi, sin, solve)

from dimswe.logger import EmptyLogger  # noqa: E402
from dimswe.models import get_model  # noqa: E402
from dimswe.parameters import get_parameters  # noqa: E402
from dimswe.variance_form import DEPTH_TENDENCY, ratio_to_depth_name, uses_variance_form  # noqa: E402
from run_model import run_model  # noqa: E402
from tests.gradient_helpers import build_model  # noqa: E402
from tests.surface_helpers import energy_rate, mass_rate, randomize_state, sphere_parameters  # noqa: E402
from tests.unit.test_density_advection import F_FORM, norm_squared, roughen, tendency  # noqa: E402
from tests.unit.test_pv_stabilization import enstrophy_rates  # noqa: E402
from tests.unit.test_well_balanced import lake_parameters, speed_after_one_step  # noqa: E402

VARIANCE_FORM = {**F_FORM, 'variance_form': True}
#: the q variant with a centred depth and an upwinded buoyancy: a common mass flux for h, S and q
COMMON_FLUX = {**VARIANCE_FORM, 'upwind_v': False, 'alpha_depth': 0.0}
LU = {'ksp_type': 'preonly', 'pc_type': 'lu'}


def variance_parameters(cells=6, mesh='squares', tracer=False, **disc):
    """The dry double vortex with the variance form and one Euler step (mesh: squares, triangles, or line with a Gaussian bump)."""
    parameters = get_parameters('tests/mtswe-cf.cfg')
    parameters['model']['hamiltonian'] = 'tswe'
    parameters['mesh'].update(nx=cells, ny=cells, simplicial_cells=mesh == 'triangles')
    parameters['timestepping'].update(method='Euler', num_steps=1)
    parameters['spatial-discretization'].update({**VARIANCE_FORM, **disc})
    if mesh == 'triangles':
        parameters['mesh']['diagonal'] = 'left'
        parameters['spatial-discretization']['family'] = 'P-'
    if mesh == 'line':
        parameters['mesh'] = {'type': 'line-periodic', 'nx': 4 * cells, 'simplicial_cells': False}
        parameters['initial-conditions'] = {'name': 'gaussian', 'tracer_init_conds': [], 'dg_tracer_init_conds': []}
    if tracer:
        parameters['model']['tracer_names'] = ['T1']
        parameters['initial-conditions']['tracer_init_conds'] = ['gaussian']
    return parameters


def rough_setup(parameters, sphere=False):
    """The model of a cfg with random values added to its initial state."""
    setup = build_model(parameters=parameters)
    if sphere:
        randomize_state(setup.x0[0])
    else:
        roughen(setup)
    return setup


def variance_rate(setup, name='S'):
    """(rate of the variance (h b, b) / 2 of a density, rate that variance_dissipation gives, size of the parts of the first).

    The rate is (b, da/dt) - (b^2, dh/dt) / 2, by the equation (phi, h b) = (phi, a) of b.
    """
    model, state = setup.model, setup.x0_sub
    bracket, dx, names = model.dynamics.poisson_brackets[0], model.spaces.dx, model.get_x_var_list()
    h, v, a = state['h'], state['v'], state[name]
    xdot = tendency(setup)
    adot, hdot = (xdot.subfunctions[names.index(field)] for field in (name, 'h'))
    b, F = Function(a.function_space()), Function(v.function_space())
    test, trial = TestFunction(b.function_space()), TrialFunction(b.function_space())
    solve(inner(test, h * trial) * dx == inner(test, a) * dx, b, solver_parameters=LU)
    z, w = TestFunction(v.function_space()), TrialFunction(v.function_space())
    solve(inner(z, w) * dx == inner(z, h * v) * dx, F, solver_parameters=LU)
    first, second = assemble(b * adot * dx), assemble(0.5 * b ** 2 * hdot * dx)
    # the sizes of the terms, which cancel to a large part: (b, |da/dt|) and (b^2, |dh/dt|) / 2
    size = assemble(abs(b * adot) * dx) + assemble(0.5 * b ** 2 * abs(hdot) * dx)
    fields = {**{field: state[field] for field in names}, 'F': F, ratio_to_depth_name(name): b}
    # (without upwinding the form is zero)
    dissipation = assemble(bracket.variance_dissipation(name, fields)) if bracket.alpha_s.alpha_s != 0 else 0.0
    return first - second, dissipation, size


# ------------------------------------------------------------------------------------- configuration
def test_option_is_validated():
    """Absent and null mean false; only booleans are accepted."""
    assert not uses_variance_form({'spatial-discretization': {}})
    assert not uses_variance_form({'spatial-discretization': {'variance_form': None}})
    assert uses_variance_form({'spatial-discretization': {'variance_form': True}})
    for value in (1, 'yes'):
        with pytest.raises(ValueError, match='must be true or false'):
            uses_variance_form({'spatial-discretization': {'variance_form': value}})


def test_invalid_models_raise():
    """The U form, limited densities, the split form, entropy, open faces, LP and H1, and alpha_depth without the variance form are errors."""
    entropy = variance_parameters()
    entropy['model']['thermo_variable'] = 'entropy'
    others = [get_parameters(cfg) for cfg in ('tests/mtswe-lp.cfg', 'tests/mtswe-h1.cfg')]
    others[0]['spatial-discretization']['variance_form'] = True
    others[1]['spatial-discretization']['alpha_depth'] = 0.0
    cases = [(variance_parameters(density_velocity='U'), 'needs density_velocity: F'),
             (variance_parameters(positivity_limiter={'densities': ['h', 'S']}), 'limited densities'),
             (variance_parameters(use_split_form=True), 'replaces the split form'), (entropy, 'entropy form'),
             (variance_parameters(variance_form=False, alpha_depth=0.0), 'needs variance_form: true'),
             (variance_parameters(alpha_depth=2.0), 'between 0'), (others[0], 'CF bracket only'), (others[1], 'CF bracket only')]
    for parameters, message in cases:
        with pytest.raises(ValueError, match=message):
            get_model(parameters, EmptyLogger(), has_dynamics_statistics=False)
    # an alpha_depth that changes nothing is accepted
    get_model(variance_parameters(variance_form=False, alpha_depth=1.0), EmptyLogger(), has_dynamics_statistics=False)


def test_aux_variables():
    """A ratio for every density but h, dh/dt, and a weighted potential for S only (the others have no momentum term)."""
    parameters = variance_parameters(tracer=True)
    parameters['model']['hamiltonian'] = 'mtswe'
    model = get_model(parameters, EmptyLogger(), has_dynamics_statistics=False)
    assert model.dynamics.poisson_brackets[0].get_aux_vars_list() == ['S_b', 'T1_b', 'Qv_b', 'Qc_b', 'Qr_b']
    assert [name for name, _ in model.get_dependent_aux()] == [DEPTH_TENDENCY, 'S_Y']
    model = get_model(variance_parameters(**COMMON_FLUX), EmptyLogger(), has_dynamics_statistics=False)
    assert model.dynamics.poisson_brackets[0].get_aux_vars_list() == ['q', 'S_b']


# ------------------------------------------------------------------------------------- variance
@pytest.mark.parametrize('mesh,disc', [('squares', {}), ('squares', {'order': 1}), ('squares', {'order': 3, 'lump_mass': True}),
                                       ('squares', {'alpha_depth': 0.0}), ('triangles', {'alpha_depth': 0.0}), ('line', {})],
                         ids=lambda value: value if isinstance(value, str) else '-'.join(f'{k}{v}' for k, v in value.items()) or 'default')
@pytest.mark.parametrize('upwind', [0.0, 1.0], ids=['centred', 'upwinded'])
def test_variance_rate(mesh, disc, upwind):
    """The variance falls at exactly the rate of variance_dissipation: positive with upwinding, 0 without."""
    setup = rough_setup(variance_parameters(mesh=mesh, alpha_density=upwind, **{'alpha_depth': 1.0, **disc}))
    rate, dissipation, size = variance_rate(setup)
    print(mesh, disc, upwind, rate, dissipation, size)
    assert abs(rate + dissipation) <= 1e-11 * size
    assert dissipation > 1e-5 * size if upwind else dissipation == 0.0


@pytest.mark.parametrize('name', ['cubed', 'icosahedral'])
def test_variance_energy_and_mass_on_a_sphere(name):
    """On curved cells the variance has the rate of variance_dissipation too, and energy and the totals are conserved."""
    setup = rough_setup(sphere_parameters(name, 2, **COMMON_FLUX, pv_stabilization='projected'), sphere=True)
    rate, dissipation, size = variance_rate(setup)
    xdot = tendency(setup)
    change, scale = energy_rate(setup, xdot)
    print(name, rate, dissipation, size, 'relative dE/dt', abs(change) / scale)
    assert abs(rate + dissipation) <= 1e-10 * size and dissipation > 0
    assert scale > 0 and abs(change) <= 1e-10 * scale
    for density in ('h', 'S'):
        assert mass_rate(setup, xdot, density) < 1e-10


def test_tracer_variance():
    """A passive tracer is transported in the same form."""
    setup = rough_setup(variance_parameters(tracer=True, alpha_depth=0.0))
    setup.x0_sub['T1'].dat.data[:] += 0.1 * np.random.default_rng(2).uniform(-1, 1, setup.x0_sub['T1'].dat.data_ro.shape)
    rate, dissipation, size = variance_rate(setup, 'T1')
    print(rate, dissipation, size)
    assert abs(rate + dissipation) <= 1e-11 * size and dissipation > 1e-5 * size


def test_the_plain_form_does_not_conserve_the_variance():
    """Control: with centred fluxes the plain form changes the variance."""
    setup = rough_setup(variance_parameters(variance_form=False, alpha_density=0.0, alpha_depth=0.0))
    rate, _, size = variance_rate(setup)
    print(rate, size)
    assert abs(rate) > 1e-7 * size


# ------------------------------------------------------------------------------------- consistency with the depth
@pytest.mark.parametrize('alpha_depth', [0.0, 1.0])
def test_linear_relations_between_densities_are_kept(alpha_depth):
    """T1 = 2 S + 3 h stays so, for any weight of the depth, and so does S = s0 h."""
    setup = rough_setup(variance_parameters(tracer=True, alpha_depth=alpha_depth))
    names, state = setup.model.get_x_var_list(), setup.x0_sub
    state['T1'].dat.data[:] = 2 * state['S'].dat.data_ro + 3 * state['h'].dat.data_ro

    def rates():
        """The tendencies of h, S and T1."""
        xdot = tendency(setup)
        return [xdot.subfunctions[names.index(name)].dat.data_ro.copy() for name in ('h', 'S', 'T1')]

    h, S, T = rates()
    assert np.max(np.abs(T - 2 * S - 3 * h)) <= 1e-10 * np.max(np.abs(T))
    state['S'].dat.data[:] = 1.3 * state['h'].dat.data_ro
    h, S, _ = rates()
    assert np.max(np.abs(S - 1.3 * h)) <= 1e-10 * np.max(np.abs(S))


@pytest.mark.parametrize('mesh', ['squares', 'triangles'])
def test_potential_enstrophy_with_an_upwinded_buoyancy(mesh):
    """A centred depth alone gives the common mass flux; control: with an upwinded depth the potential enstrophy changes."""
    relative = []
    for alpha_depth in (0.0, 1.0):
        setup = rough_setup(variance_parameters(mesh=mesh, **{**COMMON_FLUX, 'alpha_depth': alpha_depth}))
        assert setup.model.dynamics.poisson_brackets[0].shares_mass_flux() == (alpha_depth == 0.0)
        setup.x0_sub['S'].dat.data[:] = setup.x0_sub['h'].dat.data_ro   # uniform buoyancy: q has no source
        rate, _, size = enstrophy_rates(setup)
        relative.append(abs(rate) / size)
    print(mesh, relative)
    assert relative[0] <= 1e-10 and relative[1] > 1e-6


# ------------------------------------------------------------------------------------- energy, accuracy, rest, runs
def test_energy_and_mass_on_a_line():
    """The 1D bracket conserves energy and the totals as well."""
    setup = rough_setup(variance_parameters(mesh='line'))
    xdot = tendency(setup)
    change, scale = energy_rate(setup, xdot)
    print('relative dE/dt', abs(change) / scale)
    assert scale > 0 and abs(change) <= 1e-10 * scale
    for density in ('h', 'S'):
        assert mass_rate(setup, xdot, density) < 1e-10


def test_variance_form_converges_to_the_plain_form():
    """For a smooth state the tendencies of the two forms differ by the discretization error, at second order.

    The buoyancy is compared by its cell means: the tendency of a DG1 density itself is first-order accurate in every form (its error
    oscillates in the cells, and the solution is second order).
    """
    differences = {'v': [], 'S': []}
    for cells in (6, 12):
        fields = []
        for option in (False, True):
            setup = build_model(parameters=variance_parameters(cells=cells, variance_form=option))
            x, y = SpatialCoordinate(setup.model.mesh)
            a, b = 2 * pi * x, 2 * pi * y   # the box has unit length
            setup.x0_sub['v'].project(as_vector([sin(a) * cos(b) + 0.3, 0.5 * cos(a + b)]), solver_parameters=LU)
            setup.x0_sub['h'].project(1 + 0.2 * cos(a + 1) * sin(b), solver_parameters=LU)
            setup.x0_sub['S'].project(1 + 0.15 * sin(a - b), solver_parameters=LU)
            fields.append(tendency(setup))
        for k, name in ((0, 'v'), (2, 'S')):
            plain, other = (field.subfunctions[k] for field in fields)
            if name == 'S':
                # (each model has a mesh of its own)
                plain, other = (Function(FunctionSpace(field.function_space().mesh(), 'DG', 0)).project(field, solver_parameters=LU)
                                for field in (plain, other))
            difference = Function(plain.function_space())
            difference.dat.data[:] = other.dat.data_ro - plain.dat.data_ro
            differences[name].append(np.sqrt(norm_squared(difference) / norm_squared(plain)))
    print('relative differences', differences)
    for coarse, fine in differences.values():
        assert 0 < fine < 0.4 * coarse and fine < 0.1


@pytest.mark.parametrize('disc', [VARIANCE_FORM, {**COMMON_FLUX, 'pv_stabilization': 'projected'}], ids=['upwinded', 'common-flux'])
def test_balanced_lake_stays_at_rest(disc):
    """A balanced lake over topography stays at rest."""
    speeds = []
    for balanced in (None, False):
        parameters = lake_parameters('cf', well_balanced=balanced, topography='seamount')
        parameters['spatial-discretization'].update(disc, positivity_limiter={'densities': []})
        parameters['timestepping']['method'] = 'Euler'
        speeds.append(speed_after_one_step(build_model(parameters=parameters)))
    print(speeds)
    assert speeds[1] > 0 and speeds[0] <= 1e-6 * speeds[1]


def test_run_records_the_variance(tmp_path):
    """run_model records the variance and the minimum of the buoyancy: upwinding removes variance, a centred run keeps it."""
    changes = []
    for upwind in (0.0, 1.0):
        parameters = variance_parameters(**COMMON_FLUX, alpha_density=upwind)
        parameters['timestepping'].update(method='RK4', num_steps=4)
        parameters['output'].update(outfile_name=str(tmp_path / str(upwind)), output_freq=4, stat_freq=1)
        statistics = run_model(parameters).get_statistics()
        variance, smallest = (statistics[name][:5] for name in ('buoyancy_variance', 'buoyancy_min'))
        assert np.all(variance > 0) and np.all((smallest > 0.5) & (smallest < 1.05))
        changes.append(variance[4] / variance[0] - 1)
    print(changes)
    assert abs(changes[0]) < 1e-9 and changes[1] < -10 * abs(changes[0])
