"""Integration tests: short runs of the thermal shallow-water initial conditions (plan §6, Phase 3).

Through ``run_model``, on small meshes:

- **example cfgs:** every example cfg of the plan (in cfg/) runs a few steps on an 8 x 8 mesh with
  finite statistics; the dry metriplectic ones conserve energy to the accuracy of their integrator, and the moist vortex
  over topography (``subsaturation: 0.01``) makes no cloud (check E: none in 20 steps on 50 x 50);
- **case x model matrix:** each new case with ``tswe`` on CF, LP and H1, and with ``mtswe`` and
  ``threewayphysics`` on CF (``subsaturation: 0.01``);
- **spurious condensation** (plan §2.4): one physics step of the moist double vortex (the root
  ``cfg/mtswe-cf-physics.cfg``, as in check E) makes no cloud at ``ζ = 0.01``; the cloud at ``ζ = 0`` is
  recorded, not asserted. Later steps may condense physically (a gravity-wave front raises ``h`` by
  more than 1%), so the other moist runs do not assert on clouds;
- **discrete lake at rest** (plan §10, §11): a flat lake stays at rest on CF and LP, and so does a
  lake over the seamount with the default well-balanced initialization, to the tolerance of the
  default iterative auxiliary solves; without it (``well_balanced_init: false``) the seamount lake
  moves (recorded; the round-off check with direct solves is ``tests/unit/test_well_balanced.py``);
- **plane wave:** a small-amplitude run converges to the exact linear solution under mesh refinement:
  at second order on CF, and at first order on LP, whose DG-DG wave coupling has effectively centred
  fluxes at this amplitude (``PLANE_WAVE_RATE``), unless ``wavespeedmetric`` is on.
"""
import copy
import math

import numpy as np
import pytest
from firedrake import Constant, SpatialCoordinate, assemble, dx, inner, max_value

from dimswe.initial_conditions import ADVDENS_INITCONDS
from dimswe.parameters import get_parameters
from run_model import run_model
from tests.gradient_helpers import SOLVER_PARAMETERS

pytestmark = pytest.mark.integration

#: example cfgs of the plan and the mesh they are shrunk to, (nx, ny) or the refinement level of a sphere; None keeps the cfg's mesh (the moist
#: vortex over topography, whose no-cloud check needs the 50 x 50 resolution check E measured it at)
EXAMPLES = {'cfg/tswe-isolatedvortices.cfg': (8, 8), 'cfg/tswe-galewsky.cfg': (8, 4), 'cfg/tswe-galewsky-channel.cfg': (8, 4),
            'cfg/tswe-isolatedvortices-betachannel.cfg': (8, 8),
            'cfg/tswe-gravitywave.cfg': (8, 8), 'cfg/tswe-gravitywave-planewave.cfg': (8, 8), 'cfg/tswe-gravitywave-open.cfg': (8, 8),
            'cfg/tswe-gravitywave-radiation.cfg': (8, 8),
            'cfg/tswe-geostrophicturbulence.cfg': (8, 8), 'cfg/tswe-sphere-tc2.cfg': 1, 'cfg/tswe-sphere-tc5.cfg': 1, 'cfg/tswe-sphere-galewsky.cfg': 1,
            'cfg/tswe-h1-sphere-galewsky.cfg': 1, 'cfg/tswe-h1-sphere-galewsky-hyperthermoviscous.cfg': 1,
            'cfg/tswe-lp-sphere-galewsky.cfg': 1, 'cfg/tswe-lp-gravitywave-planewave.cfg': (8, 8),
            'cfg/mtswe-vortexovertopography-physics.cfg': None}
#: model kinds of the matrix: (cfg, hamiltonian or None to keep the cfg's)
KINDS = {'cf': ('tests/mtswe-cf.cfg', 'tswe'), 'lp': ('tests/mtswe-lp.cfg', 'tswe'),
         'h1': ('tests/tswe_small.cfg', None), 'cf-physics': ('tests/mtswe-cf-physics.cfg', None)}
NEW_CASES = ['isolatedvortices', 'galewsky', 'gravitywave', 'geostrophicturbulence', 'vortexovertopography']
#: relative energy change allowed over 3 steps of RK4, or of the SSPKG64 of the example cfgs. The semi-discrete energy is exact, but RK4 damps a
#: mode of frequency ω by |R(iωdt)|² ≈ 1 - (ωdt)⁶/72 per step. On the 50 x 50 example meshes check E
#: measured at most 1.3e-10 over 20 steps; on these 8 x 8 test meshes the waves are barely resolved, and
#: at Courant 0.5 the first CI run measured 1.3e-6 to 4.4e-6 (galewsky, gravitywave). A non-conservative
#: term (hyperviscosity, a wrong flux) changes the energy by far more.
ENERGY_RTOL = 2e-5


def with_run_sections(parameters, tmp_path, num_steps):
    """Add the output/plot sections run_model needs (from tests/mtswe-cf.cfg where missing) and set the run length.

    Args:
        parameters: cfg dict, modified in place.
        tmp_path: directory for the output files (created if missing).
        num_steps: number of time steps.

    Returns:
        parameters.
    """
    tmp_path.mkdir(parents=True, exist_ok=True)  # callers pass sub-directories (tmp_path / 'coarse')
    reference = get_parameters('tests/mtswe-cf.cfg')
    for section in ('output', 'plot'):
        parameters.setdefault(section, copy.deepcopy(reference[section]))
    parameters['output']['outfile_name'] = str(tmp_path / 'sim')
    parameters['output']['stat_freq'] = 1
    parameters['output']['output_freq'] = 10 ** 6
    parameters['timestepping']['num_steps'] = num_steps
    return parameters


def ic_section(name, **keys):
    """An initial-conditions section without tracers."""
    section = {'name': name, 'tracer_init_conds': [], 'dg_tracer_init_conds': []}
    section.update(keys)
    return section


def is_conservative(parameters):
    """True for a metriplectic model without forcing terms and without flow through a boundary, whose energy RK4 conserves to O(dt^5) per step."""
    if parameters['initial-conditions'].get('mode') == 'plane-wave' and parameters['model'].get('boundary_conditions'):
        return False
    return parameters['model']['type'] == 'metriplectic' and not parameters['model'].get('forcing_terms')


def check_run(model, parameters, expect_no_cloud=False):
    """Assert finite statistics, energy conservation where it holds, and optionally that no cloud formed.

    Args:
        model: the model returned by run_model.
        parameters: its cfg dict.
        expect_no_cloud: assert that the total cloud water is zero (relative to the vapour) at the end.

    Returns:
        the statistics dict (numpy arrays).
    """
    stats = {key: np.asarray(value, dtype=float) for key, value in model.get_statistics().items()}
    assert all(np.all(np.isfinite(value)) for value in stats.values())
    if is_conservative(parameters):
        energy = stats['total_energy']
        assert abs(energy[-1] - energy[0]) <= ENERGY_RTOL * abs(energy[0]), energy
    if expect_no_cloud:
        assert abs(stats['total_Qc'][-1]) <= 1e-12 * abs(stats['total_Qv'][-1]), stats['total_Qc']
    return stats


# ----------------------------------------------------------------- example cfgs
@pytest.mark.parametrize('cfg', sorted(EXAMPLES))
def test_example_cfg_runs(cfg, tmp_path):
    """Each example cfg runs 3 steps, on a small mesh where possible (its own CFL time step, walls and physics)."""
    parameters = with_run_sections(get_parameters(cfg), tmp_path, 3)
    if isinstance(EXAMPLES[cfg], int):
        parameters['mesh']['refinement'] = EXAMPLES[cfg]
    elif EXAMPLES[cfg] is not None:
        parameters['mesh']['nx'], parameters['mesh']['ny'] = EXAMPLES[cfg]
    model = run_model(parameters)
    check_run(model, parameters, expect_no_cloud=cfg.startswith('cfg/mtswe-vortexovertopography'))


# ----------------------------------------------------------------- case x model matrix
@pytest.mark.parametrize('kind', sorted(KINDS))
@pytest.mark.parametrize('case', NEW_CASES)
def test_new_case_runs_on_each_model(case, kind, tmp_path):
    """Each new case runs 3 CFL steps with tswe on CF, LP and H1, and with mtswe and threewayphysics on CF."""
    cfg, hamiltonian = KINDS[kind]
    parameters = with_run_sections(get_parameters(cfg), tmp_path, 3)
    if hamiltonian is not None:
        parameters['model']['hamiltonian'] = hamiltonian
    moist = parameters['model']['hamiltonian'] == 'mtswe'
    parameters['initial-conditions'] = ic_section(case, **({'subsaturation': 0.01} if moist else {}))
    parameters['timestepping']['dt_type'] = 'cfl'
    parameters['timestepping']['cfl_const'] = 0.5
    model = run_model(parameters)
    assert type(model.initcond) is ADVDENS_INITCONDS[case]
    check_run(model, parameters)


# ----------------------------------------------------------------- spurious condensation
def condensation_run(tmp_path, zeta):
    """One threewayphysics step of the moist double vortex (cfg/mtswe-cf-physics.cfg, 50 x 50)
    at subsaturation zeta; returns (total Qc, total Qv) after the step."""
    parameters = with_run_sections(get_parameters('cfg/mtswe-cf-physics.cfg'), tmp_path, 1)
    parameters['initial-conditions']['subsaturation'] = zeta
    stats = run_model(parameters).get_statistics()
    return float(np.asarray(stats['total_Qc'])[-1]), float(np.asarray(stats['total_Qv'])[-1])


def test_slight_subsaturation_avoids_spurious_condensation(tmp_path, record_property):
    """ζ = 0.01: no cloud after the first physics step. ζ = 0: the cloud made by projection error
    alone (check E) is recorded (plan §2.4), not asserted."""
    qc_saturated, _ = condensation_run(tmp_path / 'saturated', 0.0)
    qc, qv = condensation_run(tmp_path / 'subsaturated', 0.01)
    record_property('total_Qc_at_zeta_0', float(qc_saturated))
    print('total Qc after one step: zeta = 0:', qc_saturated, ' zeta = 0.01:', qc)
    assert abs(qc) <= 1e-12 * abs(qv)


# ----------------------------------------------------------------- discrete lake at rest
def rms_speed(mesh, x_sub):
    """RMS speed of a state: the CF velocity v, or m/h for LP."""
    u = x_sub['v'] if 'v' in x_sub else x_sub['m'] / x_sub['h']
    area = assemble(Constant(1.0) * dx(domain=mesh))
    return math.sqrt(assemble(inner(u, u) * dx(domain=mesh)) / area)


def lake_run(kind, tmp_path, initial_conditions, num_steps=5, well_balanced=None):
    """Run a dry lake at rest on the CF or LP test model; return the RMS speed after num_steps CFL steps.

    well_balanced sets ``spatial-discretization.well_balanced_init`` (None keeps the default, true).
    """
    cfg, hamiltonian = KINDS[kind]
    parameters = with_run_sections(get_parameters(cfg), tmp_path, num_steps)
    parameters['model']['hamiltonian'] = hamiltonian
    if well_balanced is not None:
        parameters['spatial-discretization']['well_balanced_init'] = well_balanced
    parameters['initial-conditions'] = initial_conditions
    parameters['timestepping']['dt_type'] = 'cfl'
    parameters['timestepping']['cfl_const'] = 0.5
    parameters['output']['output_freq'] = num_steps
    speeds = {}

    def record(model, xn, xn_sub, t, step, out):
        """Keep the RMS speed of each output step (0 and num_steps)."""
        speeds[step] = rms_speed(model.mesh, xn_sub)

    run_model(parameters, output_callback=record)
    assert speeds[0] == 0.0
    return speeds[num_steps]


@pytest.mark.parametrize('kind', ['cf', 'lp'])
def test_flat_lake_stays_at_rest(kind, tmp_path):
    """No topography, uniform h and s, u = 0: nothing moves, up to the projection solver's tolerance."""
    flat = ic_section('vortexovertopography', Ro=0.0, topography_height=0.0)
    assert lake_run(kind, tmp_path, flat) <= 1e-7


@pytest.mark.parametrize('kind', ['cf', 'lp'])
def test_lake_at_rest_over_seamount_stays_at_rest(kind, tmp_path, record_property):
    """A lake at rest over the default seamount (Ro = 0), through run_model with the default solvers.

    With the default well-balanced initialization (plan §11) it stays at rest as well as the flat lake
    does (the iterative aux solves set the floor). Without it the RMS speed after 5 steps measures the
    imbalance of the CG-interpolated B and the projected h (plan §10): recorded, and asserted to be far
    larger.
    """
    lake = ic_section('vortexovertopography', Ro=0.0)
    balanced = lake_run(kind, tmp_path / 'balanced', lake)
    unbalanced = lake_run(kind, tmp_path / 'unbalanced', lake, well_balanced=False)
    record_property('lake_at_rest_rms_speed_' + kind, float(balanced))
    record_property('lake_at_rest_rms_speed_unbalanced_' + kind, float(unbalanced))
    print(kind, 'lake at rest over the seamount: RMS speed after 5 steps', balanced,
          'balanced,', unbalanced, 'unbalanced')
    assert math.isfinite(unbalanced)
    assert balanced <= 1e-7
    assert balanced <= 1e-2 * unbalanced


# ----------------------------------------------------------------- plane wave convergence
def plane_wave_error(kind, n, tmp_path, final_time=0.0617, steps_per_cell=0.5):
    """Relative L2 error of h against the exact linear plane wave after final_time, on an n x n mesh ('lp-waves': LP with wavespeedmetric).

    The amplitude is 1e-6 H0, so the O(A²) nonlinear floor is far below the discretization error; the
    step count grows with n (fixed Courant number), and RK4 keeps the time error negligible.
    """
    cfg, hamiltonian = KINDS[kind.split('-')[0]]
    parameters = with_run_sections(get_parameters(cfg), tmp_path, max(int(round(steps_per_cell * n)), 1))
    parameters['model']['hamiltonian'] = hamiltonian
    if kind == 'lp-waves':
        parameters['model']['metric_bracket'] = 'wavespeedmetric'
    parameters['mesh']['nx'] = parameters['mesh']['ny'] = n
    parameters['initial-conditions'] = ic_section('gravitywave', mode='plane-wave', amplitude=1e-6,
                                                  wave_numbers=[1, 1])
    parameters['timestepping']['dt_type'] = 'direct'
    parameters['timestepping']['dt'] = final_time / parameters['timestepping']['num_steps']
    final = {}

    def keep_final(model, xn, xn_sub, t, step, out):
        """Remember the depth and time of the last output step."""
        final['h'], final['t'] = xn_sub['h'], float(t)

    parameters['output']['output_freq'] = parameters['timestepping']['num_steps']
    model = run_model(parameters, output_callback=keep_final)
    assert final['t'] == pytest.approx(final_time)
    exact = model.initcond.get_value(model.mesh, Constant(final['t']))['h']
    amplitude = 1e-6 * model.initcond.H0
    area = assemble(Constant(1.0) * dx(domain=model.mesh))
    error = math.sqrt(assemble(inner(final['h'] - exact, final['h'] - exact) * dx(degree=8)) / area)
    return error / amplitude


#: minimum observed convergence rate of the plane-wave depth error, per model (order-2 spaces: the
#: depth is DQ1). CF's velocity is H(div)-conforming, so its divergence needs no facet flux and the wave
#: converges at second order. In LP the momentum and depth are both DG, so the wave couples through facet
#: fluxes. LP upwinds them by the flow velocity, which is about 1e-6 for this small-amplitude wave,
#: far below the switch width 1e-4, so the fluxes are effectively centred. Centred-flux DG of odd
#: degree loses an order on wave problems, which gives first order for DQ1 (the first CI run measured 0.97).
#: The wave-speed penalties of the metric bracket wavespeedmetric give the order back.
PLANE_WAVE_RATE = {'cf': 1.5, 'lp': 0.8, 'lp-waves': 1.7}


@pytest.mark.parametrize('kind', ['cf', 'lp', 'lp-waves'])
def test_plane_wave_converges(kind, tmp_path, monkeypatch):
    """The error against the exact plane wave falls from 10 x 10 to 20 x 20 at the model's expected rate
    (PLANE_WAVE_RATE: second order for CF, first order for LP's centred DG fluxes, second order for LP with wavespeedmetric).

    The solves are direct: run_model's CG solves the velocity derivative, of the size of the wave (1e-6), together with
    those of h and S, of order 1, to a common tolerance of 1e-5, which would hide the convergence.
    """
    monkeypatch.setattr('run_model.overall_solver_parameters', SOLVER_PARAMETERS)
    coarse = plane_wave_error(kind, 10, tmp_path / 'coarse')
    fine = plane_wave_error(kind, 20, tmp_path / 'fine')
    rate = math.log(coarse / fine, 2.0)
    print(kind, 'plane-wave errors', coarse, fine, 'rate', rate)
    assert fine < 0.1 and rate >= PLANE_WAVE_RATE[kind]


# ----------------------------------------------------------------- beta drift (plan §9)
#: the drift run: the beta-channel example on 20 x 20 cells for one day (86400 s on the 5000 km box with H0 = 750 m)
DRIFT_MESH, DRIFT_TIME = 20, 1.482


def cyclone_centroid(mesh, h, H_ref):
    """Centroid of the cyclone's depth deficit, weighted by ``max(H_ref - h, 0)²`` (the square favours the
    core over the adjustment waves).

    Args:
        mesh: the mesh.
        h: depth Function.
        H_ref: reference depth (the initial domain mean).

    Returns:
        (x, y).
    """
    xs = SpatialCoordinate(mesh)
    w = max_value(H_ref - h, 0.0) ** 2
    total = assemble(w * dx(domain=mesh))
    return (assemble(xs[0] * w * dx(domain=mesh)) / total, assemble(xs[1] * w * dx(domain=mesh)) / total)


def drift_run(tmp_path, beta):
    """Run the beta-channel cyclone for DRIFT_TIME; return its centroid displacement (dx, dy)."""
    parameters = with_run_sections(get_parameters('cfg/tswe-isolatedvortices-betachannel.cfg'), tmp_path, 1)
    parameters['mesh']['nx'] = parameters['mesh']['ny'] = DRIFT_MESH
    parameters['initial-conditions']['beta'] = beta
    # a fixed step close to the CFL step of this mesh (order 2, cells of 0.05): 0.01235
    parameters['timestepping']['dt_type'] = 'direct'
    parameters['timestepping']['dt'] = 0.01235
    num_steps = int(round(DRIFT_TIME / 0.01235))
    parameters['timestepping']['num_steps'] = num_steps
    parameters['output']['output_freq'] = num_steps
    centroids = {}

    def record(model, xn, xn_sub, t, step, out):
        """Keep the cyclone centroid at steps 0 and num_steps."""
        h = xn_sub['h']
        if step == 0:
            centroids['H_ref'] = assemble(h * dx(domain=model.mesh)) / assemble(1.0 * dx(domain=model.mesh))
        centroids[step] = cyclone_centroid(model.mesh, h, centroids['H_ref'])

    run_model(parameters, output_callback=record)
    (x0, y0), (x1, y1) = centroids[0], centroids[num_steps]
    # Python floats: assemble returns numpy scalars, which pytest-xdist cannot send back in the
    # report's user properties (record_property), so a numpy value crashes the worker
    return float(x1 - x0), float(y1 - y0)


def test_cyclone_drifts_north_west_on_the_beta_plane(tmp_path, record_property):
    """A cyclone in a CF channel on the beta-plane drifts north-west (beta drift, about beta R² = 0.058).

    The displacement is taken relative to the same run on an f-plane (beta = 0), which removes any drift
    from the discretization or the walls. Asserted: west and north, by at least 0.01 in a day (a
    tenth of the beta R² estimate of 0.086).
    """
    dx_beta, dy_beta = drift_run(tmp_path / 'beta', 5.83)
    dx_f, dy_f = drift_run(tmp_path / 'fplane', 0.0)
    west, north = -(dx_beta - dx_f), dy_beta - dy_f
    record_property('beta_drift_west', float(west))
    record_property('beta_drift_north', float(north))
    print('beta drift in %.2f: %.3f west, %.3f north (f-plane run moved %.3f, %.3f)' % (DRIFT_TIME, west, north, dx_f, dy_f))
    assert west > 0.01
    assert north > 0.01

