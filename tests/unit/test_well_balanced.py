"""Well-balanced initialization of the CF and LP models (TODO-thermal-sw-initial-conditions.md §11, Phase 6).

A lake at rest (``u = 0``, ``h + B = H``, uniform buoyancy ``s0``) is discretely steady on the CF and LP
models when ``h + P(b) = H`` and ``S = s0 h`` hold to round-off, where ``b`` is the CG-interpolated
topography and ``P`` the projection into the DG density space: the two diamond terms then combine to
``-(s0 (h + P(b)), L h)``, which vanishes for a constant. ``spatial-discretization.well_balanced_init``
(default true on CF/LP) projects ``h + B - b`` and ``(S/h)(h + B - b)`` instead of ``h`` and ``S``.

With direct solves everywhere (``tests.gradient_helpers.SOLVER_PARAMETERS``):

- after ``Model.initialize`` of a lake at rest over a seamount or a ridge, on a periodic domain and in a
  walled channel, ``h + P(b)`` is constant and ``S = s0 h`` to round-off;
- one RK4 step leaves the balanced lake at rest to round-off, far below the speed the unbalanced
  initialization (``well_balanced_init: false``) produces;
- without topography the option changes nothing (bit-identical initial states); with topography and a
  vortex the depth changes by exactly ``P(B - b)``, the projected interpolation error of ``B``;
- ``ParametricInitialCondition`` projects the same balanced state as ``Model.initialize`` (LP, Ro);
- the moist densities are rescaled with the depth, so ``Qv / h`` and ``S / h`` stay uniform for a
  uniform lake;
- with the positivity limiter on ``h`` and ``S`` the lake stays at rest for any width; in entropy
  form, where ``Eta`` is not limited, up to the squared width;
- ``advdens-cf-h1`` rejects the option, and a non-bool value is an error.

In entropy form (``model.thermo_variable: entropy``, prognostic ``Eta = h η``) the same holds with ``Eta = η0 h``:
the diamond terms combine to ``-(B_h + η0 B_Eta, L h)`` and ``B_h + η0 B_Eta = P((h + b) θ0) = θ0 (h + P(b))``
(plan ``metriplectic-moist-tswe-plan.md`` section 3.1); the ``-entropy`` kinds check the relations and the step,
with the DIMSWE entropy on CF (``η0 = 0``) and the ideal-gas entropy on LP, for a lake of buoyancy 1.1
(``η0 = c ln 1.1``; at the reference buoyancy 1 it would be 0 as well).
"""
import math

import numpy as np
import pytest
from firedrake import Constant, Function, assemble, dx, inner

from dimswe.models import get_model
from dimswe.optimize_common import ParametricInitialCondition
from dimswe.parameters import get_parameters
from dimswe.logger import EmptyLogger
from dimswe.positivity_limiter import InitialStateLimiter
from dimswe.tswe_initial_conditions import VortexOverTopography
from dimswe.variables import WELL_BALANCED_PROJECTION, well_balanced_expressions

from tests.gradient_helpers import build_model, flat

#: model kinds: (cfg, hamiltonian); the walled channel is CF only
KINDS = {'cf': ('tests/mtswe-cf.cfg', 'tswe'), 'lp': ('tests/mtswe-lp.cfg', 'tswe'),
         'cf-walls': ('tests/tswe-cf-walls.cfg', 'tswe'),
         'cf-entropy': ('tests/mtswe-cf.cfg', 'tswe'), 'lp-entropy': ('tests/mtswe-lp.cfg', 'tswe')}
#: round-off bound of the balance relations, relative to the depth scale
ROUNDOFF = 1e-11


@pytest.fixture(autouse=True)
def warmer_lake(request, monkeypatch):
    """Give the ``lp-entropy`` lake the buoyancy 1.1. The limited lakes keep 1, the ratio S/h that the limiter is built for."""
    kind = getattr(request.node, 'callspec', None) and request.node.callspec.params.get('kind')
    if kind == 'lp-entropy' and 'limited' not in request.node.name:
        monkeypatch.setattr(VortexOverTopography, 'g', 1.1)


def lake_parameters(kind, well_balanced=None, hamiltonian=None, **ic):
    """A test cfg with a vortex over topography (default: a lake at rest, Ro = 0) and the given option.

    Args:
        kind: a key of KINDS.
        well_balanced: value of ``spatial-discretization.well_balanced_init`` (None leaves it unset).
        hamiltonian: overrides the kind's Hamiltonian (for example ``mtswe``).
        **ic: further ``initial-conditions`` keys (``Ro``, ``topography``, ...).
    """
    cfg, default_hamiltonian = KINDS[kind]
    parameters = get_parameters(cfg)
    parameters['model']['hamiltonian'] = hamiltonian or default_hamiltonian
    if kind.endswith('-entropy'):
        parameters['model']['thermo_variable'] = 'entropy'
        # LP with the ideal-gas entropy, so that the lake's entropy η0 = c ln θ0 is not zero (warmer_lake)
        parameters['model']['entropy'] = 'idealgas' if kind.startswith('lp') else 'dimswe'
    section = {'name': 'vortexovertopography', 'Ro': 0.0, 'tracer_init_conds': [], 'dg_tracer_init_conds': []}
    section.update(ic)
    parameters['initial-conditions'] = section
    if well_balanced is not None:
        parameters.setdefault('spatial-discretization', {})['well_balanced_init'] = well_balanced
    return parameters


def domain_mean(mesh, expr):
    """Mean of expr over the mesh, as a Python float (a numpy scalar times a UFL vector would iterate
    over the vector's components)."""
    return float(assemble(expr * dx(domain=mesh))) / float(assemble(Constant(1.0) * dx(domain=mesh)))


def rms(mesh, expr):
    """Root mean square of a scalar or vector expression over the mesh."""
    return math.sqrt(domain_mean(mesh, inner(expr, expr)))


def rms_speed(mesh, x_sub):
    """RMS speed of a state: the CF velocity v, or m/h for LP."""
    return rms(mesh, x_sub['v'] if 'v' in x_sub else x_sub['m'] / x_sub['h'])


def balance_defects(setup):
    """RMS of h + P(b) - mean and of S - s0 h, relative to the mean depth, after initialization.

    s0 is the ratio of the means of S and h; P(b) is the direct projection of the Hamiltonian's CG
    topography into the depth's DG space.
    """
    # the prognostic thermodynamic density: S, or Eta in entropy form (Eta = η0 h for a uniform lake)
    mesh, h = setup.model.mesh, setup.x0_sub['h']
    S = setup.x0_sub['Eta'] if 'Eta' in setup.x0_sub else setup.x0_sub['S']
    b = setup.model.dynamics.hamiltonian.bottom_topography
    Pb = Function(h.function_space()).project(b, solver_parameters=WELL_BALANCED_PROJECTION)
    mean_depth = domain_mean(mesh, h)
    surface = h + Pb
    s0 = domain_mean(mesh, S) / mean_depth
    # the DIMSWE lake has η0 = η_d(g) = 0: measure the Eta defect against the entropy scale c g/α as well
    scale = abs(s0)
    if 'Eta' in setup.x0_sub:
        scale = max(scale, getattr(setup.model.dynamics.thermodynamics.entropy, 'max_dry_entropy', 0.0))
    return (rms(mesh, surface - domain_mean(mesh, surface)) / mean_depth,
            rms(mesh, S - s0 * h) / (scale * mean_depth))


def speed_after_one_step(setup):
    """RMS speed after one step of the setup's timestepper (direct solves) from its initial state."""
    model = setup.model
    x1, x1_sub, _ = model.get_full_var('wb_x1', split_x_and_aux=True)
    setup.timestepper.take_forward_step(x1, x1_sub, setup.x0, float(setup.t0), setup.dt)
    return rms_speed(model.mesh, x1_sub)


CASES = [('cf', 'seamount'), ('cf', 'ridge'), ('lp', 'seamount'), ('lp', 'ridge'), ('cf-walls', 'seamount'),
         ('cf-entropy', 'seamount'), ('lp-entropy', 'ridge')]


@pytest.mark.parametrize('kind,topography', CASES)
def test_balanced_lake_relations_hold_to_roundoff(kind, topography):
    """After Model.initialize, h + P(b) is constant and S = s0 h to round-off; without the option the
    surface carries the projection error of B (it is not balanced)."""
    balanced = build_model(parameters=lake_parameters(kind, topography=topography))
    surface_defect, buoyancy_defect = balance_defects(balanced)
    print(kind, topography, 'balanced defects', surface_defect, buoyancy_defect)
    assert surface_defect <= ROUNDOFF
    assert buoyancy_defect <= ROUNDOFF

    plain = build_model(parameters=lake_parameters(kind, well_balanced=False, topography=topography))
    plain_surface_defect, _ = balance_defects(plain)
    print(kind, topography, 'unbalanced surface defect', plain_surface_defect)
    assert plain_surface_defect > 1e3 * ROUNDOFF


@pytest.mark.parametrize('kind,topography', CASES)
def test_balanced_lake_stays_at_rest(kind, topography):
    """One RK4 step: the balanced lake stays at rest to round-off, far below the unbalanced one."""
    balanced = speed_after_one_step(build_model(parameters=lake_parameters(kind, topography=topography)))
    plain = speed_after_one_step(build_model(parameters=lake_parameters(kind, well_balanced=False,
                                                                        topography=topography)))
    print(kind, topography, 'RMS speed after one step: balanced', balanced, ' unbalanced', plain)
    assert math.isfinite(plain) and plain > 0.0
    assert balanced <= 1e-6 * plain


def limited_lake_parameters(kind, topography, width, well_balanced=None):
    """The lake with the positivity limiter on every density it may limit, and an SSP integrator.

    The initial state is not limited (initial_condition: false), so that h + P(b) stays constant for any width.
    """
    parameters = lake_parameters(kind, well_balanced=well_balanced, topography=topography)
    parameters['spatial-discretization']['positivity_limiter'] = {'densities': 'auto', 'width': width,
                                                                  'initial_condition': False}
    parameters['timestepping']['method'] = 'SSPKG64'
    return parameters


@pytest.mark.parametrize('kind,topography', [('cf', 'seamount'), ('lp', 'ridge'), ('cf-walls', 'seamount')])
def test_limited_lake_stays_at_rest(kind, topography):
    """With h and S limited the balanced lake stays at rest to round-off, however strongly the limiter acts.

    The transport and the diamond terms see Lambda(h) and Lambda(S) = s0 Lambda(h) (s0 = 1 in model units and one
    width), so the diamond terms still combine to -(B_h + s0 B_S, L Lambda(h)) with a constant B_h + s0 B_S. The width
    0.5 makes Lambda(h) differ visibly from h (checked): at the default width the test would pass with a broken
    limiter as well.
    """
    setup = build_model(parameters=limited_lake_parameters(kind, topography, 0.5))
    bracket = setup.model.dynamics.poisson_brackets[0]
    assert sorted(bracket.limited) == ['S', 'h']
    h = setup.x0_sub['h']
    limiter = InitialStateLimiter({'h': bracket.bounds['h']}, {'h': h.function_space()}, setup.model.spaces.dx)
    change = np.max(np.abs(limiter.apply({'h': h.copy(deepcopy=True)})['h'].dat.data_ro - h.dat.data_ro))
    assert change > 1e-4, 'the limiter must act on the lake'
    balanced = speed_after_one_step(setup)
    plain = speed_after_one_step(build_model(parameters=limited_lake_parameters(kind, topography, 0.5, well_balanced=False)))
    print(kind, topography, 'limiter change', change, 'RMS speed: balanced', balanced, ' unbalanced', plain)
    assert math.isfinite(plain) and plain > 0.0
    assert balanced <= 1e-6 * plain


@pytest.mark.parametrize('kind,topography', [('cf-entropy', 'seamount'), ('lp-entropy', 'ridge')])
def test_limited_entropy_lake_stays_at_rest(kind, topography):
    """In entropy form Eta is limited by its ratio to h, so Eta = eta0 h gives eta0 Lambda(h): exact balance for any width.

    Without the ratio bounds only h is limited, and the balance holds up to the squared width.
    """
    setup = build_model(parameters=limited_lake_parameters(kind, topography, 0.5))
    bracket = setup.model.dynamics.poisson_brackets[0]
    assert bracket.limited == ['h'] and bracket.ratio_limited == ['Eta']
    balanced = speed_after_one_step(setup)
    plain = speed_after_one_step(build_model(parameters=limited_lake_parameters(kind, topography, 0.5, well_balanced=False)))
    print(kind, topography, 'RMS speed: balanced', balanced, ' unbalanced', plain)
    assert math.isfinite(plain) and plain > 0.0
    assert balanced <= 1e-6 * plain

    parameters = limited_lake_parameters(kind, topography, 1e-6)
    parameters['spatial-discretization']['positivity_limiter']['ratio_bounds'] = 'none'
    assert speed_after_one_step(build_model(parameters=parameters)) <= 1e-6 * plain


@pytest.mark.parametrize('kind', ['cf', 'lp'])
def test_option_changes_nothing_without_topography(kind):
    """A flat bottom (B a plain 0): the balanced and plain initial states are identical."""
    on = build_model(parameters=lake_parameters(kind, Ro=0.3, topography_height=0.0))
    off = build_model(parameters=lake_parameters(kind, well_balanced=False, Ro=0.3, topography_height=0.0))
    assert np.array_equal(flat(on.x0[0]), flat(off.x0[0]))


@pytest.mark.parametrize('kind', ['cf', 'lp'])
def test_depth_changes_by_the_projected_interpolation_error(kind):
    """With topography and a vortex the balanced depth differs from the plain projection P(h) by
    P(B - b), so the accuracy of the initialization is unchanged.

    The projection is linear for a fixed quadrature rule, but each right-hand side is integrated with
    the degree estimated from its own expression: ``h + B - b`` (the model), ``h`` and ``B - b`` get
    different rules, and the narrow seamount on 6 x 6 cells is not integrated exactly by them. The
    identity therefore holds only to quadrature error, measured at 5e-5 of the change (CF and LP).
    The balance itself does not depend on it (``test_balanced_lake_relations_hold_to_roundoff``).
    """
    setup = build_model(parameters=lake_parameters(kind, Ro=0.3))
    model, mesh = setup.model, setup.model.mesh
    varexpr = model.get_initial_expressions(setup.parameters, model.get_t_var())
    b = model.dynamics.hamiltonian.bottom_topography
    h_balanced = setup.x0_sub['h']
    space = h_balanced.function_space()
    # the plain initialization (well_balanced_init: false) and the projected interpolation error
    h_plain = Function(space).project(varexpr['h'], solver_parameters=WELL_BALANCED_PROJECTION)
    error = Function(space).project(varexpr['bottom_topography'] - b, solver_parameters=WELL_BALANCED_PROJECTION)
    difference = rms(mesh, h_balanced - h_plain)
    print(kind, 'RMS depth change', difference, ' RMS P(B - b)', rms(mesh, error))
    assert difference > 0.0
    residual = rms(mesh, h_balanced - h_plain - error)
    print(kind, 'quadrature residual', residual, 'relative', residual / difference)
    assert residual <= 1e-3 * difference


def test_parametric_map_matches_balanced_initialize_lp():
    """ParametricInitialCondition (Ro) projects the same balanced state as Model.initialize on LP."""
    setup = build_model(parameters=lake_parameters('lp', Ro=0.3))
    ic_map = ParametricInitialCondition(setup.model, setup.parameters, ['Ro'])
    x0_map = ic_map.forward(ic_map.get_initial_values(setup.parameters))
    x0_model = flat(setup.x0[0])
    assert np.allclose(x0_map, x0_model, rtol=1e-6, atol=1e-8 * np.max(np.abs(x0_model)))


def test_moist_densities_keep_their_mixing_ratio():
    """mtswe lake at rest: S is rescaled with h, so S / h stays uniform; the vapour keeps its mixing ratio.

    The model's saturation curve is q_sat = q0 H0 e^{α(1 − s/g)}/(h + 2b) (the DIMSWE entropy's), which is not
    uniform over topography even for a lake at rest (h + b uniform): the initial vapour follows it, at relative
    humidity 1 − ζ up to the interpolation error of the topography (plan metriplectic-moist-tswe, section 4).
    """
    setup = build_model(parameters=lake_parameters('cf', hamiltonian='mtswe', subsaturation=0.01))
    model = setup.model
    mesh, h = model.mesh, setup.x0_sub['h']
    density = setup.x0_sub['S']
    ratio = domain_mean(mesh, density) / domain_mean(mesh, h)
    defect = rms(mesh, density - ratio * h) / (abs(ratio) * domain_mean(mesh, h))
    print('S ratio', ratio, 'defect', defect)
    assert defect <= ROUNDOFF
    entropy = model.dynamics.thermodynamics.entropy
    b = model.dynamics.hamiltonian.bottom_topography
    qv = setup.x0_sub['Qv'] / h
    q_sat = entropy.qsat(setup.x0_sub['S'] / h, h / 2. + b)
    humidity_defect = rms(mesh, qv - 0.99 * q_sat) / domain_mean(mesh, q_sat)
    print('relative humidity defect', humidity_defect)
    assert humidity_defect <= 1e-2


def test_expressions_without_topography_are_returned_unchanged():
    """well_balanced_expressions returns the dict itself when B is a plain 0 or absent."""
    varexpr = {'h': 1.0, 'S': 2.0, 'bottom_topography': 0.0}
    assert well_balanced_expressions(varexpr, 0.3) is varexpr
    assert well_balanced_expressions({'h': 1.0}, 0.3) == {'h': 1.0}


def test_expressions_rebalance_depth_and_densities():
    """With numbers: h -> h + B - b, S -> (S/h)(h + B - b), Qv likewise, the velocity unchanged."""
    varexpr = {'h': 2.0, 'S': 4.0, 'Qv': 0.02, 'v': 0.5, 'bottom_topography': 0.5}
    balanced = well_balanced_expressions(varexpr, 0.4)
    assert balanced['h'] == pytest.approx(2.1)
    assert balanced['S'] == pytest.approx(2.0 * 2.1)
    assert balanced['Qv'] == pytest.approx(0.01 * 2.1)
    assert balanced['v'] == 0.5
    assert varexpr['h'] == 2.0


def test_h1_model_rejects_the_option():
    """advdens-cf-h1 keeps its own continuous densities: well_balanced_init: true is an error there."""
    parameters = get_parameters('tests/tswe_small.cfg')
    parameters.setdefault('spatial-discretization', {})['well_balanced_init'] = True
    with pytest.raises(ValueError, match='well_balanced_init'):
        get_model(parameters, EmptyLogger(), has_dynamics_statistics=False)


def test_non_bool_option_is_an_error():
    """well_balanced_init must be true, false or null."""
    with pytest.raises(ValueError, match='well_balanced_init'):
        get_model(lake_parameters('cf', well_balanced='yes'), EmptyLogger(), has_dynamics_statistics=False)
