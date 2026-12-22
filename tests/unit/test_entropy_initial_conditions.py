"""Initial conditions that supply the entropy density (plan ``metriplectic-moist-tswe-plan.md`` section 4).

``initial-conditions.thermo_input: entropy`` makes a thermal shallow-water case read its buoyancy profile ``s`` as
a dry entropy profile, ``η = η_d(s)``, and supply ``Eta = h η`` instead of ``S``; the vapour is the one at
relative humidity ``1 − ζ`` at that entropy (``vapour_at_humidity``). Tests:

- the entropies' ``vapour_at_humidity`` inverts ``q_v = r q_sat(ϑ(η, q_v), ϖ)`` (closed form for DIMSWE, Newton for
  the ideal gas), numbers only;
- the case dict has ``Eta`` and no ``S``, ``Eta/h = η_d(s)``, and after completion with the model's entropy the
  relative humidity is ``1 − ζ`` exactly;
- for a dry model the entropy input gives the buoyancy-input state;
- ``finish`` needs exactly one of ``s`` and ``eta``, and ``thermo_input`` is checked;
- models built from an entropy-input case (CF buoyancy and entropy form, LP, H1) initialize, complete ``S``
  from ``Eta``, and give the CFL wave speed of the completed state.
"""
import math

import numpy as np
import pytest
import ufl

pytest.importorskip("firedrake")

from firedrake import PeriodicRectangleMesh, SpatialCoordinate, assemble, dx  # noqa: E402

from dimswe.initial_conditions import ADVDENS_INITCONDS  # noqa: E402
from dimswe.moist_thermodynamics import complete_thermo_expressions  # noqa: E402
from dimswe.parameters import get_parameters  # noqa: E402
from dimswe.thermodynamics import DimsweEntropy, IdealGasEntropy, MoistEntropy  # noqa: E402
from dimswe.wavespeeds import max_thermal_shallow_water_wavespeed  # noqa: E402
from tests.gradient_helpers import build_model, flat  # noqa: E402

L = 36773.1
CASES = {'vortexovertopography': {}, 'isolatedvortices': {'n_vortices': 1, 'lambda': 0.5},
         'gravitywave': {'buoyancy_amplitude': 0.02}}
_MESHES = {}


def cfg(name, moist=True, **ic):
    """A minimal cfg for case ``name``: mtswe (thermodynamics.L) or tswe, no tracers, the given IC keys."""
    section = {'name': name, 'tracer_init_conds': [], 'dg_tracer_init_conds': []}
    section.update(CASES.get(name, {}))
    section.update(ic)
    return {'initial-conditions': section, 'thermodynamics': {'L': L},
            'model': {'hamiltonian': 'mtswe' if moist else 'tswe', 'tracer_names': [], 'dg_tracer_names': []}}


def mesh_of(ic, n=8):
    """A doubly periodic 8 x 8 quadrilateral mesh of the case's domain (cached)."""
    key = (n, ic.Lx, ic.Ly)
    if key not in _MESHES:
        _MESHES[key] = PeriodicRectangleMesh(n, n, ic.Lx, ic.Ly, quadrilateral=True)
    return _MESHES[key]


def norm(expr, mesh, degree=12):
    """L2 norm of a scalar UFL expression on mesh, with a fixed quadrature degree."""
    return math.sqrt(abs(assemble(ufl.inner(expr, expr) * dx(domain=mesh, degree=degree))))


# ----------------------------------------------------------------- the vapour at fixed entropy (numbers)
@pytest.mark.parametrize('humidity', [1.0, 0.9])
def test_vapour_at_humidity_inverts_the_saturation_condition(humidity):
    """q_v(η) of a state built from (θ, q_v = r q_sat(θ, ϖ)) is that q_v: DIMSWE closed form, base Newton, ideal gas."""
    entropies = [DimsweEntropy(g=9.80616, q0=0.002, H0=750., L=L),
                 IdealGasEntropy(c=1.0, R_v=10.0, q_star=0.002 / math.e, L=L)]
    for entropy in entropies:
        for theta, varpi in ((9.80616, 375.), (9.9, 400.), (9.6, 360.)):
            qv = humidity * entropy.qsat(theta, varpi)
            eta = entropy.eta(theta, qv)
            assert entropy.vapour_at_humidity(eta, varpi, humidity) == pytest.approx(qv, rel=1e-12)
            assert MoistEntropy.vapour_at_humidity(entropy, eta, varpi, humidity) == pytest.approx(qv, rel=1e-10)


# ----------------------------------------------------------------- the case dicts
@pytest.mark.parametrize('zeta', [0.0, 0.01])
@pytest.mark.parametrize('case', sorted(CASES))
def test_entropy_input_supplies_eta_at_the_requested_humidity(case, zeta):
    """Eta = h η_d(s) and no S; completed with the model's entropy, Q_v = (1 − ζ) h q_sat(S/h, h/2 + B)."""
    buoyancy_ic = ADVDENS_INITCONDS[case](cfg(case, subsaturation=zeta))
    entropy_ic = ADVDENS_INITCONDS[case](cfg(case, subsaturation=zeta, thermo_input='entropy'))
    mesh = mesh_of(entropy_ic)
    plain, fields = buoyancy_ic.get_value(mesh, 0.0), entropy_ic.get_value(mesh, 0.0)
    assert 'S' not in fields and 'Eta' in fields
    entropy = entropy_ic.entropy()
    h = fields['h']
    expected_eta = entropy.eta_dry(plain['S'] / plain['h'])
    # η is near 0 (η_d(g) = 0): compare against the entropy scale c g/α
    assert norm(fields['Eta'] / h - expected_eta, mesh) <= 1e-12 * norm(ufl.as_ufl(entropy.max_dry_entropy), mesh)
    completed = complete_thermo_expressions(fields, entropy, 'S', moist=True)
    q_sat = entropy.qsat(completed['S'] / h, h / 2. + fields['bottom_topography'])
    humidity_defect = norm(fields['Qv'] / h - (1. - zeta) * q_sat, mesh) / norm(q_sat, mesh)
    assert humidity_defect <= 1e-12
    # moisture warms the state: η_m < 0, so ϑ(η, q_v) > ϑ_d(η) = s
    assert assemble((completed['S'] / h - plain['S'] / plain['h']) * dx(domain=mesh)) > 0


@pytest.mark.parametrize('case', sorted(CASES))
def test_dry_entropy_input_gives_the_buoyancy_state(case):
    """A dry model (tswe): ϑ_d(η_d(s)) = s, so the completed S is the buoyancy-input S."""
    plain = ADVDENS_INITCONDS[case](cfg(case, moist=False))
    entropy_ic = ADVDENS_INITCONDS[case](cfg(case, moist=False, thermo_input='entropy'))
    mesh = mesh_of(entropy_ic)
    fields = entropy_ic.get_value(mesh, 0.0)
    completed = complete_thermo_expressions(fields, entropy_ic.entropy(), 'S', moist=False)
    S = plain.get_value(mesh, 0.0)['S']
    assert norm(completed['S'] - S, mesh) <= 1e-12 * norm(S, mesh)


def test_finish_needs_one_density_and_a_known_input():
    """finish raises with both or neither of s and eta; an unknown thermo_input is rejected."""
    ic = ADVDENS_INITCONDS['gravitywave'](cfg('gravitywave'))
    mesh = mesh_of(ic)
    xs = SpatialCoordinate(mesh)
    u = ufl.as_vector([0., 0.])
    with pytest.raises(ValueError, match='exactly one'):
        ic.finish(xs, 0.0, ic.H0, u)
    with pytest.raises(ValueError, match='exactly one'):
        ic.finish(xs, 0.0, ic.H0, u, s=ic.g, eta=0.0)
    fields = ic.finish(xs, 0.0, ic.H0, u, eta=0.0)
    assert 'Eta' in fields and 'S' not in fields
    with pytest.raises(ValueError, match='thermo_input'):
        ADVDENS_INITCONDS['gravitywave'](cfg('gravitywave', thermo_input='temperature'))


# ----------------------------------------------------------------- models from an entropy-input case
MODEL_CFGS = {'cf': 'tests/mtswe-cf.cfg', 'lp': 'tests/mtswe-lp.cfg', 'h1': 'tests/mtswe-h1.cfg'}


def model_parameters(kind, thermo_variable='buoyancy', **ic):
    """A moist test cfg with vortexovertopography supplying the entropy (thermo_input: entropy)."""
    parameters = get_parameters(MODEL_CFGS[kind])
    parameters['model']['thermo_variable'] = thermo_variable
    section = {'name': 'vortexovertopography', 'Ro': 0.3, 'subsaturation': 0.01, 'thermo_input': 'entropy',
               'tracer_init_conds': [], 'dg_tracer_init_conds': []}
    section.update(ic)
    parameters['initial-conditions'] = section
    return parameters


@pytest.mark.parametrize('kind, thermo_variable', [('cf', 'buoyancy'), ('cf', 'entropy'), ('lp', 'entropy'),
                                                   ('h1', 'buoyancy')])
def test_models_initialize_from_an_entropy_input(kind, thermo_variable):
    """The state is finite with positive depth; the CFL speed is that of the completed S (|v| + sqrt(S))."""
    setup = build_model(parameters=model_parameters(kind, thermo_variable))
    model = setup.model
    x0 = setup.x0_sub
    assert np.all(np.isfinite(flat(setup.x0[0])))
    assert float(np.min(x0['h'].dat.data_ro)) > 0
    assert ('Eta' if thermo_variable == 'entropy' else 'S') in x0
    speed = model.get_max_wavespeed()
    state = model.initcond.get_value(model.mesh, 0.0)
    thermodynamics = model.dynamics.thermodynamics
    completed = complete_thermo_expressions(state, thermodynamics.entropy, 'S', thermodynamics.moist)
    expected = max_thermal_shallow_water_wavespeed(completed, model.mesh, model.spaces.dim, model.spaces.order)
    assert math.isfinite(speed) and speed == pytest.approx(expected, rel=1e-12)
