"""The thermal shallow-water initial conditions in model units (plans/nondimensional-tswe-plan.md, section 2).

- **Flow numbers:** the three ways of giving two of ``Bu``, ``Ro`` and ``Fr`` give the same state; the peak (or RMS)
  speed is ``Fr``.
- **Errors:** keys in SI units, layers that would run dry, and geostrophic cases without rotation.
- **ic-params:** ``Ro`` or ``Fr`` can be optimized at a fixed ``Bu`` (Taylor test); whatever sets the Coriolis parameter
  cannot.

The fields of every case are checked against stored references in tests/integration/test_shallow_water_references.py, and
their default flow numbers against the physical constants in tests/unit/test_nondimensionalize_cfg.py.
"""
import math

import numpy as np
import pytest

from dimswe.initial_conditions import get_advdens_initcond
from dimswe.nondimensional import REMOVED_KEYS
from dimswe.parameters import get_parameters
from tests.nondimensional_helpers import initial_fields
from workflows.nondimensionalize_cfg import CASES


def case_parameters(name, mesh=None, **ics):
    """The moist test cfg on a small mesh with exactly the given initial-condition keys (the rest are defaults)."""
    parameters = get_parameters('tests/mtswe-cf.cfg')
    offsets = {'ox': 0.1, 'oy': 0.15} if name == 'doublevortex' else {}  # required keys of that case
    parameters['initial-conditions'] = {'name': name, 'tracer_init_conds': [], 'dg_tracer_init_conds': [], **offsets, **ics}
    parameters['mesh'].update({'nx': 4, 'ny': 4, **(mesh or {})})
    return parameters


def test_the_units_are_those_of_the_case():
    for name in sorted(CASES):
        ic = get_advdens_initcond(case_parameters(name))
        assert (ic.g, ic.H0, ic.q0, ic.Lx) == (1.0, 1.0, 1.0, 1.0)


# --------------------------------------------------------------------------------- flow numbers
@pytest.mark.parametrize('name', ['doublevortex', 'TC2', 'densitywave', 'isolatedvortices', 'vortexovertopography',
                                  'galewsky', 'geostrophicturbulence'])
def test_the_three_input_pairs_give_the_same_state(name):
    Bu, Ro = 16.0, 0.4
    fields = [initial_fields(case_parameters(name, **pair))
              for pair in ({'Bu': Bu, 'Ro': Ro}, {'Bu': Bu, 'Fr': 0.1}, {'Ro': Ro, 'Fr': 0.1})]
    for other in fields[1:]:
        for key, values in fields[0].items():
            np.testing.assert_allclose(other[key], values, rtol=0.0, atol=1e-12, err_msg=key)


@pytest.mark.parametrize('name, ics, tolerance', [
    ('doublevortex', {'ox': 0.25, 'oy': 0.25}, 0.02),
    ('isolatedvortices', {}, 0.03),
    ('vortexovertopography', {}, 0.02),
    ('galewsky', {}, 0.02),
    ('TC2', {}, 1e-3),
    ('densitywave', {}, 1e-3),
])
def test_the_peak_speed_is_the_froude_number(name, ics, tolerance):
    """Up to the periodic mapping of the vortices and the sampling (64 x 64 DG2 nodes)."""
    parameters = case_parameters(name, Fr=0.05, **ics)
    parameters['mesh'].update(nx=64, ny=64)
    speed = np.linalg.norm(initial_fields(parameters)['v'], axis=1)
    assert speed.max() == pytest.approx(0.05, rel=tolerance)


def test_the_rms_speed_of_turbulence_is_the_froude_number():
    """The mean of the squared speed at equispaced interior points is exact for the low Fourier modes."""
    from firedrake import assemble, dx, inner

    from dimswe.meshes import get_mesh_and_spaces
    parameters = case_parameters('geostrophicturbulence', Fr=0.05)
    parameters['mesh'].update(nx=32, ny=32)
    ic = get_advdens_initcond(parameters)
    mesh, _ = get_mesh_and_spaces(parameters, ic)
    v = ic.get_value(mesh, 0.0)['v']
    assert math.sqrt(assemble(inner(v, v) * dx(degree=4))) == pytest.approx(0.05, rel=1e-3)


def test_set_params_updates_the_flow():
    """Model.initialize with new parameters re-reads the flow numbers (both class families)."""
    for name in ('doublevortex', 'isolatedvortices'):
        ic = get_advdens_initcond(case_parameters(name, Bu=16.0, Ro=0.4))
        ic.set_params(case_parameters(name, Bu=16.0, Ro=0.2))
        assert ic.flow.Fr == pytest.approx(0.05, rel=1e-14)


# --------------------------------------------------------------------------------------- errors
@pytest.mark.parametrize('name', sorted(CASES))
@pytest.mark.parametrize('key', sorted(REMOVED_KEYS))
def test_keys_in_si_units_are_rejected(name, key):
    with pytest.raises(ValueError, match='initial-conditions.' + key + ' does not exist'):
        get_advdens_initcond(case_parameters(name, **{key: 1.0}))


@pytest.mark.parametrize('name', ['doublevortex', 'TC2', 'TC5', 'galewsky', 'densitywave', 'geostrophicturbulence'])
def test_a_flow_that_empties_the_layer_is_rejected(name):
    parameters = case_parameters(name, Bu=0.05, Ro=1.0)
    with pytest.raises(ValueError, match='Ro/Bu = 20'):
        initial_fields(parameters)  # the turbulence amplitudes are only known with the fields


@pytest.mark.parametrize('name, ics', [('doublevortex', {}), ('geostrophicturbulence', {}),
                                       ('vortexovertopography', {'balance': 'geostrophic'})])
def test_geostrophic_cases_need_rotation(name, ics):
    with pytest.raises(ValueError, match='needs rotation'):
        get_advdens_initcond(case_parameters(name, Bu=math.inf, Fr=0.1, **ics))


def test_a_vortex_without_rotation_is_in_cyclostrophic_balance():
    """Bu infinite with Fr: f = 0, and the depth falls by about e Fr²/2 at the centre."""
    parameters = case_parameters('isolatedvortices', n_vortices=1, ox=0.0, oy=0.0, Bu=math.inf, Fr=0.2,
                                           **{'lambda': 1.0})
    parameters['mesh'].update(nx=32, ny=32)
    fields = initial_fields(parameters)
    assert np.all(fields['coriolis'] == 0.0)
    assert fields['h'].max() - fields['h'].min() == pytest.approx(math.e * 0.2 ** 2 / 2.0, rel=0.04)


@pytest.mark.parametrize('name, key', [('gravitywave', 'Ro'), ('gravitywave', 'Fr'), ('gaussian', 'Bu')])
def test_cases_from_rest_reject_a_velocity_scale(name, key):
    with pytest.raises(ValueError, match='starts from rest'):
        get_advdens_initcond(case_parameters(name, **{key: 0.1}))


# ------------------------------------------------------------------------------------ ic-params
def optimized_parameters(**ics):
    """The moist CF test cfg (6 x 6) with a vortex over topography, and the given flow numbers."""
    parameters = get_parameters('tests/mtswe-cf.cfg')
    parameters['initial-conditions'] = {'name': 'vortexovertopography', 'tracer_init_conds': [],
                                        'dg_tracer_init_conds': [], 'subsaturation': 0.01, **ics}
    return parameters


@pytest.mark.parametrize('name, value, offset, scale', [('Ro', 0.3, 0.02, 0.1), ('Fr', 0.054, 0.004, 0.02)])
def test_gradient_in_the_flow_strength(name, value, offset, scale):
    """d loss / d(Ro or Fr, ζ) at fixed Bu converges at second order."""
    from tests.gradient_helpers import assert_taylor_convergence
    from tests.unit.test_tswe_ic_params import ic_params_rates
    parameters = optimized_parameters(Bu=31.1, **{name: value})
    remainders, rates = ic_params_rates(parameters, [name, 'subsaturation'], [offset, 0.003], [scale, 0.01], [1.0, 0.5])
    print(remainders, rates)
    assert_taylor_convergence(rates)


def test_parameters_that_set_the_coriolis_parameter_cannot_be_optimized():
    """The map holds f fixed, so a derivative in Bu, in the pair (Ro, Fr) or in the flow length would be wrong."""
    from dimswe.optimize_common import ParametricInitialCondition
    from tests.gradient_helpers import build_model
    for ics, names in (({'Bu': 31.1, 'Ro': 0.3}, ['Bu']), ({'Ro': 0.3, 'Fr': 0.054}, ['Ro']),
                       ({'Bu': 31.1, 'Ro': 0.3, 'radius': 0.05}, ['radius'])):
        parameters = optimized_parameters(**ics)
        setup = build_model(parameters=parameters)
        with pytest.raises(ValueError, match='Coriolis'):
            ParametricInitialCondition(setup.model, parameters, names)
