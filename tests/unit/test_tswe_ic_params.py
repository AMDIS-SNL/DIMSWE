"""Taylor tests of the ic-params target with the TSWE saturation knob and a new case (plan §6, saturation).

``initial-conditions.subsaturation`` enters the state only through ``Qv = (1 - ζ) h qsat``, so it is
an ``ic-params`` parameter of the moist models (``Qv`` is prognostic). These tests run the moist CF
test model (``tests/mtswe-cf.cfg``: 6 x 6, order 2, RK4) for two steps against a truth from the same
model, as ``test_optimize_gradients.py`` does for ``ox``/``oy``:

- the reduced gradient with respect to ζ (double vortex) converges at second order;
- the same for ``Ro`` and ζ together on ``vortexovertopography``, a new case whose UFL expressions are
  differentiated through ``ParametricInitialCondition``;
- the parametric map's initial state equals ``Model.initialize`` for the new case.
"""
import numpy as np

from dimswe.optimize import ParametricInitialCondition
from dimswe.parameters import get_parameters

from tests.gradient_helpers import (assert_repeatable, assert_taylor_convergence, flat, reduced_taylor_test,
                                    setup_problem)

CFG = 'tests/mtswe-cf.cfg'


def moist_parameters(name, **ic):
    """The moist CF test cfg with initial condition ``name`` and the given ``initial-conditions`` keys."""
    parameters = get_parameters(CFG)
    section = {'name': name, 'tracer_init_conds': [], 'dg_tracer_init_conds': []}
    section.update(ic)
    parameters['initial-conditions'] = section
    return parameters


def ic_params_rates(parameters, names, offset, scaling, direction):
    """Taylor remainders and rates of the ic-params reduced gradient at truth + offset.

    Args:
        parameters: the cfg dict (its IC values are the truth).
        names: the ``initial-conditions`` keys to optimize.
        offset: added to the truth values to move away from the optimum (where the gradient vanishes).
        scaling: scaling factors of the parameters.
        direction: Taylor test direction.

    Returns:
        (remainders, rates).
    """
    setup = setup_problem(2, obs_steps=[2], parameters=parameters)
    ic_map = ParametricInitialCondition(setup.model, setup.parameters, names)
    params = ic_map.get_initial_values(setup.parameters) + np.asarray(offset)

    def run_test():
        """One Taylor test (run twice by assert_repeatable)."""
        make_problem = lambda: setup.optimizer.reduced_problem(params, opt_type='ic-params', coeffs0=setup.coeff,
                                                               ic_map=ic_map, scaling_factors=np.asarray(scaling))
        return reduced_taylor_test(make_problem, direction)

    _, remainders, rates = assert_repeatable(run_test)
    return remainders, rates


def test_subsaturation_gradient_double_vortex():
    """d loss / dζ for the moist double vortex converges at second order (truth ζ = 0.01, start 0.014)."""
    parameters = moist_parameters('doublevortex', ox=0.1, oy=0.1, subsaturation=0.01)
    remainders, rates = ic_params_rates(parameters, ['subsaturation'], [0.004], [0.01], [1.0])
    print(remainders, rates)
    assert_taylor_convergence(rates)


def test_new_case_parameters_gradient():
    """d loss / d(Ro, ζ) for vortexovertopography converges at second order."""
    parameters = moist_parameters('vortexovertopography', Ro=0.3, subsaturation=0.01)
    remainders, rates = ic_params_rates(parameters, ['Ro', 'subsaturation'], [0.02, 0.003], [0.1, 0.01], [1.0, 0.5])
    print(remainders, rates)
    assert_taylor_convergence(rates)


def test_parametric_map_matches_model_initialize_for_new_case():
    """ParametricInitialCondition rebuilds vortexovertopography with R-space parameters and gives the
    state Model.initialize projects from the plain cfg values."""
    setup = setup_problem(1, obs_steps=[1], parameters=moist_parameters('vortexovertopography', Ro=0.3, subsaturation=0.01))
    ic_map = ParametricInitialCondition(setup.model, setup.parameters, ['Ro', 'subsaturation'])
    x0_map = ic_map.forward(ic_map.get_initial_values(setup.parameters))
    x0_model = flat(setup.x0[0])
    assert np.allclose(x0_map, x0_model, rtol=1e-6, atol=1e-8 * np.max(np.abs(x0_model)))
