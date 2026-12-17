"""Diagnose the NaN Taylor remainders of tests/unit/test_tswe_ic_params.py (needs Firedrake).

Both ic-params Taylor tests on the moist CF test model (tests/mtswe-cf.cfg) gave NaN remainders,
while the same target on the dry tests/tswe_small.cfg passes. No existing test differentiates a moist
(mtswe) model. This script separates the possible sources, on the double vortex at ζ = 0.01:

  A. the truth trajectory (forward model) is finite;
  B. the full-state gradient (opt_type 'ics') of the moist model: loss and gradient finite, and which
     state variables carry NaN;
  C. the ic-params map: forward state and tangents finite;
  D. ic-params gradient for 'subsaturation' (the failing test) and for 'ox' on the moist model;
  E. ic-params gradient for 'ox' on the dry model (tswe), the known-good reference.

Run from the repository root:  python spikes/tswe_initial_conditions/diagnose_moist_gradient.py
and send the printed table.
"""
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from dimswe.numpy_helpers import component_dats  # noqa: E402
from dimswe.optimize import ParametricInitialCondition  # noqa: E402
from dimswe.parameters import get_parameters  # noqa: E402
from tests.gradient_helpers import flat, setup_problem  # noqa: E402


def parameters(hamiltonian):
    """tests/mtswe-cf.cfg with the double vortex at ζ = 0.01 and the given Hamiltonian."""
    p = get_parameters('tests/mtswe-cf.cfg')
    p['model']['hamiltonian'] = hamiltonian
    p['initial-conditions'] = {'name': 'doublevortex', 'ox': 0.1, 'oy': 0.1, 'subsaturation': 0.01,
                               'tracer_init_conds': [], 'dg_tracer_init_conds': []}
    return p


def blocks(setup):
    """(name, start, stop) of each state variable in the flattened layout."""
    names = setup.model.get_x_var_list()
    sizes = [np.size(dat.data_ro) for dat in component_dats(setup.x0[0])]
    out, start = [], 0
    for name, size in zip(names, sizes):
        out.append((name, start, start + size))
        start += size
    return out


def describe(label, array, layout=None):
    """Print the NaN/inf count of an array, per state variable when a layout is given."""
    array = np.ravel(np.asarray(array, dtype=float))
    bad = ~np.isfinite(array)
    line = '%-58s size %6d  non-finite %6d  max|.| %.3e' % (label, array.size, bad.sum(),
                                                             np.max(np.abs(array[~bad])) if (~bad).any() else np.nan)
    print(line, flush=True)
    if layout is not None and bad.any() and array.size == layout[-1][2]:
        for name, a, b in layout:
            print('      %-6s non-finite %6d of %6d' % (name, bad[a:b].sum(), b - a), flush=True)


def loss_and_gradient(problem):
    """f and g at the problem's start point."""
    z0 = problem.z0.copy()
    return problem.fun(z0), problem.jac(z0)


def ic_params_check(setup, names, offset, scaling, label):
    """Loss, gradient, forward state and tangents of the ic-params map for names."""
    ic_map = ParametricInitialCondition(setup.model, setup.parameters, names)
    params = ic_map.get_initial_values(setup.parameters) + np.asarray(offset)
    describe(label + ': map forward state', ic_map.forward(params), blocks(setup))
    for name, tangent in zip(names, ic_map.tangents()):
        describe(label + ': tangent d x0 / d ' + name, tangent, blocks(setup))
    problem = setup.optimizer.reduced_problem(params, opt_type='ic-params', coeffs0=setup.coeff, ic_map=ic_map,
                                              scaling_factors=np.asarray(scaling))
    f, g = loss_and_gradient(problem)
    describe(label + ': loss', [f])
    describe(label + ': gradient', g)


moist = setup_problem(2, obs_steps=[2], parameters=parameters('mtswe'))
layout = blocks(moist)
print('state layout:', [(name, b - a) for name, a, b in layout], flush=True)

# A. truth trajectory (each stored state is get_full_var's split pair [x, aux], like setup.x0)
for k, state in enumerate(moist.objective.data_blocks[0]):
    describe('A. truth state %d' % k, flat(state[0]), layout)

# B. full-state gradient of the moist model
x0 = flat(moist.x0[0])
problem = moist.optimizer.reduced_problem(x0 * 1.01, opt_type='ics', coeffs0=moist.coeff,
                                          scaling_factors=np.abs(x0) + 1.0)
f, g = loss_and_gradient(problem)
describe('B. moist ics: loss', [f])
describe('B. moist ics: gradient', g, layout)

# C/D. ic-params on the moist model
ic_params_check(moist, ['subsaturation'], [0.004], [0.01], 'D. moist ic-params subsaturation')
ic_params_check(moist, ['ox'], [0.01], [0.1], 'D. moist ic-params ox')

# E. ic-params on the dry model (reference)
dry = setup_problem(2, obs_steps=[2], parameters=parameters('tswe'))
ic_params_check(dry, ['ox'], [0.01], [0.1], 'E. dry ic-params ox')
