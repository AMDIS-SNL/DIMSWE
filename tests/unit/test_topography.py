"""Tests of the bottom-topography fix (TODO-diff-forms step 9).

The Hamiltonian's bottom topography b (in H = ... + S b and in B_S = h/2 + b) used to stay zero,
because Hamiltonian.initialize was never called. The dynamics' initialize now calls it, so
Model.initialize sets b from the initial condition. The tests use TC5 (a conical mountain) with
the CF, LP and H1 models and check:

- the Hamiltonian's topography equals the interpolated mountain after Model.initialize, and the
  dynamics, diagnostics and Hamiltonian agree on it;
- the total energy and the projected functional derivative B_S contain b;
- the H1 model's Hamiltonian is initialized too;
- initial conditions without topography (double vortex, and the 1D gaussian, which has no
  bottom_topography key) leave b = 0.
"""
import numpy as np
import pytest
from firedrake import Function, assemble, dx, inner

from dimswe.logger import EmptyLogger
from dimswe.models import get_model
from dimswe.parameters import get_parameters

CFGS = {'cf': 'tests/mtswe-cf.cfg', 'lp': 'tests/mtswe-lp.cfg', 'h1': 'tests/mtswe-h1.cfg'}


def tc5_parameters(kind):
    """The moist test cfg of a model kind with the TC5 (mountain) initial condition."""
    parameters = get_parameters(CFGS[kind])
    parameters['initial-conditions'] = {'name': 'TC5', 'tracer_init_conds': [], 'dg_tracer_init_conds': []}
    return parameters


def initialized_model(parameters):
    """A model (with diagnostics) whose state and fixed data are initialized from its initial condition."""
    model = get_model(parameters, EmptyLogger())
    _, x_sub, _ = model.get_full_var('x0', split_x_and_aux=True)
    model.initialize(x_sub, model.get_t_var())
    return model, x_sub


def mountain(model):
    """The TC5 topography interpolated into the Hamiltonian's topography space."""
    expected = Function(model.dynamics.hamiltonian.bottom_topography.function_space())
    expected.interpolate(model.initcond.get_value(model.mesh, model.get_t_var())['bottom_topography'])
    return expected


def l2(f):
    """int f^2 dx."""
    return assemble(inner(f, f) * dx)


@pytest.mark.parametrize('kind', ['cf', 'lp', 'h1'])
def test_hamiltonian_topography_is_initialized(kind):
    """After Model.initialize the Hamiltonian's topography is the TC5 mountain (it used to be zero)."""
    model, _ = initialized_model(tc5_parameters(kind))
    topography = model.dynamics.hamiltonian.bottom_topography
    expected = mountain(model)
    size = l2(expected)
    assert size > 1e-6     # the mountain is a third of the depth high, but narrow
    assert l2(topography - expected) < 1e-20 * size
    # the diagnostics' copy (written to the output) is the same field
    assert l2(model.diagnostics.bottom_topography - expected) < 1e-20 * size


@pytest.mark.parametrize('kind', ['cf', 'lp'])
def test_energy_and_bernoulli_potential_contain_topography(kind):
    """H contains int S b, and the projected B_S is h/2 + b (CF and LP)."""
    model, x_sub = initialized_model(tc5_parameters(kind))
    hamiltonian = model.dynamics.hamiltonian
    b = hamiltonian.bottom_topography
    state = {name: x_sub[name] for name in model.get_x_var_list()}
    energy = assemble(hamiltonian.compute_total_energy(state) * dx)
    potential = assemble(inner(state['S'], b) * dx)
    assert abs(potential) > 1e-6 * abs(energy)
    raw = {}
    hamiltonian.compute_raw_dfdx_expressions(state, None, None, raw)
    difference = raw['B_S'] - (0.5 * state['h'] + b)
    assert assemble(inner(difference, difference) * dx) < 1e-20 * assemble(inner(raw['B_S'], raw['B_S']) * dx)
    # and B_S differs from the old h/2 by the mountain
    old = raw['B_S'] - 0.5 * state['h']
    assert assemble(inner(old, old) * dx) > 1e-6


@pytest.mark.parametrize('kind', ['cf', 'lp', 'h1'])
def test_initial_conditions_without_topography_keep_zero(kind):
    """The double vortex has b = 0, so the Hamiltonian's topography stays zero."""
    model, _ = initialized_model(get_parameters(CFGS[kind]))
    assert np.max(np.abs(model.dynamics.hamiltonian.bottom_topography.dat.data_ro)) == 0.0


def test_1d_initial_condition_without_topography_key():
    """The 1D gaussian has no bottom_topography key: the Hamiltonian's topography defaults to zero."""
    parameters = get_parameters(CFGS['cf'])
    parameters['mesh'] = {'type': 'line-periodic', 'nx': 8, 'simplicial_cells': False}
    parameters['model']['hamiltonian'] = 'tswe'
    parameters['initial-conditions'] = {'name': 'gaussian', 'tracer_init_conds': [], 'dg_tracer_init_conds': []}
    model, _ = initialized_model(parameters)
    assert np.max(np.abs(model.dynamics.hamiltonian.bottom_topography.dat.data_ro)) == 0.0
