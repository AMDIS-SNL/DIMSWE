"""Unit tests of the CG tracer transport of the H1 model (advdens-cf-h1).

The CG tracers of model.tracer_names used to be allocated but never transported (their rhs was
zero in every term). AdvDensCF_H1_Dynamics now transports them in the 'model' term with the
mass flux F, like the active densities, but without a momentum term. The tests check:

- the 'model' rhs of a CG tracer is nonzero;
- consistency: a tracer a = c h (constant mixing ratio c) has the rhs c times the rhs of h, in
  both the split and the plain form, so the 'model' term keeps a = c h;
- the tracers do not change the momentum rhs (they are not in the Hamiltonian);
- a tracer without a use_split_form entry is rejected when the model is built.
"""
import numpy as np
import pytest

from dimswe.logger import EmptyLogger
from dimswe.models import get_model
from dimswe.parameters import get_parameters
from dimswe.timestepping import INTEGRATORS
from tests.gradient_helpers import SOLVER_PARAMETERS

CFG = 'tests/mtswe-h1.cfg'
# mixing ratio of the consistency test
RATIO = 0.1


def h1_parameters(tracer_names=('T1', 'T2'), init_conds=('gaussian', 'block'), split_forms=None):
    """The H1 test cfg with CG tracers (T1 and T2 have use_split_form entries in it).

    split_forms optionally overrides use_split_form entries, for example {'T2': False}.
    """
    parameters = get_parameters(CFG)
    parameters['model']['tracer_names'] = list(tracer_names)
    parameters['initial-conditions']['tracer_init_conds'] = list(init_conds)
    parameters['spatial-discretization']['use_split_form'].update(split_forms or {})
    return parameters


def initialized_state(parameters):
    """An H1 model (no statistics) and its state x, initialized from the initial condition."""
    model = get_model(parameters, EmptyLogger(), has_dynamics_statistics=False)
    x, x_sub, x_split = model.get_x_var('x')
    t = model.get_t_var()
    model.initialize(x_sub, t)
    return model, x, x_sub, x_split, t


def model_rhs(model, x, t):
    """The tendency of the 'model' term at the state x, as a dict name -> dof array.

    It is the stage value of a forward Euler step, which solves for the model's aux variables first.
    """
    integrator = INTEGRATORS['Euler'](model, EmptyLogger(), SOLVER_PARAMETERS, terms=['model'])
    x1, x1_sub, _ = model.get_full_var('x1', split_x_and_aux=True)
    integrator.take_forward_step(x1, x1_sub, [x, None], t, 1e-3)
    stage = integrator.Fi[0][0][0]
    return {name: np.array(stage.subfunctions[i].dat.data_ro) for i, name in enumerate(model.get_x_var_list())}


def test_cg_tracers_are_transported():
    """The 'model' rhs of each CG tracer is nonzero (it used to be identically zero)."""
    model, x, _, _, t = initialized_state(h1_parameters())
    assert model.dynamics.cg_tracer_names == ['T1', 'T2']
    rhs = model_rhs(model, x, t)
    for name in ('T1', 'T2'):
        assert np.linalg.norm(rhs[name]) > 1e-8 * np.linalg.norm(rhs['h']), name


@pytest.mark.parametrize('split', [True, False])
def test_constant_mixing_ratio_is_consistent(split):
    """With a = RATIO * h, the tracer rhs is RATIO times the rhs of h (split and plain forms)."""
    model, x, x_sub, _, t = initialized_state(h1_parameters(split_forms={'T1': split, 'T2': split}))
    for name in ('T1', 'T2'):
        x_sub[name].assign(RATIO * x_sub['h'])
    rhs = model_rhs(model, x, t)
    scale = np.linalg.norm(rhs['h'])
    assert scale > 0
    for name in ('T1', 'T2'):
        assert np.linalg.norm(rhs[name] - RATIO * rhs['h']) < 1e-10 * RATIO * scale, name


def test_tracers_do_not_change_the_momentum():
    """The v and h rhs are the same with and without CG tracers (no momentum term for them)."""
    model, x, _, _, t = initialized_state(h1_parameters())
    plain, plain_x, _, _, plain_t = initialized_state(h1_parameters(tracer_names=(), init_conds=()))
    with_tracers, without = model_rhs(model, x, t), model_rhs(plain, plain_x, plain_t)
    for name in ('v', 'h', 'S'):
        scale = np.linalg.norm(without[name])
        assert np.linalg.norm(with_tracers[name] - without[name]) <= 1e-10 * scale, name


def test_tracer_needs_a_split_form_entry():
    """A CG tracer without a use_split_form entry raises ValueError when the model is built."""
    with pytest.raises(ValueError, match='use_split_form'):
        get_model(h1_parameters(tracer_names=('T3',), init_conds=('block',)), EmptyLogger(),
                  has_dynamics_statistics=False)
