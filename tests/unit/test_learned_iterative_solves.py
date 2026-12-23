"""Tests of learned components with iterative linear solvers (dimswe.assembly.OperatorRefreshingSolver).

A Firedrake solver whose forms contain external operators builds a new form at every solve. DIMSWE replaces its
learned operators by value Functions once, when it builds the solver, and refreshes them before each solve:

- time steps with the default (CG) solvers equal those of Firedrake's own path to round-off, and Firedrake's
  external-operator assembly is not used in them (CF, H1; learned energies, mobilities and physics);
- the projected derivatives of the entropy-production statistic follow a changed state;
- an operator that depends on the unknown is not replaced.
"""

import numpy as np
import pytest

pytest.importorskip("firedrake")

from firedrake import Function, TestFunction, inner  # noqa: E402

from dimswe.assembly import OperatorRefreshingSolver, replace_operators_for_solver  # noqa: E402
from dimswe.ml.compat import incompatibility_message, learned_components_problems  # noqa: E402
from dimswe.parameters import overall_solver_parameters  # noqa: E402
from dimswe.statistics import projected_derivatives  # noqa: E402
from tests.gradient_helpers import build_model, flat  # noqa: E402
from tests.moist_helpers import bracket_of, fill_moist_state  # noqa: E402
from tests.nondimensional_helpers import randomize_weights  # noqa: E402
from tests.shallow_water_references import case_parameters  # noqa: E402

_PROBLEMS = learned_components_problems()
pytestmark = [pytest.mark.jax, pytest.mark.skipif(bool(_PROBLEMS), reason="learned components unsupported here: "
                                                  + (incompatibility_message(_PROBLEMS) if _PROBLEMS else ""))]
FORM_FIELDS = {'cf-nn-entropy-mobility': 'Eta', 'h1-nn-energy-mobility': 'S', 'cf-nn-physics': 'S'}


def firedrake_path(monkeypatch):
    """Leave the learned operators in the solvers' forms, as Firedrake assembles them by itself."""
    for module in ('dimswe.timestepping', 'dimswe.statistics'):
        monkeypatch.setattr(module + '.replace_operators_for_solver', lambda form, unknown: (form, None))


def moist_setup(case):
    """The model of a learned reference case with random weights, at the moist test state."""
    setup = build_model(parameters=case_parameters(case))
    fill_moist_state(setup.model, setup.x0_sub, FORM_FIELDS[case])
    assert randomize_weights(setup.model) > 0
    return setup


def count_operator_assemblies(monkeypatch):
    """A list that grows by one with every external operator that Firedrake's BaseFormAssembler evaluates."""
    import ufl
    from firedrake.assemble import BaseFormAssembler

    calls, visitor = [], BaseFormAssembler.base_form_assembly_visitor

    def counting(self, expr, *args):
        """The original visitor, recording external operators."""
        if isinstance(expr, ufl.ExternalOperator):
            calls.append(type(expr).__name__)
        return visitor(self, expr, *args)

    monkeypatch.setattr(BaseFormAssembler, 'base_form_assembly_visitor', counting)
    return calls


@pytest.mark.parametrize('case', sorted(FORM_FIELDS))
def test_cg_steps_equal_firedrakes_own_path(case, monkeypatch):
    """Two steps with the default CG solvers: the same state as with the operators in the solvers' forms."""
    monkeypatch.setattr('tests.gradient_helpers.SOLVER_PARAMETERS', overall_solver_parameters)
    ends, assemblies = [], []
    for own_path in (True, False):
        with monkeypatch.context() as patch:
            if not own_path:
                firedrake_path(patch)
            calls = count_operator_assemblies(patch)
            setup = moist_setup(case)
            for _ in range(2):
                setup.timestepper.take_forward_step(setup.x0, setup.x0_sub, setup.x0, setup.t0, setup.dt)
                setup.t0.assign(setup.t0 + setup.dt)
            ends.append({name: flat(setup.x0_sub[name]) for name in setup.model.get_x_var_list()})
            assemblies.append(len(calls))
    assert assemblies[0] == 0
    assert assemblies[1] > 0
    for name, values in ends[1].items():
        assert np.max(np.abs(ends[0][name] - values)) <= 1e-11 * max(np.max(np.abs(values)), 1e-2), name


@pytest.mark.parametrize('case', ['cf-nn-entropy-mobility', 'h1-nn-energy-mobility'])
def test_projected_derivatives_follow_the_state(case, monkeypatch):
    """The solvers of the entropy-production statistic see a changed state, and equal Firedrake's own path."""
    setup = moist_setup(case)
    state = {name: setup.x0_sub[name] for name in setup.model.get_x_var_list()}
    sources = bracket_of(setup.model).derivative_sources()
    projected, solvers = projected_derivatives(sources, state, setup.t0, setup.coeff_sub)
    assert any(isinstance(solver, OperatorRefreshingSolver) for solver in solvers)
    firedrake_path(monkeypatch)
    expected, reference_solvers = projected_derivatives(sources, state, setup.t0, setup.coeff_sub)
    assert not any(isinstance(solver, OperatorRefreshingSolver) for solver in reference_solvers)
    names = [name for name in projected if name not in state]
    before = None
    for factor in (1.0, 1.05):
        state['h'].assign(factor * state['h'])
        for solver in solvers + reference_solvers:
            solver.solve()
        values = {name: flat(projected[name]) for name in names}
        for name in names:
            reference = flat(expected[name])
            assert np.max(np.abs(values[name] - reference)) <= 1e-11 * np.max(np.abs(reference)), name
        assert before is None or any(np.max(np.abs(values[name] - before[name])) > 1e-6 for name in names)
        before = values


def test_operators_of_the_unknown_are_kept():
    """A form whose operator depends on the unknown is returned unchanged, because its derivative would be lost."""
    setup = moist_setup('cf-nn-entropy-mobility')
    model = setup.model
    state = {name: setup.x0_sub[name] for name in model.get_x_var_list()}
    hamiltonian = model.dynamics.hamiltonian
    names = hamiltonian.get_aux_vars_list()
    unknowns = {name: Function(space) for name, space in zip(names, hamiltonian.get_spacelist())}
    tests = {name: TestFunction(unknown.function_space()) for name, unknown in unknowns.items()}
    expressions = {}
    hamiltonian.compute_dfdx_expressions(dict(state, **unknowns), setup.t0, setup.coeff_sub, tests, expressions)
    form = expressions['B_Eta'][1]
    replaced, values = replace_operators_for_solver(form, unknowns['B_Eta'])
    assert values is not None and replaced is not form
    assert replace_operators_for_solver(form, state['h']) == (form, None)
    analytic = inner(tests['B_Eta'], state['h']) * model.spaces.dx
    assert replace_operators_for_solver(analytic, unknowns['B_Eta']) == (analytic, None)
