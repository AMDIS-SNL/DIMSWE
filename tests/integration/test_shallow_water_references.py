"""The shallow-water models against stored reference results (tests/shallow_water_references.py).

- **Runs:** the state and the energy after two steps, for every form, bracket, boundary and physics option.
- **Outputs:** statistics, diagnostics and auxiliary variables of run_model, and the time step of ``dt_type: cfl``.
- **Initial conditions:** every field of every case.
- **Sensitivity:** changing one value of a cfg must exceed the tolerance, which shows that the references would notice it.
"""
import json

import numpy as np
import pytest

from dimswe.ml.compat import learned_components_problems
from tests import shallow_water_references as references
from workflows.common import get_by_dotted_path, set_by_dotted_path

pytestmark = pytest.mark.integration

# Largest accepted difference relative to the largest value of a field. The Firedrake release and main differ by at most
# 4e-14. A wrong value must exceed 100 times the tolerance.
TOLERANCE = 1e-11

needs_learned_components = pytest.mark.skipif(bool(learned_components_problems()),
                                              reason='the learned components need Firedrake main and JAX')


@pytest.fixture(scope='module')
def stored():
    """The stored references."""
    return references.read_references()


def check(results, reference):
    """All values are finite and equal the reference ones. A failed test shows the new values, for an intended change."""
    print(json.dumps(results))
    assert all(np.all(np.isfinite(values)) for values in results.values()), results
    differences = references.differences(results, reference)
    assert max(differences.values()) < TOLERANCE, {name: value for name, value in differences.items() if value >= TOLERANCE}


@pytest.mark.parametrize('case', [
    *references.DRY_CASES, *references.MOIST_CASES,
    *(pytest.param(case, marks=pytest.mark.slow) for case in references.LIMITED_CASES),
    *(pytest.param(case, marks=needs_learned_components) for case in references.LEARNED_CASES)])
def test_run_equals_the_reference(case, stored):
    check(references.run_summary(case), stored['runs'][case])


@pytest.mark.parametrize('case', references.OUTPUT_CASES)
def test_outputs_equal_the_reference(case, stored, tmp_path):
    check(references.output_summary(case, tmp_path / 'sim'), stored['outputs'][case])


@pytest.mark.parametrize('case', references.INITIAL_CONDITIONS)
def test_initial_condition_equals_the_reference(case, stored):
    check(references.initial_condition_summary(case), stored['initial_conditions'][case])


@pytest.mark.slow
@pytest.mark.parametrize('case, path, value', [
    ('cf-threewaymetric', 'timestepping.dt', 1.01),
    ('cf-topography-metric-defaults', 'spatial-discretization.upwind_width', 1.17e-4),
    ('cf-threewaymetric', 'thermodynamics.L', 1.01),
    ('cf-threewaymetric', 'threewaymetric.k_cv', 1.01),
    ('cf-threewaymetric', 'threewaymetric.k_r', 1.01),
    ('cf-threewaymetric', 'threewaymetric.q_p', 1.01),
    ('cf-threewaymetric', 'threewaymetric.switch_scale', 2.0),
    ('h1-hyperviscosity', 'hyperviscosity.c0', 1.01),
    ('h1-hyperviscosity', 'initial-conditions.Bu', 1.001),
    ('h1-hyperviscosity', 'initial-conditions.Ro', 1.001),
    ('cf-beta-channel', 'initial-conditions.beta', 1.001),
    ('h1-metric-rain-tanh', 'threewaymetric.k_rv', 1.01),
    ('cf-physics', 'threewayphysics.k_r', 1.01),
    ('cf-physics', 'threewayphysics.q_p', 1.01),
    ('lp-idealgas-metric', 'thermodynamics.R_v', 1.001),
    ('lp-idealgas-metric', 'thermodynamics.q_star', 1.001),
])
def test_references_notice_a_changed_value(case, path, value, stored):
    """Each value multiplied by a factor; the upwind width, which the cfg does not have, is set to that of the former models."""
    parameters = references.case_parameters(case)
    if path.endswith('upwind_width'):
        parameters['spatial-discretization']['upwind_width'] = value
    else:
        set_by_dotted_path(parameters, path, value * get_by_dotted_path(parameters, path))
    differences = references.differences(references.run_summary(case, parameters), stored['runs'][case])
    assert max(differences.values()) > 100.0 * TOLERANCE, differences
