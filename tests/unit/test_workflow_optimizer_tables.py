"""Check that the workflow's pure-Python optimizer-method tables match dimswe's.

workflows/optimize_params.py validates optimizer specs without importing Firedrake, so it keeps
its own copy of the method tables used by dimswe.optimize_scipy.resolve_hessp_use. This test (which
needs Firedrake, to import dimswe) keeps the two in sync.
"""

from dimswe import optimize_common as dimswe_optimize_common
from dimswe import optimize_scipy as dimswe_optimize
from workflows import optimize_params


def test_hessp_method_tables_match():
    assert set(optimize_params.HESSP_METHODS) == set(dimswe_optimize.HESSP_METHODS)
    assert set(optimize_params.HESSP_REQUIRED_METHODS) == set(dimswe_optimize.HESSP_REQUIRED_METHODS)
    assert set(optimize_params.BOUNDED_METHODS) == set(dimswe_optimize.BOUNDED_METHODS)
    assert tuple(optimize_params.CHECKPOINT_MODES) == tuple(dimswe_optimize_common.CHECKPOINT_MODES)
    from dimswe import assembly as dimswe_assembly
    assert tuple(optimize_params.MASS_INVERSE_MODES) == tuple(dimswe_assembly.MASS_INVERSE_MODES)
    assert optimize_params.DEFAULT_OPTIMIZER["mass_inverse"] == "auto"
    # the workflow default null is passed through and resolved by dimswe (stages when supported)
    assert optimize_params.DEFAULT_OPTIMIZER["checkpoint"] is None


def test_workflow_validation_agrees_with_runtime_checks():
    # every method/bounds combination the workflow accepts for the coeffs target is also accepted
    # by the runtime check in optimize() (has_hessp is always true for the workflow's optimizer)
    for method in optimize_params.KNOWN_METHODS:
        if method in optimize_params.FULL_HESSIAN_METHODS:
            continue
        for use_bounds in (True, False):
            spec = {**optimize_params.DEFAULT_OPTIMIZER, "method": method, "use_bounds": use_bounds}
            try:
                optimize_params.validate_optimizer_spec(spec, "coeffs", {})
            except ValueError:
                continue
            dimswe_optimize.resolve_hessp_use(method, None, True, has_hessp=True, has_bounds=use_bounds)


def test_workflow_ic_params_bounds_agree_with_runtime_checks():
    """The same agreement for ic-params with bounded and unbounded parameters (§4a of
    TODO-thermal-sw-initial-conditions.md): when validation accepts a method, the runtime check does
    too, with has_bounds as the workflow decides it (target_has_bounds)."""
    bounded = optimize_params.normalize_parameter_specs(
        "ic-params", {"initial-conditions.subsaturation": {"initial": 0.01, "bounds": [0.0, 0.05]}})
    unbounded = optimize_params.normalize_parameter_specs("ic-params", {"initial-conditions.ox": {"initial": 0.1}})
    for method in optimize_params.KNOWN_METHODS:
        if method in optimize_params.FULL_HESSIAN_METHODS:
            continue
        for parameters in (bounded, unbounded):
            for use_bounds in (True, False):
                spec = {**optimize_params.DEFAULT_OPTIMIZER, "method": method, "use_bounds": use_bounds}
                try:
                    optimize_params.validate_optimizer_spec(spec, "ic-params", parameters)
                except ValueError:
                    continue
                has_bounds = optimize_params.target_has_bounds("ic-params", use_bounds, parameters)
                dimswe_optimize.resolve_hessp_use(method, None, True, has_hessp=True, has_bounds=has_bounds)
