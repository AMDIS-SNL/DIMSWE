"""Tests for what a loss compares: variables, given weights and the energy norm (workflows/losses.py).

- Checks, labels and the resulting quadratic form: pure Python.
- The assembled objective of a small H1 model against the energy norm written out (any Firedrake).

Taylor tests of gradients and Hessian-vector products with a coupled quadratic form are in test_optimize_gradients.py and
test_optimize_hvp.py, and an optimization with these losses in tests/integration/test_loss_options_workflow.py.
"""

import numpy as np
import pytest

from workflows.common import loss_label, validate_target_and_losses
from workflows.losses import check_loss_options, energy_form, loss_weighting

NAMES = ["v", "h", "S", "Qv", "Qc", "Qr"]
SIZES = {"v": 20.0, "h": 1.0, "S": 1.1, "Qv": 2.0, "Qc": 1.0e4, "Qr": 1.0e5}
TRAJECTORY = {"type": "trajectory", "obs_every": 5}


def quadratic_form(weights, couplings, names):
    """The matrix M of ½ δᵀ M δ for one value per variable."""
    matrix = np.diag([weights[name] for name in names])
    for (a, b), value in couplings.items():
        i, j = names.index(a), names.index(b)
        matrix[i, j] += value
        matrix[j, i] += value
    return matrix


def test_default_loss_is_unchanged():
    """Without options the weights are the normalized ones, or None without normalization."""
    assert loss_weighting(TRAJECTORY, NAMES, SIZES) == (SIZES, {})
    assert loss_weighting(TRAJECTORY, NAMES, None) == (None, {})
    assert loss_weighting({**TRAJECTORY, "weights": SIZES}, NAMES, None) == (SIZES, {})


@pytest.mark.parametrize("sizes, expected", [(SIZES, SIZES), (None, dict.fromkeys(NAMES, 1.0))])
def test_variables_that_do_not_count_get_weight_zero(sizes, expected):
    """variables keeps the weights of the listed ones."""
    weights, couplings = loss_weighting({**TRAJECTORY, "variables": ["Qv", "Qc", "Qr"]}, NAMES, sizes)
    assert weights == {name: expected[name] if name.startswith("Q") else 0.0 for name in NAMES} and couplings == {}


def test_given_weights_with_a_choice_of_variables():
    """Given weights replace the computed ones; what does not count gets 0."""
    loss = {**TRAJECTORY, "variables": ["h", "Qv"], "weights": {"h": 2, "Qv": 3}}
    check_loss_options(loss, NAMES)
    assert loss_weighting(loss, NAMES, SIZES)[0] == {"v": 0.0, "h": 2.0, "S": 0.0, "Qv": 3.0, "Qc": 0.0, "Qr": 0.0}


@pytest.mark.parametrize("casimir", [0.26, 0.5, 1.0, 3.0])
def test_energy_form_is_the_shifted_energy(casimir):
    """It equals |δv|² + δh² + δh δs + c δs² with δs = δS − δh, and is positive."""
    names = ["v", "h", "S"]
    matrix = quadratic_form(*energy_form(names, casimir), names)
    for v, h, S in np.random.default_rng(0).standard_normal((20, 3)):
        s = S - h
        assert np.array([v, h, S]) @ matrix @ np.array([v, h, S]) == pytest.approx(v ** 2 + h ** 2 + h * s + casimir * s ** 2)
    assert np.linalg.eigvalsh(matrix).min() > 0


def test_energy_form_at_the_limit():
    """At c = 1/4 the form is not positive any more, which is why the check asks for more."""
    names = ["m", "h", "S"]
    assert np.linalg.eigvalsh(quadratic_form(*energy_form(names, 0.25), names)).min() == pytest.approx(0.0, abs=1e-14)


def test_energy_norm_with_moisture():
    """Velocity, h and S are scaled as a whole; water keeps its own weights; unobserved water gets none."""
    weights, couplings = loss_weighting({**TRAJECTORY, "norm": "energy"}, NAMES, SIZES, energy_size=100.0)
    assert weights == {"v": 100.0, "h": 100.0, "S": 100.0, "Qv": 2.0, "Qc": 1.0e4, "Qr": 1.0e5}
    assert couplings == {("h", "S"): -50.0}
    weights, couplings = loss_weighting({**TRAJECTORY, "norm": "energy", "variables": ["v", "h", "S"]}, NAMES, None)
    assert weights == {"v": 1.0, "h": 1.0, "S": 1.0, "Qv": 0.0, "Qc": 0.0, "Qr": 0.0} and couplings == {("h", "S"): -0.5}


@pytest.mark.parametrize("options, match", [
    ({"norm": "H1"}, "L2 or energy"),
    ({"variables": []}, "list of different"),
    ({"variables": ["h", "h"]}, "list of different"),
    ({"variables": ["Eta"]}, "not in the state"),
    ({"weights": {"h": 1.0}}, "exactly the variables that count"),
    ({"variables": ["h"], "weights": {"h": 1.0, "S": 1.0}}, "exactly the variables that count"),
    ({"variables": ["h"], "weights": {"h": -1.0}}, "nonnegative"),
    ({"variables": ["h"], "weights": {"h": 0.0}}, "not all zero"),
    ({"weights": [1.0]}, "must map"),
    ({"norm": "energy", "weights": {"h": 1.0}}, "not both"),
    ({"casimir": 1.0}, "belongs to norm: energy"),
    ({"norm": "energy", "casimir": 0.25}, "casimir > 1/4"),
    ({"norm": "energy", "variables": ["Qv"]}, "needs velocity or momentum"),
])
def test_invalid_options(options, match):
    """Options that do not fit the state or each other are rejected when the jobs are planned."""
    with pytest.raises(ValueError, match=match):
        check_loss_options({**TRAJECTORY, **options}, NAMES)


def test_energy_norm_needs_the_buoyancy_form():
    """In entropy form there is no S. Models with unknown names are checked for consistency only."""
    with pytest.raises(ValueError, match="needs velocity or momentum, h and S"):
        check_loss_options({**TRAJECTORY, "norm": "energy"}, ["m", "h", "Eta", "Qv", "Qc", "Qr"])
    check_loss_options({**TRAJECTORY, "norm": "energy"}, ["m", "h", "S"])
    check_loss_options({**TRAJECTORY, "variables": ["anything"]}, None)


def test_labels_and_unknown_keys():
    """Losses that differ in what they compare get different labels; a misspelt key is an error."""
    losses = [TRAJECTORY, {**TRAJECTORY, "norm": "energy"}, {**TRAJECTORY, "weights": SIZES}, {**TRAJECTORY, "variables": ["Qv", "Qc"]},
              {**TRAJECTORY, "norm": "energy", "variables": ["v", "h", "S"]}]
    assert [loss_label(loss) for loss in losses] == ["trajectory-5", "trajectory-5-energy", "trajectory-5-weights",
                                                     "trajectory-5-qv-qc", "trajectory-5-energy-v-h-s"]
    assert loss_label({**losses[1], "label": "mine"}) == "mine"
    validate_target_and_losses("coeffs", losses, "per-run")
    with pytest.raises(ValueError, match="unknown loss keys .*'variable'"):
        validate_target_and_losses("coeffs", [{**TRAJECTORY, "variable": ["h"]}], "per-run")


def test_objective_is_the_energy_norm():
    """The assembled loss equals the energy norm written out, divided by that of the truth's deviation from its means."""
    pytest.importorskip("firedrake")
    from firedrake import Constant, assemble, inner

    from tests.gradient_helpers import build_model
    from workflows.losses import build_objective

    setup = build_model()
    model, dx, casimir = setup.model, setup.model.spaces.dx, 0.7
    schedule = {"block_steps": 2, "obs_steps": [1, 2]}
    objective = build_objective(model, schedule, [[setup.x0, setup.x0, setup.x0]], [[setup.t0]], normalize=True,
                                loss={"type": "trajectory", "obs_every": 1, "norm": "energy", "casimir": casimir})
    error, error_sub, error_split = model.get_x_var("error")
    test, _, test_split = model.get_x_var("test_function_stand_in")
    loss_form, _ = objective.build_forms(error, error_split, test, test_split, dx)

    def energy(v, h, S):
        """The norm as in the theory note, with s = S - h."""
        s = S - h
        return assemble((inner(v, v) + h ** 2 + h * s + casimir * s ** 2) * dx)

    area = assemble(Constant(1.0) * dx(model.mesh))
    truth = setup.x0_sub
    h, S = (truth[name] - Constant(assemble(truth[name] * dx) / area) for name in ("h", "S"))
    size = energy(truth["v"], h, S)
    assert size > 0
    rng = np.random.default_rng(3)
    for part in error.subfunctions:
        part.dat.data[:] = 1.0e-3 * rng.standard_normal(part.dat.data_ro.shape)
    expected = 0.5 * energy(*(error_sub[name] for name in ("v", "h", "S"))) / size / 2  # the mean of two observations
    assert expected > 0
    assert assemble(loss_form) == pytest.approx(expected, rel=1e-10)
