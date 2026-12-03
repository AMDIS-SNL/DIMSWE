"""Spike for TODO-jax-nn.md section 1: can a JaxOperator subclass carry DIMSWE's derivatives?

This module holds a minimal prototype of the pointwise JAX operator planned for
``dimswe/ml/pointwise_operator.py`` (TODO-jax-nn.md section 2) and checks the three assumptions the
plan rests on, on Firedrake main and UFL main (the learned components need them; see
``dimswe/ml/compat.py``). On older installs, such as Firedrake 2026.10.0 with UFL 2026.2, the
whole module is skipped with the reason.

1. A ``firedrake.ml.jax.ml_operator.JaxOperator`` subclass whose ``_ufl_expr_reconstruct_`` returns
   an ordinary UFL expression when UFL asks it for a derivative (``J_i(operands) * direction``,
   with ``J_i`` another operator of the same class) works with everything DIMSWE's time steppers
   do to forms: ``derivative``, ``expand_derivatives``, ``adjoint``, ``action``, ``replace``
   (with RK stage expressions of split mixed Functions), DIMSWE's ``directional_derivative``,
   tangent directions in the parameter vector, DIMSWE's scalar R coefficients in a mixed space,
   assembled Jacobian matrices, and second and third derivatives (HVPs).
2. Forms containing the operator assemble correctly through ``dimswe.assembly.PersistentAssembler``,
   and its persistent ``get_assembler`` strategy (not the plain-assemble fallback) is kept while the
   operand values change between calls.
3. Interpolating into a ``Quadrature`` element space and integrating with the matching measure is
   exact (to round-off): the default rule on triangles and quadrilaterals, and, for the
   lumped-mass discretization, a ``KMV`` quadrature space against DIMSWE's own GLL measure
   (``dimswe.meshes.gauss_lobatto_legendre_cube_rule``).
4. The gradient with respect to the parameter vector (the network weights) can be computed
   outside UFL, as a JAX vector-Jacobian product of the cotangent at the quadrature points.
   Firedrake does not support an Argument on a vector-valued Real space (also on main), so the
   weights cannot be differentiated with a trial function like DIMSWE's R coefficients.

Every check compares the operator against the same model written directly in UFL
(``scalar_model`` / ``vector_model`` against ``*_model_ufl``). Both are evaluated at the same
quadrature points, so the assembled values must agree to round-off.

The tests need Firedrake and JAX (``pip install jax``) and are skipped otherwise. Run them
serially, with ``-rfEs`` so that skips and failures are listed::

    pytest tests/unit/test_jax_operator_spike.py -v -rfEs

Record the outcome in TODO-jax-nn.md section 1. A failure in the item-1 tests means the
``_ufl_expr_reconstruct_`` approach does not work on the installed version, and the fallback
described there (explicit higher-derivative assembly methods) is needed.
"""

import functools
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("firedrake")

from dimswe.ml.compat import incompatibility_message, learned_components_problems  # noqa: E402

_PROBLEMS = learned_components_problems()
if _PROBLEMS:
    pytest.skip("learned components unsupported here: " + incompatibility_message(_PROBLEMS),
                allow_module_level=True)

import jax  # noqa: E402
# Firedrake works in double precision; JaxOperator warns without this.
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
from finat.ufl import FiniteElement, TensorElement, VectorElement  # noqa: E402
from firedrake import (  # noqa: E402
    Function, FunctionSpace, MixedFunctionSpace, SpatialCoordinate, TestFunction, TrialFunction,
    UnitSquareMesh, VectorFunctionSpace, action, adjoint, as_vector, assemble, cos, derivative,
    dot, dx, exp, inner, pi, replace, sin, split,
)
from firedrake.ml.jax.ml_operator import JaxOperator  # noqa: E402
from ufl.algorithms import expand_derivatives  # noqa: E402
from ufl.algorithms.analysis import extract_type  # noqa: E402
from ufl.core.external_operator import ExternalOperator  # noqa: E402

from dimswe.assembly import PersistentAssembler  # noqa: E402
from dimswe.meshes import gauss_lobatto_legendre_cube_rule  # noqa: E402
from dimswe.numpy_helpers import (  # noqa: E402
    create_flattened_numpy_arr_from_mixed_function, write_owned_values,
)
from dimswe.timestepping import directional_derivative  # noqa: E402

pytestmark = pytest.mark.jax

# Polynomial order of the finite element spaces, as spatial-discretization.order.
ORDER = 2
# Quadrature degree of the point space: the ThreeWayPhysics default, 2 * order + 2.
QUAD_DEGREE = 2 * ORDER + 2
# Default quadrature rule of that degree (what dx(degree=...) uses).
SCHEME = "default"
# Parameter vector of the test models (the "network weights").
THETA = np.array([0.7, -1.3, 0.4])
# Relative tolerance of all comparisons: both sides evaluate the same values at the same points.
RTOL = 1e-10


# ---------------------------------------------------------------------------------------------
# Prototype operator (to be moved to dimswe/ml/ in TODO-jax-nn.md section 2)
# ---------------------------------------------------------------------------------------------

_SPACE_CACHE = {}


def quadrature_space(mesh, degree, scheme, shape=()):
    """Return the Quadrature-element function space of the given value shape (cached).

    Its nodes are the points of the quadrature rule (degree, scheme) on each cell, so a Function in
    it holds pointwise values that a measure with the same rule integrates without any projection.

    Args:
        mesh: the Firedrake mesh.
        degree: quadrature degree.
        scheme: FInAT quadrature scheme name ("default", "canonical" or "KMV").
        shape: value shape, () for scalars, (n,) for vectors, (n, m, ...) for tensors.
    """
    key = (id(mesh), degree, scheme, tuple(shape))
    if key not in _SPACE_CACHE:
        element = FiniteElement("Quadrature", mesh.ufl_cell(), degree=degree, quad_scheme=scheme)
        if len(shape) == 1:
            element = VectorElement(element, dim=shape[0])
        elif len(shape) > 1:
            element = TensorElement(element, shape=tuple(shape))
        _SPACE_CACHE[key] = FunctionSpace(mesh, element)
    return _SPACE_CACHE[key]


def pointwise_operator(pointwise, mesh, degree, scheme, out_shape=()):
    """Return a two-stage constructor of SpikePointwiseJaxOperator, like firedrake's ml_operator.

    Args:
        pointwise: JAX function f(z, theta) of one point, with z the vector of scalar features and
            theta the parameter vector, returning an array of shape out_shape.
        mesh, degree, scheme: define the quadrature point space (see quadrature_space).
        out_shape: value shape of f.

    Returns:
        A callable taking the operands (*features, theta) and returning the operator.
    """
    out_shape = tuple(out_shape)
    operator_data = {
        # JaxOperator's model: f batched over the points (inputs_format 1, pointwise)
        'model': jax.jit(jax.vmap(pointwise, in_axes=(0, 0))),
        'inputs_format': 1,
        'pointwise': pointwise,
        'degree': degree,
        'scheme': scheme,
        'out_shape': out_shape,
    }
    space = quadrature_space(mesh, degree, scheme, out_shape)
    return functools.partial(SpikePointwiseJaxOperator, function_space=space,
                             operator_data=operator_data)


class SpikePointwiseJaxOperator(JaxOperator):
    """A JAX model evaluated pointwise at quadrature points, with symbolic UFL derivatives.

    Operands are (*features, theta): scalar UFL expressions of any kind (also RK stage expressions
    after replace()) and a parameter vector theta (an R-space Function or an expression such as
    split(coeff)[k]). The operator itself is never differentiated by Firedrake: when UFL asks for a
    derivative, _ufl_expr_reconstruct_ returns J_i(operands) * direction, where J_i is a new
    operator of this class whose model is the JAX Jacobian of f with respect to operand i. Only
    forward evaluation is ever assembled, so no Argument enters an operator and every derivative
    of any order is plain UFL.
    """

    def _ufl_expr_reconstruct_(self, *operands, function_space=None, derivatives=None,
                               argument_slots=None, operator_data=None, add_kwargs={}):
        """Reconstruct the operator, or return its derivative as a UFL expression.

        A reconstruction with unchanged derivatives (from replace() or derivative expansion of
        operands) goes to JaxOperator. One with a raised derivative index is UFL's chain rule
        (ufl/algorithms/apply_derivatives.py, ExternalOperator handler), which appends the
        direction DO_i(u)[v] of operand i to the argument slots; the derivative is returned as
        the contraction of the Jacobian operator J_i with that direction.
        """
        if derivatives is None or tuple(derivatives) == tuple(self.derivatives):
            return super()._ufl_expr_reconstruct_(
                *operands, function_space=function_space, derivatives=derivatives,
                argument_slots=argument_slots, operator_data=operator_data, add_kwargs=add_kwargs)
        increments = tuple(d - d0 for d, d0 in zip(derivatives, self.derivatives))
        if any(self.derivatives) or sorted(increments) != [0] * (len(increments) - 1) + [1]:
            raise NotImplementedError("expected one first derivative of an underived operator, got "
                                      + str(derivatives))
        i = increments.index(1)
        direction = argument_slots[-1]
        jacobian = self._jacobian_operator(operands, i)
        if operands[i].ufl_shape == ():
            # scalar feature: J_i has the output shape, scale by the scalar direction
            return jacobian * direction
        # parameter vector: J_theta has shape out_shape + (ntheta,), contract the last index
        return dot(jacobian, direction)

    def _jacobian_operator(self, operands, i):
        """Return the operator of df/d(operand i) at the given operands.

        For a scalar feature it has the output shape; for theta it has out_shape + theta's shape.
        """
        data = self.operator_data
        pointwise = data['pointwise']
        nfeatures = len(operands) - 1
        if i < nfeatures:
            def jacobian(z, theta):
                """Derivative of f with respect to feature i (forward mode: few inputs)."""
                return jax.jacfwd(pointwise, argnums=0)(z, theta)[..., i]
            shape = data['out_shape']
        else:
            def jacobian(z, theta):
                """Derivative of f with respect to the parameter vector."""
                return jax.jacfwd(pointwise, argnums=1)(z, theta)
            shape = data['out_shape'] + tuple(operands[-1].ufl_shape)
        mesh = self.function_space().mesh()
        return pointwise_operator(jacobian, mesh, data['degree'], data['scheme'], shape)(*operands)

    def point_inputs(self):
        """Return the model inputs at the quadrature points as numpy arrays (z, theta).

        Each feature expression and theta are interpolated into the point space (pointwise
        evaluation at the quadrature points), stacked to z of shape (npoints, nfeatures) and
        theta of shape (npoints, ntheta).
        """
        *features, theta = self.ufl_operands
        data = self.operator_data
        mesh = self.function_space().mesh()
        scalar_space = quadrature_space(mesh, data['degree'], data['scheme'])
        columns = []
        for feature in features:
            if feature.ufl_shape != ():
                raise NotImplementedError("the spike operator takes scalar features only")
            columns.append(Function(scalar_space).interpolate(feature).dat.data_ro.copy())
        z = np.stack(columns, axis=-1)
        theta_space = quadrature_space(mesh, data['degree'], data['scheme'], theta.ufl_shape)
        theta_values = Function(theta_space).interpolate(theta).dat.data_ro.copy()
        theta_values = theta_values.reshape(z.shape[0], -1)
        return z, theta_values

    def _forward(self):
        """Evaluate the model at every quadrature point and return it as a Function."""
        z, theta_values = self.point_inputs()
        y = self.model(jnp.asarray(z), jnp.asarray(theta_values))
        result = Function(self.function_space())
        write_owned_values(result.dat, np.asarray(y))
        return result


# ---------------------------------------------------------------------------------------------
# Test models: the same function in JAX (pointwise) and in UFL (reference)
# ---------------------------------------------------------------------------------------------

def scalar_model(z, th):
    """Smooth scalar test model of two features and three parameters (JAX, one point)."""
    return th[0] * z[0]**2 * z[1] + th[1] * jnp.sin(z[1]) + th[2] * z[0]


def scalar_model_ufl(f, th):
    """scalar_model written in UFL."""
    return th[0] * f[0]**2 * f[1] + th[1] * sin(f[1]) + th[2] * f[0]


def vector_model(z, th):
    """Smooth 2-vector test model, like the (dE/dh, dE/dS) operator of a learned energy."""
    return jnp.stack([scalar_model(z, th), th[0] * z[0] * jnp.exp(-z[1])])


def vector_model_ufl(f, th):
    """vector_model written in UFL."""
    return as_vector([scalar_model_ufl(f, th), th[0] * f[0] * exp(-f[1])])


MODELS = {
    'scalar': (scalar_model, scalar_model_ufl, ()),
    'vector': (vector_model, vector_model_ufl, (2,)),
}


# ---------------------------------------------------------------------------------------------
# Helpers and fixtures
# ---------------------------------------------------------------------------------------------

def values(tensor):
    """Return the owned values of an assembled (co)function, matrix or number as a numpy array."""
    if hasattr(tensor, 'petscmat'):
        return tensor.petscmat.convert('dense').getDenseArray().copy()
    if hasattr(tensor, 'dat'):
        return create_flattened_numpy_arr_from_mixed_function(tensor).copy()
    return np.atleast_1d(np.asarray(tensor, dtype=float))


def assert_same(form, reference):
    """Assemble form and reference and check that they agree to round-off."""
    a = values(assemble(form))
    b = values(assemble(reference))
    assert a.shape == b.shape
    scale = max(np.max(np.abs(b), initial=0.0), 1.0)
    assert np.allclose(a, b, rtol=RTOL, atol=RTOL * scale), np.max(np.abs(a - b)) / scale


def build_operator(s, kind, features, theta, degree=QUAD_DEGREE, scheme=SCHEME):
    """Return (operator, UFL reference expression) of the test model `kind` on these operands."""
    model, model_ufl, out_shape = MODELS[kind]
    N = pointwise_operator(model, s.mesh, degree, scheme, out_shape)(*features, theta)
    return N, model_ufl(features, theta)


def residual_forms(s, kind, features=None, theta=None, measure=None):
    """Return the 1-forms inner(N, v) dx_q and inner(reference, v) dx_q, as an RK rhs would hold them."""
    features = (s.u + 1.0, s.u * s.w) if features is None else features
    theta = s.theta if theta is None else theta
    N, reference = build_operator(s, kind, features, theta)
    v = TestFunction(s.V if kind == 'scalar' else s.V2)
    measure = s.dxq if measure is None else measure
    return inner(N, v) * measure, inner(reference, v) * measure


@pytest.fixture(params=[False, True], ids=['triangles', 'quads'])
def s(request):
    """Small mesh with smooth fields u, w, directions, an adjoint-like mu, and theta in R^3."""
    quadrilateral = request.param
    mesh = UnitSquareMesh(3, 3, quadrilateral=quadrilateral)
    V = FunctionSpace(mesh, "CG", ORDER)
    V2 = VectorFunctionSpace(mesh, "CG", ORDER)
    x, y = SpatialCoordinate(mesh)
    u = Function(V).interpolate(1.0 + 0.3 * sin(2 * pi * x) * cos(pi * y))
    w = Function(V).interpolate(0.5 + 0.2 * x * y)
    du = Function(V).interpolate(cos(pi * x) * y)
    du2 = Function(V).interpolate(x - 0.5 * y**2)
    du3 = Function(V).interpolate(sin(pi * y) + x)
    mu = Function(V).interpolate(1.0 + x**2 - y)
    mu2 = Function(V2).interpolate(as_vector([x * y, 1.0 - x]))
    R = VectorFunctionSpace(mesh, "R", 0, dim=len(THETA))
    theta = Function(R)
    write_owned_values(theta.dat, THETA)
    dtheta = Function(R)
    write_owned_values(dtheta.dat, np.array([0.3, 0.5, -0.2]))
    return SimpleNamespace(mesh=mesh, quadrilateral=quadrilateral, V=V, V2=V2, u=u, w=w,
                           du=du, du2=du2, du3=du3, mu=mu, mu2=mu2, R=R, theta=theta,
                           dtheta=dtheta, dxq=dx(degree=QUAD_DEGREE, scheme=SCHEME))


def adjoint_direction(s, kind):
    """Function in the test space of residual_forms(kind), for adjoint actions (DIMSWE's mu)."""
    return s.mu if kind == 'scalar' else s.mu2


# ---------------------------------------------------------------------------------------------
# Item 1: forms, derivatives, adjoints and replace()
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("kind", MODELS)
def test_forward_matches_ufl(s, kind):
    """The assembled residual equals the same model written in UFL."""
    F, F_ref = residual_forms(s, kind)
    assert_same(F, F_ref)


def test_energy_zero_form(s):
    """A 0-form (an energy integral) of the operator, and its first variation."""
    N, reference = build_operator(s, 'scalar', (s.u + 1.0, s.u * s.w), s.theta)
    assert_same(N * s.dxq, reference * s.dxq)
    assert_same(derivative(N * s.dxq, s.u, TestFunction(s.V)),
                derivative(reference * s.dxq, s.u, TestFunction(s.V)))


@pytest.mark.parametrize("kind", MODELS)
def test_derivative_is_plain_ufl(s, kind):
    """After expansion, every operator in a derivative form is an underived forward operator.

    This is the load-bearing assumption: UFL's chain rule goes through _ufl_expr_reconstruct_,
    so no Argument and no derivative multi-index ever reaches Firedrake's external-operator
    assembly.
    """
    F, _ = residual_forms(s, kind)
    for form in (derivative(F, s.u), derivative(F, s.theta, s.dtheta),
                 derivative(derivative(F, s.u, s.du), s.u)):
        expanded = expand_derivatives(form)
        operators = extract_type(expanded, ExternalOperator)
        assert operators, "the derivative should still contain (Jacobian) operators"
        for operator in operators:
            assert isinstance(operator, SpikePointwiseJaxOperator)
            assert not any(operator.derivatives)
            assert len(operator.argument_slots()) == 1


@pytest.mark.parametrize("kind", MODELS)
def test_tangent_action(s, kind):
    """Tangent-linear directional derivative, also through DIMSWE's directional_derivative."""
    F, F_ref = residual_forms(s, kind)
    assert_same(derivative(F, s.u, s.du), derivative(F_ref, s.u, s.du))
    assert_same(directional_derivative(F, [(s.u, s.du), (s.theta, s.dtheta)]),
                directional_derivative(F_ref, [(s.u, s.du), (s.theta, s.dtheta)]))


@pytest.mark.parametrize("kind", MODELS)
def test_jacobian_matrix(s, kind):
    """Assembled Jacobian matrix (as implicit steppers and solver setup need): sparse UFL, not dense."""
    F, F_ref = residual_forms(s, kind)
    assert_same(derivative(F, s.u, TrialFunction(s.V)), derivative(F_ref, s.u, TrialFunction(s.V)))


@pytest.mark.parametrize("kind", MODELS)
def test_adjoint_action(s, kind):
    """DIMSWE's adjoint pattern action(adjoint(derivative(rhs, x, trial)), mu)."""
    F, F_ref = residual_forms(s, kind)
    mu = adjoint_direction(s, kind)
    trial = TrialFunction(s.V)
    assert_same(action(adjoint(derivative(F, s.u, trial)), mu),
                action(adjoint(derivative(F_ref, s.u, trial)), mu))


@pytest.mark.parametrize("kind", MODELS)
def test_theta_tangent(s, kind):
    """Directional derivative in the parameter vector (tangent-linear in the network weights)."""
    F, F_ref = residual_forms(s, kind)
    assert_same(derivative(F, s.theta, s.dtheta), derivative(F_ref, s.theta, s.dtheta))


def theta_gradient(scalar_form, operator):
    """Return d(scalar_form)/d(theta) by a JAX vector-Jacobian product (spike item 4).

    The operator is replaced by a Function holding its values, the cotangent dJ/dN at the
    quadrature points is assembled as a Cofunction on the point space, and JAX pulls it back
    through the model to the parameters: dJ/dtheta = sum_p c_p . df/dtheta(z_p, theta). No
    Argument on the parameter space is needed, and no npoints x ntheta Jacobian is stored.
    """
    outputs = Function(operator.function_space()).assign(assemble(operator))
    cotangent = assemble(derivative(replace(scalar_form, {operator: outputs}), outputs))
    z, theta_values = operator.point_inputs()
    c = np.asarray(cotangent.dat.data_ro).reshape((z.shape[0],) + operator.ufl_shape)
    pointwise = jax.vmap(operator.operator_data['pointwise'], in_axes=(0, 0))
    _, pullback = jax.vjp(lambda th: pointwise(jnp.asarray(z), th), jnp.asarray(theta_values))
    (per_point,) = pullback(jnp.asarray(c))
    return np.asarray(per_point).sum(axis=0)


@pytest.mark.parametrize("kind", MODELS)
def test_theta_gradient_by_vjp(s, kind):
    """The adjoint-weighted residual's gradient in theta, as DIMSWE's gradient step needs it.

    J = <mu, F(u, theta)>, with mu an adjoint-like Function. The reference is the UFL derivative
    of the same model written in UFL, in each unit direction of theta (Function directions).
    """
    features = (s.u + 1.0, s.u * s.w)
    N, reference = build_operator(s, kind, features, s.theta)
    mu = adjoint_direction(s, kind)
    J, J_ref = inner(N, mu) * s.dxq, inner(reference, mu) * s.dxq
    got = theta_gradient(J, N)
    expected = []
    for k in range(len(THETA)):
        unit = Function(s.R)
        write_owned_values(unit.dat, np.eye(len(THETA))[k])
        expected.append(assemble(derivative(J_ref, s.theta, unit)))
    expected = np.array(expected, dtype=float)
    assert np.allclose(got, expected, rtol=RTOL, atol=RTOL * max(np.max(np.abs(expected)), 1.0))


def test_scalar_coefficients_in_mixed_space(s):
    """DIMSWE's scalar R coefficients (split of a mixed R space) inside the operator's features.

    This is how coefficients such as gamma_r or L enter a learned physics term. Their gradient
    uses DIMSWE's existing path, action(adjoint(derivative(rhs, coeff, trial)), mu).
    """
    W = MixedFunctionSpace([FunctionSpace(s.mesh, "R", 0), FunctionSpace(s.mesh, "R", 0)])
    coeff = Function(W)
    write_owned_values(coeff.subfunctions[0].dat, 2.0)
    write_owned_values(coeff.subfunctions[1].dat, 0.3)
    scale, offset = split(coeff)
    features = (scale * (s.u + 1.0), offset + s.u * s.w)
    F, F_ref = residual_forms(s, 'scalar', features=features)
    assert_same(F, F_ref)
    trial = TrialFunction(W)
    assert_same(action(adjoint(derivative(F, coeff, trial)), s.mu),
                action(adjoint(derivative(F_ref, coeff, trial)), s.mu))


@pytest.mark.parametrize("kind", MODELS)
def test_second_derivatives(s, kind):
    """Second derivatives (tangent of the adjoint, needed by the HVPs), state and parameters."""
    F, F_ref = residual_forms(s, kind)
    assert_same(derivative(derivative(F, s.u, s.du), s.u, s.du2),
                derivative(derivative(F_ref, s.u, s.du), s.u, s.du2))
    assert_same(derivative(derivative(F, s.u, s.du), s.theta, s.dtheta),
                derivative(derivative(F_ref, s.u, s.du), s.theta, s.dtheta))
    mu = adjoint_direction(s, kind)
    trial = TrialFunction(s.V)
    # second-order adjoint pattern: directional derivative of the adjoint action
    adjoint_form = action(adjoint(derivative(F, s.u, trial)), mu)
    adjoint_ref = action(adjoint(derivative(F_ref, s.u, trial)), mu)
    assert_same(directional_derivative(adjoint_form, [(s.u, s.du), (s.theta, s.dtheta)]),
                directional_derivative(adjoint_ref, [(s.u, s.du), (s.theta, s.dtheta)]))


def test_third_derivative(s):
    """Third derivative, which an HVP needs for a learned Hamiltonian (dH/dx is a network derivative)."""
    F, F_ref = residual_forms(s, 'scalar')
    form = derivative(derivative(derivative(F, s.u, s.du), s.u, s.du2), s.u, s.du3)
    reference = derivative(derivative(derivative(F_ref, s.u, s.du), s.u, s.du2), s.u, s.du3)
    assert_same(form, reference)


def test_replace_with_rk_stage_expressions(s):
    """replace() of split mixed-state components by RK stage expressions, then stage derivatives.

    Mirrors GeneralRK.build_stage_substitutions: x -> xk + dt * a * K, with features built from
    split(xk). Also differentiates the replaced form with respect to the stage variable K, as the
    adjoint steps do.
    """
    W = s.V * s.V
    xk = Function(W)
    xk.subfunctions[0].assign(s.u)
    xk.subfunctions[1].assign(s.w)
    K = Function(W)
    K.subfunctions[0].assign(s.du)
    K.subfunctions[1].assign(s.du2)
    xs, ks = split(xk), split(K)
    features = (xs[0] + 1.0, xs[0] * xs[1])
    F, F_ref = residual_forms(s, 'scalar', features=features)
    dt_a = 0.25
    mapping = {xs[0]: xs[0] + dt_a * ks[0], xs[1]: xs[1] + dt_a * ks[1]}
    F_stage, F_stage_ref = replace(F, mapping), replace(F_ref, mapping)
    assert_same(F_stage, F_stage_ref)
    dK = Function(W)
    dK.subfunctions[0].assign(s.du3)
    dK.subfunctions[1].assign(s.du)
    assert_same(derivative(F_stage, K, dK), derivative(F_stage_ref, K, dK))
    trial = TrialFunction(W)
    assert_same(action(adjoint(derivative(F_stage, K, trial)), s.mu),
                action(adjoint(derivative(F_stage_ref, K, trial)), s.mu))


# ---------------------------------------------------------------------------------------------
# Item 2: persistent assembly
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("which", ["residual", "adjoint_action"])
def test_persistent_assembler(s, which):
    """PersistentAssembler sees changing operand values and keeps its get_assembler strategy.

    Firedrake main's get_assembler sends forms with base-form operators to BaseFormAssembler,
    which should evaluate the operator on every call. The loop runs past the validated calls
    (validate_calls=2) so that the unchecked persistent path is compared too.
    """
    F, F_ref = residual_forms(s, 'scalar')
    if which == "adjoint_action":
        trial = TrialFunction(s.V)
        F = action(adjoint(derivative(F, s.u, trial)), s.mu)
        F_ref = action(adjoint(derivative(F_ref, s.u, trial)), s.mu)
    assembler = PersistentAssembler(F)
    x, y = SpatialCoordinate(s.mesh)
    for k in range(5):
        s.u.interpolate(1.0 + 0.1 * (k + 1) * sin(2 * pi * x) * cos(pi * y))
        write_owned_values(s.theta.dat, THETA * (1.0 + 0.1 * k))
        got = assembler.assemble_flat().copy()
        expected = values(assemble(F_ref))
        scale = max(np.max(np.abs(expected), initial=0.0), 1.0)
        assert np.allclose(got, expected, rtol=RTOL, atol=RTOL * scale), (k, assembler.strategy)
    assert assembler.strategy == "get_assembler", assembler.strategy


# ---------------------------------------------------------------------------------------------
# Item 3: point spaces and measures
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("degree", [ORDER, QUAD_DEGREE])
@pytest.mark.parametrize("explicit_scheme", [False, True], ids=['dx(degree)', 'dx(degree,scheme)'])
def test_default_point_space_is_exact(s, degree, explicit_scheme):
    """Interpolating into a default Quadrature space and integrating with the same rule is exact.

    dx(degree=q) alone (as ThreeWayPhysics.get_physics_measure builds it) must select the same
    points as the Quadrature element of degree q with the default scheme.
    """
    x, y = SpatialCoordinate(s.mesh)
    expr = exp(x) * sin(3 * y) + s.u**3
    measure = dx(degree=degree, scheme=SCHEME) if explicit_scheme else dx(degree=degree)
    point_value = Function(quadrature_space(s.mesh, degree, SCHEME)).interpolate(expr)
    v = TestFunction(s.V)
    assert_same(point_value * measure, expr * measure)
    assert_same(inner(point_value, v) * measure, inner(expr, v) * measure)


def test_gll_point_space_matches_dimswe_lumped_measure():
    """Lumped mass (family Q, GLL): a KMV Quadrature space of degree `order` against DIMSWE's dx.

    FInAT's KMV scheme on a quadrilateral is the tensor-product GLL rule with order + 1 points
    per direction, the rule DIMSWE builds with gauss_lobatto_legendre_cube_rule. Checks plain
    integration, the network operator (forward and a derivative) on DIMSWE's measure, and that
    dx(scheme='KMV', degree=order) is the same rule.
    """
    mesh = UnitSquareMesh(3, 3, quadrilateral=True)
    V = FunctionSpace(mesh, "Q", ORDER)
    x, y = SpatialCoordinate(mesh)
    u = Function(V).interpolate(1.0 + 0.3 * sin(2 * pi * x) * cos(pi * y))
    du = Function(V).interpolate(cos(pi * x) * y)
    R = VectorFunctionSpace(mesh, "R", 0, dim=len(THETA))
    theta = Function(R)
    write_owned_values(theta.dat, THETA)
    v = TestFunction(V)
    dimswe_dx = dx(scheme=gauss_lobatto_legendre_cube_rule(dimension=2, degree=ORDER))
    kmv_dx = dx(scheme="KMV", degree=ORDER)

    expr = exp(x) * sin(3 * y) + u**3
    point_value = Function(quadrature_space(mesh, ORDER, "KMV")).interpolate(expr)
    for measure in (dimswe_dx, kmv_dx):
        assert_same(inner(point_value, v) * measure, inner(expr, v) * measure)
    # the two measures are the same rule
    assert_same(inner(expr, v) * kmv_dx, inner(expr, v) * dimswe_dx)

    features = (u + 1.0, u * u)
    N = pointwise_operator(scalar_model, mesh, ORDER, "KMV")(*features, theta)
    reference = scalar_model_ufl(features, theta)
    F, F_ref = inner(N, v) * dimswe_dx, inner(reference, v) * dimswe_dx
    assert_same(F, F_ref)
    assert_same(derivative(F, u, du), derivative(F_ref, u, du))
