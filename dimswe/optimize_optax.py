"""optax optimizer backend: JAX first-order methods and L-BFGS on a ``ReducedProblem`` (serial).

optax (and JAX) are optional: this module imports without them, and running it raises an
ImportError that names the ``optax`` extra. The import turns on ``jax_enable_x64``, so the
optimizer state is float64 like the rest of DIMSWE (TODO-optimization-backends.md section 7).

Reached through ``run_minimize(problem, backend='optax', ...)``, or a driver's
``optimize(..., backend='optax')``. Methods (``OPTAX_METHODS``):

- ``adam`` (default), ``adamw``, ``rmsprop``, ``sgd``: first-order methods, with bounds handled
  by projecting onto the box after every step; the result is the **best** iterate seen;
- ``lbfgs``: optax's L-BFGS with its zoom line search, unbounded; the objective is wrapped as a
  JAX function (``jax_objective``) so the line search can evaluate it.

The optimization vector z is the reduced, scaled vector (x / scale on free entries), so learning
rates are in those variables. It is presented to optax as a dict keyed by segment name (see
``ReducedProblem.segments``), so ``backend_options['partition']`` can give each kind of parameter
(``coeffs``, ``weights``, ``ic``, ``ic-params``) or each named segment its own transform.

backend_options:

- ``kwargs``: keyword arguments of the method (``learning_rate`` defaults to 1e-3 for the
  first-order methods; ``memory_size`` to 10 for lbfgs);
- ``schedule``: ``{'name': <optax.schedules function>, 'kwargs': {...}}``, used as the learning rate;
- ``partition``: ``{label: {'method': ..., 'kwargs': ..., 'schedule': ...}}``; a segment's label is
  its name if listed, else its kind if listed, else it uses the main method;
- ``clip_norm``: clip the gradient to this global norm before the method;
- ``patience``: iterations without a relative improvement of ``ftol`` before stopping (default 20
  for first-order methods, 1 for lbfgs).

Stopping: ``gtol`` on the 2-norm of the projected gradient, ``ftol`` through ``stalled`` with
``patience`` (first-order methods are not monotone), ``xtol`` on the step 2-norm (zero steps at
the start, such as SOAP's first, do not count), and ``maxiter`` updates. ``ftol <= 0`` (or None)
turns the ftol test off: with ftol 0, ``stalled`` would stop an oscillating run whenever
``patience`` iterations pass without a new best value, which is not what "no ftol" means.
"""
import numpy as np
import scipy as sp

from .optimize_common import (IterationReporter, MethodTable, finish_result, ftol_reached, projected_gradient_norm,
                              resolve_hessp_use, stalled)

FIRST_ORDER_METHODS = ('adam', 'adamw', 'rmsprop', 'sgd')

# optax's capabilities for the shared validation (TODO-optimization-backends.md section 7.5)
OPTAX_METHODS = MethodTable(
    backend='optax',
    known=FIRST_ORDER_METHODS + ('lbfgs',),
    hessp=(),
    hessp_required=(),
    bounded=FIRST_ORDER_METHODS,
    gradient_required=FIRST_ORDER_METHODS + ('lbfgs',),
    # lbfgs has no bound handling, so bounds with it are an error
    strict_bounds=True,
    # optax keeps the whole vector on every rank
    distributed=False,
    gtol_norm='l2',
    default_unbounded='adam',
    default_bounded='adam',
    case='lower',
    bounds_hint=('use a first-order method (adam, adamw, rmsprop, sgd: projected onto the bounds), SciPy L-BFGS-B '
                 'or TAO blmvm, or optimize without bounds (use_bounds=False)'),
)

OPTAX_OPTION_KEYS = ('kwargs', 'schedule', 'partition', 'clip_norm', 'patience')
DEFAULT_LEARNING_RATE = 1e-3
DEFAULT_PATIENCE = {'lbfgs': 1}
DEFAULT_FIRST_ORDER_PATIENCE = 20


def import_optax():
    """Import jax (with float64 enabled) and optax; return (jax, jnp, optax).

    Raises ImportError naming the optax extra when either is missing. x64 is process-global and
    is turned on before any array is created, as dimswe.ml.jax_setup does for the learned
    components; unlike that module, this works on the Firedrake release too.
    """
    try:
        import jax
        jax.config.update('jax_enable_x64', True)
        import jax.numpy as jnp
        import optax
    except ImportError as exc:
        raise ImportError("the optax optimizer backend needs jax and optax: pip install 'dimswe[optax]' "
                          "(or pip install optax); " + str(exc)) from exc
    return jax, jnp, optax


def require_dependencies():
    """Raise ImportError (naming the optax extra) if jax or optax cannot be imported."""
    import_optax()


def jax_objective(problem):
    """Return the problem's objective as a differentiable JAX function of the reduced vector z.

    optax's L-BFGS line search evaluates a value_fn that jax.value_and_grad can differentiate
    (section 7.4). The Firedrake objective is numpy code, so the primal is a jax.pure_callback to
    problem.fun and the VJP a callback to problem.jac times the cotangent. The problem memoizes
    its last point, so a callback repeated at the same point costs nothing; the objective is
    deterministic in z, so it qualifies as pure.
    """
    jax, jnp, _ = import_optax()

    @jax.custom_vjp
    def objective(z):
        return jax.pure_callback(lambda zz: np.float64(problem.fun(np.asarray(zz))),
                                 jax.ShapeDtypeStruct((), jnp.float64), z)

    def forward(z):
        return objective(z), z

    def backward(z, cotangent):
        gradient = jax.pure_callback(lambda zz: np.asarray(problem.jac(np.asarray(zz)), dtype=np.float64),
                                     jax.ShapeDtypeStruct(z.shape, jnp.float64), z)
        return (cotangent * gradient,)

    objective.defvjp(forward, backward)
    return objective


class SegmentTree:
    """Convert the reduced vector z to and from a dict of float64 arrays keyed by segment name.

    Segments without free entries are left out. Labels for optax.partition come from
    labels(partition): a segment's name if it is a partition key, else its kind if that is, else
    '__default__' (the main method).
    """

    def __init__(self, problem):
        """Read the segments' slices of z from the problem."""
        slices = problem.segment_slices()
        self.size = problem.z0.size
        self.slices = {seg.name: slices[seg.name] for seg in problem.segments
                       if slices[seg.name].stop > slices[seg.name].start}
        self.kinds = {seg.name: seg.kind for seg in problem.segments if seg.name in self.slices}

    def to_tree(self, jnp, z):
        """Return {segment name: jnp float64 array} for the reduced vector z."""
        z = np.asarray(z, dtype=np.float64)
        return {name: jnp.asarray(z[sl]) for name, sl in self.slices.items()}

    def from_tree(self, tree):
        """Return the reduced vector z held by a tree of to_tree's form."""
        z = np.empty(self.size)
        for name, sl in self.slices.items():
            z[sl] = np.asarray(tree[name], dtype=np.float64)
        return z

    def labels(self, partition):
        """Return {segment name: partition label} (see the class docstring)."""
        return {name: name if name in partition else self.kinds[name] if self.kinds[name] in partition
                else '__default__' for name in self.slices}


def make_transform(optax, method, kwargs=None, schedule=None):
    """Return the optax GradientTransformation of a first-order method.

    kwargs are the method's keyword arguments; learning_rate defaults to DEFAULT_LEARNING_RATE.
    schedule {'name', 'kwargs'} names a function of optax.schedules whose result replaces the
    learning rate.
    """
    if method not in FIRST_ORDER_METHODS:
        raise ValueError('unknown optax first-order method ' + repr(method) + '; choose one of '
                         + ', '.join(FIRST_ORDER_METHODS))
    kwargs = dict(kwargs or {})
    kwargs.setdefault('learning_rate', DEFAULT_LEARNING_RATE)
    if schedule:
        name = schedule.get('name')
        if not hasattr(optax.schedules, str(name)):
            raise ValueError('unknown optax schedule ' + repr(name))
        kwargs['learning_rate'] = getattr(optax.schedules, name)(**(schedule.get('kwargs') or {}))
    return getattr(optax, method)(**kwargs)


def build_first_order(optax, method, options, tree):
    """Return the optax transformation for a first-order run: partition, method and clipping.

    Without options['partition'] it is the method itself; with it, optax.partition applies each
    label's transform to its segments, and segments without a label get the main method.
    clip_by_global_norm(options['clip_norm']) is chained in front when set.
    """
    main = make_transform(optax, method, options.get('kwargs'), options.get('schedule'))
    partition = options.get('partition') or {}
    if partition:
        transforms = {'__default__': main}
        for label, spec in partition.items():
            spec = dict(spec or {})
            unknown = sorted(set(spec) - {'method', 'kwargs', 'schedule'})
            if unknown:
                raise ValueError('unknown keys ' + str(unknown) + ' in optax partition entry ' + repr(label))
            transforms[label] = make_transform(optax, spec.get('method', method), spec.get('kwargs'),
                                               spec.get('schedule'))
        transform = optax.partition(transforms, tree.labels(partition))
    else:
        transform = main
    if options.get('clip_norm') is not None:
        transform = optax.chain(optax.clip_by_global_norm(float(options['clip_norm'])), transform)
    return transform


def check_options(method, backend_options):
    """Validate backend_options for method; return them as a dict."""
    options = dict(backend_options or {})
    unknown = sorted(set(options) - set(OPTAX_OPTION_KEYS))
    if unknown:
        raise ValueError('unknown optax backend_options ' + str(unknown) + '; allowed: ' + ', '.join(OPTAX_OPTION_KEYS))
    if method == 'lbfgs':
        for key in ('partition', 'schedule', 'clip_norm'):
            if options.get(key):
                raise ValueError('optax lbfgs does not take backend_options[' + repr(key) + ']')
    return options


def run_optax_minimize(problem, method='adam', use_jacobian=True, gtol=1e-5, ftol=1e-5, maxiter=200000,
                       callback=None, return_result=False, verbose=True, use_hessp=None, use_bounds=True,
                       xtol=None, backend_options=None):
    """Minimize a ReducedProblem with an optax method; return x_full or (x_full, OptimizeResult).

    The signature is the one shared by every backend (see run_minimize); see the module docstring
    for the methods, backend_options and stopping rules. Each iteration costs one objective and
    one gradient evaluation (lbfgs adds its line-search evaluations). callback(iteration, x_full,
    f, gnorm) is called at every evaluated iterate, from iteration 0.

    The OptimizeResult has x (reduced; the best iterate for first-order methods, the last for
    lbfgs), fun, nit (updates made), success, status (0 converged, 1 iteration limit), message
    (the stop reason), optax_method, and for first-order methods x_last and fun_last (the last
    iterate) and best_iteration, plus the counters of finish_result (hessp_used is False: optax
    uses no Hessian-vector products).
    """
    jax, jnp, optax = import_optax()
    name = OPTAX_METHODS.normalize(method)
    if name not in OPTAX_METHODS.known:
        raise ValueError('unknown optax method ' + repr(method) + '; choose one of ' + ', '.join(OPTAX_METHODS.known))
    bounds = problem.reduced_bounds() if use_bounds else None
    resolve_hessp_use(name, use_hessp, use_jacobian, problem.has_hessp(), bounds is not None, table=OPTAX_METHODS)
    options = check_options(name, backend_options)
    patience = int(options.get('patience', DEFAULT_PATIENCE.get(name, DEFAULT_FIRST_ORDER_PATIENCE)))
    reporter = IterationReporter(problem, callback)
    if name == 'lbfgs':
        outcome = _run_lbfgs(jax, jnp, optax, problem, options, gtol, ftol, maxiter, xtol, patience, reporter)
    else:
        outcome = _run_first_order(jnp, optax, problem, name, options, bounds, gtol, ftol, maxiter, xtol, patience,
                                   reporter)
    z, value, nit, reason, extra = outcome
    converged = reason != 'maxiter'
    messages = {'gtol': 'projected gradient norm <= gtol', 'ftol': 'no relative improvement > ftol within patience',
                'xtol': 'step norm <= xtol', 'maxiter': 'iteration limit reached'}
    res = sp.optimize.OptimizeResult(x=z, fun=float(value), nit=int(nit), success=converged,
                                     status=0 if converged else 1, message=messages[reason], optax_method=name,
                                     **extra)
    finish_result(res, problem, 'optax', False, verbose, use_jacobian=use_jacobian)
    x_opt = problem.to_full(z)
    if return_result:
        return x_opt, res
    return x_opt


def _run_first_order(jnp, optax, problem, method, options, bounds, gtol, ftol, maxiter, xtol, patience, reporter):
    """Projected first-order loop (section 7.3); returns (best z, best f, nit, reason, extra fields)."""
    tree = SegmentTree(problem)
    transform = build_first_order(optax, method, options, tree)
    lb, ub = bounds if bounds is not None else (None, None)

    def project(z):
        # projection onto the box after every step (projected gradient method)
        return z if bounds is None else np.clip(z, lb, ub)

    z = project(np.array(problem.z0, dtype=float))
    state = transform.init(tree.to_tree(jnp, z))
    history = []
    best_value, best_z, best_iteration = np.inf, z.copy(), 0
    moved = False
    step = None
    reason = 'maxiter'
    k = 0
    while True:
        value = problem.fun(z)
        gradient = problem.jac(z)
        reporter.report(k, z, value)
        history.append(value)
        if value < best_value:
            best_value, best_z, best_iteration = value, z.copy(), k
        if projected_gradient_norm(z, gradient, lb, ub, vector_norm=problem.global_norm) <= gtol:
            reason = 'gtol'
            break
        if k > 0 and ftol and ftol > 0 and stalled(history, ftol, patience):
            reason = 'ftol'
            break
        # zero steps at the start (for example SOAP's first update) do not count for xtol
        if xtol is not None and moved and step <= xtol:
            reason = 'xtol'
            break
        if k >= maxiter:
            break
        updates, state = transform.update(tree.to_tree(jnp, gradient), state, tree.to_tree(jnp, z))
        z_new = project(tree.from_tree(optax.apply_updates(tree.to_tree(jnp, z), updates)))
        step = float(problem.global_norm(z_new - z))
        moved = moved or step > 0.0
        z = z_new
        k += 1
    extra = {'x_last': z.copy(), 'fun_last': float(history[-1]), 'best_iteration': int(best_iteration)}
    return best_z, best_value, k, reason, extra


def _run_lbfgs(jax, jnp, optax, problem, options, gtol, ftol, maxiter, xtol, patience, reporter):
    """optax L-BFGS loop with the zoom line search (section 7.4); returns (z, f, nit, reason, {})."""
    kwargs = dict(options.get('kwargs') or {})
    kwargs.setdefault('memory_size', 10)
    transform = optax.lbfgs(**kwargs)
    objective = jax_objective(problem)
    value_and_grad = optax.value_and_grad_from_state(objective)
    params = jnp.asarray(np.array(problem.z0, dtype=np.float64))
    state = transform.init(params)
    history = []
    step = None
    reason = 'maxiter'
    k = 0
    while True:
        # value and gradient come from the line search's state when it already has them
        jax_value, gradient = value_and_grad(params, state=state)
        z = np.asarray(params, dtype=np.float64)
        value = float(jax_value)
        reporter.report(k, z, value)
        history.append(value)
        if problem.global_norm(np.asarray(gradient)) <= gtol:
            reason = 'gtol'
            break
        if k > 0 and ftol and ftol > 0 and (stalled(history, ftol, patience) if patience > 1
                                            else ftol_reached(history[-2], value, ftol)):
            reason = 'ftol'
            break
        if xtol is not None and step is not None and 0.0 < step <= xtol:
            reason = 'xtol'
            break
        if k >= maxiter:
            break
        updates, state = transform.update(gradient, state, params, value=jax_value, grad=gradient,
                                          value_fn=objective)
        new_params = optax.apply_updates(params, updates)
        step = float(problem.global_norm(np.asarray(new_params) - z))
        params = new_params
        k += 1
    return np.asarray(params, dtype=np.float64), history[-1], k, reason, {}
