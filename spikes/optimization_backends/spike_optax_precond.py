"""Phase 0 spike: Shampoo and SOAP for network weights (TODO-optimization-backends.md, section 9,
optax item 6, and section 7.6).

Checks:

- ``optax_shampoo`` (PyPI ``optax-shampoo``) and ``soap_jax`` (``SOAP_JAX`` from git) import with
  the current JAX/optax, and what each needs.
- Each returns an optax ``GradientTransformation`` and runs in float64 under ``jax_enable_x64``.
- On a two-layer-MLP-shaped parameter pytree with a Kronecker-structured, ill-conditioned
  objective (f = sum over layers of 1/2 ||A W B − T||², plus biases), how many iterations Adam,
  SOAP and Shampoo need to reach the same loss.
- The plan's mechanism of section 7.6: a flat weights segment ``z`` is unflattened into the
  network's pytree with ``jax.flatten_util.ravel_pytree`` (as ``dimswe.ml.networks`` does), the
  optimizer runs on the pytree, and the update is flattened back.
- The plan's claim that SOAP on a flat 1-D vector (``precondition_1d=False``) reduces to Adam.
- SOAP's default ``weight_decay`` (the plan assumed 0.01).

Run: ``python spike_optax_precond.py`` (no Firedrake needed).
"""

import inspect

import numpy as np

from spike_common import FAIL, INFO, PASS, SKIP, SpikeReport

report = SpikeReport("spike_optax_precond")


def import_jax_x64():
    """Import jax with float64 enabled and return (jax, jnp, optax)."""
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import optax
    return jax, jnp, optax


def import_shampoo():
    """Return the optax_shampoo.distributed_shampoo module (raises if it does not import)."""
    from optax_shampoo import distributed_shampoo
    return distributed_shampoo


def import_soap():
    """Return the soap_jax.soap function (raises if it does not import)."""
    from soap_jax import soap
    return soap


def kron_problem(seed=0):
    """A two-layer MLP-shaped problem with a Kronecker-structured, ill-conditioned Hessian.

    Returns (params0, loss, optimum_loss): params0 is a dict pytree {"layer0": {"w", "b"},
    "layer1": {...}}, loss(params) is a JAX function, optimum_loss is its minimum (0).
    """
    jax, jnp, _ = import_jax_x64()
    rng = np.random.default_rng(seed)
    shapes = [(4, 8), (8, 2)]
    data = []
    for (m, n) in shapes:
        # left/right factors with condition number ~30 each, so the Hessian (B Bᵀ ⊗ AᵀA) has ~1e3
        qa, _ = np.linalg.qr(rng.standard_normal((m, m)))
        qb, _ = np.linalg.qr(rng.standard_normal((n, n)))
        a = qa @ np.diag(np.geomspace(1.0, 30.0, m)) @ qa.T
        b = qb @ np.diag(np.geomspace(1.0, 30.0, n)) @ qb.T
        target = rng.standard_normal((m, n))
        data.append((jnp.asarray(a), jnp.asarray(b), jnp.asarray(target), jnp.asarray(rng.standard_normal(n))))

    def loss(params):
        total = 0.0
        for i, (a, b, target, bias_target) in enumerate(data):
            layer = params["layer" + str(i)]
            total = total + 0.5 * jnp.sum((a @ layer["w"] @ b - target) ** 2) \
                + 0.5 * jnp.sum((layer["b"] - bias_target) ** 2)
        return total

    params0 = {"layer" + str(i): {"w": jnp.zeros(s, dtype=jnp.float64), "b": jnp.zeros(s[1], dtype=jnp.float64)}
               for i, s in enumerate(shapes)}
    return params0, loss, 0.0


def run_flat(opt, loss, params0, maxiter, tol):
    """Optimize through a flat vector, as the backend will (section 7.6).

    The flat z is unflattened into the pytree with ravel_pytree's unravel, the optimizer updates
    the pytree, and the result is flattened back. Returns (iterations to loss <= tol or maxiter,
    final loss, dtypes seen in the optimizer state).
    """
    jax, jnp, optax = import_jax_x64()
    from jax.flatten_util import ravel_pytree
    z, unravel = ravel_pytree(params0)
    value_and_grad = jax.jit(jax.value_and_grad(lambda zz: loss(unravel(zz))))
    params = unravel(z)
    state = opt.init(params)
    update = jax.jit(opt.update)
    its = maxiter
    f = None
    for k in range(maxiter):
        f, g = value_and_grad(z)
        if float(f) <= tol:
            its = k
            break
        updates, state = update(unravel(g), state, unravel(z))
        z = ravel_pytree(optax.apply_updates(unravel(z), updates))[0]
    dtypes = sorted({str(x.dtype) for x in jax.tree_util.tree_leaves(state)
                     if hasattr(x, "dtype") and getattr(x, "ndim", 0) > 0})
    return its, float(loss(unravel(z))), dtypes


def check_imports():
    """Which of the two packages import with this JAX/optax, and what they need."""
    jax, _, optax = import_jax_x64()
    out = ["jax " + jax.__version__, "optax " + optax.__version__]
    status = PASS
    try:
        import_shampoo()
        out.append("optax_shampoo imports")
    except Exception as exc:  # noqa: BLE001
        out.append("optax_shampoo FAILS: " + type(exc).__name__ + ": " + str(exc)[:200])
        status = FAIL
    try:
        import importlib.metadata as md
        soap = import_soap()
        out.append("soap_jax " + md.version("soap-jax") + " imports")
        _ = soap
    except Exception as exc:  # noqa: BLE001
        out.append("soap_jax FAILS: " + type(exc).__name__ + ": " + str(exc)[:200])
        status = FAIL
    return status, "; ".join(out)


def check_soap_defaults():
    """SOAP signature: weight_decay default, precondition_1d present, dtype options."""
    soap = import_soap()
    sig = inspect.signature(soap)
    defaults = {k: v.default for k, v in sig.parameters.items() if v.default is not inspect.Parameter.empty}
    keys = ["learning_rate", "b1", "b2", "weight_decay", "precondition_frequency", "precondition_1d",
            "max_precond_dim", "mu_dtype", "qr_dtype"]
    shown = {k: defaults.get(k, "MISSING") for k in keys}
    status = INFO if "precondition_1d" in defaults else FAIL
    return status, str(shown)


LEARNING_RATES = (0.3, 0.1, 0.03, 0.01, 0.003)


def make_optimizer(name, lr):
    """Build the optax optimizer for one method at learning rate lr."""
    _, _, optax = import_jax_x64()
    if name == "adam":
        return optax.adam(lr)
    if name == "soap":
        return import_soap()(learning_rate=lr, precondition_frequency=1)
    if name == "shampoo":
        ds = import_shampoo()
        return ds.distributed_shampoo(learning_rate=lr, block_size=128, start_preconditioning_step=1,
                                      preconditioning_compute_steps=1, graft_type=ds.GraftingType.ADAGRAD)
    raise ValueError(name)


def check_method(name, maxiter=1000):
    """Best relative loss after ``maxiter`` iterations over a learning-rate sweep, and float64 state.

    The Kronecker problem's Hessian has a condition number of about 8e5, which no constant-rate
    first-order method solves to a tight tolerance in a few thousand steps. So the methods are
    compared by the loss each reaches in a fixed budget, at its best rate from LEARNING_RATES.
    PASS means the method runs in float64 and cuts the loss by at least 100x.
    """
    params0, loss, _ = kron_problem()
    f0 = float(loss(params0))
    rows = []
    best = None
    dtypes_seen = set()
    for lr in LEARNING_RATES:
        _, final, dtypes = run_flat(make_optimizer(name, lr), loss, params0, maxiter, tol=0.0)
        dtypes_seen.update(dtypes)
        rel = final / f0
        rows.append(format(lr, "g") + ":" + format(rel, ".1e"))
        if np.isfinite(rel) and (best is None or rel < best[1]):
            best = (lr, rel)
    detail = ("loss/f0 after " + str(maxiter) + " iterations per lr {" + ", ".join(rows) + "}; best lr="
              + format(best[0], "g") + " loss/f0=" + format(best[1], ".1e") + "; state dtypes " + str(sorted(dtypes_seen)))
    float64_only = all(d in ("float64", "int32", "int64") for d in dtypes_seen) and "float64" in dtypes_seen
    return (PASS if (best[1] < 1e-2 and float64_only) else FAIL), detail


def check_shampoo_with_shim():
    """Fallback check: does optax_shampoo run once the removed ``jax.tree_map`` is shimmed back?

    Answers whether the plan's 'vendor and patch' fallback (section 7.6) is a small patch.
    """
    import jax
    patched = []
    for old, new in (("tree_map", jax.tree_util.tree_map), ("tree_leaves", jax.tree_util.tree_leaves),
                     ("tree_flatten", jax.tree_util.tree_flatten), ("tree_unflatten", jax.tree_util.tree_unflatten)):
        if not hasattr(jax, old):
            setattr(jax, old, new)
            patched.append("jax." + old)
    status, detail = check_method("shampoo")
    return status, "shimmed " + str(patched) + "; " + detail


def check_soap_flat_equals_adam():
    """Section 7.6 claim: SOAP on a flat 1-D vector (no 1-D preconditioning) follows Adam's path.

    SOAP's first update is zero (it only initializes the preconditioner), so SOAP step k+1 is
    compared with Adam step k. The zero first step matters for the backend: a step-norm (xtol)
    stopping test must not fire on it.
    """
    jax, jnp, optax = import_jax_x64()
    soap = import_soap()
    rng = np.random.default_rng(3)
    d = jnp.asarray(np.geomspace(1.0, 100.0, 12))
    b = jnp.asarray(rng.standard_normal(12))
    grad = jax.grad(lambda z: 0.5 * jnp.dot(d * z, z) - jnp.dot(b, z))
    paths = {}
    for name, opt in (("adam", optax.adam(0.05, b1=0.95, b2=0.95)),
                      ("soap", soap(learning_rate=0.05, b1=0.95, b2=0.95, precondition_1d=False))):
        z = jnp.zeros(12)
        state = opt.init(z)
        path = []
        for _ in range(51):
            updates, state = opt.update(grad(z), state, z)
            z = optax.apply_updates(z, updates)
            path.append(np.asarray(z))
        paths[name] = path
    first_soap_step = float(np.max(np.abs(paths["soap"][0])))
    shifted = max(float(np.max(np.abs(paths["adam"][k] - paths["soap"][k + 1]))) for k in range(50))
    ok = first_soap_step == 0.0 and shifted < 1e-6
    return (PASS if ok else INFO), ("first SOAP step size " + format(first_soap_step, ".1e")
                                    + "; max |adam step k - soap step k+1| over 50 steps: " + format(shifted, ".1e"))


if __name__ == "__main__":
    report.run("optax 6", "optax_shampoo and soap_jax import", check_imports)
    try:
        import_soap()
        soap_ok = True
    except Exception:  # noqa: BLE001
        soap_ok = False
    try:
        import_shampoo()
        shampoo_ok = True
    except Exception:  # noqa: BLE001
        shampoo_ok = False
    report.run("optax 7.6", "SOAP defaults (weight_decay, precondition_1d)", check_soap_defaults) if soap_ok else None
    # Adam is only the reference for the comparison, so its outcome is recorded as INFO
    report.run("optax 6", "adam on the Kronecker MLP problem (reference)",
               lambda: (INFO, check_method("adam")[1]))
    if soap_ok:
        report.run("optax 6", "SOAP on the Kronecker MLP problem, float64", lambda: check_method("soap"))
        report.run("optax 7.6", "SOAP on a flat 1-D vector follows Adam", check_soap_flat_equals_adam)
    else:
        report.add("optax 6", "SOAP runs", SKIP, "soap_jax does not import")
    if shampoo_ok:
        status = report.run("optax 6", "Shampoo on the Kronecker MLP problem, float64", lambda: check_method("shampoo"))
        if status != PASS:
            report.run("optax 7.6", "Shampoo with the removed jax.tree_* functions shimmed back", check_shampoo_with_shim)
    else:
        report.add("optax 6", "Shampoo runs", SKIP, "optax_shampoo does not import")
    report.summary()
