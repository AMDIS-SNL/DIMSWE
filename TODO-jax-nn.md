# JAX Neural-Network Components Plan

Goal: let DIMSWE operators contain neural networks written in JAX, embedded in the UFL forms
through Firedrake's `MLOperator` / `JaxOperator` external operators, and trained with DIMSWE's
own adjoint (and HVP) optimization stack. Two operators show it off:

- **A. A data-driven thermal shallow-water Hamiltonian**: the kinetic energy is always the exact
  analytic one. Only the potential energy or the internal energy is learned, as a density that
  depends on the densities (`h`, `S`, and `b` for the potential energy), never on the velocity
  or momentum. Both the CF and LP formulations are covered.
- **B. A data-driven `ThreeWayPhysics`**: learned vapour/cloud/rain conversion rates, inside a
  structure that conserves water exactly and keeps the positivity caps.

In both cases the network weights `θ` are ordinary DIMSWE model coefficients, so
`workflows/optimize_params.py` with target `coeffs` trains them against truth runs with no new
optimizer path.

## 0. What the existing code imposes (checked against the sources)

**Target versions: the latest Firedrake and UFL.** The facts below were read from Firedrake
`main` (version `2026.11.0.dev0`, commit `7cc2249`, 2026-12-01) and the UFL it depends on,
`fenics-ufl` from FEniCS UFL `main` (version `2026.3.0.dev0`, commit `8661509`, 2026-11-26).
Firedrake's `pyproject.toml` pins `fenics-ufl @ git+https://github.com/FEniCS/ufl.git@main`, so
there is no separate Firedrake UFL fork to support. CI runs in `firedrakeproject/firedrake:latest`
(`.github/workflows/auto-test.yml`). No compatibility code for older Firedrake or UFL releases is
planned. Where an API differs between that image and `main`, `main` decides, and the CI image is
updated.

Firedrake (`firedrake/external_operators/ml_operator.py`, `firedrake/ml/jax/ml_operator.py`):

- `MLOperator` registers assembly methods only up to first derivatives: forward evaluation
  `(0, (0,))`, assembled Jacobian `(1, (0, 1))`, assembled adjoint `(1, (1, 0))`, JVP action
  `(1, (0, None))` and VJP action `(1, (None, 0))`. `AbstractExternalOperator.assemble` rejects
  anything with derivatives above 2.
- `JaxOperator._pre_forward_callback` calls `to_jax(op)` on every operand, so **operands must be
  `Function`s** (it reads `op.dat`), and it concatenates all operands into one vector.
  `_jvp` / `_vjp` push the direction through the same callback, so derivatives with respect to
  *one* of several operands (a derivative multi-index like `(0, 1, 0)`) have the wrong shape.
- `_jac` calls `jax.jacobian` on the whole dof vector and stores it as a **dense** PETSc matrix.
- `inputs_format` (`0` global, `1` pointwise) is only stored. The model itself has to handle
  batching (for example with `jax.vmap`).
- UFL `main` (`ufl/algorithms/apply_derivatives.py`, the `ExternalOperator` handler of the
  Gateaux derivative ruleset) differentiates `N(O(u))` by the chain rule. For each operand `i` it
  adds `N._ufl_expr_reconstruct_(*operands, derivatives=…, argument_slots=slots + (DO_i(u)[v],))`,
  so the result is `N` with a raised derivative index and an **argument slot holding the
  expression `DO(u)[v]`**, which is not a bare `Function` or `Argument`. Because it goes through
  `_ufl_expr_reconstruct_`, a subclass can intercept it (section 2).
- Firedrake `main`'s `get_assembler` sends any form with base-form operands to
  `BaseFormAssembler`, which evaluates the external operators on every assembly.
  `PersistentAssembler`'s first candidate (`get_assembler(form).assemble(tensor=...)`) therefore
  goes through the same path as a plain `assemble`.
- Firedrake has a `jax` optional extra (`pip install firedrake[jax]`).

DIMSWE:

- `GeneralRK.build_stage_substitutions` (`dimswe/timestepping.py`) `replace()`s every `xk_split`
  component with the stage expression `xk + dt Σ_j A_ij F_j`. So after substitution **every
  operand is a UFL expression**, never a bare `Function`.
- The adjoint builds `action(adjoint(derivative(rhs, F_i / xk / coeff, trial)), mu)`. The tangent
  and second-order adjoint use `directional_derivative` on those forms. For a Hamiltonian, whose
  `dH/dx` is already a first derivative of the network, the forward step needs `e'`, the
  tangent and adjoint need `e''`, and HVPs need `e'''`.
- Residuals are assembled through `PersistentAssembler` / `AffineSolver` (`dimswe/assembly.py`,
  `get_assembler(form).assemble(tensor=...)`), which are checked against a plain `assemble`.
- Coefficients are collected **only from forcing terms** (`MetriplecticDynamics.__init__`,
  `Dynamics.set_coeffs / get_coeff_bounds / get_coeff_scaling_factors`, with a comment saying
  Hamiltonian parameters are an easy extension).
- `dH/dx` are auxiliary variables, L²-projected with mass matrices
  (`compute_dfdx_expressions` → `[mass, rhs]` pairs).

**Consequence:** the stock `JaxOperator` derivative path cannot be used as is. Its operands and
directions are UFL expressions, and its Jacobians are dense. It has no second or third
derivatives, and both the adjoint step and the HVPs need them. The core of this plan is a small
`JaxOperator` subclass that keeps Firedrake's evaluation and assembly machinery. It represents
every derivative symbolically, as another (Jacobian) `JaxOperator` contracted in UFL with the
direction. After that, `derivative`, `adjoint`, `action`, `replace` and assembled matrices are all
plain UFL again.

## 1. Spike: check the load-bearing assumptions (do this first, small script + test)

Run this on the latest Firedrake (`firedrakeproject/firedrake:latest` with `jax` installed, and a
Firedrake `main` install if the image lags behind it).

1. A `JaxOperator` subclass whose
   `_ufl_expr_reconstruct_` returns an ordinary UFL expression when asked for nonzero
   `derivatives` is accepted by `apply_derivatives` (the `ExternalOperator` rule builds
   `dN += N._ufl_expr_reconstruct_(..., derivatives=..., argument_slots=...)`). Check that
   `derivative`, `expand_derivatives`, `adjoint(derivative(...))`, `action` and `replace` all give
   the expected forms on a 1-element mesh.
2. A form containing the operator assembles correctly through
   `get_assembler(form).assemble(tensor=...)` and picks up changed operand values on every call.
   This is the `PersistentAssembler` "get_assembler" candidate. If not, check that its validation
   drops cleanly to the next candidate, then measure the cost.
3. Interpolating an expression into a `Quadrature` element space and integrating it with the
   matching `dx(scheme, degree)` reproduces `∫ expr dx` to round-off, for both the default
   measure and the lumped-mass GLL rule from `dimswe/meshes.py`.

**Implementation:** `tests/unit/test_jax_operator_spike.py` (marker `jax`). It contains a minimal
prototype of the operator (`SpikePointwiseJaxOperator`, to be moved to `dimswe/ml/` in section 2)
and tests for items 1–3. Every test compares the operator with the same model written in UFL, on
triangles and quadrilaterals. Run it with
`pytest tests/unit/test_jax_operator_spike.py -v -rfEs` in the latest Firedrake container with `jax`
installed. CI installs `jax`, but CI runs only on `main`.

**Status:** written; not yet run (it can only be syntax-checked in the agent environment). Record
the results here.

If (1) fails, the fallback is to register explicit assembly methods for derivative indices up to
3 (JVP-of-VJP etc.) on the subclass. That route is more code and keeps the dense-Jacobian and
argument-slot problems for matrices, so it is decided here, before anything else is built.

## 2. Common infrastructure: `dimswe/ml/` subpackage

New, optional subpackage. Nothing else imports it unless a neural operator is configured.

- `dimswe/ml/__init__.py`: import guard (a clear `ImportError` naming the `jax` extra), and
  `jax.config.update('jax_enable_x64', True)` (`JaxOperator` warns otherwise).
- `dimswe/ml/networks.py`: pure-JAX models with a **flat parameter vector**
  (`jax.flatten_util.ravel_pytree`), so `θ` maps one-to-one onto an R-space `Function`:
  - `MLP(sizes, activation)`. Use smooth activations only (`tanh`, `softplus`, `swish`), since
    second and third derivatives are needed. No ReLU, unlike Firedrake's test models.
  - `ICNN` (input-convex network) for convex energy densities (section 3).
  - `init_params(seed)` (explicit `jax.random.PRNGKey` seed, per AGENTS.md),
    `save_params / load_params` (`.npz` next to the run, never committed).
  - Input/output normalization (reference scales such as `H0`, `g`, `q0`) as fixed, non-trained
    affine maps inside the model.
- `dimswe/ml/point_spaces.py`: `get_point_space(spaces, degree=None, scheme=None)` returns a
  *matched pair*, a `Quadrature`-element space `P` (scalar, vector or tensor) and the measure
  `dx_P` that integrates exactly on `P`'s points. The default degree follows
  `ThreeWayPhysics.get_physics_measure` (`2*order+2`, or the lumped-mass GLL rule). Evaluating
  networks at quadrature points makes "pointwise network" mean exactly "integrand evaluated by
  the network", with no extra projection error.
- `dimswe/ml/pointwise_operator.py`: `PointwiseJaxOperator(JaxOperator)`:
  - Operands: a list of **scalar UFL expressions** (the features), plus `θ`, a `Function` in
    `VectorFunctionSpace(mesh, 'R', 0, dim=nθ)`. `operator_data` holds the model
    `f(features, θ) -> outputs` (pointwise, `inputs_format=1`), the point space, the output shape
    and the derivative order.
  - `_pre_forward_callback` override: interpolate each feature expression into `P` (one persistent
    interpolator per operand, rebuilt only when `replace()` makes a new operator), stack the
    results to `(npoints, k)`, and read `θ` as a JAX vector.
  - `_forward`: `jax.jit(jax.vmap(f, in_axes=(0, None)))`. `_post_forward_callback` writes into `P`
    with the output shape (`from_jax`).
  - `_ufl_expr_reconstruct_` override: with zero derivatives (as from `replace()`) it reconstructs
    normally. With a raised derivative on operand `i` it returns the UFL contraction
    `J_i(ops) · df_i`. Here `J_i` is a new `PointwiseJaxOperator` whose model is the pointwise
    `jax.jacfwd(f, argnums=…)` slice for operand `i`, and `df_i` is the direction expression from
    the argument slot. For `θ`, the contraction is over the R-space vector. Higher derivatives
    recurse, since `J_i` is itself differentiable, so `e''` and `e'''` come for free with no
    hand-written derivative code.
  - The result: no `Argument` ever enters a `JaxOperator`, and every operator assembles only with
    the registered `(0, (0,))` forward method. Jacobian *matrices* (for implicit steppers) are
    ordinary sparse UFL matrices, never dense.
  - The parallel behaviour is local. Quadrature points are owned per cell, so there is no gather,
    and `to_jax(..., gather=False)` is the default.
- `pointwise_operator(model, point_space, out_shape, theta)` factory, mirroring Firedrake's
  `ml_operator` two-stage `functools.partial`, so operators can be made inside
  `compute_*_expressions` with fresh operands.
- `pyproject.toml`: `[project.optional-dependencies] jax = ["jax"]`, matching Firedrake's own
  `jax` extra. Tests use `pytest.importorskip("jax")`, plus a new marker `jax` in
  `[tool.pytest.ini_options]`.
- `.github/workflows/auto-test.yml`: add `pip install jax` to the `firedrake:latest` container
  steps, so the `jax` tests run in CI.
- Use only current APIs: `firedrake.ml.jax.ml_operator`, `to_jax` and `from_jax`;
  `firedrake.external_operators.MLOperator` and `assemble_method`; and
  `ufl.core.external_operator.ExternalOperator`. No version checks or shims.

## 3. Coefficient plumbing for Hamiltonian parameters

- In `MetriplecticDynamics.__init__` and `AdvDensCF_H1_Dynamics.__init__`, collect
  `hamiltonian.get_coeff()` (when `hamiltonian.has_coeff()`) together with the forcing terms. Do
  the same in `Dynamics.set_coeffs`, `get_coeff_bounds` and `get_coeff_scaling_factors`, with the
  Hamiltonian's parameters under its own name (`parameters['neural_hamiltonian']`). Keep the
  coefficient order deterministic: Hamiltonian first, then forcing terms in config order.
- Pass `coeff` through to `compute_dfdx_expressions` / `compute_total_energy`. The signatures
  already take `coeff`, but `statistics.py` calls `compute_total_energy(xn)` without it, so add an
  optional `coeff=None`.
- Check that a `VectorFunctionSpace(mesh, 'R', 0, dim=nθ)` component works in the mixed coefficient
  space and in `ReducedProblem` (`free_mask`, scaling, bounds). Add a unit test with `nθ ≈ 10³`.
- Neural operators use bounds `(-inf, inf)`. Scaling factors come from the initialization scale
  (per layer), or `1`.

## 4. A. Data-driven thermal shallow-water Hamiltonian

Module `dimswe/neural_hamiltonians.py`, with classes `NeuralThermalShallowWater_Hamiltonian_CF` and
`_LP`. They subclass the existing CF and LP Hamiltonians, so the variable sets, `initialize`
(topography), aux-variable lists and spaces are reused unchanged.

**Only potential or internal energy is learned. The kinetic energy is never learned.** The
analytic TSWE energy density in `hamiltonians.py` splits into three parts:

| part | CF | LP | learned? |
|---|---|---|---|
| kinetic `K` | `h|v|²/2` | `|m|²/(2h)` | never: always the analytic expression |
| internal (self-potential of the layer) `I` | `hS/2` | `hS/2` | with `energy_part: internal` |
| external (topographic) potential `Φ` | `S b` | `S b` | with `energy_part: potential` (together with `I`) |

- **Energy**, with a config switch `neural_hamiltonian.energy_part`:
  - `internal`: `H = ∫ K dx + ∫ e_θ(h, S) dx_P + ∫ S b dx`. The network replaces `hS/2`, and the
    topographic term stays analytic.
  - `potential`: `H = ∫ K dx + ∫ U_θ(h, S; b) dx_P`. The network replaces the whole potential
    energy `hS/2 + S b`. The topography `b` is a fixed input feature, not a state variable, so it
    is never differentiated.
- **No velocity or momentum dependence, by construction.** The network models take only the
  density features (`h`, `S`, and `b` for `potential`). The config parser rejects any other
  feature, and `_LP`/`_CF` never pass `v` or `m` to the operator. So `δH/δv = h v` (CF) and
  `δH/δm = m/h` (LP) stay exactly analytic. The mass flux `F` (CF) and velocity `u` (LP), the
  Poisson-bracket structure and the advection of `h` and `S` are unchanged. Only the density
  potentials `B_h` and `B_S` get learned parts.
- **Functional derivatives** (`compute_raw_dfdx_expressions`): one pointwise operator `G_θ`, whose
  model is `jax.grad` of the learned density with respect to `(h, S)` only, gives
  - CF: `F = h v`, `B_h = |v|²/2 + G_θ[0]`, `B_S = G_θ[1] (+ b for internal)`
  - LP: `u = m/h`, `B_h = -|m|²/(2h²) + G_θ[0]`, `B_S = G_θ[1] (+ b for internal)`

  The kinetic parts are the existing analytic expressions. The existing
  `compute_dfdx_expressions` projections stay as they are. The `G_θ` terms are integrated with
  `dx_P` (the projection right-hand side is split into the analytic part on `spaces.dx` plus the
  network part on `dx_P`), so that `B` is the exact discrete variational derivative of the
  discrete `H`. This is what keeps the energy-conservation property of the bracket.
- **Energy operator** `E_θ` (the learned density itself) for `compute_total_energy`.
  `AdvDensStatistics_*` must integrate the network part with `dx_P`, so the Hamiltonian gets a
  `total_energy_form(state, coeff)` returning the whole 0-form (analytic kinetic part on `dx` plus
  the learned part on `dx_P`). Statistics uses it in preference to `compute_total_energy(...)*dx`.
  Also add the learned potential/internal energy as its own statistic, next to total energy, so
  energy exchange can be checked.
- **Features and normalization:** `h/H0`, `S/(h g)` (the buoyancy) and, for `potential`, `b/H0`.
  The normalization is fixed and not trained.
- **Architectures** (`neural_hamiltonian.architecture`):
  - `residual` (default): analytic density plus `ε · NN_θ(features)`, that is `hS/2 + ε·NN` for
    `internal` and `hS/2 + S b + ε·NN` for `potential`. The last layer is initialized to zero, so
    training starts exactly at the analytic model. This is the configuration for twin
    experiments.
  - `mlp`: the full learned density.
  - `icnn`: convex in `(h, S)` (with `b` as a non-convex conditioning input for `potential`), for a
    positive-definite `∂²/∂(h,S)²`, which keeps the linearized system hyperbolic. This is the
    recommended choice when training from scratch.
- **Max wavespeed / CFL:** `diagnostics` and `get_max_wavespeed` use analytic gravity-wave speeds.
  These depend only on the potential/internal part, so estimate them from the Hessian of the
  learned density (the Hessian `PointwiseJaxOperator` is free), or use the analytic speed times a
  configurable safety factor. Log it.
- **Config:** `model.hamiltonian: tswe-nn` (and `mtswe-nn`, whose moist variables reuse the same
  Hamiltonian), plus a block:

  ```yaml
  neural_hamiltonian:
   energy_part: internal    # internal (replaces hS/2) | potential (replaces hS/2 + S b)
   architecture: residual   # residual | mlp | icnn
   hidden: [32, 32]
   activation: tanh
   seed: 0
   residual_scale: 1.0e-2
   weights_file: null       # .npz from pretraining or a previous optimization
   treat_as_coeffs: true
   quadrature_degree: null  # default as ThreeWayPhysics
  ```

  Wire it into `MetriplecticModel.__init__` and `AdvDensH1Model.__init__` next to the `tswe` and
  `mtswe` branches.

## 5. B. Data-driven `ThreeWayPhysics`

Module `dimswe/neural_physics.py`, class `NeuralThreeWayPhysics(ThreeWayPhysics)`, with forcing
term name `neuralthreewayphysics` (registered in `get_forcing_terms`) and its own config block.
It reuses `qsat`, the topography, `get_physics_measure`, `tau_v`, `tau_r` and `dt` from the parent.

- **Structure kept exactly** (the network only supplies rates):
  - A pointwise operator `R_θ` gives three **nonnegative** rates (softplus outputs):
    condensation `C`, evaporation `E` and autoconversion `A`. Its features are `qv, qc, qr`,
    `s = S/h`, `h`, the analytic `q_sat` (computed in UFL and passed in as a feature, so the
    network learns a correction, not thermodynamics), and `b`. All are normalized by `q0`, `H0`
    and `g`.
  - The same positivity caps as `rhs`, applied in UFL *outside* the network:
    `E ← min(E, qc/dt)` and `A ← min(A, max(0, qc/dt − E))`. This keeps the one-step `qc ≥ 0`
    argument in the existing comment valid.
  - The same antisymmetric assembly: `Sv = E − C`, `Sc = C − E − A`, `Sr = A`, `Sb = E − C`,
    `S` source `h β² Sb`. It stays one integrand on the single `physics_dx` measure, so
    `Sv + Sc + Sr = 0` pointwise and total water is conserved discretely. The point space comes
    from `get_point_space` with exactly `physics_dx`'s rule.
- **Modes** (`neuralthreewayphysics.mode`):
  - `residual` (default): the analytic `Dqv, Dqc, Dqr` times `exp(NN_θ)` (a multiplicative
    correction, so positivity holds by construction and it starts at the analytic model with a
    zero last layer).
  - `rates`: the network gives the rates directly.
- **Latent heat `L` and the other scalar coefficients** (`gamma_r`, `qprecip` in residual mode)
  can stay learnable next to `θ`, through the existing `treat_as_coeffs` path. `get_coeff`
  returns the parent's `[name, R-space]` list plus `['nn_physics_theta', R^nθ]`.
- **Smoothness:** the `max/min` kinks of the parent stay, and the network must be smooth (section
  2). Gradient Taylor tests must avoid states sitting on a kink, as the existing physics tests do.
- **Config:**

  ```yaml
  neuralthreewayphysics:
   mode: residual        # residual | rates
   hidden: [32, 32]
   activation: tanh
   seed: 0
   weights_file: null
   treat_as_coeffs: true  # also gamma_r, qprecip, L as in threewayphysics
   gamma_r: .001
   qprecip: .0001
   L: 10.
  ```

  `timestepping.termlist` uses `neuralthreewayphysics` in place of `threewayphysics` (LieSplit
  substep, Euler).

## 6. Training workflow

- **Twin experiments as the reference demonstration:**
  - Hamiltonian: truth runs with the analytic `tswe`, or with a modified analytic internal or
    potential energy (for example a nonlinear `hS/2 + c h²S`, or a modified topographic term),
    added as a test-only Hamiltonian so there is something to learn. The kinetic energy is the
    same in truth and model. Then learn the `residual` network for the matching `energy_part`,
    from the analytic start or a perturbed one.
  - Physics: truth from `ThreeWayPhysics` with different `gamma_r` / `L` or a modified `qsat`
    exponent. Learn the `residual` network.

  Both use `workflows/run_batch.py` → `optimize_params.py` (target `coeffs`, L-BFGS-B first) →
  `validate.py` → `plot_validation.py` (the existing `run_pipeline.sh` chain).
- **Optional offline pretraining** (`workflows/pretrain_nn.py` plus a `.sh` wrapper). It reads
  states from truth `sim.h5`, evaluates the features at the point-space points, and fits by
  regression in pure JAX (`jax.value_and_grad` with `scipy.optimize.minimize` L-BFGS, so no new
  dependency): the learned internal or potential energy density against a target density (never
  the kinetic energy), or `R_θ` against analytic rates. It writes
  `weights_file`. This gives a cheap warm start before the PDE-constrained optimization.
- **Regularization:** an optional `optimizer.weight_decay` (`λ/2 ||θ − θ0||²`), added in the
  workflow loss (`workflows/losses.py`) and its gradient/HVP terms in `ReducedProblem` or the
  full-space objective. Keep it off by default.
- **Second-order methods:** Newton-CG works unchanged, because the HVP forms are just
  `directional_derivative`s of UFL that now contain higher Jacobian operators. Add a
  `compare_optimizers.py` run of L-BFGS-B against Newton-CG on the twin problem. Cost grows with
  `nθ` (section 9).
- Example cfgs: `workflows/examples/optimize_nn_hamiltonian.cfg` and
  `workflows/examples/optimize_nn_physics.cfg`, plus truth/model cfgs at the repository root
  (`tswe-nn.cfg`, `mtswe-cf-nnphysics.cfg`) and small test copies under `tests/`.

## 7. Tests (AGENTS.md: unit for isolated logic, integration for workflows; deterministic seeds)

Only `py_compile` is possible in the agent environment, so the user runs these.

Unit (`tests/unit/`, `jax` marker):

- `test_point_spaces.py`: quadrature consistency (spike item 3), default and lumped rules, CF/LP
  meshes, quads and simplices.
- `test_jax_pointwise_operator.py`:
  - forward against a direct `jax.vmap` evaluation at the points;
  - expression operands, including after `replace()` with RK stage-style expressions;
  - `action(derivative(...))` against `jax.jvp`, and `action(adjoint(derivative(...)), mu)` against
    `jax.vjp`;
  - second and third derivatives by Taylor tests;
  - the derivative with respect to `θ`;
  - an assembled Jacobian matrix against a dense JAX Jacobian on a tiny mesh;
  - `PersistentAssembler` / `AffineSolver` agreeing with a plain `assemble` over changing operand
    values.
- `test_networks.py`: flat-parameter round trip, seeded init repeatability, ICNN convexity
  check, save/load.
- `test_neural_hamiltonian.py`: for both `energy_part`s, a "JAX-analytic" model (`hS/2` for
  `internal`, `hS/2 + S b` for `potential`) written in JAX gives the same `B_h`, `B_S`, `F`/`u`
  and total energy as `ThermalShallowWater_Hamiltonian_CF`/`_LP` (to round-off). `F`/`u` and the
  kinetic part of `B_h` do not depend on `θ` (the `θ`-derivative of the `F`/`u` forms is zero),
  and a config that asks for a velocity or momentum feature is rejected. The `residual` architecture at init equals the analytic model. A short RK4 run
  conserves energy as well as the analytic run.
- `test_neural_physics.py`: a JAX copy of the analytic rates gives the same assembled `rhs` as
  `ThreeWayPhysics`. `residual` at init equals the analytic model. Water conservation and
  positivity mirror `test_physics_water_conservation.py` and `test_physics_positivity.py`.
- `test_hamiltonian_coeffs.py`: Hamiltonian coefficients are collected, ordered, bounded and
  scaled, and mixed with forcing-term coefficients.
- Gradient and HVP Taylor tests for target `coeffs` with neural operators, reusing
  `tests/gradient_helpers.py` and following `test_optimize_gradients.py` /
  `test_optimize_hvp.py`, plus repeatability as in `test_optimize_hvp_repeatability.py`.

Integration (`tests/integration/`):

- `test_neural_workflows.py`: tiny twin optimization (6×6 mesh, 2 steps) where the loss decreases
  and `result.yaml` / `history.csv` contain the weights. Pretraining writes a loadable
  `weights_file`. Configs are validated (unknown architecture or mode, missing jax → clear error).
- One `mpi`-marked smoke test: a 2-rank forward step with a neural Hamiltonian matches serial.

## 8. Documentation

- `docs/sphinx/theory/neural_operators.md`: the pointwise-operator design (symbolic
  linearization, point spaces), why energy and water conservation are kept, and the
  architectures.
- `docs/sphinx/user_guide/configuration.md`: the `neural_hamiltonian` and
  `neuralthreewayphysics` blocks and `model.hamiltonian: tswe-nn`. `workflows.md` and
  `workflows/README.md`: pretraining, NN training examples, weights files.
- `README.md`: the optional `jax` extra. API autosummary for `dimswe.ml`.

## 9. Performance follow-ups (after correctness)

- Cache each operator's forward output per operand-state version. The same `G_θ` appears in
  several forms per stage.
- `θ`-derivative memory: `J_θ` is `npoints × nout × nθ`. Above a threshold, add a VJP-only fast path
  for the gradient with respect to `θ` (a registered `(1, (None, 0))` method for the `θ` operand
  only, using `jax.vjp`) instead of materializing `J_θ`.
- `jax.jit` once per operator signature. Control the threads: XLA CPU threads against MPI ranks
  (`XLA_FLAGS`, documented in `getting_started.md`).
- Profile with `workflows/profile_hvp.py`. The new region is "jax operator evaluation", added in
  `dimswe/profiling.py`.

## Design constraints

- Subclass Firedrake's `JaxOperator` (via `MLOperator`). Do not reimplement external-operator
  assembly. Only override operand handling and how derivatives are represented.
- Do not add a second optimizer or adjoint path. The weights are coefficients, and the
  timesteppers stay untouched.
- Structure first: the networks only replace the internal or potential energy density or the
  conversion rates. Brackets, the kinetic energy (never learned, never an input), the antisymmetric source structure and the positivity caps stay
  analytic. The `residual` modes start exactly at the analytic model, which is the main
  correctness anchor for tests.
- Use smooth activations, float64 and explicit seeds.
- JAX stays an optional dependency. Analytic runs must not import it.

## Open questions

- Whether the spike (section 1) confirms the `_ufl_expr_reconstruct_` approach on the latest
  Firedrake/UFL. If not, use the fallback in section 1 (explicit higher-derivative assembly
  methods).
- Whether `firedrakeproject/firedrake:latest` lags Firedrake `main` in any API used here. If so,
  CI should follow `main` (section 0).
