# TODO: an advection model (`model.type: advection`)

Goal: a time-dependent model that solves the linear advection equation

$$
\partial_t a + \mathcal{L}_u a = 0
$$

for every advected form `a` that the Lie-derivative transport operators already support, with a
prescribed (possibly time-dependent) velocity `u` taken from the initial condition. The velocity
lives in H(div) or in vector-valued DG. The model has its own diagnostics and statistics (energy
norm, domain total, min/max). It ships with example cfgs and is integrated into `run_model.py`,
`plot_model.py`, the workflows and the docs. It replaces the dangling `AdvectionModel` reference in
`get_model` (`NameError` today, listed in `known_bugs.md`).

Constraints (`AGENTS.md`):
- only `py_compile` can be run here, so every step must be py_compile-clean and its tests are run
  by the user;
- new code goes in new modules where possible;
- docstrings and comments for every method;
- unit and integration tests for every new path;
- no commits.

## 0. Current state and what is reused

| Piece | Where | Use in the advection model |
| --- | --- | --- |
| `lie_derivative(form, velocity, a, ahat, alpha_s, n, dx, dS, skip_cell_terms, boundary)` | `transport_operators.py` | The whole spatial operator. Implemented: scalar (`S`) k-forms, k = 0..dim, in their conforming spaces, and covector-valued (`CV`) top forms (DGV). `VV` forms and `CV` below top degree raise `NotImplementedError`, and stay out of scope. |
| `TransportVelocity.from_field(u)` | `transport_operators.py` | Cell value `u`, facet value `avg(u)`, upwinding with `u`. Works for both an H(div) and a DGV `u`. |
| `UpwindSwitch` (`alpha_s`, `upwind_switch`, `upwind_width`) | `dg_forms.py` | The same upwinding options as CF/LP; the smooth default keeps the adjoints exact. |
| `BoundaryTrace`, `boundary_transport_terms`, face registry / `MetriplecticBCConfig` | `dg_forms.py`, `metriplectic_bcs.py`, `boundary_conditions.py` | Natural inflow/outflow faces with exterior data from the initial condition. |
| `FormType`, `form_space`, `constant_form_proxy`, `is_scalar_form` | `differential_forms.py` | The quantity spaces and the initial values of 0 < k < dim forms. |
| `FormVariable` | `variables.py` | One advected quantity. `FormVariableSet` itself cannot be used as is: it requires a momentum variable first. |
| `tracer_form_value`, gaussian/block profiles | `initial_conditions.py` | Initial values of k-forms from scalar profiles. |
| `GeneralRK`/`LieSplit`, adjoint/TLM/SOA, stage substitution `t -> t + c_i dt` | `timestepping.py` | Unchanged. An aux variable with a data-only right-hand side gets stage-time data for free. |
| `CellPositivity` | `positivity.py` | Cell-mean / whole-cell-minimum fields and extrema for the densities. |
| `run_model.py`, `Output` | root, `output.py` | Generic over the `Model` interface (no type checks on the time-dependent path). |
| `plot_adv_dens` | `plotting/plot_adv_dens.py` | Generic except for the hard-coded `vector_list = ['m','v','u','F']`. |

## 1. Mathematics

### 1.1 Equation and weak form

For each quantity `a` (a scalar k-form or the covector n-form):

$$
\langle \hat a, \partial_t a\rangle + \mathcal{T}_u(a, \hat a) = 0
\quad\text{for all } \hat a,
$$

where $\mathcal{T}_u$ is `lie_derivative(form, TransportVelocity.from_field(u), a, ahat, ...)`
plus, on natural faces, its boundary terms. In terms of the time stepper's convention
(`M F = -model.rhs`), `model.rhs` returns $+\sum_a \mathcal{T}_u(a, \hat a)$. The quantities are
uncoupled, so the mass matrix is block diagonal; DG blocks get the cellwise inverse automatically
(`MassSolver`).

What the equation means per degree:
- **k = 0:** pure advection $\partial_t a + u\cdot\nabla a = 0$. Centred Galerkin, no upwinding.
- **k = n (densities):** the continuity equation $\partial_t a + \nabla\cdot(a u) = 0$. Upwind DG.
- **0 < k < n:** Cartan's formula. In 2D/3D this includes the "vector-invariant" and the
  "frozen-in field" forms, for example $\partial_t B + \nabla\times(B\times u)$-type transport of
  an H(div) 2-form in 3D.
- **CV n-form:** momentum-like transport $\partial_t m + \nabla\cdot(m\otimes u) + (\nabla u)^T m = 0$.

### 1.2 Conservation and the energy norm

- **Total** ($\int a\,dx$, scalars and densities only):
  - **densities:** conserved exactly on periodic meshes and with walls, for any `u` and any
    upwinding (the facet terms cancel). On natural faces the rate is the boundary flux.
  - **0-forms:** $\int a$ is *not* conserved unless $\nabla\cdot u = 0$:
    $\frac{d}{dt}\int a = \int a\,\nabla\cdot u$. It is reported anyway, as the user asked.
- **Energy norm** $E_a = \tfrac12\|a\|^2_{L^2}$, for every quantity: with
  $\nabla\cdot u = 0$ and centred fluxes ($\alpha_s = 0$) on a periodic mesh, $E_a$ is
  conserved semi-discretely for densities and 0-forms. With upwinding it decays by the
  dissipation $\propto \alpha\,(u\cdot n)[a]^2 \ge 0$. For divergent `u`, or for 0 < k < n, it is
  not conserved even in the continuum. The statistic is reported as `energy_<name>`; the tests use
  it only in the cases where its behaviour is known.
- **Min/max** (scalars and densities): the continuum keeps 0-forms between their initial bounds,
  and densities only for divergence-free `u`. The discrete (high-order, unlimited) scheme does not
  preserve bounds, so the statistics report under- and overshoots.

### 1.3 Velocity

- **Where it comes from:** the initial condition provides `u` as a UFL expression in the time
  `Constant` `t` (key `'u'` of `get_value(mesh, t)`).
- **Spaces** (`model.velocity_space`):
  - `hdiv` (default): `spaces.Hdiv`, the (n-1)-form space; continuous normal component.
  - `dgv`: `spaces.DGV`; discontinuous, facet value `avg(u)`.
  - In 1D, `hdiv` is CG and `dgv` is DG.
- **Discretization: an aux variable `u`** with the data-only equation
  `(û, u) = (û, u_ic(t))`. Reasons:
  - **stage times:** the explicit RK stage substitution maps `t -> t + c_i dt`, so every stage
    sees the velocity at its stage time, with no new time-stepper code;
  - **adjoints and second-order solves:** the aux machinery and its adjoints are already exact.
    The right-hand side does not depend on the state, so the aux adjoint `ν` is driven only by
    `∂f/∂u` and contributes nothing to `λ`;
  - **projection:** the aux solve is the L2 projection into the velocity space. For RTCF/NCF/BDMCF
    this is the global projection, which interpolation cannot do.
- **Fast path for time-independent velocities:** if the expression does not depend on `t`
  (checked as in `check_walls`: `ufl.diff(u, t)` expands to `Zero`), `u` is projected once in
  `initialize` into a fixed Function and is not an aux variable. That saves one aux solve per stage.
  `model.velocity_mode: auto | aux | fixed` (default `auto`) overrides the detection, for tests and
  profiling.
- **Divergence:** `u` need not be divergence-free. The diagnostics output `div_velocity`, so
  the non-conservation of the 0-form total and of the energy norm is visible.

### 1.4 Boundary conditions

- **Periodic meshes:** no BCs.
- **Natural faces:** `BoundaryTrace(measure, u_ic(t), a_ic(t))`. On inflow facets the boundary
  value is the initial condition's value at the current time (the exact solution for the
  translation ICs); on outflow facets it is the interior value. The `homogeneous` data mode uses
  the interior state, as in CF/LP.
- **Essential faces:** rejected (`ValueError`). Strong inflow data for traced k-forms would need
  the non-homogeneous DirichletBC machinery deferred in TODO-diff-forms §9.
- **Wall check:** walls are natural faces where the data velocity has no normal component; no
  check is needed.
- **Exact inflow data:** for the ICs with an exact solution, `get_value(mesh, t)` returns that
  solution at time `t`, not just at `t0`. The natural-face data are then exact, and a bounded domain
  is as good as a periodic one for convergence tests. The rotations of §1.5 need this, since a
  rotating velocity is not periodic on a box.

### 1.5 Exact solutions for affine flows (rotations, and the k-form proxies)

A velocity that is linear about a centre `c`, `u(x) = A (x - c)` with a constant matrix `A`, has the
affine flow map `φ_t(x) = c + F(t) (x - c)` with `F(t) = exp(t A)`. The solution of
`∂_t a + L_u a = 0` is the push-forward of the initial form, `a(t) = (φ_t)_* a_0 = φ_{-t}^* a_0`.
With the back-traced point `y = c + G(t) (x - c)` and `G(t) = F(t)^{-1} = exp(-t A)` (the Jacobian
of `φ_{-t}`, constant in space), the pullback acts on the proxies as follows:

| Quantity | Proxy | Exact solution `a(t, x)` |
| --- | --- | --- |
| 0-form | scalar | `a_0(y)` |
| n-form (density) | scalar | `det(G) a_0(y)` |
| covector 1-form (2D `grad-curl`, 3D Hcurl) | vector | `G^T a_0(y)` |
| flux (n-1)-form (2D `curl-div`, 3D Hdiv; 1D: the 0-form) | vector | `det(G) G^{-1} a_0(y) = det(G) F a_0(y)` |
| CV n-form (momentum-like) | vector | `det(G) G^T a_0(y)` |

For 2D, the two 1-form complexes are the covector and the flux rows; in 3D the 1-forms are covector
and the 2-forms flux proxies.

**Rotations.** For a rotation, `A` is skew, `F = R(t)` is orthogonal and `det G = 1`, so every
vector proxy, covector or flux, rotates the same way:
- the exact solution is `a(t, x) = R(t) a_0(c + R(t)^T (x - c))`;
- scalars and densities are just rotated: `a(t, x) = a_0(c + R^T (x - c))`.

This is the "k-form proxy rotation": a constant 1-form `dx` or 2-form `dy∧dz` initial value
rotates its direction with the flow.

The rotation matrices are closed-form UFL expressions in the time `Constant` `t`, so the exact
solutions are UFL too. They can therefore serve as natural-face data with RK stage times, and be
differentiated in `t` for the tests:
- **2D:** `R(θ) = [[cos θ, -sin θ], [sin θ, cos θ]]`, `θ = ω t`, `A = ω [[0, -1], [1, 0]]`.
- **3D:** about a unit axis `n̂` (default the tilted `(1, 1, 1)/√3`, so that every component and
  both 3D proxies are exercised), the Rodrigues formula
  `R(θ) = I + sin θ K + (1 - cos θ) K²`, with `K v = n̂ × v` and `A = ω K`.

**Other affine flows (cheap extras).** They have the same closed-form `G(t)`, and they are not
volume preserving or not orthogonal. So they separate the covector rule `G^T` from the flux rule
`det(G) G^{-1}`, which rotations cannot do; that is a stronger test of the proxy conventions:
- **uniform strain** `A = diag(λ_i)`: `G = diag(exp(-λ_i t))`. It is divergent when
  `Σ λ_i ≠ 0`, so it also tests the non-conservation of 0-form totals (§1.2);
- **simple shear** `A = γ e_1 e_2^T` (nilpotent): `G = I - t A`.

**General affine flows (time-dependent, with translation).** The table above holds for any velocity
that is affine in space, `u(t, x) = A(t) x + b(t)`. The flow map is still affine,
`φ_t(x) = F(t) x + g(t)`, with

- `F' = A(t) F`, `F(0) = I`, and `g' = A(t) g + b(t)`, `g(0) = 0`;
- the back-traced point `y = G(t) (x - g(t))`, with `G = F^{-1}`, still the (spatially constant)
  Jacobian of `φ_{-t}`.

Every proxy row of the table applies unchanged with this `y` and `G(t)`. Only `F(t)` and `g(t)`
have to be closed-form UFL in `t`. Two families are closed-form and are added:

1. **Time-dependent amplitude:** `A(t) = α(t) A_0` and `u = α(t) A_0 (x - c)`, for any of the
   flows above (rotation, strain, shear).
   - The matrices `A(t)` commute at all times, so `F(t) = exp(β(t) A_0)` with `β(t) = ∫_0^t α`:
     the constant-`A` formulas with `t` replaced by `β(t)`.
   - Built-in amplitudes with closed-form `β`:
     - `constant`: `α = 1`, `β = t`;
     - `cosine`: `α = cos(2π t / T)`, `β = (T / 2π) sin(2π t / T)`. This is a reversing flow: it
       returns to the initial state at `t = T`, with large intermediate deformation, like the
       LeVeque test, but exact at every time;
     - `ramp`: `α = t / T`, `β = t² / (2T)`.
   - This family is the main exact test of the **time-dependent velocity path** (the aux
     velocity with stage times, §1.3). `advection-deformation` is exact only at `t = T`.
2. **Rotation about a moving centre (rotation combined with translation):**
   `u = A_0 (x - c(t)) + c'(t)` with `c(t) = c_0 + v t` (constant translation velocity `v`) and
   `A_0` skew.
   - Then `x - c(t)` rotates rigidly: `φ_t(x) = c(t) + R(t) (x - c_0)`, so
     `y = c_0 + R(t)^T (x - c(t))`, `G = R(t)^T`, and every proxy is `R(t) a_0(y)`.
   - **Translation normal to the axis** (2D always, 3D when `v ⊥ n̂`): the velocity is time
     dependent. It is the same as a fixed-centre rotation with an extra uniform translation
     added to the profile's motion, and exercises the aux velocity mode.
   - **Translation along the axis** (3D, `v ∥ n̂`): `A_0 v = 0`, so the velocity
     `u = A_0 (x - c_0) + v` is steady, and the flow is a **helix**. This exercises the fixed
     mode with non-trivial 3D motion.
   - Combined with an amplitude `α(t)` from family 1, the rotation angle becomes `ω β(t)`.
   - `c(t)` with closed-form derivatives (for example a circular orbit of the centre) fits the
     same formula; only the linear `c(t)` is built in.

General `A(t)` that do not commute at different times have no closed form; they stay out of scope.

**Checking the formulas.** The table is derived by hand, so the tests do not trust it. For every
case they check that the exact solution satisfies the strong equation: the squared residual
`ufl.diff(a_ex, t) + lie_derivative_expr(u, a_ex, k, dim, complex)` integrates to round-off. For CV
the residual is written out: `∂_t m + div(m ⊗ u) + (∇u)^T m`. With a time-dependent velocity the same
check also covers `F(t)`, `g(t)` and `β(t)`: `ufl.diff` differentiates through them, so a wrong `β`
or a missing `c'(t)` term fails it.

## 2. Configuration

```yaml
model:
  type: advection
  quantities:                         # one entry per advected quantity, in state order
    - {name: rho, degree: 2}          # density (DG); degree defaults to mesh.dim
    - {name: phi, degree: 0}          # 0-form (CG)
    - {name: w, degree: 1, complex: grad-curl, index_set: [y]}   # 2D 1-form in Hcurl, w = f dy
    - {name: m, bundle: CV}           # covector n-form (DGV), degree must be dim
  velocity_space: hdiv                # hdiv | dgv
  velocity_mode: auto                 # auto | aux | fixed
  boundary_conditions: {}             # non-periodic meshes: natural faces only
  boundary_data: initial-condition    # initial-condition | homogeneous
  forcing_terms: []                   # none supported (validated)

spatial-discretization:
  family: Q
  order: 2
  lump_mass: false
  alpha_s: 1.0
  upwind_switch: tanh
  upwind_width: 0.01

initial-conditions:
  name: advection-rotation            # see §4.4; on a bounded mesh with natural faces (§1.4)
  profiles: {rho: gaussian, phi: cosine-bell, w: gaussian, m: gaussian}
  # IC-specific parameters (centres, widths, velocity amplitude, period, rotation axis), all optional
  u0: 1.0
  period: 1.0
  axis: [1, 1, 1]                     # 3D rotation only; normalized
  amplitude: constant                 # constant | cosine | ramp: alpha(t) of §1.5 (rotation and affine)
  translation_velocity: [0.0, 0.0]    # rotation only: moving centre c(t) = c0 + v t (§1.5)

timestepping:                         # as for the other time-dependent models
  method: SSPRK33
  dt_type: direct
  dt: 0.002
  num_steps: 500
```

Validation (`AdvectionConfig.from_parameters`, all `ValueError` with a message naming the key):
- **names:** unique, not `u` and not a diagnostic name (`velocity`, `div_velocity`);
- **degrees:** an integer in 0..dim (default dim);
- **`complex`:** only for 2D 1-forms; `index_set` only for 0 < k < dim, with k distinct
  directions;
- **`bundle`:** `S` (default) or `CV`, and `CV` only with degree dim. `VV` and `CV` below top
  degree raise `NotImplementedError` with the `transport_operators` message;
- **`velocity_space`, `velocity_mode`:** one of the allowed values;
- **forcing terms:** a non-empty `forcing_terms` is rejected;
- **essential faces:** rejected;
- **profiles:** every quantity needs a profile known to the IC.

Keys the shallow-water models read (`hamiltonian`, `poisson_bracket`, `tracer_names`, ...) are
ignored by `advection` and documented as such.

## 3. Design overview

New modules (the existing ones only get small hooks):

1. `dimswe/advection.py`:
   - `AdvectionConfig`, `AdvectedQuantitySet`, `AdvectionDynamics`, `AdvectionModel`;
   - `AdvectionDiagnostics`, `AdvectionStatistics`. They live here rather than in
     `diagnostics.py` / `statistics.py`, whose classes are Hamiltonian-bound.
2. `dimswe/advection_initial_conditions.py`: the advection IC family and `get_advection_initcond`.
3. `dimswe/plotting/plot_advection.py`: the plot driver.
4. `workflows/advection_convergence.py` / `.sh`: a refinement study against the exact solutions.
5. Hooks in existing code:
   - `models.get_model` and `plot_model.py`;
   - `metriplectic_bcs.MetriplecticBCConfig.from_parameters`: an `essential_allowed` /
     `variables=None` path;
   - `workflows/common.py`, `plot_adv_dens.py`: vector detection from the model instead of names;
   - `Model.get_max_wavespeed`: fix the undefined `name`.

## 4. Implementation tasks

### 4.1 Quantities (`AdvectedQuantitySet`, `advection.py`)

- A `VariablesBase`-compatible set built from `FormVariable(name, FormType(k, dim, bundle, cx),
  'inactive')`. It does not subclass `FormVariableSet`, which needs a momentum variable.
  - It provides `varlist`, `spacelist`, `variables`, `get_variable(name)`, `density_names` (scalar
    top forms), `scalar_names` (0-forms and densities, which get totals and min/max) and
    `vector_names` (quantities whose proxy has a vector shape: 0 < k < dim in 2D/3D, and CV).
  - `initialize(varexpr, x)` projects each quantity as `VariablesBase.initialize` does. It uses
    `harmonic_forms.interpolate_or_project`-style handling where needed, because the Q-family
    Hcurl/Hdiv elements cannot interpolate.
- Validation helper `check_quantity_forms` (reuses `check_tracer_forms` logic for degrees and
  complexes, plus bundle and index-set checks).

### 4.2 Dynamics (`AdvectionDynamics(Dynamics)`)

- **Space bookkeeping:** `xspacelist`/`xvarlist` from the quantities, and `auxspacelist`/
  `auxvarlist = ['u']` in the aux velocity mode (empty otherwise). It also fills `fullspace`,
  `coeffspace = None`, `has_coeff = False` and `forcing_terms = []`, the attributes the time
  steppers and `opt_helpers` read.
- **`get_aux_var_list(terms)`:** `['u']` when `'model'` is in terms (aux mode), else `[]`.
- **`compute_aux_expressions(x, t, coeff, xhats, terms)`:** `{'u': [inner(uhat, u)*dx, inner(uhat,
  u_ic(t))*dx]}`. `get_q_aux_var_list` returns `[]` and `get_dfdx_aux_var_list` returns `['u']`, so
  `Model.compute_*` keeps working.
- **`rhs(x, t, coeff, xhats, terms)`:**
  - sum over the quantities of `lie_derivative(var.form, TransportVelocity.from_field(u), a,
    xhats[name], switch, n, dx, dS, boundary=trace)`;
  - `u` is `x['u']` in aux mode or the fixed Function;
  - `trace` is a `BoundaryTrace` on the natural faces, with the IC velocity and value at `t`
    (§1.4);
  - in the fixed mode with natural faces, the boundary velocity is still the IC expression at `t`
    (it does not depend on `t`).
- **`initialize(x, varexpr)`:** projects the quantities, and in fixed mode projects `u` once.
- **`linear_rhs`:** raises `NotImplementedError` (like the other dynamics).

### 4.3 Model (`AdvectionModel(Model)`)

- **`create_initcond(parameters)`:** `get_advection_initcond(parameters)`.
- **`__init__(parameters, logger, has_dynamics_statistics=True, mesh=None)`:**
  - validates the config;
  - builds the mesh and spaces from the IC domain (`get_mesh_and_spaces`), the quantity set, the
    boundary config and the dynamics;
  - creates the statistics and diagnostics when `has_dynamics_statistics` is set.
- **`get_max_wavespeed()`:** max |u| of the IC velocity at `t0`, sampled on the velocity space,
  so `dt_type: cfl` works for this model. The same step fixes the undefined `name` in
  `Model.get_max_wavespeed` and moves the known-bugs entry.
- **`get_vector_variable_names()`:** `vector_names + ['u', 'velocity']`, for the plotting and
  workflow hooks (§4.7).
- **`get_model`:** dispatches `advection` to `AdvectionModel`, passing `mesh=mesh`, which the old
  branch omitted.

### 4.4 Initial conditions (`advection_initial_conditions.py`)

- **Base class** `AdvectionIC(IC)`:
  - domain attributes for `get_mesh_and_spaces`;
  - `get_value(mesh, t)` returns `{'u': ..., <name>: ...}`;
  - `exact(mesh, t)` returns the exact solution where one is known, else `None`.
- **Profiles** (scalar functions of position):
  - `gaussian`, `cosine-bell` (C1), `slotted-cylinder` (discontinuous; used for the min/max and
    positivity behaviour), `constant`;
  - centres and widths come from the cfg, with defaults.
  - Quantity values: densities and 0-forms take the profile itself. A 0 < k < dim form takes
    `profile * constant_form_proxy(index_set)`. A CV form takes `profile * e_1` (a fixed covector
    direction, default x).
  - These are the "data" of `tracer_form_value` without the depth factor.
- **ICs:**
  - `advection-translation` (1D/2D/3D, periodic):
    - constant `u = u0 * e`;
    - exact solution `a(x - u t)` for every degree, via the periodic shift. Constant `u` has
      `L_u` equal to the plain shift for any k-form with constant-coefficient proxies;
    - the main convergence test case.
  - `advection-rotation` (2D and 3D):
    - solid-body rotation about the domain centre with period `T` (`ω = 2π/T`); in 3D about
      `axis` (Rodrigues formula);
    - the velocity is divergence-free and time-independent (fixed mode); the exact solution is
      time-dependent;
    - exact solution for **every** implemented quantity, from the rotation rows of §1.5:
      - scalars and densities: the rotated profile;
      - covector and flux k-forms and CV: the rotated proxy, `R(t) a_0(c + R^T (x - c))`;
    - `exact(t)` exists at every time, so `l2error_*` is reported at every statistics step;
    - **mesh:** a rotation is not periodic on a box. It runs on a bounded `rectangle`/`box` with
      every face natural (exact inflow data, §1.4), or on `unit-disk`/`unit-ball`, where the normal
      velocity vanishes up to the polygonal approximation of the boundary. The centre `c` is read
      from `spaces.domain_bounds`, not assumed: 2D bounded rectangles are centred at
      `(xc, yc)`, while boxes occupy `[0, L]^3`;
    - **profiles:** localized (gaussian width ≤ 1/8 of the domain, placed off-centre), so that
      the boundary data are small and the solution actually moves.
    - `amplitude` (`constant | cosine | ramp`) makes the angular velocity time-dependent
      (`θ = ω β(t)`);
    - `translation_velocity` `v` moves the centre, `c(t) = c_0 + v t`. In 3D with `v ∥ axis`
      the flow is a steady helix; otherwise the velocity is time-dependent.
  - `advection-affine` (2D and 3D, bounded):
    - `u = α(t) A_0 (x - c)` with `flow: strain` (`lambdas`) or `flow: shear` (`gamma`) and
      `amplitude` as above, exact for every quantity from §1.5;
    - the case that distinguishes covector and flux proxies; `strain` with `Σ λ ≠ 0` is the
      divergent case with an exact solution;
    - `amplitude: cosine` is the reversing exact test case: the state at `t = T` equals the
      initial state.
  - Implementation: one helper `AffineFlow` gives the velocity, `F(t)`, `G(t)`, `g(t)`, the
    back-traced point `y` and the per-proxy transformation of §1.5. It is built from:
    - `A_0` (the flow);
    - an `Amplitude` (`α`, `β` as UFL in `t`);
    - a centre path `c(t)` (constant, or linear with `v`).

    Rotation and affine ICs only choose `A_0`. A closed-form `exp(β A_0)` is provided per flow:
    the Rodrigues formula for skew `A_0`, `diag(exp(β λ))` for strain, and `I + β A_0` for the
    nilpotent shear. The profiles take a coordinate expression, `profile(X)`, so they can be
    evaluated at `y`.
    - Whether the velocity depends on `t` (constant amplitude and a steady centre path, or the
      axial helix) is decided by the same `ufl.diff` check as `velocity_mode: auto`, so these
      ICs exercise both velocity modes.
  - `advection-deformation` (2D, periodic):
    - the time-dependent swirling flow `u = u0 sin^2(pi x) sin(2 pi y) cos(pi t / T)`
      (LeVeque), divergence-free;
    - exact solution only at `t = T` (equal to the initial state), exposed as `exact(mesh, T)`;
    - the time-dependent-velocity test case.
  - `advection-compression` (1D/2D):
    - a divergent, time-independent velocity, for example `u = u0 sin(2 pi x) e_x`, with no
      exact solution;
    - used to show the density-vs-0-form difference (total conserved vs not).
- **`set_params(params)`** for IC-parameter optimization of the quantity profiles (centre,
  amplitude). The velocity parameters are frozen at the model's own IC, like the CF/LP boundary
  data; their optimization is future work (§9).

### 4.5 Statistics (`AdvectionStatistics`)

Per quantity `a`:

| Statistic | For | Value |
| --- | --- | --- |
| `energy_<a>` | all | $\tfrac12\int a\cdot a$ |
| `total_<a>` | 0-forms, densities | $\int a$ |
| `min_<a>`, `max_<a>` | 0-forms, densities | min/max over the degrees of freedom, all MPI ranks (`allreduce`). This is the nodal min/max for Lagrange CG/DG, a bound for Bernstein/GLL; documented as dof extrema. |
| `<dens>_cellmean_min/max`, `<dens>_cellmin_min/max` | densities | from `CellPositivity` (reused unchanged) |
| `boundary_flux_<dens>` | densities, natural faces | via `boundary_transport_terms`, as in CF/LP |
| `l2error_<a>` | when the IC has an exact solution at that time | $\|a - a_{\mathrm{exact}}(t)\|$ |

- The `total_` prefix makes `plot_validation.py` pick the totals by default.
- Same interface as `AdvDensStatistics`: `get_statistics_list`, `get_statistics`, `initialize`,
  `create_statistics(xn, t, coeff)` (builds the forms once), `compute_statistics(step, stat_step)`.
- **Time-dependent forms:** the exact-solution forms depend on `t`, so `create_statistics` keeps
  the `t` Constant and the forms are assembled at the current time. For `advection-deformation`,
  `l2error_*` is only defined at `t = T`; it is NaN elsewhere, and the plot skips NaNs.

### 4.6 Diagnostics (`AdvectionDiagnostics`)

- Output fields (written to the checkpoint and VTK):
  - `velocity`: the velocity at the output time, projected into the velocity space. It is
    always written, also in fixed mode, where `u` is not an aux variable;
  - `div_velocity` (DG);
  - for every quantity with an exact solution, `<a>_exact` and `<a>_error`;
  - the `CellPositivity` fields of the densities.
- Same interface as `AdvDensDiagnostics`: `get_diagnostics_list`, `get_diagnostics`,
  `initialize`, `create_diagnostics`, `compute_diagnostics`.
- Solver parameters come from new `overall_solver_parameters` entries (`advdiag`), using the
  `interpolate_or_project` pattern.

### 4.7 Plotting

- **`plot_model.py`:** add an `advection` branch that calls `plot_advection`. While there, remove
  the silent no-op for unknown types by raising a `ValueError`.
- **`dimswe/plotting/plot_advection.py`:**
  - reuses the `plot_adv_dens` loop: statistics, positivity statistics, animations of the x,
    aux and diagnostic variables, and static plots;
  - groups the statistics per quantity into one figure each (energy, total, min/max, error);
  - adds a "numerical vs exact" snapshot pair at the last output step where the exact solution
    exists;
  - scalar vs vector comes from the model (`get_vector_variable_names`), not from names;
  - 3D is not plotted (the existing `plot_variable` limitation, documented).
- **`plot_adv_dens.py`:** replace the hard-coded `vector_list` with
  `getattr(model, 'get_vector_variable_names', default)()`, so both drivers share the rule.
  This is a behaviour-neutral refactor for the shallow-water models.
- **`dimswe/plotting/__init__.py`:** export the new module.

### 4.8 Workflows

- **`workflows/common.py`:** `is_vector_quantity(name, model=None)` asks the model first and
  falls back to `VECTOR_VARIABLES`. Update its call sites in `compare_runs.py` and
  `plot_validation.py`, which already have a model or can build one.
- **`validate.py`:**
  - `FIXED_FIELDS`: the advection velocity diagnostics (`velocity`, `div_velocity`) are data, so
    exclude them from the error tables, as `coriolis` / `bottom_topography` are;
  - also exclude `*_exact` and `*_error`, which are not solution fields;
  - keep the duplicate in `plot_validation.py` in sync. Better: move both to `common.py` as
    `fixed_fields(model)`.
- **`generate_cfgs.py` / `run_batch.py` / `compare_runs.py`:** generic; no changes beyond the
  vector hook.
- **Optimization (`optimize_params.py`, `opt_helpers.py`):**
  - the time-dependent path works unchanged for `ic-field` and `ic-params` (the quantity profile
    parameters);
  - coefficient optimization has nothing to optimize (no forcing terms). `enable_coefficients`
    already raises for a missing section; check its message is clear for `advection`;
  - add `workflows/examples/advection_truth_sweep.cfg` and
    `workflows/examples/optimize_advection_ic.cfg` (recover the centre of a translated gaussian);
  - add both to the parametrized example list of `tests/integration/test_optimization_workflows.py`.
- **`workflows/advection_convergence.py` + `.sh`:**
  - refinement study (nx = n0·2^j, dt ∝ dx) for a cfg with an exact solution;
  - writes the same `summary.yaml` layout as `elliptic_convergence.py` (errors per quantity, observed
    rates), so `plot_model.py summary.yaml` → `plot_convergence` plots it unchanged;
  - built-in cases, each for every quantity type:
    - translation (periodic);
    - 2D/3D rotation and strain/shear (bounded, natural faces), with constant and `cosine`
      amplitudes;
    - rotation about a moving centre (2D, and the 3D helix).
  - checks the layout, or generalizes `plot_convergence`'s field names if they are
    elliptic-specific.
- **`workflows/examples/advection_sweep.cfg`:** a `generate_cfgs` sweep over `velocity_space`,
  `upwind_switch`, `alpha_s` and the order, for `run_batch` + `compare_runs`.
- **`workflows/README.md`:** a section on the advection model's workflows, and the new scripts in
  the script list.

### 4.9 Example cfgs

- **Root `advection.cfg`** (annotated, user-facing):
  - 2D, `advection-deformation` on the periodic unit square, Q order 2, SSPRK33, with a commented
    alternative block for `advection-rotation` on a bounded square with natural faces;
  - one density, one 0-form, both 1-form complexes, one CV form;
  - `plot` block for `plot_model.py`;
  - listed in `getting_started.md`.
- **`advection-1d.cfg`** (root, optional): 1D translation with a natural inflow/outflow boundary.
- **`tests/advection.cfg`:** small (8×8, order 2, a few steps), translation, every quantity type.
- **`tests/advection-td.cfg`:** small, `advection-deformation`, aux velocity mode.
- **`advection-rotation-3d.cfg`** (root): 3D rotation about the tilted axis on a bounded box
  (natural faces), with every quantity degree 0-3 and CV. Not plotted (no 3D plots); the
  statistics, including `l2error_*`, are the output.
- **`advection-reversing.cfg`** (root): 2D `advection-affine` shear with `amplitude: cosine`, one
  period (an exact, time-dependent counterpart of the deformation test).
- **`tests/advection-rotation.cfg`:** small 2D bounded rotation. A 3D variant is built in the
  test from the same cfg (box 4³, order 1, a few steps).
- **Leftover comments:** fix the `type: … #metriplectic advection` comments in the existing cfgs
  so they list the real types.

### 4.10 Docs

- **`docs/sphinx/theory/advection.md`** (new, in the `index.md` theory toctree):
  - the equation per degree, and the velocity treatment (aux vs fixed, stage times);
  - conservation and energy-norm properties (§1.2), with the divergence caveats;
  - BCs, the statistics definitions, and the ICs with their exact solutions.
- **`configuration.md`:**
  - the `model.type` row;
  - the "Which blocks a model uses" table (a new column, or `advection` in the time-dependent one);
  - the new `model` keys and the new initial-condition names and parameters;
  - remove the "advection is not available" limitation.
- **`known_bugs.md`:** remove the `model.type: advection` `NameError` row, and the `dt_type: cfl`
  row if §4.3 fixes it.
- **`api/index.rst`:** `dimswe.advection`, `dimswe.advection_initial_conditions`,
  `dimswe.plotting.plot_advection`, and `workflows.advection_convergence` in the workflows list.
- **`README.md`, `dimswe/__init__.py` docstring, `Model` docstring, `getting_started.md`:** list
  the advection model and its cfg.

## 5. Implementation order (each step py_compile-clean, with its tests)

1. **Config, quantity set and ICs:**
   - `AdvectionConfig`, `AdvectedQuantitySet`, `advection_initial_conditions.py` (profiles,
     translation; `AffineFlow` with the 2D/3D rotation, strain and shear ICs, the
     time-dependent amplitudes, the moving rotation centre, and their exact k-form proxy
     solutions, §1.5);
   - unit tests of the validation, the spaces per degree/bundle/complex and the IC values;
   - the strong-residual check of every exact solution (§1.5).
   - Notes (done, py_compile only; tests to be run on Firedrake):
     - **Modules:**
       - `dimswe/advection_config.py`: `QuantitySpec`, `AdvectionConfig.from_parameters`,
         `mesh_dimension`. It is a separate module so that the model and the ICs share it without
         an import cycle.
       - `dimswe/advection.py`: `AdvectedQuantitySet`. Its `initialize` uses
         `interpolate_or_project`, since the Q-family Hcurl/Hdiv elements cannot interpolate.
       - `dimswe/advection_initial_conditions.py`:
         - `Amplitude`, `AffineFlow`, `Profile`;
         - the five ICs and `get_advection_initcond`;
         - `strip_variables` / `time_derivative` (`ufl.diff` in a time `Constant`, without
           leftover `ufl.variable` nodes).
     - **Proxy kinds** (`QuantitySpec.proxy_kind`): scalar, density, covector, flux and cv. They
       select the transformation row of §1.5.
     - **Verification:** the table of §1.5, including time-dependent amplitudes and moving centres,
       was also checked numerically in plain Python (finite differences against the strong
       equations, residuals ~1e-7, for every kind in 1D/2D/3D) before the UFL tests were written.
     - **Departures from the plan:**
       - **Moving centre:** supported for every affine flow, not only rotations. With
         `c(t) = c_0 + v t` the relative position `x - c(t)` follows the flow of `α(t) A_0` for any
         `A_0`. When `A_0 v = 0` (the axial helix) the `t A_0 v` term is dropped exactly, so the
         velocity is recognized as steady.
       - **Translation on periodic meshes:** the profiles use the smooth periodic distance
         `(L/π) sin(π d / L)` along periodic directions, so the shifted profile is exactly
         periodic. That makes the translation exact there, with no `floor` wrap.
       - **Rotation and affine ICs** raise `ValueError` on (partially) periodic meshes. **Radial
         meshes** (disk, annulus, ball) are centred at the origin; box meshes at `L/2`.
     - **Tests:**
       - `tests/unit/test_advection_config.py`: validation, proxy kinds and base proxies, the space
         of every quantity type in 1D/2D/3D, initialization;
       - `tests/unit/test_advection_initial_conditions.py`:
         - the strong residual for 2D/3D rotation, strain and shear × three amplitudes × fixed or
           moving centre, plus the 3D helix and the translation (periodic and bounded);
         - swapping the covector and flux rules fails the residual check;
         - `F G = I`, `F' = α A_0 F`, orthogonality, the quarter turn, the reversing amplitude,
           `β' = α`, and the steady/unsteady detection;
         - profiles (including periodicity), deformation and compression, invalid ICs,
           `set_params`;
       - `tests/conftest.py`: the `make_advection_parameters` builder and the
         `advection_parameters` fixture.
2. **Dynamics and model (periodic, fixed velocity):**
   - `AdvectionDynamics.rhs`, the fixed-velocity mode, `AdvectionModel`, `get_model` dispatch,
     `get_max_wavespeed` (with the `Model.get_max_wavespeed` fix);
   - minimal statistics and diagnostics stubs, so `run_model` works;
   - tests: the rhs equals the summed `lie_derivative`; the strong form for continuous fields;
     a forward step with direct solves.
   - Notes (done, py_compile only; tests to be run on Firedrake):
     - **`dimswe/advection.py`:**
       - `AdvectionDynamics(Dynamics)`:
         - no aux variables, coefficients or forcing terms; the velocity is a Function in Hdiv or
           DGV, interpolated or projected once in `initialize`;
         - `rhs` is the sum of `lie_derivative` over the quantities, with the cfg's
           `UpwindSwitch`;
         - `get_max_wavespeed`: |u| sampled in DG. The H(div) dofs are fluxes, not velocities.
       - `AdvectionDiagnostics` (`velocity`, `div_velocity`) and `AdvectionStatistics`
         (`energy_<a>`): minimal versions, completed in step 4.
       - `AdvectionModel(Model)`:
         - resolves `velocity_mode` (`auto`: steady → `fixed`);
         - raises `NotImplementedError` for the aux mode (step 3) and for non-periodic meshes or
           boundary conditions (step 5);
         - `get_vector_variable_names` for §4.7.
     - **`models.get_model`:** dispatches `advection`, imported lazily because `advection`
       imports `models`. It now passes `mesh=`. `Model.get_max_wavespeed` no longer passes the
       undefined `name`.
     - **Changes for aux-free models in existing code** (no other model had an empty aux space):
       - `GeneralRK.take_forward_step` / `take_tangent_step` skip the aux copies when the aux
         block is `None`;
       - `Output.output` skips `None` blocks of `xn`.
     - **`run_model.minimum_cell_spacing`:** the CFL path used `min(mesh.dx, mesh.dy, mesh.dz)`,
       which exists only on uniform periodic box meshes. It now falls back to the smallest cell
       diameter.
     - **Docs:**
       - `known_bugs.md`: the `advection` NameError row is removed. The `dt_type: cfl` row is
         moved to "silently wrong": the shallow-water wave speed is a placeholder (speed of light),
         and the H1 dynamics has none;
       - `configuration.md`: the cfl and model-type limitations.
     - **Tests:** `tests/unit/test_advection_dynamics.py`:
       - setup and dispatch; the later-step `NotImplementedError`s;
       - rhs = Σ `lie_derivative` (Hdiv and DGV velocity);
       - weak = strong for continuous fields, every quantity type, 1D/2D (quads and triangles)/3D;
       - exact density totals over RK4 steps (LU) in 1D/2D/3D;
       - centred energy within the RK4 error, and the translated profile approaching the exact
         solution;
       - `run_model` output; the CFL spacing and speed.
3. **Time-dependent velocity:**
   - the aux mode, `velocity_mode` detection, `advection-deformation` and
     `advection-compression`;
   - tests:
     - the aux velocity at each RK stage equals the projected `u_ic(t_n + c_i dt)`;
     - `auto` picks `fixed` for time-independent ICs and `aux` otherwise;
     - aux and fixed give identical results for a time-independent velocity;
     - gradient and HVP Taylor tests through the aux velocity.
   - Notes (done, py_compile only; tests to be run on Firedrake):
     - **`AdvectionDynamics` (aux mode):**
       - an aux space with `u` (the velocity space); `compute_aux_expressions` gives
         `(û, u) = (û, u_ic(t))`, with `t` the time stepper's Constant, which the stage
         substitution maps to `t + c_i dt`;
       - the aux variable is reported through `get_dfdx_aux_var_list` and selected only by the
         `model` term;
       - `transport_velocity` uses `x['u']` in the aux mode and the fixed Function otherwise.
     - **One projection for both modes:** `project_velocity(t, target)` is the L2 projection
       (`harmonic_forms.l2_project`), the same as the aux solve. `initialize` uses it too
       (step 2 interpolated where it could), so the fixed and aux modes agree to round-off for
       steady velocities. In the aux mode `initialize` also writes the initial guess into `x['u']`.
     - **Mode resolution:** `auto` → `fixed` for steady velocities, `aux` otherwise. `fixed` with a
       time-dependent velocity is a `ValueError`, since it would freeze the velocity at `t0`.
     - **`get_max_wavespeed`:** in the aux mode it samples `WAVESPEED_SAMPLES` times over the
       IC's velocity period (`velocity_sample_times`), because a ramp amplitude vanishes at `t0`.
       `AdvectionModel.get_max_wavespeed` raises for a zero velocity (no CFL step).
     - **Diagnostics:** the `velocity` diagnostic is the projection of `u_ic` at the output time.
       The aux variable of the state holds the last stage's value, which is not the value at the
       output time.
     - **Tests** (`tests/unit/test_advection_velocity.py`):
       - `auto` detection; `fixed` with a time-dependent velocity is an error;
       - every RK4 stage's aux velocity is the projection of `u_ic(t_n + c_i dt)`;
       - aux and fixed give the same steps for a steady velocity;
       - exact density total with a time-dependent velocity, and the `velocity` diagnostic;
       - `run_model` in the aux mode;
       - the wavespeed sampling;
       - IC gradient and HVP Taylor tests through the aux velocity.

       `tests/gradient_helpers.build_model` / `setup_problem` take an optional `parameters`
       dict. `test_advection_dynamics.py` was updated: the aux mode no longer raises.
4. **Statistics and diagnostics:**
   - the full `AdvectionStatistics` and `AdvectionDiagnostics` (§4.5, §4.6);
   - tests:
     - density totals are conserved to round-off with direct solves;
     - the 0-form total changes only for divergent `u` (compression IC);
     - energy is conserved with centred fluxes and divergence-free `u`, and decays with upwinding;
     - min/max and positivity statistics are correct on known fields;
     - `l2error_*` is NaN where undefined.
   - Notes (done, py_compile only; tests to be run on Firedrake):
     - **`AdvectionStatistics`:**
       - `energy_<a>` for every quantity; `total_<a>`, `min_<a>`, `max_<a>` (dof extrema over all
         ranks) for 0-forms and densities;
       - `l2error_<a>` when the IC has an exact solution; NaN at the times where it is unknown
         (`exact_at` reads the IC's `exact_times`);
       - the `CellPositivity` extrema of the densities.
       - The forms are built once in `create_statistics`, in the shared time Constant, so the
         exact solutions are evaluated at the current time.
     - **`AdvectionDiagnostics`:**
       - `velocity`, `div_velocity`, `<a>_exact`, `<a>_error` (zero fields where the exact
         solution is unknown), and the positivity fields;
       - the projections use `LinearVariationalSolver`s built once (`_Projector`, solver
         parameters `advdiag`: LU) and reassemble only the right-hand side each output.
     - **Other files:** `dimswe/parameters.py` gets `overall_solver_parameters['advdiag']`.
       `test_advection_dynamics.py` now checks name subsets, not the exact step-2 lists.
     - **Tests** (`tests/unit/test_advection_statistics.py`):
       - the names per quantity type, with and without an exact solution;
       - energy, totals and dof extrema on hand-set states, and a small initial error;
       - the exact and error diagnostics;
       - density totals to round-off for steady, time-dependent and divergent velocities;
       - the 0-form total kept for divergence-free `u` and changed for the compression flow;
       - centred energy within the RK4 error; strictly decaying DG energy with `sign` upwinding;
       - NaN errors between the deformation's exact times, and zero error fields there;
       - `run_model` writes every statistic.
5. **Natural boundaries:**
   - the `MetriplecticBCConfig` hook (essential rejected), the BoundaryTrace terms and
     `boundary_flux_<dens>`;
   - tests:
     - the 1D/2D translation through an inflow/outflow box matches the exact solution to
       discretization accuracy;
     - the mass budget equals the boundary flux to round-off;
     - essential faces raise.
   - Notes (done, py_compile only; tests to be run on Firedrake):
     - **`metriplectic_bcs.MetriplecticBCConfig.from_parameters`:** accepts `variables=None`
       (models without a momentum variable). Essential faces are then a `ValueError`.
     - **`AdvectionModel._boundary_config`:** reuses that parser (every face needs a type), with a
       fixed boundary quadrature degree.
     - **`AdvectionDynamics.boundary_trace`:** `BoundaryTrace(natural measure, u_ic(t), a_ic(t))`,
       or a `None` exterior value with `boundary_data: homogeneous`. `t` is the time stepper's
       Constant, so the stages get their own times.
       - The boundary velocity is the analytic IC velocity also in the aux mode; the interior
         transport uses the projected aux velocity.
       - The budget identity holds because the flux statistic uses the same boundary velocity
         and the interior facet terms cancel for any velocity.
     - **`AdvectionDynamics.boundary_flux`:** the density's boundary terms tested with 1
       (`boundary_transport_terms`), giving `boundary_flux_<dens>` in `AdvectionStatistics`.
     - **Tests** (`tests/unit/test_advection_boundaries.py`):
       - the boundary configuration: essential, missing and periodic cases are errors;
       - the mass budget equals the boundary flux to round-off (1D, 2D, homogeneous data);
       - translation out through a face in 1D and 2D: the error drops by more than 2.5 per
         refinement, and the total changes by the time-integrated flux;
       - the 2D bounded rotation converges;
       - a cosine-amplitude rotation (aux mode) on a bounded mesh keeps the budget identity.

       `test_advection_dynamics.py`: bounded meshes no longer raise; missing faces do.
6. **Run/plot integration:**
   - the example cfgs, `plot_advection.py`, the `plot_model.py` branch, and the vector hook in
     `plot_adv_dens.py`;
   - integration tests: `run_model` on both test cfgs (checkpoint, VTK, statistics names, finite
     values) and `plot_advection` on the output, skipping when matplotlib is missing, as
     `test_plot_elliptic.py` does.
   - Notes (done, py_compile only; tests to be run on Firedrake):
     - **`dimswe/plotting/plot_advection.py`:**
       - per-quantity statistics figures (energy, total, min/max; L2 error in a second panel,
         NaNs skipped), boundary fluxes, positivity;
       - in 1D/2D: animations of the state, aux and diagnostic fields, and the numerical-vs-exact
         pair at the last output step with a known exact solution (`last_exact_output_step`),
         plus static plots on request;
       - 3D: statistics only.
       - It is exported from `dimswe.plotting` (with an `__all__`).
     - **`plotting.vector_variable_names(model)`:** the model's `get_vector_variable_names`, or the
       shallow-water default (`m, v, u, F`). `plot_adv_dens` uses it in place of its hard-coded
       list, with unchanged behaviour for the shallow-water models.
     - **`plot_model.py`:** an `advection` branch. Unknown model types, and metriplectic models
       with other Hamiltonians, now raise `ValueError`; they used to do nothing silently.
     - **Cfgs:**
       - root: `advection.cfg` (annotated; deformation on the periodic square, with a commented
         bounded-rotation alternative), `advection-rotation-3d.cfg` and `advection-reversing.cfg`;
       - tests: `tests/advection.cfg`, `tests/advection-td.cfg` and `tests/advection-rotation.cfg`.
       - The leftover `type: metriplectic #metriplectic advection` comments in 14 cfgs now list
         the real types.
       - Departure from §4.9: the optional `advection-1d.cfg` was not added; the 1D cases are
         covered by the unit tests.
     - **Tests** (`tests/integration/test_advection_model.py`):
       - `run_model` on the three test cfgs (checkpoint fields, VTK, finite statistics; NaN errors
         only between the deformation's exact times);
       - a 3D rotation variant;
       - the root cfgs build;
       - `plot_advection` (2D: every figure; 3D: statistics only);
       - the `plot_model.py` dispatch and its unknown-type error;
       - the shared vector rule.
7. **Workflows:**
   - the `common.py` vector and fixed-field hooks, `validate`/`plot_validation`/`compare_runs`
     updates, `advection_convergence.py`/`.sh`, the example sweep and optimize cfgs;
   - tests:
     - the convergence workflow on 2-3 coarse levels reaches the expected rates for translation:
       about order+1 for densities with upwinding, order for 0-forms (centred CG on smooth data
       shows order+1 on uniform meshes; the test checks ≥ order);
     - the summary is readable by `plot_convergence`;
     - the optimization example parses and runs one iteration.
   - Notes (done, py_compile only; tests to be run on Firedrake):
     - **`workflows/common.py`:**
       - `vector_names_for(model)`; `is_vector_quantity(name, vector_names=None)`, whose default
         is still the shallow-water names;
       - `FIXED_FIELDS` (now with `velocity`, `div_velocity`), `REFERENCE_FIELD_SUFFIXES`
         (`_exact`, `_error`) and `is_fixed_field`.
     - **Callers:**
       - `validate.py` and `plot_validation.py` use `is_fixed_field`; their duplicate
         `FIXED_FIELDS` are removed;
       - `compare_runs.py` stores each run's vector names in its context and passes them to the
         panel functions (`run_vector_names`);
       - `plot_validation.scalar_view` already treated vector-shaped Functions as vectors.
     - **`plot_elliptic.plot_convergence`:** generalized to advection summaries.
       - `error_names` also picks up `l2error_*` series, with generated styles (`series_style`).
       - `summary_expected_rates` reads `summary['advection']['expected_rates']`, and
         `summary_title` adapts. Elliptic summaries plot as before.
     - **`workflows/advection_convergence.py` / `.sh`:**
       - the built-in cases (`CASES`, every quantity type: translation, rotation, cosine rotation,
         3D rotation, strain, shear, cosine shear, moving centre, helix);
       - a fixed CFL number with dt scaled per resolution and the same final time (`time_steps`);
       - statistics at the first and last step; final errors read with NaNs skipped;
       - the summary in the elliptic layout plus an `advection` section.
       - The expected rate is the order r for every quantity. This corrects §5's "order + 1 for
         densities": the DG space of the complex has degree r - 1, so rate r is the lower bound.
     - **IC-parameter optimization:** the profile parameters (`cx`/`cy`/`cz` centre offsets,
       `width`, `amplitude_value`, and the background) stay symbolic (`_scalar`), so
       `ParametricInitialCondition` can differentiate them. `tests/advection.cfg` declares
       `cx`/`cy`.
     - **Examples:** `advection_sweep.cfg`, `advection_truth_sweep.cfg`,
       `optimize_advection_ic.cfg`, registered in `test_optimization_workflows.py`;
       `workflows/README.md` has an "Advection workflows" section.
     - **Departure from the plan:** the optimization example is checked by spec validation and by a
       direct Taylor test of the `(cx, cy)` gradient, not by running `optimize_params.py` for
       one iteration (that needs the generated truth manifest).
     - **Tests** (`tests/unit/test_advection_workflows.py`):
       - the common hooks;
       - CFL steps and the cases; refinement parameters and expected rates;
       - the final-error reader; `plot_convergence` on an advection summary;
       - a two-level translation sweep (marked slow);
       - the IC-parameter Taylor test.
8. **Docs** (§4.10), and the docs build test (`tests/integration/test_docs_build.py`) updated for
   the new page and modules.
   - Notes (done; the docs build could not be run here, so the RST was checked by hand and with a
     scan for substitution-like `|...|` pairs, which broke the build before):
     - **`docs/sphinx/theory/advection.md`** (in the theory toctree after `metriplectic`):
       - the equation and the quantity table; the velocity modes; the conservation properties;
       - boundaries; the affine-flow exact solutions; the ICs; the statistics and diagnostics;
       - limitations.
     - **`configuration.md`:**
       - an `advection` column in the "Which blocks a model uses" table, and the `model.type` row;
       - the subsections `cfg-advection` (model keys) and `cfg-advection-ics` (IC names and
         keys);
       - the model-type limitation updated.
     - **`api/index.rst`:** `dimswe.advection`, `dimswe.advection_config`,
       `dimswe.advection_initial_conditions`, `dimswe.plotting.plot_advection` and
       `workflows.advection_convergence`.
     - **Other docs:** `getting_started.md` (the root cfgs, convergence summaries); `README.md`
       (an advection bullet group); the `dimswe/__init__.py` and `Model` docstrings;
       `TODO-documentation.md` (the old limitations marked fixed).
     - **Docstrings:** five `|u|` / `|X - c|` uses rewritten as `abs(...)` (they are RST
       substitution references).
     - **`known_bugs.md`:** nothing left to remove (step 2 did it).
     - **`tests/integration/test_docs_build.py`:** checks `theory/advection.html` and the autodoc
       entries of `dimswe.advection`, `dimswe.advection_initial_conditions` and
       `dimswe.plotting.plot_advection`.

## 6. Testing plan

New files, following `AGENTS.md` naming; the shared fixture `make_advection_parameters` goes in
`tests/conftest.py`.

- `tests/unit/test_advection_config.py`:
  - validation errors for every bad key;
  - the defaults;
  - spaces per (degree, bundle, complex) in 1D/2D/3D.
- `tests/unit/test_advection_initial_conditions.py`:
  - profile values;
  - k-form shaping (index sets, both complexes);
  - exact solutions equal `get_value` at `t = 0`, and `get_value(t) = exact(t)` for later `t`;
  - translation exactness (`a(x, t) = a(x - u t, 0)`) and the deformation period;
  - **strong residual of the affine/rotation solutions:**
    - `∂_t a_ex + L_u a_ex = 0` to round-off, via `ufl.diff` and `lie_derivative_expr`;
    - cases: every degree k = 0..dim, both 2D complexes and CV;
    - flows: 2D and 3D rotation (tilted axis), strain and shear, each with the `constant`,
      `cosine` and `ramp` amplitudes; rotation about a moving centre in 2D, normal to the axis
      in 3D, and the 3D helix;
  - **affine flow helper:** `F(t) G(t) = I`; `F' = A(t) F` and `g' = A(t) g + b(t)` hold
    symbolically (via `ufl.diff`); the `cosine` amplitude returns every quantity to its initial
    value at `t = T`; the helix velocity has `ufl.diff(u, t) = 0` (fixed mode) while the normal
    translation does not (aux mode);
  - **rotation properties:** `R(t)` is orthogonal with `det = 1`; after one period the exact
    solution equals the initial state; a constant 1-form/2-form proxy rotates by `R(t)` (for
    example, `dx` turns into `cos θ dx + sin θ dy` after the angle `θ`, in the grad-curl proxy);
  - **proxy discrimination:** for strain and shear the covector and flux exact solutions of the
    same initial proxy differ, and swapping the two rules fails the residual check. This guards
    the convention.
- `tests/unit/test_advection_dynamics.py`:
  - **rhs:** equals the sum of `lie_derivative` terms; strong-form consistency for continuous
    fields with constant `u`; Hdiv vs DGV velocity give the same strong limit;
  - **conservation:** the density total exactly (periodic and walls); the 0-form total exactly only
    for divergence-free `u`; the energy norm with centred fluxes and divergence-free `u`;
  - **dissipation:** non-negative with upwinding;
  - **velocity:** stage-time velocity in aux mode; fixed vs aux equivalence.
- `tests/unit/test_advection_statistics.py`: names and values on hand-built states, MPI-safe
  min/max (serial run), NaN handling of the error statistic.
- `tests/unit/test_advection_gradients.py`: IC-field gradient and HVP Taylor tests on
  `tests/advection-td.cfg`, with `tests/gradient_helpers.py`, the smooth upwind switch and LU
  solves.
- `tests/integration/test_advection_model.py`:
  - `run_model` on both test cfgs;
  - convergence of the translation case to its exact solution;
  - **2D rotation, bounded square with natural faces:**
    - `l2error_*` decreases at the expected rate on two refinements for a density, a 0-form,
      both 1-form complexes and CV;
    - one full period returns the initial state to discretization accuracy;
  - **3D rotation** (4³ and 8³, order 1, a few steps): `l2error_*` for degrees 0-3 and CV
    decreases under refinement;
  - **time-dependent exact flows** (aux velocity mode, compared with the exact solution at every
    statistics step, not only at `t = T`):
    - 2D reversing shear: `l2error_*` decreases under refinement; the final state is close to the
      initial state;
    - 2D rotation about a moving centre: `l2error_*` decreases under refinement;
    - 3D helix (fixed mode): `l2error_*` decreases under refinement;
  - natural inflow/outflow in 1D;
  - `plot_model.py` dispatch;
  - the `advection_convergence` CLI;
  - the optimization example.
- Existing tests to update:
  - `test_docs_build.py`: the new page and modules;
  - `test_optimization_workflows.py`: the new examples;
  - `test_plot_adv_dens`-style tests, if any, for the vector-name hook;
  - `test_workflows.py`: `is_vector_quantity` with a model.

## 7. Decisions (proposed; confirm before step 1)

1. **Velocity in an aux variable** (exact stage times and adjoints for free), with the `auto`
   fixed-Function fast path for time-independent velocities.
2. **Natural BCs only** (inflow from the IC, free outflow); essential faces rejected.
3. **Statistic names:** `energy_<a>`, `total_<a>`, `min_<a>`, `max_<a>`, `l2error_<a>`, plus
   the existing positivity and boundary-flux names.
4. **Min/max are degree-of-freedom extrema,** not pointwise extrema.
5. **No forcing terms;** `forcing_terms` must be empty.
6. **New modules** `dimswe/advection.py` and `dimswe/advection_initial_conditions.py`, rather
   than extending `models.py`, `diagnostics.py`, `statistics.py` and `initial_conditions.py`
   with more classes.
7. **The CV n-form** (DGV) is included, since it is implemented; `VV` forms and lower-degree `CV`
   forms are not.
8. **Velocity parameters** are not optimizable in this push (frozen at the model's IC).
9. **Exact solutions of affine flows** (§1.5): the rotation ICs (2D and 3D, including rotation about
   a moving centre and the 3D helix) and the strain/shear ICs, with time-dependent amplitudes,
   run on bounded meshes with exact natural inflow data, since these flows are not periodic.
   Their k-form proxy solutions are checked against the strong equation in the tests, rather
   than trusted.

## 8. Explicitly out of scope

- `VV` forms and `CV` forms below top degree (they still raise `NotImplementedError`).
- Limiters / bound preservation: positivity of densities done (`docs/sphinx/theory/positivity_limiter.md`, PR #46);
  other bounds (maxima, lower-degree forms) are still only reported.
- Strong (essential) inflow data.
- Coupling to the shallow-water models (the velocity is prescribed, not dynamic).
- 3D plotting.

## 9. Deferred / future work

- **Velocity as model coefficients:** for example `advection.treat_as_coeffs` making `u0`, the
  rotation rate, or a velocity field a coefficient. The aux formulation makes the coefficient
  gradient automatic. Plan it together with the `opt_helpers.coefficient_paths` assumption that
  coefficients live in forcing terms.
- **Essential inflow BCs** for traced k-forms (the open essential faces of TODO-diff-forms §9, done for the velocity, are the model).
- **Stabilization for 0-forms** (SUPG), shared with the CF/LP 0-form tracers.
- **More exact-solution cases:** affine flows whose `A(t)` do not commute at different times (no
  closed form; a numerically integrated `F(t)` would make the exact solution non-UFL), and
  non-linear centre paths `c(t)` (supported by the formula, not built in).
