# TODO: CF and LP models on the differential-forms infrastructure

Goal: rewrite the curl-form (CF) and Lie–Poisson (LP) metriplectic models (variables, transport
operators, Poisson brackets, Hamiltonian derivative spaces, diagnostics, Coriolis, boundary
conditions) in terms of the form-degree-aware utilities built for the elliptic problems
(`dimswe/differential_forms.py`, `dimswe/boundary_conditions.py`, `DeRhamComplex`). This removes the
hard-coded 2D/planar operators (`rot2D`, `skewgrad`, `curl2D`, `dim == 3: raise`) and the
"1-forms vs (n-1)-forms" hacks. It also adds essential and natural boundary conditions whose
(possibly time-dependent) values come from the initial condition.

Status: plan only, no code written yet. Per AGENTS.md, only `py_compile` can run in the authoring
environment. Every test listed here has to be run by the user on a Firedrake install.

Scope decisions (resolved):

- The CF velocity stays in H(div) (the (n-1)-form proxy). There is **no** H(curl) velocity option.
- The H1 model (`advdens-cf-h1`, `AdvDensVariables_CF_H1`, `AdvDensCF_H1_Dynamics`, its
  diagnostics/statistics) is **out of scope** and must keep working unchanged.
- Essential (Dirichlet) and natural BCs are in scope for CF and LP. Boundary values come from
  `initcond.get_value(mesh, t)` and may depend on time.
- `n`-forms (DG densities, the LP momentum) have no trace, so they reject essential faces. LP,
  whose variables are all `n`-forms, therefore accepts only natural faces. **Superseded (2026-12-24):** LP takes essential
  faces as weak walls, and `advdens-cf-h1` as strong ones (`docs/sphinx/theory/metriplectic.md`, boundaries).
- Boundary data are frozen for IC-parameter gradients. The time derivative of the boundary data
  comes from `ufl.diff`. New code goes in new modules (`dg_forms.py`, `metriplectic_bcs.py`).
- Transport of **scalar-valued k-forms for every k = 0, ..., dim** (1D: 0, 1; 2D: 0, 1, 2; 3D:
  0, 1, 2, 3) is a core deliverable, in the conforming spaces `form_space(k)` only (no
  broken-space option), for active and inactive advected quantities (§1.3, §4.3).
- `linear_rhs` is **not** part of this push. It will be fixed together with the future time
  stepper that uses it (§8).

## 0. Current state (what is being generalized)

| Piece | Where | Problem |
| --- | --- | --- |
| `get_diff_form_space(spaces, bundle, degree, dim, nm1)` | `variables.py` | Boolean `nm1` instead of the 2D complex. `DiffFormVariablesBase` always passes `nm1=True` ("NEED TO HANDLE 1-FORMS VS N-1 FORMS"). `VV`/`CV` bundles of degree 1..n-1 point at `HdivV`/`HcurlV`, which `DeRhamComplex` never sets. |
| `CFVariablesBase`, `LPVariablesBase`, `AdvDensVariables_CF/_LP` | `variables.py` | Parallel lists (`names`, `bundles`, `degrees`, `dhdx`, `dsdx`) are passed around positionally. The momentum-like variable is hard-wired. |
| `Hamiltonian_Base.get_spacelist` | `hamiltonians.py` | dH/dx spaces are the first `len(dhdx_var_list)` state spaces, which depends on variable order. |
| `SVLieDerivative` | `transport_operators.py` | Only top forms (`degree == dim`). No `ds` terms. Facet/cell scaling goes through `afac_edge`/`afac`. |
| `VVLieDerivative` | `transport_operators.py` | Every branch raises, and the function would otherwise hit `UnboundLocalError` (listed in `known_bugs.md`). |
| `CVLieDerivative` | `transport_operators.py` | Only covector n-forms (LP momentum). No `ds` terms. |
| `LiePoisson_AdvectedQuantities_Bracket` | `poisson_brackets.py` | Coriolis term is `rot2D(u)`, so 3D raises. Bundle dispatch is an `if` chain repeated twice. |
| `CurlForm_AdvectedQuantities_Bracket` | `poisson_brackets.py` | The upwinded vorticity term is written out by hand with `rot2D`/`skewgrad`/`nperp` (2D planar only). The `q` aux equation uses `skewgrad`/`curl` by `dim`. 3D raises. |
| `AdvDensDiagnostics_CF/_LP` | `diagnostics.py` | PV/vorticity use `skewgrad`/`curl` by `dim`, with spaces picked by hand (CG/Hcurl). |
| Coriolis field | brackets, diagnostics | `Function(CG)` in 2D. In 3D it is `Function(CGV)` with the comment "PRETTY UNCLEAR ACTUALLY". Decision: keep it in 2D only, and drop it in 1D/3D (§1.5). |
| Boundary conditions | transport code, time steppers | "MISSING BOUNDARY TERMS - ds". There is no DirichletBC support anywhere in `timestepping.py`/`assembly.py`. Only fully periodic meshes are correct. |

Already available and reusable:

- `differential_forms`: `normalize_complex`, `is_scalar_form`, `form_space`,
  `exterior_derivative`, `codifferential`, `boundary_pairing` (the `B_k` of
  `(dw, z) = (w, δz) + ∫ B_k(w, z)`), `constant_form_proxy`, `surface_normal` (manifold-aware
  `skewgrad`/`curl2D`/2D cross product), `apply_weight`.
- `boundary_conditions`: face registry (`get_boundary_registry`, `parse_boundary_conditions`,
  `faces_of_type`, `measure_for`, `face_bcs_by_direction`), the essential-BC pattern of
  `build_essential_bcs` (`DirichletBC` per face with the extruded `bottom`/`top` handling), and
  `_data_in_space` for elements that cannot be interpolated (RTCF/NCF/BDMCF...).
- `DeRhamComplex`: every FEEC family (Q, P-, P+, S), 1D/2D/3D, and immersed manifolds.
- Initial conditions: `IC.get_value(mesh, t)` returns UFL expressions in the time `Constant` `t`.
  The ERK stage substitution (`build_stage_substitutions`) already maps `t -> t + c_i dt` in every
  stage form, so boundary data written in terms of `self.t` get stage times for free.

## 1. Mathematical reference

### 1.1 Lie derivative, interior product, diamond

Cartan: `L_u a = i_u d a + d i_u a` for a scalar-valued k-form `a`.
Diamond (dual of the Lie derivative): `⟨b ◇ a, w⟩ = -⟨b, L_w a⟩`. In the code the diamond is
always "the Lie derivative with the test vector field in the velocity slot". The LP/CF brackets
already do this: `-SVLieDerivative(..., mtest, a, B_a, ...)`. Writing it this way keeps the bracket
antisymmetric by construction. It also means the "velocity slot" and the "upwinding velocity" stay
separate arguments, as they are today.

### 1.2 Interior-product proxy table (new; signs fixed by tests, §6)

`i_u` maps a k-form proxy to a (k-1)-form proxy. The rows below are written so that the proxies stay
the physical fields the code stores today. In particular, a density proxy `ρ` gives `i_u ρ ↔ ρu`, and
then `d_{n-1}(ρu) = div(ρu) = L_u ρ`. This holds in **both** 2D complexes, even though curl-div maps
`dx∧dy → -1`, because the sign cancels against the curl-div 1-form proxy map.

| case (a is a k-form) | `i_u a` | adjoint `i_u^* b` (`(i_u a, b) = (a, i_u^* b)`) |
| --- | --- | --- |
| k = 0 | 0 | — |
| k = n, scalar proxy ρ (all complexes) | `ρ u` (an (n-1)-form proxy; 1D: `ρ u`, a 0-form) | `u · b` (sign by test) |
| Hcurl 1-form (2D grad-curl, 3D), proxy w | `u · w` | `b u` |
| 2D curl-div 1-form (Hdiv proxy w) | `cross2d(u, w)` | `b rot(u)` (sign by test) |
| 2D grad-curl k = 2 | `ρ rot(u)` (Hcurl proxy) | `cross2d(...)` |
| 3D 2-form (Hdiv proxy B) | `B × u` (Hcurl proxy) | `u × b` |

Sanity anchors: 2D `L_u ρ = div(ρu)`; 0-forms `L_u φ = u · grad φ`; the 3D induction equation
`L_u B = curl(B × u) + u div B`; Hcurl 1-forms `L_u w = curl(w) × u + grad(u · w)` (3D).
On manifolds, `rot`/`cross2d` go through `surface_normal` as `_skewgrad`/`_cross_2d` already do.

### 1.3 Weak Lie derivative of scalar-valued k-forms (all k)

For `a` in the conforming space of k-forms `V^k = form_space(k)` (CG, Hcurl/Hdiv, DG) and `â` a
test function in the same space, the weak Lie derivative is built from Cartan's formula. The
`d i_u a` part is applied *weakly and cellwise* with upwinded traces. The `i_u d a` part is written
below in the same cellwise form, but for conforming spaces it is applied strongly (see below):

```
ℓ_h(u; a, â) = Σ_K (i_u a, δ â)_K + Σ_F Σ_± ∫_F B_{k-1}( \widetilde{i_u a}, â^± )      (d i_u a part)
             + Σ_K (a, δ(i_u^* â))_K + Σ_F Σ_± ∫_F B_k( ã, (i_u^* â)^± )              (i_u d a part)
             + exterior-facet terms (§1.6)
```

Here `ã` is the upwind trace `½((1+α)a⁺ + (1-α)a⁻)` with `α = alpha_s sign(v⁺·n⁺)`. For k = n the
second line vanishes (`i_u^* â` would be an (n+1)-form). The first line then reproduces the current
`SVLieDerivative` exactly:
`Σ_± â^± (ū · n^±) ã dS - (grad â, a u) dx`, using `B_{n-1}(w, z) = (w·n) z` and `δ_n = -grad`.
For k = 0 only the second line remains, which gives the advective form `u · grad a` (centred
for CG, see below). The intermediate degrees follow the same template, in the spirit of the upwind DG
schemes for Lie derivatives of differential forms (Heumann–Hiptmair):

- 1-forms in 2D (both complexes) and 3D;
- 2-forms in 3D (the induction-equation operator).

One code path covers every (k, dim, complex) through `exterior_derivative`, `codifferential`,
`boundary_pairing` and `interior_product`, with no per-case branches.

Only conforming spaces are supported. The terms then simplify as follows:

- **Second line (`i_u d a`).** `V^k` makes exactly the trace of `a` that enters `B_k` continuous
  (the value for CG, tangential for Hcurl, normal for Hdiv), so `ã = a` there. The global `d a`
  exists, and by cellwise integration by parts the second line equals the strong volume term
  `Σ_K (d a, i_u^* â)_K`. Implement it in this strong form, with no facet terms, and test the
  equivalence (§6). For k = n the term is absent.
- **First line (`d i_u a`).** `i_u a` is not conforming in `V^{k-1}`. For example, `u · a` for an
  Hcurl `a` jumps with the normal part of `a`, and `ρ u` for a DG density jumps entirely. This line
  therefore keeps its facet terms, with the upwinded trace of `i_u a`, and **this is where upwinding
  enters**. For k = n (DG) it is the current upwind DG scheme.
- **k = 0 (CG).** The first line is absent, so the scheme is the centred Galerkin advection
  `(u · grad a, â)`, with no upwind dissipation (energy-neutral, like the rest of the bracket) and
  no upwinding available. Document this caveat. Stabilization (for example SUPG) is deferred (§9).

Every (k, dim, complex) case is validated against the strong form and by convergence tests (§6)
before the corresponding cfg is accepted. All cases are in scope.

The same building block, "cellwise weak δ with an upwinded trace", is the CF upwinded vorticity
term. In 2D, with `φ = (v̂ · F^⊥)/ρ` (the current `Fpart`):
`∫ ζ φ = -(v, skewgrad φ)_K + Σ_± ∫ φ^± cross2d(n^±, ṽ)`, and the second term is exactly
`boundary_pairing(φ, ṽ, 0, 2, 'curl-div', n)` (the current `nperp` term). In 3D the same call with
k = n-2 = 1 gives `(n × φ) · ṽ`.

### 1.4 Bundle-valued forms (CV, VV)

`L_u (a ⊗ e)` = componentwise scalar Lie derivative + connection term:

- CV (covector-valued, e.g. momentum m, an n-form): `(L_u m)_i = d_j(u_j m_i) + m_j ∂_i u_j`.
- VV (vector-valued): `(L_u a)^i = (componentwise) - a^j ∂_j u^i`. Listed for reference only:
  **VV is not implemented in this push** (§4.3).

The current `CVLieDerivative` already has this structure. Its first facet/volume pair is the
componentwise SV term. The `- (u·ã)(â_avg·n)` facet term and the `+ (a ⊗ â) : grad u` volume term
are the connection term, integrated by parts for a discontinuous (DG) `u`. The plan is to split them explicitly
(`componentwise_lie_derivative` + `connection_term(bundle, ...)`), so that a future VV
implementation only needs the connection sign and transpose. Only CV k = n is implemented. CV of
other degrees and VV of every degree raise `NotImplementedError`.

### 1.5 CF velocity as an (n-1)-form, and Coriolis (2D only) as a 2-form

The CF velocity `v ∈ H(div)` (stored as the physical velocity vector) is the **(n-1)-form proxy**.
In 2D it lives in the 1-form space of the **curl-div** complex
(`form_space(spaces, n-1, dim, 'curl-div')`, the existing `nm1=True`). The complex is therefore fixed
for CF and LP (2D: `'curl-div'`, 1D/3D: `None`) and is not a cfg option. With this:

- vorticity is weak in `V^{n-2}` (CG in 2D, Hcurl in 3D):
  `(q̂, ρ q) = s (d_{n-2} q̂, v) + (q̂, f)`, which is the elliptic σ-equation pattern with sign `s`
  fixed by the table (2D curl-div: `s = -1`, giving the current `-(skewgrad q̂, v)`);
- `F = δH/δv` lives in `V^{n-1}` like `v`; density transport is `d_{n-1} F = div F`;
- the vorticity term is written via `interior_product` (§1.2).

**Coriolis is 2D only.** The 1D and 3D CF and LP models have **no Coriolis term**. In 2D, `f` is
a 2-form: in CF it is added to the vorticity, so it lives in `V^{n-2} = CG` (as now), and in LP the
term `fρ u^⊥` becomes `ρ i_u(f)` (`interior_product` of a 2-form, §1.2). This removes `rot2D` from
both brackets. In 1D and 3D the brackets create no Coriolis `Function` and do not read
`varexpr['coriolis']`. If an IC provides a nonzero `coriolis` there, log that it is ignored. The 3D
`raise` goes away because the 3D brackets have only the vorticity and transport terms.

### 1.6 Boundary conditions: what essential and natural mean per variable

Faces use the elliptic registry and per-face types (`'essential' | 'natural'`). What a type means
depends on the space of each variable, following the trace that the space carries:

| variable (space) | trace | essential face | natural face |
| --- | --- | --- | --- |
| CF `v`, `F` (H(div), (n-1)-forms; 1D: CG) | normal component `v·n` | `DirichletBC` on the normal trace: `v·n = g·n` with `g = v_ic(t)`, and `F·n = (h_b g)·n` with the upwinded boundary depth `h_b` (decided, see below) | no constraint; exterior-facet terms with the exterior state from the IC |
| CF `q` (`V^{n-2}`, when `upwind_v: false`) | tangential trace | `DirichletBC` from the IC PV | weak |
| LP `m`, `u` (DG vectors) | none | rejected (`n`-form, no trace): cfg error; since 2026-12-24 a weak wall | same |
| advected scalar k-forms of every degree in `form_space(k)` (densities, tracers), and their `B_a` | depends on the space, but never constrained | always weak: inflow/outflow with IC exterior state (on an essential CF face with `g_v·n = 0` the flux terms vanish identically). Essential faces do not create `DirichletBC`s for advected quantities, because imposing data on outflow parts would over-determine the transport problem. | same |

Exterior-facet terms (`ds`, through `measure_for` for each face) are the interior-facet terms of
§1.3 with `(+)` = interior trace and `(-)` = exterior state `a_ext(t)` taken from
`initcond.get_value(mesh, t)`, upwinded with the normal velocity. This gives:

- inflow faces: data from the IC;
- outflow faces: the interior value;
- wall faces (`g_v·n = 0`): no mass, entropy or tracer flux.

Antisymmetry, and therefore energy conservation, holds exactly only for walls. Open (natural)
boundaries give an energy budget with boundary fluxes. Natural BCs built this way are upwind
(characteristic-free) data. They are not guaranteed to be well-posed for subcritical
inflow/outflow, so document this and test only walls and supercritical/advective cases first.

Boundary data provider (§4.7): `BoundaryData.evaluate(xvars, t)` evaluates `initcond.get_value(mesh, t)`
for the state variables (implemented in step 7). The IC needs no extra keys.

Essential CF faces (decided after step 7; **implemented differently on 2026-12-31**, see §9). **Step 8 implemented walls only** (`v·n = F·n = 0`, both
homogeneous DirichletBCs; see the step 8 notes). The open and time-dependent case below is future
work (§9), and may be superseded by a U-based CF formulation (Wimmer), where `U` is data-only:

- **Density transport on essential faces** uses the same boundary velocity as natural faces, the
  data velocity `u_b = g = v_ic(t)`. The density flux is `h̃_b g·n`, with `h̃_b` the upwinded
  boundary value: `h_ic` on inflow facets, the interior `h` on outflow facets. Using the interior
  `F/ρ` instead would put `h_ic` into the outflow flux through `F`'s BC.
- **`F`'s essential data** are `F·n = (h_b g)·n` with `h_b = exterior_upwind_trace(h, h_ic, g, n,
  alpha_s)`, the *same* upwinded depth as the transport flux. `F·n` then equals the mass flux on
  every facet: walls (`g·n = 0`) and open faces alike. `h_ic v_ic` was rejected because it
  disagrees with the mass flux on outflow facets.
- **Consequences** of this choice:
  1. **`F`'s data depend on the state** (the interior `h` on outflow facets). The aux solve uses
     the stage state, and its tangent/adjoint solves need the linearized data
     `δF·n = δh_b g·n` (the outflow part `δh g·n`, weighted by the upwind factor for
     `alpha_s < 1`) instead of homogeneous BCs (§4.8).
  2. **The data contain the facet-dependent upwind switch** `sign(g·n)`, so they cannot be
     interpolated or globally projected into H(div). Build them with a face-wise normal-trace
     projection: on the essential faces, solve `∫_f (F·n)(F̂·n) = ∫_f (h_b g·n)(F̂·n)` for the
     boundary DOFs (or a Firedrake `EquationBC`). On axis-aligned box faces `n` is the constant
     face normal, which also allows the upwind switch to be written as a cell expression if that
     is simpler.
  3. **`v`'s data** `g·n` stay state-independent: homogeneous BCs for its tangent/adjoint, and
     `ġ` for the stage increments, as planned.

## 2. Design overview

New/changed modules:

1. `differential_forms.py` (extend): `interior_product`, `interior_product_adjoint`,
   `lie_derivative_expr` (strong, via Cartan; for MMS and tests), and a `get_diff_form_space` that
   takes `complex` instead of `nm1`.
2. `dg_forms.py` (new, small composable functions):
   - `upwind_trace(a_int, a_ext, v, n, alpha_s)`;
   - `facet_pairing(...)`: `Σ_± B_k` on interior facets, via `boundary_pairing` with `('+','-')`
     restrictions;
   - `exterior_facet_pairing(...)`: registry faces with the IC exterior state (§1.6);
   - `cellwise_weak_d(...)` / `cellwise_weak_codifferential(...)`: cellwise integration by parts
     with an upwinded trace (§1.3; also the CF vorticity term).
3. `transport_operators.py` (rewrite): one `lie_derivative(form, velocity, a, ahat, upwind, boundary)`
   that dispatches on `form.bundle`. The SV branch is a single implementation of §1.3 for every
   degree k = 0..dim in the conforming space `form_space(k)`; the CV branch adds the connection term
   (§1.4); the VV branch raises `NotImplementedError` for every k. `SVLieDerivative`/`CVLieDerivative`
   stay as thin deprecated wrappers so `tests/unit/test_transport_operators.py` keeps passing
   unchanged.
   `DG1LimiterTransport` (used by the H1 model) is **not touched**.
4. `variables.py`: a `FormVariable` dataclass plus a `FormVariableSet` for CF/LP (§4.2).
5. `poisson_brackets.py`: brackets written with the operators above (§4.4, §4.5).
6. `metriplectic_bcs.py` (new): the cfg parsing, per-variable BC mapping (§1.6), and the IC-driven
   boundary data. It reuses `boundary_conditions.py` and is shared by the brackets (natural terms)
   and the time steppers (essential BCs).
7. `timestepping.py`, `assembly.py`: essential BC support in the explicit RK solves (§4.8).
8. `diagnostics.py`, `hamiltonians.py`, `models.py`: spaces from `FormVariable`, Coriolis (2D only) as a
   form, and cfg keys (§3).

Velocity as an object: replace `(u, afac_edge, afac)` with a small `TransportVelocity` dataclass
(`cell`, `facet`, `upwind`): LP gives `cell = u`, `facet = avg(u)`; CF gives `cell = F/ρ`,
`facet = avg(F)/avg(ρ)`, `upwind = v`. The formulas stay identical (linearity), but the calls are no
longer positional. On exterior facets, `facet` uses the interior trace (CF, with `F·n` fixed by the
essential BC) or the IC exterior state (natural).

## 3. Configuration

All new keys default to today's behaviour, so existing cfgs and truth checkpoints keep working.

```yaml
model:
  tracer_degrees: {}           # optional {tracer_name: k}, 0 <= k <= dim; default k = dim (DG density)
                               # Tracers always live in the conforming space form_space(k).
  tracer_complexes: {}         # optional, 2D 1-form tracers only: {tracer_name: curl-div | grad-curl};
                               # default curl-div (Hdiv). grad-curl puts the tracer in Hcurl.
  boundary_conditions: {}      # per face, registry names (left/right/bottom/top/back/front,
                               # inner/outer): essential | natural. Same parser as elliptic
                               # (parse_boundary_conditions). Every non-periodic face needs an
                               # entry; fully periodic meshes need none (default {}).
  boundary_data: initial-condition   # initial-condition (default) | homogeneous
                               # homogeneous: zero normal velocity on essential faces, and the
                               # interior state as exterior state on natural faces
```

Validation lives in one dataclass (`MetriplecticBCConfig`, like `EllipticConfig`) at model build
time:

- non-periodic faces without a BC type are an error;
- essential faces on `n`-forms are an error, since `n`-forms have no trace. In particular, an LP
  model (DG momentum and densities) with any essential face is rejected (until 2026-12-24; now a weak wall). In CF an essential face
  constrains only `v`/`F`, and the densities on it are handled by the flux terms (§1.6);
- `boundary_data: initial-condition` with an IC that does not provide the needed keys is an error
  that names the missing keys;
- the H1 model rejects `model.boundary_conditions` (out of scope);
- `tracer_degrees` outside `0..dim`, `tracer_degrees`/`tracer_complexes` for unknown tracers, and
  `tracer_complexes` for anything but 2D 1-forms are errors.

## 4. Implementation tasks

### 4.1 Form utilities (`differential_forms.py`)

- `interior_product(u, a, k, dim, complex)` and `interior_product_adjoint(u, b, k, dim, complex)`
  per §1.2, manifold-aware through `surface_normal`.
- `lie_derivative_expr(u, a, k, dim, complex)` = `d(i_u a) + i_u(d a)` (skipping absent terms, like
  `hodge_laplacian_expr`).
- `get_diff_form_space(spaces, bundle, degree, dim, complex)`: replace `nm1` with `complex`. Keep a
  keyword-compatible shim for the boolean during the transition (`tests/unit/test_meshes.py` calls
  it positionally with `False`; the H1 path does not use it). Raise a clear error for `VV`/`CV` of
  intermediate degree, since `HdivV`/`HcurlV` do not exist (rather than an `AttributeError`).
- `form_space` and `interior_product` take the complex **per variable** (a 2D 1-form tracer may use
  `grad-curl` while the CF velocity uses `curl-div`).
- Extend the module docstring's operator table with the `i_u` column.

### 4.2 Variables (`variables.py`)

- `@dataclass FormVariable`: `name`, `degree`, `bundle` (`'S'|'CV'|'VV'`), `role`
  (`'momentum'|'active'|'inactive'`), `dfdx_name` (`'F'`, `'u'`, `'B_h'`, … or None), `dsdx_name`,
  `complex` (per variable; 2D default `'curl-div'`).
  - `space(spaces, dim)` resolves to the conforming space via `get_diff_form_space`.
  - `has_trace(dim)` drives the BC mapping of §1.6.
  - `is_density` is true for k = dim. Only densities go into `density_names`, `CellPositivity`
    and the total-mass statistics. k < dim tracers get an L2-norm statistic instead (their proxies
    are vectors for 0 < k < dim and need not be positive).
- `FormVariableSet(VariablesBase)`: built from a list of `FormVariable` plus `dim` (complex fixed per
  §1.5). It derives `varlist`, `spacelist`, `dhdx_var_list`, `dsdx_var_list`, `density_names`, and
  the legacy `advected_quantity_*` / `inactive_advected_quantity_*` lists as read-only properties
  (existing consumers: brackets, statistics, positivity, physics). It also provides
  `dfdx_spacelist()`, the explicit space of each dH/dx variable, which replaces the ordering
  assumption in `Hamiltonian_Base.get_spacelist`.
- `CFVariablesBase`/`LPVariablesBase` become small factories: CF adds
  `FormVariable('v', dim-1, 'S', 'momentum', 'F')`, LP adds
  `FormVariable('m', dim, 'CV', 'momentum', 'u')`. `AdvDensVariables_CF/_LP` add densities as
  `FormVariable(name, dim, 'S', ...)`. Tracers use `model.tracer_degrees` and `tracer_complexes`
  (any k = 0..dim, conforming spaces).
- **Invariant:** for default cfgs, `varlist` order, names and spaces are identical to today's (needed
  for checkpoints, `ic_map_cache`, stage checkpoints, and optimization workflows).
- `AdvDensVariables_CF_H1` and the H1 shallow-water classes stay as they are. They keep deriving
  from `VariablesBase` and must not import anything new.
- Delete the commented-out CF/LP legacy classes in `variables.py` once the new set covers them. The
  MHD/Maxwell sketches move to §9 as form specs.

### 4.3 Transport operators (`transport_operators.py`, `dg_forms.py`)

- Implement `lie_derivative` for:
  - **SV, every k = 0..dim, every dim = 1, 2, 3, both 2D complexes, conforming spaces:** one
    implementation of §1.3. For k = n it reproduces the current form exactly. k = 0 gives
    `u · grad a`; 2D 1-forms are Hdiv (curl-div) or Hcurl (grad-curl); 3D 1-forms are Hcurl and 3D
    2-forms Hdiv (the induction operator). Manifolds go through `surface_normal`.
  - **CV k = n:** exact reproduction of `CVLieDerivative`.
  - **VV: nothing is implemented.**
    - `VVLieDerivative` (and the VV branch of `lie_derivative`) raises `NotImplementedError` for
      every k = 0..dim, as its first statement, with a message pointing to this file.
    - This replaces the current per-degree `if` chain, which ends in an `UnboundLocalError` path.
    - Keep the signature unchanged, so existing callers (the bracket loops) still resolve.

  CV of degrees other than n also keeps raising `NotImplementedError`, because it needs
  vector-valued Hcurl/Hdiv spaces, which do not exist.
- Config validation rejects `VV` advected quantities at model build time, with the same message,
  so a cfg never reaches the raise mid-assembly.
- Both bracket slots work for every SV degree:
  - the transport term `lie_derivative(a; u, â)`;
  - the diamond term `-lie_derivative(a; m̂ or v̂ as velocity, B_a)` for **active** k-forms.

  The diamond uses the test function in the velocity slot (§1.1). That slot is a DG vector (LP) or
  an Hdiv function (CF), so the interior-product cell and facet terms must accept either.
- The `i_u d a` part is the strong volume term `(d a, i_u^* â)` (§1.3). Keep the term list explicit
  and tested against the cellwise-integrated form.
- Every operator takes an optional `boundary` argument (from `metriplectic_bcs`) that adds the
  exterior-facet terms of §1.6. With `boundary=None` (periodic) the forms are bit-identical to
  today's.
- Keep the `order > 1` shortcut generic: skip a cell term when the test function's `δ`/`d` vanishes
  identically (piecewise-constant spaces), not by checking `order`. This keeps the "WHY IS SV LIE
  DERIVATIVE FAILING? ONLY FOR ORDER > 1" comment from the CF bracket in view. Investigate and
  either resolve or document it during this step.
- `VVLieDerivative`: replace the body with an unconditional `raise NotImplementedError` (see above),
  and update its docstring and the `known_bugs.md` entry accordingly.

### 4.4 LP bracket (`poisson_brackets.py`)

- `rhs` = `lie_derivative(m)` + Σ_active [`lie_derivative(a; u, â)` − `lie_derivative(a; m̂ as
  velocity, B_a)`] + Σ_inactive `lie_derivative(a; u, â)` + (2D only) Coriolis `(m̂, ρ i_u f)` +
  boundary terms.
- A single loop over `FormVariable`s, with no bundle `if` chains.
- Coriolis `Function` in CG, 2D only, as now. 1D and 3D have no Coriolis term (§1.5), so 3D no
  longer raises. Whether 3D LP is *useful* depends on 3D ICs (§9).
- Boundary terms: exterior state `(m_ext, a_ext)` from the IC. On walls (natural face with
  `v_ic·n = 0`, or the `homogeneous` mode), mirror the normal momentum so the mass flux vanishes. Pin
  down the exact wall flux in a test (no mass flux, energy conserved to round-off).

### 4.5 CF bracket (`poisson_brackets.py`)

- Upwinded vorticity term via `cellwise_weak_codifferential` (§1.3) with `φ = (v̂ · i-product of F)/ρ`.
  This must reproduce the current 2D expression term by term, and gives 3D (NCF velocity, Hcurl
  `φ`) from the same code. On boundary faces the trace of `v` is the IC exterior state (natural) or
  the interior trace (essential: only the normal component is fixed, and the tangential trace is
  upwinded with the IC state).
- Coriolis term `(v̂, f/ρ i_F)` via `interior_product`, **2D only**. In 3D the vorticity term uses the
  relative vorticity alone. 1D CF has neither (no vorticity, `n-2 < 0`), only the Bernoulli/diamond
  and transport terms.
- Density transport via `lie_derivative` with `TransportVelocity(F/ρ, avg F/avg ρ, upwind=v)`.
- `compute_q_expressions` (`upwind_v: false`) is written with `exterior_derivative(q̂, n-2)`, with q
  in `form_space(n-2)` plus the `B_{n-2}` boundary term with IC data. Enabled in step 8, together
  with the time-stepper support for aux variables with a state-dependent lhs.

### 4.6 Hamiltonians and diagnostics

- `Hamiltonian_Base.get_spacelist` uses `vars.dfdx_spacelist()` (only for `FormVariableSet`; the H1
  variables keep the current slicing).
- The TSWE Hamiltonians need no formula changes: they use `inner(v, v)`, `h * v`, and so on, and the
  proxies are the physical fields. Add a docstring note that this relies on the proxy convention of
  §1.2.
- Diagnostics (`AdvDensDiagnostics_CF`/`_LP`): PV, η, ζ in `form_space(n-2)` using
  `exterior_derivative`, plus the `B_{n-2}` boundary term with the IC velocity on non-periodic
  meshes. This removes the hand-picked CG/Hcurl spaces and `skewgrad`/`curl` dispatch. The LP
  diagnostics compute `v = m/h` first, as they do now. `AdvDensDiagnostics_CF_H1` is untouched.
  Without Coriolis (3D), absolute vorticity η equals relative vorticity ζ, so PV is `ζ/ρ`. In 1D
  there are no vorticity diagnostics (PV, η, ζ are not created).
- Statistics: add the boundary energy/mass flux integrals on non-periodic meshes, so tests can check
  budgets instead of conservation.
- Fix along the way (independent but touched): `Hamiltonian.initialize` is never called, so
  topography is zero (`known_bugs.md`). Call it from `MetriplecticDynamics.initialize`. **This changes
  results for TC5-type ICs**, so do it as a separate, clearly labelled commit after the
  equivalence tests (§6) pass.

### 4.7 Boundary data and BC objects (`metriplectic_bcs.py`)

- `MetriplecticBCConfig` (validated cfg, §3) holds the registry (`get_boundary_registry(mesh, ...)`)
  and the parsed face types.
- `BoundaryData`: built once with the model's time `Constant`. `state(t)` returns
  `initcond.get_value(mesh, t)` restricted to the state keys. `dfdx(t)` returns
  `hamiltonian.compute_raw_dfdx_expressions` at that state. Both are UFL in `t`, so the RK stage
  substitution (`t -> t + c_i dt`) applies to them automatically, in the forms and in the
  `DirichletBC` values.
- Time derivative of the data, needed for the stage increments (§4.8): `ġ = ∂_t g`, computed
  symbolically by evaluating `get_value(mesh, tv)` with `tv = ufl.variable(t)` and applying
  `ufl.diff(g, tv)`. Verify this works with every IC: some build data with Python floats or
  `conditional`s, and time-independent data just give `ġ = 0`. There is no finite-difference
  fallback: an IC whose data cannot be differentiated this way is an error at model build time
  that names the IC and key. Fix such ICs to build their data from `t`.
- `essential_bcs(W, kind, t)` returns the `DirichletBC`s for the trace-carrying variables
  (`v` and the aux `F`; `q` if ever enabled) on essential faces. It follows `build_essential_bcs`:
  mixed sub-space indices, extruded `bottom`/`top`, and `_data_in_space` for RTCF/NCF, which cannot
  be interpolated. `kind` is one of:
  - `'state'`: data `g` (`v`), and `(h_b g)·n` at the current state (`F`, face-wise trace
    projection, §1.6);
  - `'increment'`: data `ġ` (`v` only; `F` is an aux variable solved at the stage state);
  - `'homogeneous'`: zero, for the adjoint, tangent and second-order solves of `v`;
  - `'linearized'`: the tangent data `δh_b g·n` of `F` (for its tangent/adjoint/second-order
    aux solves), which are not homogeneous because `F`'s data depend on `h`.
- Performance: `_data_in_space` is an L2 projection. For time-dependent data on non-interpolable
  elements it would run every stage. Cache the solver (persistent assembler + factored boundary mass
  matrix) and skip it entirely when the data are time-independent (detect with `ġ == 0`).

### 4.8 Essential BCs in the time steppers (`timestepping.py`, `assembly.py`)

> **Status:** step 8 implemented the wall case only (homogeneous BCs on `v` and `F`), which needs
> neither `ġ`, the reset nor linearized data. The rest of this section describes the open and
> time-dependent case (future work, §9).

The explicit RK stage solves are `M F_i = r_i` (`AffineSolver` + shared `MassSolver`), with
`x_{n+1} = x_n + dt Σ b_i F_i`. The design is:

- **Forward stages:** solve the x-space increment `F_i` with `DirichletBC`s of kind
  `'increment'` (data `ġ(t + c_i dt)`). Solve the aux block (`F`) with kind `'state'` at the stage
  time and stage state (`F·n = (h_b g)·n`, §1.6).
- **Step update:** after `x_{n+1}` is assembled, reset its essential boundary DOFs to `g(t_{n+1})`.
  Without the reset, the RK sum of `ġ` only matches `g(t_{n+1})` to the order of the scheme. With
  time-independent data (walls), `ġ = 0` and the reset is a no-op. Keep it anyway, for robustness
  against round-off drift.
- **Initialization:** project the IC, then apply the `'state'` BCs, so `x_0` satisfies the BCs
  exactly.
- **Adjoint / tangent-linear / second-order adjoint stages:** `v`'s BC data do not depend on the state
  or the model coefficients, so its solves use `'homogeneous'` BCs on the same constrained
  operator. `F`'s data `(h_b g)·n` depend on the interior `h` on outflow facets. Its tangent aux
  solves therefore use the `'linearized'` data `δh_b g·n`, and its adjoint aux solves get the
  transpose of that boundary map: the adjoint of the constrained DOFs feeds back into the `h`
  adjoint through the outflow trace. The second-order solves follow the same pattern. Walls
  (`g·n = 0`) make all of this homogeneous. Test both walls and open faces in the Taylor tests. The final reset is an affine map `x -> P x + (I-P) g`, so its adjoint zeroes the boundary
  DOFs of `λ_{n+1}`. Apply that in `take_adjoint_step` / `take_second_order_adjoint_step`, and the
  corresponding `P` in `take_tangent_step`.
- **IC-parameter gradients:** if IC parameters are optimized (`ParametricInitialCondition`), the
  boundary data depend on them. The BC data are **frozen at the reference IC**. They are built once
  from the model's own IC and are not rebuilt from `ParametricInitialCondition`, so IC-parameter
  gradients/HVPs leave out the boundary sensitivity by design. Log a warning when IC parameters
  are optimized with non-periodic BCs and `boundary_data: initial-condition`, and document it in
  `theory/optimization.md`. Coefficient gradients are unaffected.
- **Operators:**
  - `MassSolver` and `mass_solver_key` (in `assembly.py`) gain a `bcs` argument. The matrix is
    assembled with Firedrake's symmetric BC elimination (`assemble(a, bcs=...)`), and the key
    includes the (face, sub-space) set. That way the LieSplit sharing still factors each
    constrained operator once.
  - The diagonal/cellwise fast paths only apply to L2 spaces. H(div) rows are not L2, so the
    constrained x-space goes through the direct path.
  - `AffineSolver`: the right-hand side gets lifted, and its BC rows get the data (or zero), before
    the solve.
  - The validation probe and the reference `LinearVariationalSolver` both take the same `bcs`, so the
    existing self-check covers the BC path too.
- **Only the explicit RK path gets BCs.** DIRK/implicit RK already raise, and `LieSplittingIntegrator`
  passes BCs to each sub-integrator. Forcing terms (`threewayphysics`) act on DG variables only, so
  they need no BCs. Document that a forcing term on `v` with essential faces would need them.
- Lumped/GLL mass (`lump_mass: true`): the constrained rows stay diagonal (identity). Check that the
  diagonal path handles the eliminated rows, or route BC runs to the direct path.
- Output/checkpoints: no change (BCs are re-derived from the cfg and IC on restart).

### 4.9 Models and cfg (`models.py`)

- `MetriplecticModel` builds the `FormVariableSet` from the cfg via a small factory
  (`get_metriplectic_variables(parameters, spaces)`). This replaces the nested
  `poisson_bracket × hamiltonian` `if`s ("EVENTUALLY GENERALIZE THIS TO CF OR LP VARIABLES WITH
  ARBITRARY ADVECTED QUANTITIES").
- `MetriplecticModel` builds `MetriplecticBCConfig` + `BoundaryData` and passes them to the
  brackets, diagnostics and statistics. It exposes `get_essential_bcs(kind, t)` /
  `apply_state_bcs(x, t)` to the time steppers through `Model` (`AdvDensH1Model` returns no BCs).
- Statistics/diagnostics selection keys off the bracket only.
- Tracer initial conditions for k-forms: a helper
  `tracer_form_value(profile, h, k, dim, complex, index_set)` in `initial_conditions.py`, used by
  `IC1D.set_tracers`/`IC2D.set_tracers` (and any future 3D base). The value depends on k:
  - `k = dim`: `h * profile`, as now;
  - `k = 0`: `profile` (a scalar, not a density);
  - `0 < k < dim`: `profile * constant_form_proxy(index_set, k, dim, complex)`.

  The index set comes from `initial-conditions.tracer_index_sets: {name: [x, ...]}` and defaults to
  the first k directions. Existing tracer ICs (k = dim) are unchanged. The boundary data for
  tracers come from the same expressions.
- Mesh: non-periodic mesh types (`rectangle`, `box`, radial meshes) are already built by
  `build_mesh`/`get_mesh_and_spaces` for the elliptic problems. Check that the CF/LP ICs accept
  them (domain bounds, `xs` conventions).

### 4.10 Docs

- `docs/sphinx/theory/metriplectic.md`: Lie derivative/diamond/interior-product section, the proxy
  table, the DG formulation (§1.3), and the boundary conditions (§1.6, energy budget,
  well-posedness caveat).
- `docs/sphinx/theory/time_stepping.md`: essential BCs in the RK stages (increment data, final
  reset, homogeneous adjoint BCs).
- `docs/sphinx/user_guide/configuration.md`: `model.boundary_conditions`, `model.boundary_data`,
  `model.tracer_degrees`, `model.tracer_complexes`.
- `docs/sphinx/theory/metriplectic.md` also gets the weak k-form Lie derivative (§1.3), with the
  the strong `i_u d a` term for conforming spaces, and the centred CG 0-form caveat.
- `docs/sphinx/known_bugs.md`: move `VVLieDerivative` from "Options that fail" (`UnboundLocalError`)
  to "Not implemented" (raises `NotImplementedError` for every k), and remove the "3D brackets", "Lie derivatives of
  0-/1-/2-forms", and "missing boundary terms" entries as they are fixed, and the topography entry
  when §4.6 lands.
- API index: add `dimswe.dg_forms` and `dimswe.metriplectic_bcs`.

## 5. Implementation order (each step py_compile-clean, independently reviewable; periodic results unchanged through step 4)

1. **Form utilities**: `interior_product` (+ adjoint), `lie_derivative_expr`, and `complex` in
   `get_diff_form_space` (with shim). Unit tests only.
   - Notes (done, py_compile only; tests to be run on Firedrake):
     - **Move:** `get_diff_form_space` moved to `differential_forms.py`. `variables.py` re-exports it
       (it previously imported in the other direction, which would have made `variables` →
       `differential_forms` circular).
     - **Signature:** `get_diff_form_space(spaces, bundle, degree, dim, complex)`. The deprecated
       boolean (`True` = `'curl-div'`) still works and emits a `DeprecationWarning`. `None` is
       accepted except for 2D 1-forms, and a given complex is always validated.
     - **Errors:** unknown bundles raise `NotImplementedError`, and out-of-range degrees raise
       `ValueError` (they used to return `None` silently). `VV`/`CV` of intermediate degree raise
       `NotImplementedError` unless the spaces object provides `HdivV`/`HcurlV`.
     - **Callers:** `DiffFormVariablesBase` passes `'curl-div'`, which gives identical spaces.
       `tests/unit/test_meshes.py` and the `hodge_laplacian.md` cross-reference point to the new
       location.
     - **New operators:** `interior_product`, `interior_product_adjoint` and `lie_derivative_expr`
       follow the §1.2 table (also in the module docstring). 1D velocities may be scalars or
       shape-(1,) vectors.
     - **Tests (`tests/unit/test_differential_forms.py`):**
       - `get_diff_form_space` (pure Python with a fake spaces object, plus agreement with
         `form_space` on real complexes);
       - the interior product against the exterior-algebra rule built from `constant_form_proxy`,
         for all 12 (dim, complex, k) cases;
       - the adjoint identity and `i_u i_u = 0`;
       - Cartan against the classical formulas for every case;
       - `d L_u = L_u d`;
       - density flux;
       - adjointness and tangentiality on the icosahedral and cubed spheres.
2. **DG building blocks + transport operators** (periodic): `dg_forms.py`, `lie_derivative` for
   SV/CV k = n reproducing the old forms, old functions as wrappers. Equivalence tests.
   - Notes (done, py_compile only; tests to be run on Firedrake):
     - **`dg_forms.py`:** `normal_component`, `upwind_weight`, `upwind_trace`, `facet_pairing`,
       `cellwise_weak_d` and `cellwise_weak_codifferential` (the last is ready for the CF vorticity
       term of step 4). Each takes an optional `skip_cell_term`.
     - **`FormType`:** a frozen dataclass in `differential_forms.py` (degree, dim, bundle, complex;
       validated, complex normalized, `.space(spaces)`). Step 3's `FormVariable` should hold one.
     - **`transport_operators.py`:**
       - `TransportVelocity(cell, facet, upwind)` with `from_field(w, scale, upwind)`;
       - `check_implemented(form)`;
       - `lie_derivative(form, velocity, a, ahat, alpha_s, n, dx, dS, skip_cell_terms=None)`. SV
         k = n is built through `interior_product` + `cellwise_weak_d`. CV k = n is the
         componentwise SV transport plus the connection term. VV raises for every k; SV/CV
         k < n raise;
       - `skip_cell_terms=None` drops a cell term when its differentiated factor is cellwise
         constant (`ufl.checks.is_cellwise_constant`). This is conservative, since mixed-space
         split views are never detected. True/False forces it;
       - the wrappers `SVLieDerivative`/`CVLieDerivative` map the old arguments: velocity
         `u/afac` in cells, `avg(u)/afac_edge` on facets, `skip = not order > 1`, curl-div
         complex. `VVLieDerivative` raises unconditionally. `DG1LimiterTransport` is untouched.
     - **Deviation:** the CV wrapper with `afac != 1` now differentiates the scaled velocity in the
       connection term. Only the LP bracket uses CV, with `afac = 1`, where the result is unchanged.
     - **Docs:** `metriplectic.md` transport paragraph, `known_bugs.md` (VV moved to "Not
       implemented"), API index (`dimswe.dg_forms`).
     - **Tests:**
       - `tests/unit/test_dg_forms.py`: upwind trace, facet pairing, the cellwise weak `d`/`δ` of
         continuous fields equal the strong integrals for every (dim, complex, degree) on quads,
         triangles and tets, and the CF vorticity term is reproduced;
       - `tests/unit/test_transport_operators.py`:
         - wrappers vs frozen legacy copies, as assembled vectors with the test function in the
           transport and in the velocity slot (LP and CF style, orders 1–2, quads and triangles,
           `alpha_s` = 0, 0.5, 1);
         - density transport vs `lie_derivative_expr` in 1D, both 2D complexes and 3D tets;
         - momentum transport vs the strong form;
         - the not-implemented cases raise;
       - `FormType` tests in `test_differential_forms.py`.
     - **Found:** `DeRhamComplex` sets `dS = dS` on every mesh, but extruded meshes (the 3D Q
       boxes) need `dS_h + dS_v`, so the step-2 3D tests use tetrahedra. Fix it in step 6, together
       with `ds` → `ds_v + ds_t + ds_b`, which step 7 needs anyway (`measure_for` already handles
       faces).
3. **Variables**: `FormVariable`/`FormVariableSet`, CF/LP factories, `dfdx_spacelist`,
   `Hamiltonian_Base.get_spacelist`. Test that `varlist`/`spacelist` match the old classes exactly.
   - Notes (done, py_compile only; tests to be run on Firedrake):
     - **`FormVariable`:** a frozen dataclass `(name, form: FormType, role, dfdx_name, dsdx_name)`.
       It validates that the momentum and active quantities have a dH/dx name and inactive ones
       don't. It provides `degree`, `bundle`, `is_density` (S top form), `has_trace`
       (degree < dim) and `space(spaces)`.
     - **`FormVariableSet(VariablesBase)`:**
       - `(spaces, dim, variables)`: the momentum must be first and unique, names unique, and all
         forms in `dim`;
       - `varlist`, `bundlelist`, `degreelist`, `dhdx_var_list`, `dsdx_var_list`,
         `density_names` (S top forms other than the momentum) and the `advected_quantity_*` /
         `inactive_advected_quantity_*` lists are read-only properties;
       - `spacelist` is set only when `spaces` is given, as before;
       - helpers `dfdx_spacelist()`, `get_variable(name)` and `momentum`.
     - **CF/LP classes:** `advected_densities(dim, active, inactive)`;
       `CFVariablesBase`/`LPVariablesBase(spaces, dim, advected)` prepend `v` (S, n-1, `F`, `dSdv`)
       or `m` (CV, n, `u`, `dSdm`). `METRIPLECTIC_COMPLEX = 'curl-div'`.
       `AdvDensVariables_CF/_LP` and the shallow-water classes keep their signatures.
     - **Removed:** `DiffFormVariablesBase`, the commented-out CF/LP prototypes, and the commented
       compressible Euler/MHD/Maxwell/Euler–Maxwell/scalar-wave sketches (now in §9 as form
       specs). `variables.py` no longer imports unused Firedrake names.
     - **`Hamiltonian_Base.get_spacelist`:** uses `vars.dfdx_spacelist()` when available. The H1
       variables keep the slicing.
     - **Tests (`tests/unit/test_form_variables.py`):**
       - all lists and spaces against values written out from the previous classes (CF/LP,
         1D/2D/3D, several density sets);
       - the TSWE/MTSWE sets (entropy name, total density);
       - `spaces = None`;
       - dH/dx spaces and the Hamiltonian;
       - H1 unchanged;
       - real 2D spaces and mixed spaces;
       - `FormVariable`/`FormVariableSet` validation and a mixed-degree set.
     - **Docs:** the variable-sets section of `metriplectic.md`.
4. **Brackets + diagnostics + Coriolis as a form** (periodic, 2D), with assembled-rhs equivalence
   against frozen copies of the old brackets.
   - Notes (done, py_compile only; tests to be run on Firedrake):
     - **`AdvectedQuantitiesBracket`** is the new common base of the LP and CF brackets:
       - roles come from the `FormVariableSet` (momentum, active, inactive);
       - the Coriolis `Function` (CG) exists only in 2D. 1D/3D `initialize` warns if a nonzero
         `coriolis` is given;
       - `transport_terms` loops over the advected quantities, adding the transport and (for
         active ones) the diamond via `lie_derivative` with the test function in the velocity
         slot;
       - `check_dimension` keeps 1D/3D raising until step 6 (`SUPPORTED_DIMENSIONS = (2,)`).
     - **LP:** CV `lie_derivative` of `m`, plus transport terms, plus `ρ i_u(f)`.
     - **CF:** the vorticity term is `-cellwise_weak_codifferential(v, upwind_trace(v), φ, 1, 2,
       'curl-div')` with `φ = v̂ · i_F(1/ρ)`. Coriolis is `v̂ · i_F(f/ρ)`, and transport uses
       `TransportVelocity.from_field(F, ρ, upwind=v)`. The `q` aux path is written with
       `exterior_derivative` in `form_space(n-2)` and still raises in the constructor.
     - **Finding — proxy convention:** `v` and the covector part of `m` are stored as Cartesian
       components, which are the **grad-curl** 1-form proxies. So the Coriolis and vorticity
       contractions use `interior_product(…, 'grad-curl')` (`COVECTOR_COMPLEX`), giving
       `f rot(u)`. The variable spaces stay curl-div. §1.5's "`ρ i_u(f)`" holds with this complex.
     - **Cell terms:** skipped per variable (`degree == dim and order <= 1`, i.e. DG0), which
       reproduces the old `order > 1` switch and stays right for conforming tracers (step 5).
     - **Diagnostics:** `FormVorticityDiagnostics.build_vorticity_solvers(v)` uses
       `-(d_{n-2} q̂, v)`, plus `f` in 2D only; CF and LP use it. The base class, shared with H1,
       is unchanged. It still allocates a CGV Coriolis field in 3D; drop it in step 6.
     - **Hamiltonians:** the proxy-convention note is in the `ThermalShallowWater_Hamiltonian_Base`
       docstring.
     - **Docs:** `metriplectic.md` (dimension note, vorticity paragraph).
     - **Tests:**
       - the frozen legacy operators and brackets moved to `tests/legacy_operators.py`;
       - `tests/unit/test_poisson_brackets.py` covers:
         - the assembled rhs vector of the new CF/LP brackets equals the legacy one (MTSWE with
           a tracer; quads and triangles, orders 1–2, `alpha_s` 0/1, varying Coriolis);
         - exact energy conservation (test functions := dH/dx);
         - 1D/3D raise and drop Coriolis with a warning;
         - `upwind_v: false` still raises;
         - CF/LP q/η/ζ diagnostics equal the old weak forms.
5. **Scalar-valued k-form transport, k = 0..dim** (periodic):
   - the general SV `lie_derivative` (conforming spaces, both 2D complexes, 1D/2D/3D);
   - `tracer_degrees`/`tracer_complexes`;
   - tracer ICs (§4.9);
   - statistics for non-density tracers;
   - strong-form, convergence and bracket tests for every case.
   - Notes (done, py_compile only; tests to be run on Firedrake):
     - **`lie_derivative` (SV):** every k = 0..dim is supported. `d(i_u a)` (k ≥ 1) goes through
       the existing cellwise weak-`d` path with flux `i_u a` and facet value `i_{ū} ã`. `i_u(d a)`
       (k < dim) is the strong `inner(i_u(d a), â) dx`; `interior_product` of `d a` is used
       directly, so the adjoint is only needed in the tests. `check_implemented` now rejects only
       VV (any k) and CV with k < n. The `skip_cell_terms` flag applies to the first part only.
     - **Variables:**
       - `check_tracer_forms` and `advected_densities(dim, active, inactive, inactive_degrees,
         inactive_complexes)` handle tracer degrees and complexes;
       - `AdvDensVariables_CF/_LP` take `inactive_degrees`/`inactive_complexes`, and the
         (moist) shallow-water CF/LP classes take `tracer_degrees`/`tracer_complexes` (keywords).
         Only `tracer_names` may change degree, so the moisture variables stay densities;
       - `density_names` excludes non-density tracers, so positivity, `total_*` and the
         `*_l` diagnostics are unaffected.
     - **Models:** `MetriplecticModel` passes `model.tracer_degrees`/`tracer_complexes`, and
       `AdvDensH1Model` rejects them.
     - **Initial conditions:** `tracer_form_value(make_profile, h, k, dim, complex, index_set)` and
       `set_form_tracers(ic, x, t, initcond, dim)` replace the duplicated `IC1D`/`IC2D`
       `set_tracers` loops. They read `initial-conditions.tracer_index_sets`. DG tracers (H1) stay
       densities.
     - **Statistics:** `l2norm_<name>` for the non-density tracers of form-based variable sets.
     - **Docs:**
       - `configuration.md`: `tracer_degrees`, `tracer_complexes`, `tracer_index_sets`;
       - `metriplectic.md`: the transport paragraph;
       - `known_bugs.md`: removed the lower-degree Lie derivative entry.
     - **Tests:**
       - `test_transport_operators.py`, for every (dim, complex, k) on quads/intervals,
         triangles and tets:
         - agreement with the strong Lie derivative (continuous fields, `alpha_s` 0 and 1);
         - the strong `i_u d a` equals its cellwise integration by parts for conforming `a`;
         - upwinding does not add energy, and centred transport conserves it for k = 0 and n;
         - convergence of `M⁻¹ℓ_h(Pa)` to `L_u a` (rate > 0.75, rates printed with `-s`);
         - only CV k < n raises;
       - `test_poisson_brackets.py`: CF/LP energy conservation with active and inactive k-forms
         (k = 0, 1 in both complexes, 2), quads and triangles, orders 1–2;
       - `test_form_variables.py`: tracer spaces, densities and validation;
       - `test_tracer_initial_conditions.py` (new);
       - `tests/integration/test_metriplectic_forms.py` (new):
         - CF/LP `run_model` runs with tracers of every degree, with finite statistics including
           `l2norm_*`;
         - passive tracers leave the active fields unchanged in an LU forward step (with
           `run_model`'s iterative CG mass solves the coupling is at solver tolerance);
         - H1 rejects tracer degrees.
6. **New capability on periodic meshes**: 3D CF (NCF velocity) and LP, 1D CF/LP (the Riemann-problem
   ICs already provide `v`/`m`). First make `DeRhamComplex.dS` `dS_h + dS_v` on extruded meshes
   (found in step 2), and check that nothing else relies on the plain `dS` there.
   - Notes (done, py_compile only; tests to be run on Firedrake):
     - **Measures:** on extruded meshes `DeRhamComplex._build_measures` sets
       `dS = dS_h + dS_v` and `ds = ds_v + ds_t + ds_b` (GLL schemes too). Every user only
       multiplies by them; nobody calls them.
     - **Brackets:** `SUPPORTED_DIMENSIONS = (1, 2, 3)`.
       - The CF vorticity term is now dimension-generic:
         `cellwise_weak_d(v, ṽ, φ, 1, dim, 'grad-curl')` with `φ = i_F^*(v̂/ρ)`, i.e.
         `(ω, φ) = (v̂, i_F(ω)/ρ)` for the vorticity 2-form `ω = dv` of the grad-curl 1-form `v`.
         In 2D it is algebraically the step-4 form; in 3D it is `v̂·(curl v × F)/ρ`. 1D has none.
       - The `q` aux path uses `(v, δ₂ q̂)`.
       - `COVECTOR_COMPLEX` moved to `variables.py`.
     - **Found and fixed:** the previous 3D CF/LP vorticity diagnostics (and the 3D `q` aux) used
       `-(curl q̂, v)`, i.e. ζ = −curl v. `FormVorticityDiagnostics` now uses
       `(v, codifferential(q̂, 2, dim, 'grad-curl'))`, which is the same in 2D and the correct sign
       in 3D.
     - **Diagnostics base:** the Coriolis field and output only exist in 2D (`has_coriolis`), and
       `initialize` defaults `bottom_topography` to 0 (the 1D ICs don't set it).
     - **Variables/models:** the (moist) shallow-water CF/LP classes take `dim` (default 2), and
       `MetriplecticModel` passes the mesh dimension.
     - **Scope limit:** there is no 3D initial condition (only `IC1D`/`IC2D` exist), so 3D is
       enabled and tested at the bracket/diagnostics level only. 3D model runs need a 3D IC
       (§9). 1D model runs use the `gaussian` IC with the `tswe` Hamiltonian.
     - **Docs:** `metriplectic.md` (dimension note) and `known_bugs.md` (3D entry).
     - **Tests:**
       - `test_meshes.py`: the extruded `spaces.dS`/`spaces.ds` cover all interior/exterior
         facets;
       - `test_transport_operators.py`: the extruded hex box is added to every consistency,
         k-form and convergence case (with the complex's measures);
       - `test_poisson_brackets.py`, for 1D, quads, triangles, hexes and tets:
         - the full CF/LP rhs equals its strong form for continuous fields (including the 3D
           vorticity sign);
         - energy conservation;
         - 3D ζ = η = q is the projection of `curl v` (h = 1);
         - 1D/3D drop Coriolis with a warning;
       - `tests/integration/test_metriplectic_forms.py`: 1D CF/LP `run_model` runs (finite
         statistics, no vorticity/Coriolis diagnostics), and an LU step conserves the densities
         exactly and the energy to 1e-8.
7. **Natural BCs**: `metriplectic_bcs.py` (cfg, registry, `BoundaryData`), exterior-facet terms in the
   transport operators (every SV degree), brackets and diagnostics, and boundary-flux statistics. This needs no
   time-stepper changes, so it is testable on its own (LP walls, inflow/outflow advection).
   - Notes (done, py_compile only; tests to be run on Firedrake):
     - **Design decision — boundary terms only on transport terms.** The diamond terms have none,
       like the continuous force `a ∇B_a`. Weak = strong for continuous fields with exact data,
       and the energy budget is the physical `dH/dt = -∮(…) u_b·n`. Putting boundary terms on
       both would make the bracket antisymmetric even through open boundaries, which is
       unphysical.
     - **Boundary velocity:** the transport velocity on natural faces is that of the *exterior*
       state (`u = m/ρ` for LP, `F/ρ = v` for CF, from the Hamiltonian's raw dH/dx at the
       exterior state). Upwinding uses `u_b·n`. Data without normal velocity are therefore exact
       walls: zero mass and energy flux. This replaces the "mirror the normal momentum" idea of
       §4.4. In the `homogeneous` mode the interior state and velocity are used.
     - **`dg_forms`:** `BoundaryTrace(measure, velocity, exterior)`, `exterior_upwind_trace` and
       `exterior_facet_pairing`.
     - **`lie_derivative(..., boundary=BoundaryTrace)`:**
       - SV: the flux `B_{k-1}(i_{u_b} ã_b, â)` (k ≥ 1), plus the upwind correction
         `B_k(ã_b − a, i_{u_b}^* â)` (k < n; the classical inflow term for 0-forms);
       - CV: the componentwise flux `(ã_b·â)(u_b·n)`, with no connection boundary term;
       - domain-free UFL zeros (zero wall data) are skipped.
     - **`metriplectic_bcs.py`:**
       - `MetriplecticBCConfig.from_parameters` validates faces, types and `boundary_data`.
         Essential faces raise `ValueError` for LP (n-forms) and `NotImplementedError` for CF
         (step 8); `file` meshes are skipped unless BCs are given;
       - `BoundaryData` checks the IC keys (initial-condition mode), and `evaluate(xvars, t)`
         returns a `BoundaryState` with `measure`, `state`, `transport_velocity`, `velocity` and
         `.trace(name)`. It is evaluated from the `t` the rhs receives, so RK stage times apply;
       - `build_boundary_data` returns None without natural faces.
     - **Brackets:** take `boundary=`. Transport terms and the LP momentum transport get the
       traces. The CF vorticity gets `B_1(ṽ_b, φ)` with `ṽ_b` upwinded between `v` and the
       exterior velocity. The `q` aux path still has no boundary term (it raises anyway).
     - **Diagnostics:** `boundary=` keyword; the vorticity gets `B_1(v_b, q̂)` with the exterior
       velocity.
     - **Statistics:** `boundary=`/`alpha_s=` keywords add `boundary_flux_<dens>`. H1 doesn't pass
       them.
     - **Models:** `MetriplecticModel` builds `self.boundary` and passes it to the bracket,
       statistics and diagnostics. `AdvDensH1Model` rejects `model.boundary_conditions`.
     - **Boundary-flux statistics vs the bracket (follow-up fix).**
       - The problem: UFL sums all integrals over one measure before estimating a quadrature
         degree, so a statistic built as a separate expression only matched the bracket's mass rate
         to quadrature accuracy (about 1e-5 in 3D with rational `u_b` and upwind switches inside
         facets).
       - The fix: the natural-face measure has a fixed quadrature degree
         (`spatial-discretization.boundary_quadrature_degree`, default `2*order + 2`, validated
         in `MetriplecticBCConfig`). `transport_operators.boundary_transport_terms` exposes the
         exact boundary terms `lie_derivative` adds, and `AdvDensStatistics` uses them, tested
         with a Function equal to 1 in the density's space.
       - The result: the statistic equals the bracket's mass rate to round-off for general data
         (the mass-budget test uses general data again).
     - **Behaviour change:** CF/LP on a bounded mesh now need a BC for every face; before, they ran
       silently without boundary terms. All existing CF/LP cfgs are periodic.
     - **Docs:** `metriplectic.md` §Boundary conditions, `configuration.md` (`boundary_conditions`,
       `boundary_data`), API index.
     - **Tests:**
       - `tests/unit/test_metriplectic_bcs.py`:
         - config validation;
         - the natural measure covers the boundary;
         - IC keys;
         - k-form transport with exact data is strong for every (dim, complex, k) on bounded
           intervals, quads, triangles, tets and hexes;
         - the density flux is upwinded (interior out, data in);
         - the 0-form inflow correction;
         - the full CF/LP rhs with exact data is strong (1D, 2D, 3D);
         - the mass rate equals `boundary_flux_h`;
         - walls conserve mass and energy exactly;
         - vorticity diagnostics with boundary terms;
       - `tests/integration/test_metriplectic_forms.py`:
         - bounded rectangle (double vortex; both data modes) and bounded line runs;
         - a missing BC is an error;
         - H1 rejects BCs.
8. **Essential CF walls, the general aux-adjoint fix, and the CF q variant.** The first attempt (a
   trace multiplier for `F`, open faces planned) was rolled back. Open/time-dependent faces moved
   to §9.
   - Notes (done, py_compile only; tests to be run on Firedrake):
     - **Walls (`v = F = 0` on the boundary, normal traces):**
       - Both conditions are homogeneous and state-independent, so both are plain DirichletBCs:
         `v` on the x space (stage solves), `F` on the aux space (aux solves).
       - Discrete adjoint: the forward increments solve `M_bc F_i = P r_i`, so the exact adjoint
         is the same constrained solve with homogeneous BCs for `μ_i`, `ν_i` and for the tangent
         and second-order stages. The `λ`/`λ̇` increments and the step update stay unconstrained
         (the constrained entries of `x_n` are carried unchanged). No reset and no `ġ`.
       - `Model.initialize` zeroes the wall dofs of the initial state; the IC-parameter map of
         `optimize.py` applies the same zeroing to `x0` and its first and second tangents (a fixed
         linear map, so the gradients stay exact).
     - **General aux-adjoint fix (`timestepping.py`):**
       - the derivatives of the aux equations with respect to the state, the stages and the
         coefficients use the full aux residual `R_W = lhs_W − rhs_W`, so a state-dependent lhs is
         differentiated;
       - `residual_muaux = action(adjoint(A_i), ν_i) − ...` with `A_i = d lhs_W^i / dW_i`, and
         per-stage operators `mass_muaux[i] = adjoint(mass_aux[i])` for the aux-adjoint and
         second-order aux-adjoint solves;
       - `_operator_is_constant`: aux operators that depend on `xk`, a stage, the coefficients,
         `t` or `dt` are not factored once; their solves always use the reference
         `LinearVariationalSolver` with `constant_jacobian=False`. An lhs nonlinear in `W` raises.
     - **`assembly.py`:** `MassSolver(bcs=)`, `bcs_key` in `mass_solver_key`,
       `shared_mass_solver(bcs=)`, `AffineSolver(bcs=)` with the residual check on the
       unconstrained rows (`bc_row_mask`), `zero_bc_rows`.
     - **`metriplectic_bcs.py`:** CF essential faces accepted (LP still `ValueError`);
       `essential_faces`/`essential_measure`; `BoundaryData.has_natural`/`has_essential`;
       `check_walls` (the IC normal velocity and its `ufl.diff` time derivative must vanish on the
       essential faces, else `NotImplementedError`); `essential_bcs(space, index)`;
       `build_boundary_data` returns data when there are only essential faces.
     - **`poisson_brackets.py`:**
       - `boundary_state` is None without natural faces; `wall_measure`;
       - `vorticity_boundary_terms`: natural faces upwinded with the data, walls with the
         interior `v` (free slip); used by the upwinded vorticity and by `compute_q_expressions`;
       - `wall_terms`: the transport of `k`-forms with `0 < k < n` gets its exterior-facet terms
         with the interior state on walls (densities: zero flux since `F·n = 0`; 0-forms: none);
         the diamond terms get none (as on natural faces), so such active forms have the
         continuous boundary energy flux;
       - the q variant is enabled (2D and 3D), with natural and wall boundary terms.
     - **Models, diagnostics, statistics:** `Model.get_essential_bcs`, `get_essential_aux_bcs`,
       `apply_essential_bcs`; the diagnostics' weak curl gets the wall term; the boundary-flux
       statistics only exist with natural faces.
     - **Docs:** `metriplectic.md` (walls-only limitation, q variant), `time_stepping.md` (aux
       operator `L_W(x)`, full-residual adjoint, walls), `configuration.md`, `known_bugs.md`.
     - **Tests:**
       - `tests/tswe-cf-walls.cfg`, `tests/tswe-cf-q-walls.cfg` (density wave, periodic in y, x
         walls; first with `alpha_s: 0`, since step 8b `alpha_s: 1` with the smooth `tanh` switch);
       - `tests/unit/test_essential_walls.py` (both cfgs): setup, a forward step keeps
         `v·n = F·n = 0` with exact mass and energy to RK4 accuracy, IC gradient and HVP Taylor
         tests, tangent and second-order adjoint step Taylor tests; the q of the aux solve equals
         the PV diagnostic; state-dependent aux operators take the reassembling path;
       - `tests/unit/test_metriplectic_bcs.py`: walls-only boundary data, the wall check, the BCs
         zero the normal trace, wall mass/energy conservation, strong form with walls, wall
         vorticity diagnostics, q variant equals the projected vorticity with natural faces and
         walls, q-variant conservation with walls;
       - `tests/unit/test_poisson_brackets.py`: the q variant has the `q` aux variable in 2D/3D;
       - `tests/integration/test_metriplectic_forms.py`: `run_model` wall runs (both variants), a
         periodic q-variant run, LP rejects essential faces, open CF essential faces raise.
8b. **Smooth upwind switch** (after step 8). The hard `sign(v·n)` switch of every upwinded trace
   made the discrete operators non-differentiable where `v·n` vanishes (the wall Taylor tests needed
   `alpha_s: 0`).
   - Notes (done, py_compile only; tests to be run on Firedrake):
     - `dg_forms.UpwindSwitch(alpha_s, kind, width)`, `kind` in `tanh` (default) / `algebraic` /
       `sign`, `width` a fixed velocity scale `δ` (default `1e-2`); `upwind_weight` and
       `exterior_upwind_trace` accept it or a plain number (meaning `sign`, as before), so the
       `alpha_s` argument of every transport function is unchanged.
     - cfg: `spatial-discretization.upwind_switch`, `upwind_width`; the brackets and the
       boundary-flux statistics build the same switch (`UpwindSwitch.from_parameters`). The H1
       model's `DG1LimiterTransport` keeps `sign`.
     - Conservation of mass and energy is unchanged (any `α`); the dissipation stays non-negative.
     - **Default change:** CF/LP runs now default to `tanh` with `δ = 1e-2`, which changes results
       slightly near stagnation facets; `upwind_switch: sign` restores the old behaviour.
     - Tests: `test_dg_forms.py` (convergence to sign as `δ → 0`, finite slope at `v·n = 0`,
       exterior traces, cfg validation), `test_poisson_brackets.py` (legacy comparisons pinned
       to `sign`; conservation with smooth switches in 1D/2D/3D; convergence of the bracket to the
       sign bracket), the wall cfgs back to `alpha_s: 1` with `tanh`, `δ = 0.1`.
9. **Topography fix** (§4.6), separate commit.
   - Notes (done, py_compile only; tests to be run on Firedrake):
     - `MetriplecticDynamics.initialize` and `AdvDensCF_H1_Dynamics.initialize` call
       `hamiltonian.initialize(varexpr)`, so `Model.initialize` sets the Hamiltonian's `b` (in `H`
       and `B_S = h/2 + b`). `Hamiltonian.initialize` defaults `bottom_topography` to 0 (1D ICs).
     - **Changes results** for initial conditions with topography (`TC5`); the others (`b = 0`,
       including every test cfg) are unchanged. Paths that call `Model.initialize` (run_model,
       `workflows/opt_helpers.build_model`, the gradient tests) get `b` automatically.
     - Docs: the `known_bugs.md` entry and the warnings in `metriplectic.md` / `advdens_h1.md`
       removed.
     - Tests: `tests/unit/test_topography.py` (TC5 with CF, LP and H1: `b` is the mountain after
       `initialize`; `H` and `B_S` contain it; zero for the double vortex and the 1D gaussian).

## 6. Testing plan

Unit (`tests/unit/`):

- `test_differential_forms.py` (extend):
  - interior product against coordinate formulas for every (k, dim, complex), on flat meshes and on
    the sphere;
  - `i_u i_u = 0`;
  - adjoint identity `(i_u a, b) = (a, i_u^* b)`;
  - Cartan: `lie_derivative_expr` equals the classical formulas (§1.2 anchors);
  - `L_u d = d L_u`.
- `test_dg_forms.py` (new): `facet_pairing` against hand-written `('+','-')` expressions; upwind
  trace limits (`alpha_s` = 0 and 1); exterior pairing with `a_ext = a_int` reduces to the
  one-sided flux.
- `test_transport_operators.py` (extend), parametrized over **every** SV case: k = 0..dim,
  dim = 1, 2, 3, 2D complexes `curl-div`/`grad-curl` for k = 1 (conforming spaces), and the
  Q and P- families (P+ where cheap):
  - the weak form equals `∫ â · L_u a` (via `lie_derivative_expr`) for smooth fields, with DG and
    Hdiv velocities (LP/CF slots). Run it periodic, and non-periodic with the exact field as
    exterior state;
  - the strong `i_u d a` term equals its cellwise-integrated form with `ã = a` (§1.3);
  - translation by a constant velocity on a periodic mesh converges to the shifted exact proxy at
    the expected rate. Record the rates per case (the centred CG 0-form case is expected to be
    suboptimal);
  - L2 norm: non-increasing with upwinding (`alpha_s = 1`) for k = dim; conserved with
    `alpha_s = 0` and divergence-free `u` for k = 0 and k = dim. Intermediate degrees stretch, so
    there is no norm check there;
  - CV k = n: the strong-form comparison as now;
  - `VVLieDerivative` and the VV branch of `lie_derivative` raise `NotImplementedError` for every
    k = 0..dim and dim = 1, 2, 3, and cfg validation rejects VV quantities;
  - antisymmetry in (velocity slot, test) where the bracket needs it;
  - new == old for SV/CV k = n on random DG fields (to round-off);
  - conservation: `ℓ_h(u; a, 1) = 0` for top forms on periodic meshes and with walls.
- `test_form_variables.py` (new): `FormVariableSet` reproduces the old `varlist`/`spacelist`/
  `dhdx_var_list`/`advected_quantity_*` for TSWE/MTSWE × CF/LP; dH/dx spaces; H1 classes unchanged.
- `test_poisson_brackets.py` (new):
  - assembled rhs of the new CF/LP brackets equals frozen copies of the current implementations
    (copied into the test file) on random states, for orders 1 and 2, quads and triangles;
  - discrete energy conservation `⟨δH, {·, H}⟩ = 0`, periodic and with walls, in 2D and 3D;
  - an active k-form for every k: a synthetic test Hamiltonian `H = KE + ½∫|a|²` (CF and LP) gives
    an antisymmetric bracket and conserves energy to round-off.
- `test_metriplectic_bcs.py` (new):
  - cfg validation (missing faces, essential faces on `n`-forms and any essential face in LP, H1
    rejection, missing IC keys, ICs not differentiable in `t`);
  - per-variable BC mapping (§1.6);
  - `BoundaryData` time derivative: `ufl.diff` against a finite difference for a time-dependent
    manufactured IC;
  - DirichletBC sub-space indices on mixed spaces (2D quads, triangles, 3D extruded);
  - RTCF/NCF data via projection.
- `test_mass_inverse.py` / `test_affine_solver.py` (extend): constrained `MassSolver` (direct path,
  BC rows identity, `mass_solver_key` distinguishes BC sets); `AffineSolver` validation probe and
  reference fallback with BCs.
- `test_timestepping_*` (extend):
  - forward step with time-dependent essential data keeps `v·n = g(t_{n+1})` exactly;
  - with walls, mass and energy match periodic-style conservation;
  - adjoint/TLM/second-order Taylor tests (`tests/gradient_helpers.py`) with essential walls and
    coefficients (hyperviscosity off; `threewayphysics` on);
  - IC-parameter gradient Taylor test on a walled domain with time-independent wall data: the
    frozen boundary data have zero sensitivity, so the test passes, and the warning is logged.

Integration (`tests/integration/`):

- Existing CF and LP cfgs (`tests/mtswe-cf.cfg`, `tests/mtswe-lp.cfg`) and H1 cfgs: statistics
  identical to stored baselines before and after every phase.
- New `test_metriplectic_forms.py`:
  - 3D CF/LP short run on an extruded periodic box: energy and mass conservation, no
    `NotImplementedError`, no Coriolis `Function` created (and an IC `coriolis` value logged as
    ignored);
  - 1D Sod-type run;
  - CF and LP runs with one inactive tracer of every degree k = 0..dim (2D
    1-forms in both complexes) in 1D, 2D and 3D: they run, and the tracers stay bounded;
  - `run_model.py` CLI with `model.tracer_degrees`/`tracer_complexes` set.
- New `test_metriplectic_boundaries.py`:
  - 2D `rectangle` with all-essential walls (CF) and all-natural walls (LP): energy/mass conserved;
  - a channel with time-dependent inflow from a manufactured IC (natural inflow/outflow for the
    densities, essential `v·n` on the inflow face): boundary values tracked and boundary-flux budget
    closed;
  - CLI run through `run_model.py` with `model.boundary_conditions`;
  - inflow of k-form tracers (k = 0..dim) through a natural face, with the inflow value taken from
    the IC;
  - optimizer workflow with coefficients on a walled domain runs end to end.

## 7. Decisions (resolved)

1. `n`-forms reject essential faces (no trace), so LP accepts only natural faces (walls are weak,
   §4.4).
2. Boundary data are frozen at the reference IC for IC-parameter gradients (§4.8).
3. The time derivative of the boundary data comes from `ufl.diff` (§4.7), with no fallback.
4. New code goes in the new modules `dg_forms.py` and `metriplectic_bcs.py`.
5. `linear_rhs` is deferred to the future time stepper that will use it.
6. The CF velocity is H(div) only, and the H1 model is out of scope.
7. Scalar-valued k-form transport for every k = 0..dim is in scope, in the conforming spaces
   `form_space(k)` only (no broken-space option). Advected quantities are never constrained by
   essential faces (§1.6).
8. Essential CF faces: density transport uses the data velocity `g` (as natural faces), and `F`'s
   essential data are `F·n = (h_b g)·n` with the transport's upwinded boundary depth `h_b`
   (consistent with the mass flux; state-dependent on outflow facets, §1.6).

## 8. Explicitly out of scope

- An H(curl) CF velocity (decided: H(div) only).
- The H1 model: variables, dynamics, `DG1LimiterTransport`, diagnostics, statistics, and BCs.
- `linear_rhs` / `compute_dfdx_linear` (all models). These belong with the future time stepper that
  uses them (for example a restored AVF2 quasi-Newton solver). Notes for that work:
  - `PoissonBracket.linear_rhs` calls `rhs` with the wrong signature;
  - `MetriplecticDynamics.linear_rhs` lacks `t`/`coeff`;
  - the commented-out TSWE `compute_dfdx_linear` bodies are wrong;
  - the `BracketBase`/`ForcingBase` defaults return `0.0` and silently drop terms;
  - linearizing the upwinded fluxes about a rest state gives centred fluxes.

  New brackets and forcing terms written in this push leave `linear_rhs` as it is.

## 9. Deferred / future work

- 3D initial conditions (and, for physically meaningful 3D runs, a 3D Hamiltonian such as
  compressible Euler): the 3D CF/LP brackets and diagnostics work (step 6), but no 3D IC exists.
- LP on manifolds: `DGV` on an immersed surface is an ambient 3-vector, not tangential. It needs a
  tangential constraint or a different momentum space.
- ~~Characteristic (Riemann-invariant) natural BCs for subcritical open boundaries.~~ Done: face type `characteristic` (docs: `metri-boundaries`).
- Stabilization (for example SUPG) for the centred CG 0-form transport (§1.3).
- Hyperviscosity for forms: a biharmonic operator built from the elliptic weak Hodge Laplacian,
  replacing the `grad`-only `Hyperviscosity`. That class reads `vars.active_density_names`, which
  only the H1 variables define, so it does not currently work with CF/LP.
- VV (vector-valued) Lie derivatives, using the CV structure of §1.4 with the connection sign and
  transpose changed.
- Variable sets removed from the code as commented-out sketches in step 3, as form specs
  (degree in `n`D, all with the curl-div complex in 2D):
  - **compressible Euler** CF/LP: like the shallow-water sets, with active densities `rho`, `S`
    and total density `rho`;
  - **MHD** LP: `m` (CV n-form, `u`), `rho`, `S` (S n-forms, `B_rho`, `B_S`), `B` (S
    (n-1)-form in Hdiv, `H`);
  - **Euler–Maxwell** LP: MHD plus `D` (S 1-form in Hcurl, `E`);
  - **Maxwell**: `B` (Hdiv, `H`), `D` (Hcurl, `E`);
  - **scalar wave**: `h` (DG, `B`), `v` (Hdiv, `F`).

  Maxwell and the scalar wave have no momentum variable, so `FormVariableSet`'s
  momentum-first rule would need relaxing for them.
- Compressible Euler (`ce`) Hamiltonian, MHD (`B` an Hdiv 2-form, transported by the 3D 2-form operator of §5 step 5; still needs its Hamiltonian and coupling), Maxwell and
  Euler–Maxwell (the commented-out sketches), expressed as `FormVariable` specs.
- ~~Open and time-dependent essential CF faces~~ (split from step 8): **done** (2026-12-31) on CF, LP and H1, see `docs/sphinx/theory/metriplectic.md`
  (open essential faces) and `time_stepping.md`. It differs from decision 8 in two points:
  - `F` has no essential data. With the U forms as the default the transport does not read `F`, and in F form the boundary fluxes hold the data, as on natural
    faces. So no state-dependent conditions are needed.
  - There is no reset at the end of a step. The stage increments of the data get a correction that makes them add up to the exact change, so the
    adjoint is that of walls.
- Moving walls, natural faces for H1, and conditions for oblique waves (characteristic faces reflect them weakly).
- Faster solves for state-dependent aux operators (the q variant): for example a cellwise or
  factored-per-stage operator instead of the reassembling `LinearVariationalSolver`.
