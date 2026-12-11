# Plan: more SSPRK methods, Kinnmark–Gray integrators and SSP Kinnmark–Gray hybrids; SSPRK3 → SSPRK33; removal of the SOMEDIRK / SOMEIMPLICITRK placeholders

Status: implemented on branch `time-integrators` (PR #18). The plan below is kept as written; the
places where the implementation differs from it are listed in §8. Planned against `main` at `3efbe3d`.

Decisions so far:
- `SSPRK3` stops with an error that names `SSPRK33`.
- The ⁺ (`P`) hybrids stay.
- SSP versions of `KG32` and `KG52` are added, with `P` variants.
- The docs get a stability table for every implemented RK scheme (§6.1).
- `SSPRK63` is added.
- The second-order SSPRK(s,2) family is not added: it has no imaginary-axis stability.

There are no open questions.

## 0. Summary

```
dimswe/rk_tableaux.py                     new: pure-numpy Butcher tableaux, Shu–Osher → Butcher converter, registry, stability/SSP functions
dimswe/timestepping.py                    new integrator classes, registry-based get_time_integrator, SSPRK3 → SSPRK33 (old name is an error), placeholders removed
workflows/rk_methods/optimize_sspkg.py    new: reproducible generator of the SSP-KG and KG64 coefficients (not run by tests)
workflows/rk_methods/stability_table.py   new: writes the docs stability table from the registry
tests/unit/test_rk_tableaux.py            new: order conditions, stability limits, SSP coefficients, nonlinear convergence, table drift (no Firedrake)
tests/unit/test_timestepping_*.py, tests/integration/...  new methods added to the Taylor tests and run_model tests
docs/sphinx/theory/time_stepping.md, user_guide/configuration.md, known_bugs.md, TODO-*.md, *.cfg
```

- **All new methods are explicit**, so they reuse `GeneralRK` unchanged: forward, adjoint, tangent and
  second-order-adjoint steps, stage reuse, stage checkpoints and `LieSplit` all work with no new
  derivative code. The work is in the tableaux, their verification, the registry and the docs.
- **New cfg names** (`timestepping.method` and `timestepper_list` entries):
  - SSP: `SSPRK22`, `SSPRK53`, `SSPRK63`, `SSPRK93`, `SSPRK54`, `SSPRK104`;
  - Kinnmark–Gray: `KG32`, `KG52`, `KG53`, `KG64`;
  - SSP Kinnmark–Gray hybrids: `SSPKG32`, `SSPKG32P`, `SSPKG52`, `SSPKG52P`, `SSPKG53`, `SSPKG53P`,
    `SSPKG64`, `SSPKG64P`.
- **Renamed:** `SSPRK3` → `SSPRK33` (class and cfg name). The old name stops with
  `ValueError: timestepping method 'SSPRK3' was renamed 'SSPRK33'`. There is no alias.
- **Removed:** the classes `SOMEDIRK` and `SOMEIMPLICITRK` (`timestepping.py:1248-1276`). They were never
  selectable from a cfg. The placeholder classes `KGRK2`/`KGRK3` are replaced by the `KG..` classes.
- **22 explicit methods in all:** 4 existing and 18 new.
- **Effort:** about 4.5–5.5 days (§7).

## 1. How integrators work today

- `get_time_integrator` (`timestepping.py:81-116`) is an `if/elif` chain over `RK4`, `Euler`, `SSPRK3`,
  `SSPRK43` and `LieSplit`. `LieSplittingIntegrator.__init__` (`:1324-1326`) uses the same function for
  every entry of `timestepper_list`, so any name added there is available inside `LieSplit` automatically.
- The concrete classes (`:1176-1216`) are thin `GeneralRK` subclasses that pass `A`, `b`, `c` and `nstages`.
- `GeneralRK` (`:258-527`) accepts any explicit tableau (strictly lower-triangular `A`). It skips zero
  entries of `A` when it builds stage values (`build_stage_substitutions`, `:546-570`), and skips empty
  derivative forms in the adjoint residuals (`.empty()` checks, `:388-411`). So a sparse tableau gives
  small forms, and a dense one gives O(s²) adjoint terms. DIRK and fully implicit tableaux raise
  `NotImplementedError` (`:494-527`).
- The forward update is in Butcher form, `x_{n+1} = x_n + dt Σ b_i F_i` (`:983`). No limiter is applied
  between stages: `DG1LimiterTransport` is plain upwind transport (`transport_operators.py:396-397`).
- `KGRK2`, `KGRK3`, `SOMEDIRK` and `SOMEIMPLICITRK` (`:1218-1276`, under `#ADD THESE!!!`) assign the
  undefined name `SOMETHING`. The docstrings of `KGRK2`/`KGRK3` call them "kinetic-energy-preserving".
  That is wrong: KG is Kinnmark–Gray.
- The time at stage i is `t + c_i dt` (`:567`). Only time-dependent terms (forcing, coefficients,
  boundary data) see the abscissas c, which is why the `P` variants exist (§2.3).
- `ode_adjoint/adjoint_timesteppers.py` has its own, older `SSPRK3`/`SSPRK43`. It is legacy code
  (AGENTS.md) and stays unchanged, including its `SSPRK3` name.

## 2. The methods

All values below were computed during planning:
- order conditions and SSP coefficients with nodepy and a scratch optimizer;
- stability limits by sampling |R| on fine grids: the imaginary interval [−iβ_I, iβ_I] and the
  negative real interval [−β_R, 0];
- the best possible KG limits for each (stages, order) by a convex (SOCP) search over the free polynomial
  coefficients.

The implementation re-checks everything in unit tests (§5). The §6.1 docs table is this table,
generated from the registry.

| cfg name | s | order | real limit β_R | imag. limit β_I | β_I / s | SSP coeff. C | C / s | source |
|---|---|---|---|---|---|---|---|---|
| `Euler` (existing) | 1 | 1 | 2 | 0 | – | 1 | 1 | |
| `RK4` (existing) | 4 | 4 | 2.785 | 2.828 | 0.71 | – (not SSP) | – | |
| `SSPRK33` (renamed) | 3 | 3 | 2.513 | 1.732 | 0.58 | 1 | 0.33 | Shu & Osher 1988 |
| `SSPRK43` (existing) | 4 | 3 | 5.150 | 2.156 | 0.54 | 2 | 0.50 | Kraaijevanger 1991; Spiteri & Ruuth 2002 |
| **`SSPRK22`** | 2 | 2 | 2 | 0 (note 1) | – | 1 | 0.50 | Shu & Osher 1988 (Heun) |
| **`SSPRK53`** | 5 | 3 | 6.214 | 2.695 | 0.54 | 2.651 | 0.53 | Spiteri & Ruuth 2002 |
| **`SSPRK63`** | 6 | 3 | 7.213 | 3.067 | 0.51 | 3.518 | 0.59 | Spiteri & Ruuth 2002 |
| **`SSPRK93`** | 9 | 3 | 13.290 | 4.118 | 0.46 | 6 | 0.67 | Ketcheson 2008 (n² family, n = 3) |
| **`SSPRK54`** | 5 | 4 | 5.332 | 3.278 | 0.66 | 1.508 | 0.30 | Spiteri & Ruuth 2002 |
| **`SSPRK104`** | 10 | 4 | 13.917 | 4.921 | 0.49 | 6 | 0.60 | Ketcheson 2008 |
| **`KG32`** | 3 | 2 | 2 | 2 = K−1 | 0.67 | – (not SSP) | – | Kinnmark & Gray 1984a |
| **`KG52`** | 5 | 2 | 2.591 | 4 = K−1 | 0.80 | – | – | Kinnmark & Gray 1984a |
| **`KG53`** | 5 | 3 | 3.049 | √15 ≈ 3.873 | 0.77 | – | – | Kinnmark & Gray 1984b (HOMME) |
| **`KG64`** | 6 | 4 | 3.228 | √24 ≈ 4.899 | 0.82 | not optimized (note 3) | – | Kinnmark & Gray 1984b polynomial |
| **`SSPKG32`** | 3 | 2 | 2 | 2 | 0.67 | 2/3 | 0.22 | this plan (note 4) |
| **`SSPKG32P`** | 3 | 2 | 2 | 2 | 0.67 | 1/2 | 0.17 | this plan |
| **`SSPKG52`** | 5 | 2 | 2.591 | 4 | 0.80 | 0.8 | 0.16 | this plan |
| **`SSPKG52P`** | 5 | 2 | 2.591 | 4 | 0.80 | 3/4 | 0.15 | this plan |
| **`SSPKG53`** | 5 | 3 | 3.049 | √15 | 0.77 | 1.000 | 0.20 | Isherwood, Grant & Gottlieb 2018, eSSPKG(5,3) |
| **`SSPKG53P`** | 5 | 3 | 3.049 | √15 | 0.77 | 0.875 | 0.18 | same, eSSPKG⁺(5,3) |
| **`SSPKG64`** | 6 | 4 | 3.228 | √24 | 0.82 | 0.9904 | 0.17 | same, eSSPKG(6,4) |
| **`SSPKG64P`** | 6 | 4 | 3.228 | √24 | 0.82 | 0.7851 | 0.13 | same, eSSPKG⁺(6,4) |

Notes:
1. Second-order SSP methods have no imaginary-axis interval: |R(iy)| > 1 for every y ≠ 0, though only
   slightly (β_I ≈ 0.002 on a grid, really 0). `SSPRK22` is kept as the basic 2nd-order SSP method for
   the dissipative upwind-DG `advection` model. The longer SSPRK(s,2) family is not added, because it has
   the same problem (decided). For the energy-conserving shallow-water discretizations without
   hyperviscosity `SSPRK22` is weakly unstable. The docs must say so.
2. A hybrid has exactly the same stability polynomial, and so the same β_R and β_I, as the `KG` method of
   the same (s, p). It differs in the nonlinear realization: nonnegative Shu–Osher coefficients with the
   largest SSP coefficient. That costs a dense tableau, where the KG realizations are sparse.
3. `KG64` needs its own nonlinear 4th-order realization. A nested (one sub-diagonal) form can't be more
   than 2nd order, or 3rd with two nonzero weights. It is the realization with the smallest 5th-order
   error norm, from the same generator as the hybrids (§2.3). Its C, possibly 0, is listed in the docs
   table as computed.
4. Isherwood, Grant & Gottlieb only treat (3,3), (5,3) and (6,4). The 2nd-order hybrids are new here.
   They are built the same way, so the docs credit the construction and say the coefficients were
   generated for DIMSWE.
5. `SSPRK63` sits between `SSPRK53` and `SSPRK93`:
   - its C/s (0.59) beats `SSPRK53` (0.53);
   - it has 6 stages instead of `SSPRK93`'s 9, so smaller forms and 2/3 of the stage-checkpoint memory;
   - its β_I/s (0.51) is slightly below `SSPRK43`/`SSPRK53`.

   It is also the fallback if the Phase 3 timings show `SSPRK93` is too costly to compile or store.

### 2.1 Which Kinnmark–Gray methods exist up to 6 stages

The SOCP search maximized β_I over all degree-K polynomials of order p, for K ≤ 6:

| K \ p | 2 | 3 | 4 |
|---|---|---|---|
| 3 | **2** (`KG32`) | 1.732 (only the Taylor polynomial: same as `SSPRK33`) | – |
| 4 | 2.828 (this is RK4's polynomial) | 2.828 (RK4's polynomial) | 2.828 (`RK4`) |
| 5 | **4** (`KG52`) | **3.873**, KG's closed form √15 (`KG53`) | 3.46 (worse) |
| 6 | 4.899 (the 4th-order polynomial) | 4.899 (the 4th-order polynomial) | **4.899** (`KG64`) |

- **Odd K** reaches the optimal K−1 with a 2nd-order polynomial (Kinnmark & Gray 1984a). With 3rd order,
  √((K−1)²−1) is reached (1984b).
- **Even K** can't reach K−1 at 2nd order. The best achievable at any order 2–4 is √((K−1)²−1), and the
  4th-order polynomial reaches it. So KG42, KG43, KG62 and KG63 would be dominated by `RK4` and `KG64` at
  the same stage count, and are left out. KG33 is the 3-stage Taylor polynomial, which `SSPRK33` already
  realizes optimally.
- The optimal polynomials, with exact coefficients:

```
KG32: R = 1 + z + z²/2 + z³/4
KG52: R = 1 + z + z²/2 + 3z³/16 + z⁴/32 + z⁵/128
KG53: R = 1 + z + z²/2 + z³/6 + z⁴/30 + z⁵/150
KG64: R = 1 + z + z²/2 + z³/6 + z⁴/24 + z⁵/180 + z⁶/1080
```

### 2.2 KG tableaux (sparse)

- **Nested (Horner) form** for 2nd order: `Y_1 = x_n`, `Y_j = x_n + dt a_j F(Y_{j−1})`,
  `x_{n+1} = x_n + dt F(Y_K)`. Here a_j are the ratios of consecutive polynomial coefficients. Nonlinear
  2nd order needs b·c = c_K = 1/2, and that holds automatically.
  - `KG32`: A sub-diagonal (1/2, 1/2), b = (0, 0, 1), c = (0, 1/2, 1/2).
  - `KG52`: A sub-diagonal (1/4, 1/6, 3/8, 1/2), b = (0, 0, 0, 0, 1), c = (0, 1/4, 1/6, 3/8, 1/2).
- **Nested form with two weights** for 3rd order: `x_{n+1} = x_n + dt (¼ F(Y_1) + ¾ F(Y_K))`. Third
  order forces c_K = 2/3 and c_{K−1} = 1/3. The remaining a_j fit the polynomial.
  - `KG53`: A sub-diagonal (1/5, 1/5, 1/3, 2/3), b = (1/4, 0, 0, 0, 3/4), c = (0, 1/5, 1/5, 1/3, 2/3).
    This is HOMME/E3SM's `(5u₁ − u₀)/4` method.
  - Third-order conditions: Σb = 1, b·c = ½, b·c² = ⅓, b·Ac = 1/6. All hold.
- **`KG64`**: dense, from the generator (§2.3, note 3).
- Where b_i = 0, `GeneralRK` still adds a zero-weight `λ` term to `mu_i`. That is harmless, and
  optionally skipped (§3, item 5).

### 2.3 SSP-KG hybrids and KG64: coefficients have to be generated

- **Definition.** For a KG polynomial, the hybrid is the explicit RK method of the same (s, p) whose
  stability polynomial equals it, with the largest SSP coefficient C (Isherwood, Grant & Gottlieb 2018,
  §5.1). The `P` variant (the paper's ⁺) additionally requires abscissas that are non-decreasing and lie
  in [0, 1]: 0 = c_1 ≤ c_2 ≤ … ≤ c_s ≤ 1. Stage times then never run backward or past t_{n+1}.
  - This matters only for time-dependent terms: forcing, time-dependent coefficients and boundary data.
  - The paper's ⁺ methods satisfy c ≤ 1 (max c is 0.667 for (5,3)⁺ and 0.979 for (6,4)⁺). So the
    definition matches theirs.
- **Published coefficients:** the paper reports only C: 1.0000 / 0.8750 for (5,3) and 0.9904 / 0.7851
  for (6,4). No tableaux are given, and the paper's repository (`SSPmethods/SSPIFRK-methods`) holds only
  the eSSPRK⁺ methods. (3,3) adds nothing: it has `SSPRK33`'s polynomial, and `SSPRK33` is already the
  SSP-optimal realization of it.
- **Planning runs** of the scratch optimizer:

| method | C found | c of the optimum found |
|---|---|---|
| `SSPKG53` | 1.000000 (paper 1.0000) | (0, 1, 0.169, 0.593, 0.656): within [0, 1], not monotone |
| `SSPKG53P` | 0.875000 (paper 0.8750) | (0, ⅔, ⅔, ⅔, ⅔) |
| `SSPKG64` | 0.990406 (paper 0.9904) | (0, 0.954, 0.085, 0.404, 0.540, 0.885) |
| `SSPKG64P` | 0.785086 (paper 0.7851) | (0, 0.482, 0.482, 0.482, 0.526, 0.979) |
| `SSPKG32` | 0.666667 = 2/3 | c can be made non-decreasing at no cost, but c_3 ≈ 1.43–2.97 > 1 |
| `SSPKG32P` | 0.500000 = 1/2 | (0, 1, 1) |
| `SSPKG52` | 0.800000 = 4/5 | non-decreasing possible at no cost, but c_5 ≈ 1.9–2.1 > 1 |
| `SSPKG52P` | 0.750000 = 3/4 | (0, 1, 1, 1, 1) |

  - For the 2nd-order polynomials, the cost of the `P` variant comes entirely from c ≤ 1:
    non-decreasing alone loses nothing, and c ≤ 1 alone already gives 1/2 and 3/4.
  - The C-optimal realizations are not unique. Phase 1 picks a canonical one: the smallest max c, then
    the smallest error norm. For `SSPKG32`/`SSPKG52` it also picks non-decreasing c, which is free. The
    docstrings state each method's c range, so users with time-dependent forcing know `SSPKG32`/`SSPKG52`
    sample it beyond t_{n+1}.
  - The `P` optima found have simple c and rational C, and may have closed forms (rational tableaux).
    Check in Phase 1.
- **The optimizer:** maximize r subject to:
  - the order conditions;
  - bᵀA^{k−1}e equal to the KG polynomial coefficients;
  - absolute monotonicity, K(I + rA)⁻¹ ≥ 0 and rK(I + rA)⁻¹e ≤ 1 with K = [A; bᵀ] (Ketcheson 2008);
  - for `P`, diff(c) ≥ 0 and c ≤ 1.

  It uses SLSQP from random starts.
- **Phase 1 deliverable:** `workflows/rk_methods/optimize_sspkg.py`, cleaned up from the scratch
  script.
  - More starts, then a Newton polish of the active constraints to full double precision, and
    rational recognition where the values are simple.
  - Objective `ssp` for the hybrids, and `error` (minimal 5th-order error norm) for `KG64`.
  - It writes the tableaux, with their Shu–Osher forms, to stdout, and they are pasted into
    `rk_tableaux.py`.
  - It is a provenance record, not part of the test suite (it takes minutes). The unit tests check the
    stored coefficients.

### 2.4 SSP tableaux

- Rational methods (`SSPRK22`, `SSPRK93`, `SSPRK104`) are transcribed in the published **Shu–Osher form**
  (α, β), which is how the SSP literature states them. They are converted to Butcher form exactly with
  `fractions.Fraction`: A = (I − α₀)⁻¹β₀ and bᵀ = β₁ + α₁A.
  - `SSPRK104`: five Euler steps of dt/6; q₂ ← q₂/25 + 9q₁/25; q₁ ← 15q₂ − 5q₁; four more Euler steps of
    dt/6; x_{n+1} = q₂ + 3q₁/5 + (dt/10) F(q₁).
  - `SSPRK93`: Ketcheson's n² construction with n = 3, r = 6: Euler steps of dt/6, except that stage
    k = n(n+1)/2 = 6 blends in stage m = (n−1)(n−2)/2 = 1 with weights n/(2n−1) and (n−1)/(2n−1). With
    n = 2 the construction gives `SSPRK43`, which the tests use to check the generator.
- Irrational methods (`SSPRK53`, `SSPRK63`, `SSPRK54`) are stored as Butcher arrays in double precision,
  from Spiteri & Ruuth 2002 or from nodepy's `loadRKM('SSP53')`, `loadRKM('SSP63')` and
  `loadRKM('SSP54')`, which reproduce them. For `SSP53` and `SSP54`, nodepy's order-condition residuals
  are ≤ 2e-16, and `SSP63` gets the same check in Phase 1. The source is recorded in a comment.

## 3. Code changes

**1. New module `dimswe/rk_tableaux.py`** (pure numpy plus `fractions`, no Firedrake import, so it can be
tested anywhere):
- `ButcherTableau`, a frozen dataclass:
  - fields: `name`, `A`, `b`, `c`, `order`, the recorded properties `ssp_coefficient`,
    `real_limit` and `imaginary_limit` (the §2 values), `stability_polynomial` (exact where known),
    `reference`, `description`;
  - `__post_init__` checks shapes, strict lower triangularity (explicit only) and `c == A.sum(1)`;
  - it keeps the Shu–Osher form where one was given.
- `shu_osher_to_butcher(alpha, beta)`, exact for `Fraction` input.
- `nested_tableau(a, b_first=None)`, which builds the 2nd-order and two-weight 3rd-order KG forms.
- Analysis functions:
  - `stability_polynomial(tableau)`;
  - `order_condition_residuals(tableau, order)`, the Butcher conditions up to order 4;
  - `ssp_coefficient(tableau)`, by bisection on r of the absolute-monotonicity conditions;
  - `real_stability_limit(tableau)` and `imaginary_stability_limit(tableau)`, by root finding on
    |R|² − 1 along each axis: a polynomial in y² (imaginary) or x (real). This is exact up to round-off,
    with no grid.

  All are cheap at s ≤ 10.
- `EXPLICIT_TABLEAUX: dict[str, ButcherTableau]`: the 22 methods of §2. Every entry has a description and
  a literature reference (AGENTS.md: every method documented).

**2. `timestepping.py`, integrator classes:**
- A new base `TableauRK(GeneralRK)` with a class attribute `tableau_name`. Its `__init__(model, logger,
  solver_parameters, terms='all')` looks up the tableau and calls `GeneralRK.__init__`. The signature is
  the same as today's subclasses, so `LieSplit` and the tests that construct `RK4(...)` directly
  (`test_stage_checkpoint.py:41`, `test_timestepping_second_order.py:19`) are unaffected.
- `Euler`, `RK4`, `SSPRK33` (renamed class) and `SSPRK43` become `TableauRK` subclasses, numerically
  identical. The tests check their tableaux against today's literals.
- New subclasses, one per §2 name. Each docstring gives stages, order, C, β_R, β_I, the c range and the
  reference.
- `KGRK2` and `KGRK3` are deleted together with the other placeholders. `KG52` and `KG53` replace them.

**3. `timestepping.py`, registry, rename and removals:**
- `get_time_integrator`: a table `INTEGRATORS = {name: class}` built from the `TableauRK` subclasses,
  plus the `LieSplit` branch. An unknown name raises `ValueError` listing the valid names.
- `RENAMED = {'SSPRK3': 'SSPRK33'}`. A renamed name raises `ValueError("timestepping method 'SSPRK3' was
  renamed 'SSPRK33'")`. No alias.
- A `LieSplit` entry inside `timestepper_list` gets a clear error. Today it fails on
  `None['timestepping']` because `parameters=None` is passed at `:1325`.
- Delete `KGRK2`, `KGRK3`, `SOMEDIRK`, `SOMEIMPLICITRK` and the `#ADD THESE!!!` comment (`:1218-1276`).
- Keep the `is_dirk` / implicit `NotImplementedError` branches in `GeneralRK` (`:494-527`) and
  `AdditiveGeneralRK`. They guard future implicit work and aren't "options".
- Update the module docstring (`:1-9`) and the `get_time_integrator` docstring (`:84`).

**4. The `SSPRK3` → `SSPRK33` rename, everywhere else:**
- cfgs: `advection.cfg:82`, `advection-reversing.cfg:51`, `advection-rotation-3d.cfg:52`.
- docs: `docs/sphinx/theory/time_stepping.md:65,68`, `docs/sphinx/user_guide/configuration.md:148`,
  `docs/hessian_vector_products.md:289`, `TODO-advection-model.md:247,501`.
- `runs/` is not in the repository. Saved cfgs there that use `SSPRK3` stop with the rename error when
  they are re-run; the fix is a one-word edit.

**5. Optional, measure first:** skip the `-dt b_i (λ, x̂)` term in `residuals_mu` when `b_i == 0`
(`:376`), and skip `+ 0·F_j` terms in the update (`:983`). This only affects form size for the KG
methods.

**6. cfg comments:** `advection.cfg:82` (`# explicit RK: Euler | RK4 | SSPRK3 | SSPRK43`) and the
`#AVF2 TimeStaggered SSPRK …` comments in the `*.cfg` files list stale names (AVF2 and TimeStaggered
don't exist). Replace them with a pointer to the docs table.

**7. `workflows/rk_methods/stability_table.py`:** prints the §6.1 Markdown table from
`EXPLICIT_TABLEAUX`, computing every column with the §3.1 functions. It is the only way the docs table
is written.

## 4. Cost notes (for the docs and for choosing methods)

- Per step, every stage is one aux solve plus one mass solve forward, the same again in the adjoint, and
  about 1.5–1.6 forward passes for second-order-adjoint stages (`HANDOFF-hvp-opt.md:116`). Cost is
  linear in s, so the columns that matter are β/s and C/s.
  - On the imaginary axis (the undamped shallow-water spectrum): `KG64`/`SSPKG64` 0.82,
    `KG52`/`SSPKG52` 0.80, `KG53` 0.77, then `RK4` 0.71.
  - For SSP efficiency, `SSPRK93` and `SSPRK104` are best (C/s = 0.67 and 0.60), then `SSPRK63` (0.59).
    The hybrids give only 0.13–0.22, so they suit problems that need both imaginary-axis stability and a
    positivity or boundedness guarantee.
  - On the negative real axis (diffusion, hyperviscosity): `SSPRK104` and `SSPRK93` (β_R ≈ 13–14) are far
    ahead, then `SSPRK63` (7.2); KG methods are poor (β_R ≈ 2–3.2). This is relevant for picking the
    `LieSplit` hyperviscosity integrator.
- Stage checkpoints store s Functions per step and kind (`_store_stage_kind`). `SSPRK104` stores 2.5×
  what `RK4` does, and `SSPRK63` 1.5×.
- Form size and TSFC compile time:
  - Dense tableaux are `SSPRK53`, `SSPRK63`, `SSPRK54`, `SSPRK93`, `SSPRK104`, `KG64` and all eight
    hybrids. The first-order adjoint builds one derivative per nonzero (j, i) pair, and
    `_setup_second_order` scales the same way.
  - The sparse KG methods (`KG32`, `KG52`, `KG53`) have the smallest forms of all the new methods.
  - Measure first-call compile time in Phase 3. If `SSPRK93`/`SSPRK104` are bad, `SSPRK63` is the
    documented cheaper alternative. A Shu–Osher-form evaluation of the stages is a possible follow-up; it
    needs its own adjoint derivation and is out of scope here.

## 5. Tests

**Pure numpy (`tests/unit/test_rk_tableaux.py`, runs without Firedrake):**
- For every registry entry:
  - explicit, and `c == A.sum(1)`;
  - order conditions up to `order` with residuals ≤ 1e-14 (≤ 1e-13 for generated coefficients);
  - at least one condition of order+1 violated.
- Stability:
  - `real_stability_limit` and `imaginary_stability_limit` match the recorded `real_limit` and
    `imaginary_limit` to 1e-6, and the §2 values to their printed digits;
  - KG: exactly 2, 4, √15 and √24 for β_I;
  - the KG and hybrid polynomials equal the exact coefficients of §2.1 (Fractions for the rational
    tableaux, 1e-13 for the generated ones);
  - every hybrid has the same polynomial as its KG method.
- SSP:
  - `ssp_coefficient` matches the recorded value:
    - 1, 2, 2.651, 3.518, 6, 1.508, 6 for the SSPRK methods;
    - 2/3, 1/2, 4/5, 3/4 for the 2nd-order hybrids;
    - 1.000, 0.875, 0.9904, 0.7851 for the paper's hybrids (their values, to 4 digits);
  - the `P` variants have 0 ≤ c non-decreasing ≤ 1;
  - the KG methods are not SSP.
- Generators:
  - `shu_osher_to_butcher` reproduces `SSPRK33` and `SSPRK43` from their Shu–Osher forms;
  - the n² construction with n = 2 gives `SSPRK43`;
  - `nested_tableau` reproduces HOMME's `KG53`.
- Nonlinear convergence: integrate y' = −y² + cos t (time-dependent, so it exercises c) and a nonlinear
  pendulum with each tableau in plain numpy. The observed order over 4 halvings is ≥ order − 0.1.
- Registry:
  - every name resolves;
  - `SSPRK3` raises the rename error;
  - `SOMEDIRK`, `SOMEIMPLICITRK`, `KGRK2` and `foo` raise `ValueError` listing the valid names;
  - none of these is an attribute of `dimswe.timestepping`.
- **Docs table drift:** the table between the markers in `docs/sphinx/theory/time_stepping.md` equals
  the output of `stability_table.py`, so a new or changed method can't leave the docs stale.

**Firedrake (run by the user; AGENTS.md says tests can't run in the agent environment):**
- `test_timestepping_second_order.py`: extend `INTEGRATORS` (`:30`) with `kg53` (sparse), `sspkg64` and
  `ssprk104` (dense). The tangent and second-order-adjoint Taylor tests then cover the new forms.
  (Implemented with `kg53` and `sspkg53p` instead; see §8.)
- `test_timestepping_ic_gradients.py` and `test_timestepping_coeff_gradients.py`: one parametrization
  over `[KG52, SSPRK54, SSPKG53P]` for the gradient Taylor test.
- `test_stage_checkpoint.py:123`: add `"kg52"` to `which`. It checks that checkpointed equals recomputed
  with b_i = 0 stages.
- Integration:
  - `run_model` on `tests/advection.cfg` with `method` overridden to `SSPRK33`, `SSPRK63`, `SSPRK104`,
    `KG53`, `SSPKG52` and `SSPKG64P`;
  - a `LieSplit` with `[KG52, Euler]` on `tests/tswe_small.cfg`;
  - a cfg with `SSPRK3` stops with the rename message.

## 6. Docs

### 6.1 Stability table (new)

`docs/sphinx/theory/time_stepping.md` gets a section "Stability and SSP limits of the Runge–Kutta
methods". It holds one table with a row for every implemented explicit RK scheme, all 22. It replaces
the current method table (`:60-66`).

- **Columns:** cfg name; stages s; order p; real-axis limit β_R; imaginary-axis limit β_I; β_I/s; SSP
  coefficient C (blank, "–", for methods that are not SSP); effective SSP coefficient C/s; abscissa
  range [min c, max c]; reference.
- **Rows** are grouped by family: classical, SSP, Kinnmark–Gray, SSP–KG hybrids. The values are those of
  §2, computed by `stability_table.py` and checked by the drift test (§5).
- **Text under the table** says how to use it:
  - dt ≤ β/|λ|max for linear stability, with λ the eigenvalues of the semi-discrete operator: β_I for
    the undamped (Hamiltonian) shallow-water terms, β_R for diffusion and hyperviscosity;
  - dt ≤ C·dt_FE for the SSP property, where dt_FE is the forward-Euler strong-stability step;
  - compare methods per stage (β/s, C/s), since cost is linear in s;
  - relation to `cfl_const`: `dt_type: cfl` sets dt = cfl_const · spacing / max wave speed. A stable
    `cfl_const` for a method scales with its β_I, and the table gives the ratio between methods. The
    absolute value depends on the spatial discretization (see {ref}`cfg-cfl`).
- The table sits between `<!-- rk-stability-table:start -->` / `<!-- rk-stability-table:end -->`
  markers, so the generator can rewrite it and the drift test can find it.

### 6.2 The rest

- `time_stepping.md`:
  - "SSP methods": the SSP property is a property of the tableau, evaluated in Butcher form, which is
    algebraically the same method; no limiter is applied; second-order SSP methods have no
    imaginary-axis stability (the reason only `SSPRK22` is offered).
  - "Kinnmark–Gray methods": designed for the purely imaginary spectrum of the energy-conserving
    shallow-water discretizations; the §2.1 table explains why only KG32/52/53/64 exist up to 6 stages;
    the polynomials and tableaux; poor β_R.
  - "SSP Kinnmark–Gray hybrids": the same polynomial with an SSP-optimal realization; what `P` means and
    when it matters (time-dependent forcing or boundary data); `SSPKG32`/`SSPKG52` evaluate the time
    beyond t_{n+1}; the provenance of the generated coefficients.
  - Remove the placeholder bullet from Limitations (`:206-207`).
- `docs/sphinx/user_guide/configuration.md:148`: the method list, a link to the stability table, and the
  `SSPRK3` → `SSPRK33` rename.
- `docs/sphinx/known_bugs.md:20`: delete the placeholder row.
- `TODO-documentation.md:138`: mark as fixed.
- `docs/sphinx/api`: add `dimswe.rk_tableaux`.
- References:
  - Kinnmark & Gray, *MATCOM* 26(2):87–92 and 26(3):181–188, 1984;
  - Shu & Osher, *JCP* 77, 1988;
  - Kraaijevanger, *BIT* 31, 1991;
  - Spiteri & Ruuth, *SINUM* 40, 2002;
  - Ketcheson, *SISC* 30, 2008;
  - Isherwood, Grant & Gottlieb, *SINUM* 56, 2018 (arXiv:1708.02595);
  - Gottlieb, Ketcheson & Shu, *SSP Runge–Kutta and Multistep Time Discretizations*, 2011.

## 7. Phases

| Phase | Work | Effort |
|---|---|---|
| 1. Tableaux | `rk_tableaux.py` (converter, stability/SSP functions, registry), `optimize_sspkg.py` (8 hybrids and `KG64`, polished, canonical choice, rational recognition), pure-numpy tests | 2 d |
| 2. Integrators | `TableauRK`, new classes, registry, `SSPRK33` rename across cfgs and docs, removals, docstrings, cfg comments | 0.5–1 d |
| 3. Firedrake tests and timings | Taylor and checkpoint parametrizations, integration runs, compile time and per-step cost of dense vs sparse methods | 1 d (user runs the suite) |
| 4. Docs | `stability_table.py`, stability table and drift test, theory sections, configuration, known bugs, TODOs, API index | 1–1.5 d |

**Risks:**
- Generated coefficients:
  - SLSQP finds local optima. Mitigation: many starts, and agreement with the four published C values
    (already seen in planning).
  - Precision after polishing: the tests check order conditions to 1e-13.
- Transcription errors in the published irrational tableaux: caught by the order-condition, SSP and
  convergence tests.
- Compile time of the dense forms: measured in Phase 3; `SSPRK63` is the cheaper SSP alternative.
- Users picking `SSPRK22` for undamped SWE, or a KG method for hyperviscosity: the stability table and
  text make this visible.
- The rename breaks saved cfgs that use `SSPRK3`: an explicit error with the fix.

## 8. Implementation notes (where the code differs from this plan)

- **`SSPRK63` source:** Ruuth, *Math. Comp.* 75 (2006), not Spiteri & Ruuth 2002 as in §2.
- **HOMME attribution dropped:** §2.2 and §5 call `KG53` HOMME's 5-stage method. That could not be
  confirmed, so the code and docs describe `KG53` by its construction (the two-weight nested form).
- **Generated coefficients:**
  - The hybrids reproduce the four published SSP coefficients (1.0000, 0.8750, 0.9904, 0.7851).
  - `SSPKG32` (C = 2/3, c up to 3/2) and `SSPKG32P` (C = 1/2) are exact rationals.
  - The float hybrids reach their optimal C to within about 1e-9 (`SSPKG52`: C = 4/5 with c up to 5/4;
    `SSPKG52P`: 3/4).
  - The generator does not polish the active inequality constraints, only the order and polynomial
    conditions; it re-maximizes C locally after choosing the abscissas.
- **`KG64`:** its principal error is exactly 1/360, the minimum for its polynomial. The z⁵ coefficient
  (1/180 against 1/120) fixes one fifth-order residual; all the others vanish.
- **`ButcherTableau`:** c is a property (A e, computed exactly for rational tableaux) rather than a
  stored field. Shu–Osher forms are not stored on the tableau; the SSP coefficient is computed from the
  Butcher form.
- **`order_condition_residuals`:** covers orders 1–5, so the order + 1 check also works for the
  fourth-order methods.
- **Accuracy of the real-axis limit:** for long methods it is limited by cancellation in evaluating R
  (about 1e-9 relative at β_R ≈ 14). The sampling cross-check uses a 1e-8 tolerance.
- **Convergence test:** it requires the slope over four halvings to lie in [p − 0.1, p + 0.5].
  Per-halving rates fail for `SSPKG32P` on the Riccati problem, whose leading error coefficient is
  small (superconvergent, then a sign change before the dt² regime).
- **Additional tests:** `tests/unit/test_time_integrator_registry.py` holds the registry and rename
  tests, which need `dimswe.timestepping`. `tests/gradient_helpers.parameters_with_timesteppers`
  substitutes methods into the test LieSplit.
- **§3, item 5 (skipping zero-weight terms) is required, not optional:** `0.0 * inner(λ, x̂)` is a UFL
  `Zero`, and `Zero * dx` raises "This integral is missing an integration domain", so every method with
  a zero weight (`KG32`, `KG52`, `KG53`) failed to build. `GeneralRK` now leaves the λ term out of
  `residual_mu` for b_i = 0 and sums the step updates over the stages with b_i ≠ 0 only
  (`_weighted_stages`); methods without zero weights build exactly the same forms as before.
- **Firedrake test cases are 5-stage only:** the planned second-order Taylor cases `sspkg64` and
  `ssprk104` (and the gradient case `SSPRK54`) made the release unit group take 80 min instead of
  about 7, and starved the Firedrake-main runner. The stage adjoint and second-order forms grow with the square of the
  stage count. `kg53` (sparse, zero weights) and `sspkg53p` (dense, generated) cover the same code
  paths; the gradient tests use `KG52` and `SSPKG53P`. The long methods are still run forward by the
  `run_model` integration tests.
- **Verified without Firedrake:** the tableau and registry tests (241 passed; the registry tests with the
  Firedrake stack mocked as in `docs/sphinx/conf.py`) and the Sphinx build with `-W`. The Firedrake
  Taylor, checkpoint and `run_model` tests have not been run.
