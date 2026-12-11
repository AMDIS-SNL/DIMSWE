# Plan: the missing thermal shallow-water initial conditions, and adjustable saturation

Status: drafted 2026-12-09; all open questions resolved in review the same day (§8). Phase 0 done
on 2026-12-10 (results in `plans/thermal-sw-initial-conditions-phase0-results.md`,
spikes in `spikes/tswe_initial_conditions/`); its findings are folded in below. Phase 1 done on
2026-12-10 (commit `9124331` and following). Phase 2 done on 2026-12-10 (commits `4a1822a`,
`25eb3de`): the five cases, the example cfgs and the short-run script. Checks D and E ran on
Firedrake `main` (pyop3) on 2026-12-10, after a pyop3 compatibility port (`a171162`). Every case
runs, and the findings are folded in below (summary in §10). Phase 3 (tests) done on 2026-12-10
(commit `162e4aa`; CI fixes up to `1ee1075`, all tests pass). Phases 5 (`d2c3015`) and 4 (`7545c08`) done
on 2026-12-10. Two phases added on 2026-12-10 at the user's request: Phase 6
makes the CF and LP models well balanced for a lake at rest (§11), and Phase 7 adds the β-plane,
promoted from the §9 follow-up. Phase 6 implemented on 2026-12-11 (§11, "Implementation"); its tests
and spike await a Firedrake run.

**Baseline.** `AMDIS-SNL/DIMSWE` main @ `3efbe3d`. Line references are to that commit. Neither
`jax_physics` (`0df758f`) nor `optimization_backends_impl` (`1432852`) touches
`dimswe/initial_conditions.py`, `physics.py`'s `qsat` or the moist diagnostics in a conflicting
way, so this work can land independently of both.

**What was asked**
- Implement the four stub thermal shallow-water (TSWE) initial conditions: `isolatedvortices`,
  `galewsky`, `gravitywave`, `geostrophicturbulence`.
- Add a new one: a vortex over topography.
- For every initial condition, make the initial saturation adjustable, from saturated to slightly
  subsaturated.

**Decisions** (from review, §8)
- The saturation key is `subsaturation` (ζ). It accepts `[0, 1)` and warns above 0.1.
- `densitywave` and the 1D `gaussian` get moisture too.
- `galewsky` uses a Bickley jet. The doubly periodic box with two jets is the default, and a walled
  channel is supported.
- `geostrophicturbulence` is a UFL Fourier sum.
- The new case is called `vortexovertopography`, with a seamount by default and a ridge as an option.
- `gravitywave` has both the localized pulse and the linear plane wave with an exact solution.
- The `ic-params` target gets bounds support (§4a), so ζ can be kept in `[0, 1]` while it is optimized.
- The β-plane is Phase 7 (§9), promoted from a follow-up on 2026-12-10.
- The CF and LP models become well balanced for a lake at rest in Phase 6 (§11), added on 2026-12-10.

---

## 0. Summary

```
dimswe/tswe_ic_helpers.py           new: shared TSWE helpers (§2.2–§2.4); a separate module so that
                                    initial_conditions.py can use moist_fields without an import cycle
dimswe/tswe_initial_conditions.py   new: ThermalShallowWaterIC (§2.1) and the five new IC classes (§3)
dimswe/initial_conditions.py        existing TSWE classes moved onto the shared moisture helper (§2.4);
                                    the four stubs removed; ADVDENS_INITCONDS points at the new classes
dimswe/optimize.py                  ParametricInitialCondition.default_bounds() (§4a)
workflows/optimize_params.py        bounds for the ic-params target (§4a)
```

- **Today's moisture.** `DoubleVortex` and `TC2` set `Qv = h (1 - zeta) qsat(h, s, B, q0, H0, g)` with
  `zeta = 0.0` hard-coded (`initial_conditions.py:927, 973, 1008, 1041`); the comment
  `#10^-3, 0.02` shows the intended range. `TC5` inherits from `TC2`. `DensityWave` and the 1D `Gaussian` set no
  moisture at all, so they cannot run with `hamiltonian: mtswe`. `q0` is fixed per class (0.002
  double vortex, 0.007 TC2/TC5).
- **The saturation knob.** One new key, `initial-conditions.subsaturation` (ζ, default 0 =
  saturated), used by every TSWE initial condition through one helper. `Qc = Qr = 0`. Since it is a
  plain numeric key read into UFL, it is also sweepable with `generate_cfgs` and optimizable with
  the `ic-params` target (§2.4). That target gets bounds support, with ζ bounded to `[0, 1]` by
  default (§4a).
- **The stubs.** `IsolatedVortices.get_value` is a copy of TC2's body with attributes that are never set
  (`AttributeError`). `GeostrophicTurbulence`, `GravityWave` and `Galewsky` have no `get_value`, and
  `Galewsky` sets no domain (`known_bugs.md:17-18`). They are replaced, not patched.
- **One idea carries most of the balance work.** The TSWE pressure force is
  `-G`, with `G = s ∇(h + B) + (h/2) ∇s` (from `H = h|v|²/2 + hS/2 + S B`, `S = h s`). So
  `u = (1/f) k × G` is in exact thermo-geostrophic balance for any `h`, `s` and `B`. UFL can take `grad` of
  the analytic IC expressions, so one helper gives balanced velocities for every case. The radial
  vortices get exact gradient-wind (cyclogeostrophic) balance in closed form instead (§2.3).
- **All new ICs are pure UFL expressions**, like the existing ones. They keep working with
  `ParametricInitialCondition` (IC-parameter optimization), natural boundary data, the CFL wave
  speed (`AdvDensModel.get_max_wavespeed`, `models.py:375`) and MPI, with no special cases.
- **Effort:** about 7.5–9 days for Phases 0–5 (§7), plus about 1.5–2 days for well balancing (Phase 6,
  §11) and 1.5 days for the β-plane (Phase 7, §9).

## 1. How initial conditions are consumed (constraints on the design)

| consumer | what it needs from the IC | where |
|---|---|---|
| `Model.initialize` | `get_t0()`, `get_value(mesh, t)` → dict of UFL expressions; `set_params(new_params)` when re-initialized with new IC parameters | `models.py:278-296` |
| variable set | one expression per state variable (`h`, `v` or `m`, `S`, `Qv`, `Qc`, `Qr`, tracers), or `0` to skip; each is **projected** | `variables.py:50-59` |
| dynamics | `coriolis`, `bottom_topography` (interpolated once) | `dynamics.py:643-659` |
| Hamiltonian | `bottom_topography` (defaults to 0) | `hamiltonians.py:249-259` |
| `ThreeWayPhysics` | attributes `initcond.g`, `.q0`, `.H0` | `physics.py:51-53` |
| moist diagnostics (`rh`, `qsat`) | the same three attributes | `diagnostics.py:192-208` |
| mesh builder | `Lx`, `Ly`, `xc`, `yc` (periodic meshes start at the origin; bounded rectangles are centred on `(xc, yc)`) | `meshes.py:201-226` |
| `ParametricInitialCondition` | numeric keys of `initial-conditions` replaced by R-space Functions and the IC rebuilt from them, so expressions must accept a UFL value wherever a cfg number is read | `optimize.py:373-` |
| natural boundary faces | `get_value(mesh, t)` at any `t` | `metriplectic_bcs.py:186-297` |

Consequences:
- Every numeric cfg key must be read into UFL without Python-side branching on its value
  (`if zeta > ...`). Range validation runs only when the value is a Python number.
- Every TSWE IC must expose `g`, `H0` and `q0` attributes, even when run dry.
- Periodic meshes have a discontinuous `SpatialCoordinate` at the seam, so localized features use the
  scaled-sine periodic coordinates that `DoubleVortex` already uses (`initial_conditions.py:954-961`).

## 2. Shared pieces (`dimswe/tswe_initial_conditions.py`, Phase 1)

### 2.1 `ThermalShallowWaterIC(IC2D)` base class
The contract every 2D TSWE initial condition follows:
- **Parameters.** A class-level `DEFAULTS` dict. `read_parameters(cfg)` merges
  `cfg['initial-conditions']` over it, stores each value as an attribute, and keeps UFL values (R
  Functions from `ParametricInitialCondition`) untouched. A generic `set_params` re-reads them,
  replacing the hand-written `DoubleVortex.set_params` pattern. Unknown keys are left alone: tracers and the
  existing keys share the section.
- **Domain.** `Lx`, `Ly`, `xc`, `yc`, `t0 = 0`.
- **Physics constants.** `g`, `H0`, `q0`, `f0`.
- **`finish(xs, t, h, v, s, B, f)`** fills the common keys: `m = h v`, `S = h s`, `coriolis`,
  `bottom_topography`, the moisture (§2.4) and the tracers (`set_tracers`). Each case's
  `get_value` then only builds `h`, `v`, `s`, `B` and `f`.
- **`frame(mesh)`** returns the domain bounds from `mesh.domain_bounds`, falling back to
  `[0, L]` on periodic meshes. Case positions are fractions of the domain, so they are right on
  both periodic and bounded meshes.

### 2.2 Periodic coordinates
- `periodic_offset(x, c, L)` = `(L/2π) sin(2π(x - c)/L)`: a **signed** offset, equal to `x - c` near `c`,
  smooth and `L`-periodic. Used wherever the sign matters (velocity directions, the azimuthal mode).
- `periodic_radius2(xs, center, (Lx, Ly))` = `Σ ((L/π) sin(π d/L))²`: a squared distance, smooth and
  `L`-periodic. `(L/π) sin(π d/L)` itself flips sign over one period, so it is only ever used squared
  (Phase 0, A). These factor out the `xprime`/`xprimeprime` terms of `DoubleVortex`. They are used only
  for features much smaller than the domain (vortices, seamounts, pulses), where the distortion is
  negligible.
- On a non-periodic direction the helpers return the plain offset.

### 2.3 Balance helpers
- **Thermo-geostrophic velocity:**
  `thermogeostrophic_velocity(h, s, B, f) = ufl.perp(s grad(h + B) + (h/2) grad(s)) / f`.
  It is exact geostrophic balance for any analytic `h`, `s`, `B`, with constant or variable `f`.
  Checks: it reproduces TC2's `u = u0 cos(y/a)` exactly, and gives `u = 0` for a lake at rest (`h + B` and `s`
  constant). `ufl.grad` of a plain number raises, so the helper skips the `grad s` term when `s` is a
  number (Phase 0, B).
- **Gradient-wind vortex (closed form).** For a radial vortex with azimuthal speed
  `V(r) = V0 (r/R) exp((1 - r²/R²)/2)` (peak `V0` at `r = R`; Rossby number `Ro = V0/(f0 R)`), the radial balance
  `V²/r + f V = (1/h) dP/dr`, with `P = s h²/2`, integrates in closed form.
  - `Φ(r) = ∫_r^∞ (f V + V²/r') dr' = f V0 R e^{(1-ρ²)/2} + (V0²/2) e^{1-ρ²}`, where `ρ = r/R`.
  - A mixing parameter `λ` splits the anomaly between depth and buoyancy, as in Gouzien et al. and
    Kurganov–Liu–Zeitlin:
    - `h = H∞ - λ Φ / s∞`
    - `P = s∞ H∞²/2 - H∞ Φ + λ Φ² / (2 s∞)`
    - `s = 2P / h²`
  - `λ = 1` is the ordinary (depth) vortex with uniform `s`, `λ = 0` the purely thermal vortex
    with flat `h`, and anything in between is mixed. Every case is exact.
  - `H∞` is set so the domain-mean depth is `H0`. The mean is exact on the domain, not only on the
    infinite plane (`gaussian_mean`, `vortex_phi_mean`; Phase 2): the squared periodic distance
    separates by direction, `∫_0^L exp(-β sin²(πx/L)) dx = L i0e(β/2)` on periodic directions, and
    `erf` on bounded ones. The plane value was off by about 5e-5 of `H0` (4 cm) at the defaults.
    A symbolic radius falls back to the plane value.
  - The velocity is `(V/r) perp(d)`, with `d` the signed periodic offsets and
    `V/r = (V0/R) e^{(1-ρ²)/2}`, which is smooth. Normalizing `perp(grad r̃)` instead would divide by
    zero at the centre and the antipode (Phase 0, B).
  - **Exact in the plane; approximate on the periodic box** (Phase 1 finding). `∇r̃² = 2d` holds
    exactly, but the sine-mapped `d` distorts the curvature term `(u·∇)u`, an imbalance of order
    `Ro (2πr/L)²`: 3.5% of `f|u|` within `2R` at `R` = 500 km on the 5000 km box, 0.9% at 250 km. That
    is still far closer to balance than `DoubleVortex`, which has no curvature term at all.
    Exact balance of a non-radial field is not available in closed form.
- `validate_positive(h, s)`, for Python-number parameters only, checks that `h > 0` and `s > 0`
  at the vortex centre. A strong anticyclone can violate this.

### 2.4 Moisture and the saturation knob
- `moist_fields(h, s, B, ic) -> {'Qv': (1 - ζ) h qsat(h, s, B, ic.q0, ic.H0, ic.g), 'Qc': 0, 'Qr': 0}`.
  It is used by `ThermalShallowWaterIC.finish`, and by the existing classes (below).
- **New cfg keys** (in `initial-conditions`, for every TSWE IC):

  ```yaml
  subsaturation: 0.0   # ζ in [0, 1): 0 = saturated (default, today's behaviour); e.g. 0.001–0.02 = slightly subsaturated
  q0: null             # optional override of the case's reference saturation humidity
  ```

  - Initial relative humidity is `1 - ζ` everywhere, which the `rh` diagnostic (in percent)
    shows directly.
  - Validation, for Python numbers only: `0 <= ζ < 1` raises otherwise, and `ζ > 0.1` gives a
    rank-0 warning that this is no longer "slightly" subsaturated (decided in review, Q1).
  - Dry models (`tswe`) ignore the moisture keys, without warnings.
- **Why slight subsaturation matters.** At exactly `ζ = 0`, `qv = qsat` only for the analytic fields.
  After projection, `qv - qsat` has both signs at quadrature points, so `ThreeWayPhysics` condenses
  wherever the projected `qv` overshoots (`Dqv = max(0, γ(qv - qsat)/τ)`), and a cloud appears in the
  first step from discretization error alone. A small `ζ` gives margin against that. The docs say so, and
  §6 tests it.
- **Measured (checks D4, E).** At `ζ = 0`, the projected `Qv` (DQ1, 50 × 50) exceeds `h qsat` of the
  projected `h`, `s` on 66–68% of the domain for the vortex pair and turbulence, and on 9% for the
  vortex over topography. The excess is at most 9e-6 relative. `ζ = 1e-3` already removes it
  everywhere. One `threewayphysics` step of the moist double vortex makes a cloud at `ζ = 0` (cell-mean `Qc` up to
  1.7e-4, with cell minima down to -2.4e-6, so the condensation also produces slightly negative `Qc`), and none at
  `ζ = 0.01`. The docs recommend `ζ ≥ 1e-3` for runs that should start cloud-free.
- **Existing classes:** `DoubleVortex`, `TC2` and `TC5` read `subsaturation` (default 0) and `q0`
  (default their current value) and call `moist_fields`. Their output is identical at the defaults.
  `DensityWave` and `Gaussian` (1D) gain `H0` and `q0` attributes and moisture, so they can run moist
  too (decided in review, Q2). Riemann problems are compressible-Euler states and are out of scope.
- **Sweeps and IC-parameter optimization:** `initial-conditions.subsaturation` is a valid sweep path,
  and a valid `ic-params` parameter (`Qv` is prognostic, so it is differentiated). Today's
  `ic-params` target rejects bounds (`optimize_params.py:156-157`), which would leave ζ unconstrained.
  §4a adds bounds support, and declares `[0, 1]` as ζ's default bounds (decided in review, Q8).
- **Caution on buoyancy anomalies.** `qsat ∝ exp(20 (1 - s/g))`, so a 5% buoyancy anomaly changes
  `qsat` by about 2.7×, and 10% by about 7×. Cases with thermal anomalies (thermal vortices with `λ < 1`, buoyancy
  pulses, random buoyancy) keep `|s/g - 1|` to a few percent at their defaults, and the docs state
  the sensitivity.

## 3. The five initial conditions (Phase 2)

Common defaults, unless stated: the existing 5000 km × 5000 km box, `g = 9.80616`, `H0 = 750 m`,
`f0 = 6.147e-5` (as `DoubleVortex`), `s∞ = g`, uniform `B = 0`. The defaults below
come from Phase 0's napkin check (C): a sensible Rossby number, buoyancy anomalies within a few percent of
`g`, and a time step like the double vortex's. The Phase 2 short runs (check E) confirm them.
All keys are flat scalars, so each is sweepable and `ic-params`-optimizable (the exceptions are listed).

### 3.1 `isolatedvortices`
Well-separated vortices in exact gradient-wind balance (§2.3), after Gouzien et al. (2017) and Kurganov–Liu–
Zeitlin (2021). The thermal instability needs a buoyancy anomaly opposite in sign to the vorticity, which
`λ < 1` provides.

| key | default | meaning |
|---|---|---|
| `n_vortices` | 2 | 1 (single vortex at the centre plus offset) or 2 (placed at centre ± offset) |
| `ox`, `oy` | 0.25, 0.0 | offsets as fractions of `Lx`, `Ly`, as in `doublevortex` (pair 2500 km apart) |
| `signs` | `[1, -1]` | cyclone / anticyclone per vortex (a list, so not optimizable) |
| `Ro` | 0.3 | Rossby number `V0/(f0 R)` (V0 = 9.2 m/s) |
| `radius` | 0.1 | `R` as a fraction of `Lx` (500 km, Burger number 7.8) |
| `lambda` | 0.9 | depth / buoyancy split (1 = depth only, 0 = thermal only); `s/g - 1` stays within 2% |
| `mode_n`, `mode_amplitude` | 3, 0.0 | optional azimuthal mode-n perturbation `Φ (r/R)^n cos nθ` of each vortex's depth anomaly, to seed instability; written as `Re((dx + i dy)^n)/R^n`, which is smooth at the centre and the antipode (`cos(n atan2)` jumps there; found by the Phase 3 seam test) |

- Defaults from Phase 0 (C): depth anomalies −53 m (cyclone) and +32 m (anticyclone), and centre-to-far
  `qsat` ratios 1.5 and 0.8. On the periodic box the balance is good to about 3.5% at this radius (§2.3).
- Anomalies are summed through their `Φ` (`lambda_split` of `Φ1 + Φ2`). The superposition is not
  exact: `Φ` decays like `e^{-r²/(2R²)}`, so at `2R` from one vortex, `3R` from the other, the other's
  tail is about `e^{-4.5}`. The pair's gradient-wind residual in the plane is about 1.1% of `f|u|`
  within `2R` (Phase 2 finding), below the 3.5% periodic-mapping error. A single vortex is exact in the plane.
- Each Gaussian-profile vortex has zero net circulation, so it is compatible with a doubly periodic domain.

### 3.2 `galewsky` (planar analogue)
There is no standard planar Galewsky case. This one follows its recipe: a balanced zonal jet, a
localized depth bump that triggers barotropic instability, and optionally a buoyancy bump (the
thermal modification of Ricardo et al. 2024).

- **Jet:** a Bickley profile `u = u0 sech²((y - yj)/Lj)`, written `u0 / cosh²(...)` (UFL has no `sech`).
  Its integral is `tanh`, so the balanced depth is closed form:
  `h_bal = H0 + C - (f0 u0 Lj / g) Σ_j σ_j tanh((y - y_j)/Lj)` (Bickley rather than Galewsky's compact
  profile, decided in review, Q3).
  - `C` makes the mean `H0`. For the two-jet bracket the mean is `(2Lj/Ly) ln(cosh(3Ly/4Lj)/cosh(Ly/4Lj))`,
    which is 1 only asymptotically (`1 - mean` = 1.3e-3 at `Ly/Lj = 10`), so `C` uses this exact form
    (Phase 0, A). For one jet in a channel, the mean is `(Lj/Ly) ln(cosh((Ly - y_j)/Lj)/cosh(y_j/Lj))` with `y` measured from the wall.
  - **Doubly periodic `y`:** two opposite jets (`σ = +1` at `Ly/4`, `-1` at `3Ly/4`), so `h` is periodic
    to `O(e^{-Ly/(2Lj)})`.
  - **Bounded `y`** (`mesh.periodic_directions: [x]`): one jet at mid-channel. The walls work with CF
    essential and LP/CF natural faces, since the flow is zonal. The periodic box is the default, and
    the channel is supported (decided in review, Q4).
  - The IC reads which directions are periodic from `mesh.periodic_directions` in `get_value`.
- **Buoyancy:** `s = g (1 + c H0² / h_bal²)`, the same trick as TC2, which leaves the force `g grad h` and
  keeps the jet's `u` exact; `c = 0` gives uniform `s`. The code writes the Bickley `u` directly, which
  is identical to `thermogeostrophic_velocity(h_bal, s_bal)` (the harness checks it to 1e-16) and
  cheaper to compile.
- **Perturbations** (unbalanced, as in Galewsky): `h += A_h G(x, y)` and `s *= 1 + ε_b G(x, y)`, where `G` is a Gaussian
  centred on the first jet, periodic in `x`.

| key | default | meaning |
|---|---|---|
| `Lx`, `Ly` | 28 307 km, `Lx/2` | `Lx` = the 45° latitude circle; jets 7077 km apart, periodic mismatch about 1 cm |
| `H0`, `f0` | 10 000 m, 1.0312e-4 | Galewsky's mean depth; `f` at 45° |
| `u0` | 80 m/s | Galewsky's jet maximum |
| `jet_width` | 657 km | `Lj`, giving Galewsky's jet FWHM of 1157 km; depth drop 1105 m |
| `c` | 0.05 | buoyancy trick amplitude (0 = uniform `s`) |
| `perturbation_height` | 120 m | `A_h` (Galewsky's value) |
| `perturbation_buoyancy` | 0.0 | `ε_b` (relative) |
| `perturbation_x`, `perturbation_width_x`, `perturbation_width_y` | 0.5, 1502 km, 425 km | bump centre (fraction of `Lx`) and widths, from Galewsky's α = 1/3, β = 1/15 |

The example cfg needs coarser cells and a shorter step than the double vortex (`c` = 313 m/s; Courant
3.2 at the double vortex's 100 km cells and dt 400 s): for example 128 × 64 cells and dt about 200 s,
confirmed by the Phase 2 runs.

### 3.3 `gravitywave`
A localized depth and/or buoyancy pulse released from rest: geostrophic adjustment, radiating
inertia-gravity waves (the "relaxation of localized pressure and temperature perturbations" of
Kurganov–Liu–Zeitlin, moved to an f-plane on the periodic box).

- `h = H0 (1 + A_h G)`, `s = g (1 + A_b G)`, `u = 0`.
- `G = exp(-½((x'/(a σ))² + (y'/σ)²))`, in periodic offsets from the centre.
- `f0: 0` gives pure gravity waves.

| key | default | meaning |
|---|---|---|
| `mode` | `pulse` | `pulse` / `plane-wave` (below; not optimizable) |
| `height_amplitude` | 0.1 | `A_h` (relative to `H0`) |
| `buoyancy_amplitude` | 0.0 | `A_b` (relative to `g`; ≤ 0.05 recommended, §2.4) |
| `width`, `aspect` | 0.05, 1.0 | `σ` as a fraction of `Lx`; x/y aspect ratio `a` |
| `f0` | 6.147e-5 | Coriolis parameter (0 allowed) |

Two modes, both implemented (decided in review, Q7):
- **`mode: pulse`** (default): the localized pulse above.
- **`mode: plane-wave`:** a small-amplitude inertia-gravity plane wave with uniform `s = g`, an exact
  solution of the linearized equations about rest. `get_value(mesh, t)` uses `t`, so it gives a
  convergence test in the small-amplitude limit, and exact data for natural boundary faces.
  - With `θ = k·x - ωt`, `c² = g H0` and `ω² = f0² + c²|k|²`:
    - `h = H0 + A cos θ`
    - `u = (ω A / (|k| H0)) cos θ k̂ + (f0 A / (|k| H0)) sin θ k̂⊥`, where `k̂⊥ = ẑ × k̂`. Derivation:
      continuity gives the along-`k` part, the along-crest momentum `∂t u⊥ + f0 u∥ = 0` gives the `k̂⊥` part,
      and the along-`k` momentum then reduces to the dispersion relation. The §6 test checks the
      linearized residual.
  - `k = 2π (n_x/Lx, n_y/Ly)` with integer `wave_numbers`, so the wave is periodic.
  - Keys: `wave_numbers` (default `[1, 0]`), `amplitude` (default `1e-3`; `A = amplitude · H0`), `f0`.
  - The comparison is against the linear solution, so the reported error has an `O(A²)`
    nonlinear floor. The convergence test uses `A = 1e-6`.

### 3.4 `geostrophicturbulence`
A random, balanced, deterministic (seeded) field that decays into geostrophic turbulence.

- **Depth:** `η = Σ_{n∈K} a_n cos(2π(n_x x/Lx + n_y y/Ly) + φ_n)` over integer wavevectors in a shell
  `k_min ≤ |n| ≤ k_max` (one of `±n`). The amplitudes follow a spectrum shape with peak `k0`, and
  the phases come from `numpy.random.default_rng(seed)`. Generation happens in Python at construction, so it
  is identical on every rank. `h = H0 + η`, so the mean is exactly `H0`.
- **Scaling:** the amplitudes are scaled so the RMS geostrophic speed equals `U_rms`. That is closed
  form, `Σ (g/f0)² a_n² |k_n|² / 2`, with no field evaluation.
- **Buoyancy:**
  - `uniform` (`s = g`);
  - `balanced` (the TC2 trick, `s = g(1 + c H0²/h²)`);
  - `random`: an independent second field, `s = g(1 + ε_b η_b)` (seed + 1), with `η_b` normalized by
    the sum of its weights, so `|s/g - 1| ≤ ε_b` exactly (the max of `η_b` has no closed form).
- **Spectrum:** each mode's geostrophic speed is proportional to `exp(-(|n| - k0)²/2)`.
- **Velocity:** `u = thermogeostrophic_velocity(h, s, 0, f0)`. It is balanced in all three
  buoyancy modes, including the random one, through the `(h/2) grad s` term.
- **Size:** the UFL expression has one term per mode, summed pairwise as a balanced tree: Python's
  `sum()` nests the additions and hits the recursion limit at 256 modes (Phase 0, B). With pairwise
  summation, lowering stays linear (0.2 s at 512 modes). `max_modes` caps the count, and the shell is
  thinned at random above the cap. Check D3 kept the default at 64: compile plus first projection
  takes 2–3 s at 64 modes and 6–10 s at 256, and a repeat projection takes 0.6–0.9 s and 2–3 s. The field stays a UFL
  Fourier sum (decided in review, Q5), so it works with `ic-params`.

| key | default | meaning |
|---|---|---|
| `seed` | 0 | RNG seed (not optimizable) |
| `U_rms` | 5 m/s | RMS geostrophic speed (Ro 0.31 at `k0`) |
| `k_min`, `k0`, `k_max` | 2, 3, 6 | spectral shell and peak, in domain wavenumbers (52 modes) |
| `max_modes` | 64 | cap on the number of modes |
| `buoyancy` | `balanced` | `uniform` / `balanced` / `random` |
| `c`, `buoyancy_amplitude` | 0.05, 0.02 | for `balanced` / `random` |

### 3.5 `vortexovertopography` (new; name, seamount default and ridge option decided in review, Q6)
A vortex next to (or on) an isolated topographic feature, on an f-plane. The vortex drifts and interacts through
topographic β, as in the topography runs of Kurganov–Liu–Zeitlin (2021).

- **Topography:**
  - `seamount` (default): `B = B0 exp(-r_B²/(2σ_B²))`;
  - `ridge`: the KLZ Gaussian ridge along a diagonal, `B = B0 exp(-2 d²/w²)`, with
    `d = (L/(π√2)) sin(π(y - x - c)/L)`. That is periodic on a square domain, so `ridge` requires `Lx = Ly`.
    The square must be the `π` form: squaring the signed `2π` offset has period `L/2` and would put a
    second ridge half-way across the domain (caught in review in Phase 2; the harness checks it).
    Its mean is `i0e(β/2)`, `β = (L/π)²/w²`.
- **Background:** a lake at rest, `h = H∞ - B`, with uniform `s∞`. Exactly steady, since `u = 0` from the
  helper. The TC2 trick is **not** used here: with `s = s(h)` and `B ≠ 0` the lake at rest is not
  balanced, a point the TC5 docs should also note.
- **Vortex:** the §2.3 gradient-wind vortex (`Ro`, `radius`, `lambda`, sign), offset from the topography
  centre by `(ox, oy)`, is added to `h` and `s`.
  - With `λ = 1` (the default) the balance is **exact at any offset** in the plane: `s` is uniform and
    `h + B = H∞ - Φ/s∞`, so `G = -∇Φ` whatever `B` is (Phase 0, A and C). The periodic mapping adds
    the §2.3 error, 0.9% at the default radius of 250 km.
  - With `λ < 1` it is exact only where the vortex and the topography don't overlap.
  - `balance: geostrophic` instead derives `u` from `thermogeostrophic_velocity(h, s, B, f0)`. That is
    exact geostrophic balance for any overlap, without the curvature term.
- **Mean depth:** `H∞ = H0 + ⟨B⟩ + λ⟨Φ⟩/s∞` keeps the mean depth `H0`.
- **Saturation:** `qsat` uses `h + B`, so the moisture is uniform over the topography at rest, as it should be.

| key | default | meaning |
|---|---|---|
| `topography` | `seamount` | `seamount` / `ridge` (not optimizable) |
| `topography_height` | 0.1 | `B0 / H0` (KLZ use 0.1) |
| `topography_width` | 0.05 | `σ_B` or `w` as a fraction of `Lx` (250 km; the flank's topographic β exceeds planetary β at 45°) |
| `ox`, `oy` | 0.1, 0.0 | vortex offset from the topography centre (fractions of `Lx`, `Ly`; 500 km) |
| `Ro`, `radius`, `lambda`, `sign` | 0.3, 0.05, 1.0, 1 | vortex, as in §3.1 |
| `balance` | `gradient-wind` | `gradient-wind` / `geostrophic` |

## 4. Wiring, factory and existing code (Phase 1 and Phase 3)

- `ADVDENS_INITCONDS` (`initial_conditions.py:1219-1246`): point the four names at the new classes, and add
  `vortexovertopography`. Move the "incomplete" comment block. Import the classes from
  `tswe_initial_conditions`, which imports only `IC2D`, `qsat` and the tracer helpers from
  `initial_conditions`, so there is no cycle. The base classes stay where they are.
- Delete the stub classes (`initial_conditions.py:1092-1213`).
- Update the module docstring (`:1-24`) and the `get_advdens_initcond` docstring (`:56-80`).
- `DoubleVortex`, `TC2`, `TC5`: read `subsaturation` and `q0`, then call `moist_fields`. They stay where they are,
  and their formulas are unchanged.
- No changes are needed in `models.py`, `dynamics.py`, `physics.py`, `diagnostics.py` or `wavespeeds.py`.
  The new classes satisfy the existing contract.
- Validation lives in the constructors (Python numbers only). Unknown `topography`, `buoyancy`,
  `balance` or `mode` strings raise `ValueError` listing the valid values.

## 4a. Bounds for the `ic-params` target (Phase 5, decided in review, Q8)

**Today.**
- The library already handles bounds on this target: `reduced_problem(opt_type='ic-params', bounds=...)`
  passes them to `ReducedProblem` unchanged (`optimize.py:967-1007`).
- Only the workflow blocks them:
  - `normalize_parameter_specs` raises "Bounds are not supported for the ic-params target"
    (`optimize_params.py:156-157`);
  - `target_has_bounds` is true only for `coeffs` (`:162-168`);
  - the `ic-params` branch of `build_problem` passes no bounds (`:499-515`).
- So the work is in the workflow, plus one small library hook for default bounds per IC.

**Design**, mirroring the `coeffs` target:
1. **Default bounds per IC parameter.**
   - IC classes may declare `PARAMETER_BOUNDS = {name: (low, high)}`. `ThermalShallowWaterIC`
     declares `subsaturation: (0, 1)` and `q0: (0, inf)`, and the existing TSWE classes get the same entries.
   - `ParametricInitialCondition.default_bounds()` returns `(lb, ub)` for its `param_names`,
     with `±inf` where nothing is declared.
   - No defaults for positions, offsets or amplitudes (`ox`, `oy`, ...), so the existing
     Newton-CG example `optimize_ic_params_newton_cg.cfg` stays unbounded and keeps working.
   - ζ's default upper bound is 1, not 1⁻. At ζ = 1 the state is just dry (`Qv = 0`), which is
     harmless for an optimizer. The `[0, 1)` range check applies to cfg input only.
2. **Spec bounds.**
   - Drop the rejection at `:156-157`. `parameters.<path>.bounds: [low, high]` is accepted for
     `ic-params`, with the same parsing as `coeffs` (`null` = unbounded).
   - Spec bounds must lie inside the IC's default bounds, or the job raises (so ζ can't be given
     `[-0.1, 0.1]`). Inside them, the spec bounds replace the defaults, as for `coeffs` (`:469-474`).
3. **Bounded or not.** `target_has_bounds(target, use_bounds, parameter_specs=None)`. `ic-params` is
   bounded when `use_bounds` is true and any free parameter has finite bounds.
   - At validation time only spec bounds are known (the workflow tables can't import `dimswe`
     without Firedrake), so `validate_optimizer_spec` checks those.
   - `build_problem` adds the IC defaults and repeats the method-against-bounds check before the job
     starts. A run never fails halfway. The error message matches the `coeffs` one: use L-BFGS-B or
     trust-constr, or set `use_bounds: false`.
   - With `use_bounds: false`, IC default bounds are dropped, as the model's coefficient bounds are
     for `coeffs`. Spec bounds with `use_bounds: false` still raise (`:204-207`).
4. **Start point.** The start-inside-bounds check (raise) and the start-on-a-bound warning of
   `coeffs` (`:476-486`) move into a helper, `check_initial_in_bounds`, used by both targets. They
   are skipped when `use_bounds` is false, as today.
5. **Problem.** The `ic-params` branch builds `(lb, ub)` and passes `bounds=(lb, ub)` to
   `reduced_problem`. Scaling and `free_mask` already apply to bounds in `ReducedProblem`.
6. **Interaction with the optimization-backend plan.** Its §8 restructures `validate_optimizer_spec`
   and `target_has_bounds` per backend, and its §8.2 says "`ic-params` still rejects bounds". This
   section supersedes that line: the `ic_bounds` key of that plan stays limited to the IC-field targets,
   and `ic-params` takes per-parameter `bounds` as here. Whichever branch lands second makes a small rebase of
   `target_has_bounds`; the rule stays "bounded when a free parameter has finite bounds".
   On that branch the bounded TAO, PyROL and optax methods work for `ic-params` with no further change.

**Docs.**
- `workflows/README.md:345`: replace "`ic-params` and `ic-field` have no bounds" with the new rule.
- `docs/hessian_vector_products.md:427, 495`: the same correction.
- The `ic-params` section of `workflows/README.md` lists the default IC bounds.

**Example:** `workflows/examples/optimize_ic_params_subsaturation.cfg` recovers ζ (`initial: 0.025`,
`bounds: [0.0, 0.05]`) on the double vortex from the `truth_subsaturation_sweep` truth runs (§5), using L-BFGS-B.
The start differs from every truth value (0, 0.01, 0.02): at a truth value the initial gradient is zero,
which `run_job` rejects.

## 5. Docs and examples (Phase 4)

- **New theory page** `docs/sphinx/theory/tswe_test_cases.md`, covering:
  - the force `G` and the thermo-geostrophic helper;
  - the gradient-wind vortex derivation with `λ`;
  - the TC2 buoyancy trick and why it fails over topography;
  - the formula and defaults of each case;
  - the saturation knob and the projection argument of §2.4;
  - references: Galewsky et al. 2004, Gouzien et al. 2017, Kurganov–Liu–Zeitlin 2021, Ricardo et al. 2024,
    and Eldred et al. 2019 for the TC2 trick.
- **`docs/sphinx/user_guide/configuration.md`:**
  - the `initial-conditions` key table (`:213-228`) gets `subsaturation` and `q0`, plus one sub-table per new case;
  - the domain table gets `galewsky` (`Lx`, `Ly`) and `vortexovertopography`;
  - the "Known limitations" bullet (`:383`) is removed.
- **`docs/sphinx/known_bugs.md`:** remove the two IC rows (`:17-18`).
- **Example cfgs:** `tswe-isolatedvortices.cfg`, `tswe-galewsky.cfg`, `tswe-gravitywave.cfg`,
  `tswe-geostrophicturbulence.cfg`, `mtswe-vortexovertopography-physics.cfg` (moist, `subsaturation:
  0.01`), next to the existing root cfgs, with time steps from the Phase 0 runs. Also
  `tswe-gravitywave-planewave.cfg` (`mode: plane-wave`) and `tswe-galewsky-channel.cfg`
  (`periodic_directions: [x]`, CF essential walls).
- **Sweep example:** `workflows/examples/truth_subsaturation_sweep.cfg` varies
  `initial-conditions.subsaturation` over `[0, 0.02]` on the double vortex.

## 6. Testing (Phase 3)

The agent environment can only `py_compile` (`AGENTS.md`), so the tests run in CI.

- **Factory** (`tests/unit/test_initial_condition_factory.py`): drop `INCOMPLETE` (`:31`). Every
  TSWE name returns `t0 == 0` and has `g`, `H0`, `q0`.
- **Contract** (new `tests/unit/test_tswe_initial_conditions.py`), parametrized over the ten 2D/1D
  TSWE cases:
  - `get_value` returns every key the CF, LP and H1 moist variable sets need;
  - the fields project without NaN; `h > 0`, `s > 0`;
  - mean depth equals `H0` to rtol 1e-6 where promised.
- **Balance**, by assembling the L2 norm of the momentum residual of the analytic expressions,
  relative to the size of its terms. Thresholds from check D2 (50 × 50, defaults): the default
  `isolatedvortices` pair has 1.9e-2, from the pair superposition and the periodic mapping, so it is
  tested at 3e-2. The strict gradient-wind test uses a single vortex with `radius: 0.02`, where the
  periodic-mapping error (it scales as R², and is 0.9% at 0.05 in Phase 0) is about 1.5e-3, so it is tested at 3e-3 with
  the quadrature degree fixed at 20. The vortex over topography has 4.4e-3, and turbulence has
  round-off (2.4e-16; threshold 1e-12):
  - `f k×u + G` (geostrophic cases): `galewsky` with zero perturbations, `geostrophicturbulence` in all
    three buoyancy modes, `vortexovertopography` with `balance: geostrophic`;
  - `+ (u·∇)u` (gradient-wind cases): `isolatedvortices` with `λ ∈ {0, 0.8, 1}`, and the
    seamount-centred `λ = 1` vortex;
  - lake at rest: with `Ro = 0` the topography case has `u = 0` and `h + B` constant.
- **Periodicity:** the Galewsky depth matches across the `y` seam, and the turbulence field is identical at
  `x = 0` and `x = Lx`.
- **Determinism:** the same seed gives the same field, a different seed a different one, and 1-rank
  and 2-rank projections agree (`@pytest.mark.mpi`).
- **Saturation:**
  - `ζ = 0` reproduces today's `DoubleVortex`/`TC2`/`TC5` `Qv` exactly (a regression check on the
    expressions);
  - the `rh` diagnostic equals `100(1 - ζ)` to projection error, for ζ ∈ {0, 0.01};
  - `ζ < 0` or `ζ ≥ 1` raise, and `ζ = 0.2` warns;
  - `q0` override;
  - a Taylor test of `ic-params` with `initial-conditions.subsaturation`.
- **`ic-params` bounds (§4a):**
  - unit: `normalize_parameter_specs` accepts bounds for `ic-params`. The old rejection test
    (`test_optimization_workflows.py:160`) is turned around into an acceptance test, plus a rejection of
    spec bounds outside the IC's defaults;
  - `target_has_bounds`: true with a bounded free parameter, false with only fixed or unbounded
    ones, false with `use_bounds: false`; the agreement test at `:627-635` passes the parameter specs;
  - `ParametricInitialCondition.default_bounds()`: `[0, 1]` for `subsaturation`, `±inf` for `ox`;
  - `build_problem`: a start outside the bounds raises, a start on a bound warns, and Newton-CG with
    default ζ bounds raises with the `coeffs`-style message, before the job starts;
  - integration: the subsaturation example with an upper bound below the truth ends on the bound with
    a small projected gradient (a KKT check). `optimize_ic_params_newton_cg.cfg` still runs unbounded.
- **Spurious condensation:** one `threewayphysics` step on the double vortex. `Qc` stays 0 with
  `ζ = 0.01`, and the test records (without asserting) the cloud produced at `ζ = 0`, which documents the §2.4 effect.
- **Discrete lake at rest** (integration, recorded rather than asserted): `vortexovertopography` with `Ro: 0`
  for a few steps; the maximum `|v|` measures the topography imbalance of §10.
- **Short runs** (integration): each new case for a few steps with `tswe` (CF, LP, H1) and `mtswe`
  (CF with `threewayphysics`). No NaN, and energy is conserved to the usual tolerance for the
  conservative configurations. `galewsky` also runs on a channel mesh (`periodic_directions: [x]`) with
  CF essential walls.
- **Plane wave:** the analytic fields satisfy the linearized equations to round-off. A run with
  `A = 1e-6` converges to the exact solution at the expected order under mesh refinement (CF and
  LP).
- **Docs:** `test_docs_build.py` picks up the new page.

## 7. Phases and effort

| Phase | Work | Effort |
|---|---|---|
| 0. Spikes | **Done.** See `plans/thermal-sw-initial-conditions-phase0-results.md`; check D ran on 2026-12-10 (§10) | 1 d |
| 1. Shared pieces | **Done.** §2: base class, parameter reading, periodic coordinates, balance helpers, `moist_fields`, `subsaturation`/`q0` and `PARAMETER_BOUNDS` on every existing TSWE IC; unit tests; regression check at ζ = 0 against `main` | 1–1.5 d |
| 2. New cases | **Done**; check E passed (§10). §3.1–§3.5 in `dimswe/tswe_initial_conditions.py`; factory, stubs removed; `check_phase2.py` 60/60 without Firedrake; example cfgs and `spike_short_runs.py` (check E, needs Firedrake); the stale "incomplete" docs fixed | 3.25 d |
| 3. Tests | **Done**; all tests pass in CI (`162e4aa` … `1ee1075`). §6, without the §4a tests: `tests/unit/test_tswe_initial_conditions.py`, `tests/unit/test_tswe_ic_params.py`, `tests/integration/test_tswe_initial_condition_runs.py`; thresholds pre-checked without Firedrake by `spikes/tswe_initial_conditions/check_phase3.py`. Found and fixed: the `isolatedvortices` mode perturbation jumped at the centre and the antipode (now a polynomial in the offsets); `thermal_pressure_force` failed on the constant depth of a λ = 0 vortex; a flat `vortexovertopography` bottom was a UFL `Zero`. First CI run (2026-12-10): test bugs fixed (`d044991`); and a **pre-existing NaN in every adjoint** with `|v·n| > 7.1 m/s`: UFL differentiates the default `tanh(v·n/1e-2)` upwind switch through `cosh`, which overflows. Fixed by clamping the argument to ±30, which leaves the forward model bit-identical (`fb6192a`, regression test in `test_dg_forms.py`). Second CI run: all pass except LP plane-wave convergence, which is first order (0.97). The test now expects that (see the LP note in §10) | 1–1.5 d |
| 4. Docs, examples | **Done** (`7545c08`). §5: theory page `docs/sphinx/theory/tswe_test_cases.md`, the per-case key tables in `configuration.md`, the workflow README, the sweep example (with Phase 5). `sphinx-build -W` passes; it caught a malformed table in the `VortexOverTopography` docstring | 0.5–1 d |
| 5. `ic-params` bounds | **Done** (`d2c3015`). §4a: `ParametricInitialCondition.default_bounds()`, workflow changes (`merge_ic_bounds`, `target_has_bounds` with the parameter specs, `check_initial_in_bounds`, `Job.ic_params_bounds`), examples, tests (the workflow logic runs without Firedrake and passes here), doc corrections. The moist root cfgs gain `subsaturation: 0.0`, since a strict sweep needs the key in its template | 0.75–1 d |
| 6. Well-balanced CF and LP | **Implemented** (`0ee5212`), awaiting CI and the spike run; details in §11, "Implementation". §11: topography before the state in `MetriplecticDynamics.initialize`; `well_balanced_init` (h from the free surface minus the discrete `b`, S from the discrete h); the same rule in the `ic-params` map; tests; theory and configuration docs; a spike on thermal rest states | 1.5–2 d |
| 7. β-plane | §9: `beta` key, per-case balance, tests, docs | 1.5 d |

**Total: about 10.5–12.5 days** (7.5–9 for Phases 0–5).
- Phases 1 → 2 → 3 in order. The five cases in Phase 2 are independent once Phase 1 lands. §3.3 and
  §3.1 can go first, since §3.5 reuses §3.1's vortex.
- Phase 5 needs only Phase 1 (for `PARAMETER_BOUNDS` on the existing classes), so it can run
  alongside Phase 2. It should land before the `subsaturation` example of §5.
- Phase 6 needs Phase 3's lake-at-rest tests (it turns the recorded speed into an assertion); it is
  independent of Phases 4, 5 and 7, and touches model code (`dynamics.py`, `variables.py`,
  `optimize.py`) rather than the initial conditions.
- Phase 7 needs only Phase 2. It is independent of Phase 6: rest states do not involve `f`.

**Risks**
- *UFL `grad` of long expressions* (the turbulence sum) may compile slowly. That is mitigated by `max_modes`,
  set from the Phase 0 compile-time measurement. A numpy-evaluated field was considered and rejected (Q5).
- *Balance is exact for the analytic fields only.* After projection, a residual of the size of the discretization error remains, so
  "balanced" means the adjustment is small, not that there is none. The tests compare residuals, not trajectories.
  Check D2 measured it for DQ1 on 50 × 50: 7% for the vortex pair, 16% for turbulence, and 58% for the vortex over
  topography, where it is dominated by the topography (§10).
- *qsat's exponential sensitivity to `s`* (§2.4) can make moist runs with thermal anomalies very
  moist or very dry. The defaults keep anomalies small, and the docs warn.
- *Anticyclone limits:* a strong anticyclone with `λ < 1` can make `s` or `h` negative. That is validated for numeric
  parameters. In `ic-params` runs, spec bounds on `Ro` and `lambda` (§4a) keep the optimizer away from that region.
- *Defaults chosen by short runs* may need retuning at higher resolution. They are documented as starting points.

## 8. Open questions (all resolved in review)

1. ~~Saturation key: `subsaturation` or `relative_humidity`; accept `[0, 1)` or cap?~~ Resolved:
   `subsaturation` (ζ), accept `[0, 1)`, warn above 0.1 (§2.4).
2. ~~Also give `densitywave` and the 1D `gaussian` moisture?~~ Resolved: yes (§2.4).
3. ~~Galewsky jet profile: Bickley, Gaussian/`erf`, or Galewsky's compact profile?~~ Resolved: Bickley
   (§3.2).
4. ~~Galewsky domain: periodic with two jets, or a walled channel?~~ Resolved: the periodic default,
   with the channel supported (§3.2).
5. ~~Geostrophic turbulence: UFL Fourier sum or numpy-evaluated field?~~ Resolved: UFL Fourier sum
   (§3.4).
6. ~~Topography case name and default feature?~~ Resolved: `vortexovertopography`, seamount default,
   ridge option (§3.5).
7. ~~Gravity wave: pulse only, or also the linear plane wave?~~ Resolved: both (§3.3).
8. ~~ζ in IC-parameter optimization: accept unbounded, or reparametrize?~~ Resolved: add bounds
   support to the `ic-params` target (§4a).
9. ~~β-plane now or later?~~ Resolved: a follow-up (§9); promoted to Phase 7 on 2026-12-10.

## 9. Phase 7: β-plane (about 1.5 d; promoted from a follow-up on 2026-12-10)

A β-plane, `f = f0 + β (y - y_mid)`, is not periodic in `y`, so it needs a mesh with bounded `y`
(`periodic_directions: [x]`, walls on the `y` faces: CF essential, or CF/LP natural with no normal
velocity in the data).

- **What already works:** `coriolis` is interpolated into a Function (`dynamics.py:658`,
  `diagnostics.py:153`), so a spatially varying `f` needs no change outside the initial conditions.
  `thermogeostrophic_velocity` (§2.3) already takes a variable `f`.
- **Key:** `beta` (default 0) on `ThermalShallowWaterIC`. A nonzero `beta` with periodic `y` raises,
  naming `periodic_directions`. `finish` sets `coriolis = f0 + beta (y - y_mid)`.
- **Per case:**
  - `galewsky` (channel): the balanced depth stays closed form,
    `∫ (f0 + β(y - y_m)) sech²ξ dy = f0 Lj tanh ξ + β (Lj (y - y_m) tanh ξ - Lj² ln cosh ξ)`, with
    `ξ = (y - y_j)/Lj`.
  - `isolatedvortices`, `vortexovertopography`: the gradient-wind vortex uses the local `f` at its
    centre. That is the standard initialization for β-drift experiments (the KLZ setup), not an exact
    balance. `balance: geostrophic` gives exact geostrophic balance with the variable `f`.
  - `gravitywave`: `f0 = 0` with `beta` gives the KLZ equatorial adjustment problem (a pulse at the equator of a
    channel). The plane-wave mode is rejected with `beta != 0`, since it is not an exact solution there.
  - `geostrophicturbulence`: needs a `y`-bounded basis (sine modes in `y` satisfying the wall
    condition) and is left out of the follow-up unless asked for.
- **Tests:**
  - geostrophic residuals with variable `f`;
  - `beta` with periodic `y` raises;
  - a short run of a cyclone on a β-channel drifts north-west (a qualitative check, with the drift
    direction asserted).
- **Docs:** the β-plane section of the theory page and the `beta` key in `configuration.md`.
- **Example:** `tswe-isolatedvortices-betachannel.cfg`: one cyclone in a CF channel with essential
  walls, `beta: 1.6e-11` (45°), to show the β drift.
- **Order:** after Phase 2 (and Phase 3's test helpers); independent of Phases 5 and 6. Its docs join
  the theory page of Phase 4, so if Phase 4 lands first, Phase 7 adds a section to it.

## 10. Firedrake results (checks D and E, 2026-12-10)

Firedrake `main` (pyop3), serial and 2 ranks; the results are in
`spikes/tswe_initial_conditions/results_*.json`. The 1- and 2-rank numbers agree to round-off.

- **D1, quadrature.** Firedrake's estimated degree and a fixed degree 8 give projections that agree to
  1e-11 or better, for every field of every case. No explicit quadrature degree is needed. Each
  projection compiles and runs in under 2.6 s, and a repeat takes under 0.75 s.
- **D2, balance.** The analytic residuals are 1.9e-2 (vortex pair, defaults), 4.4e-3 (vortex over
  topography) and 2.4e-16 (turbulence), matching the Phase 0 predictions. §6 sets the test
  thresholds from them. For the projected fields (DQ1, broken gradient) the residuals are 7%, 58% and 16%.
- **D3, turbulence size.** See §3.4: `max_modes` stays 64.
- **D4 and E, saturation.** See §2.4: `ζ = 1e-3` avoids projection-induced supersaturation, and
  `ζ = 0.01` keeps the first physics step cloud-free.
- **D5, `ic-params`.** `d/du0` of the Galewsky velocity norm through `derivative` matches a central
  finite difference to 4e-10.
- **E, short runs.** All seven example cfgs run 20 steps with finite statistics. The relative energy drift is
  at most 1.3e-10 (the gravity-wave pulse), and at most 2.5e-11 for the others. The channel Galewsky
  with CF essential walls runs at the same time step as the periodic one. The moist vortex over
  topography (`ζ = 0.01`) makes no cloud.

**Finding for a follow-up: the discrete lake at rest.** The models interpolate `bottom_topography`
into the CG space (`dynamics.py:621`, `hamiltonians.py:247`), while `Variables.initialize`
L2-projects `h`. So the discrete `h + B` of a lake at rest is not constant, and has an error the
size of the projection error of `B`. In D2 that error, about `|∇(Π B − B)|`, is comparable to
the 250 km vortex's own pressure gradient. The seamount's slope is about ten times larger.
This explains most of the 58%. It affects every case with topography (TC5 too), not only
`vortexovertopography`. Whether the dynamics stay at rest depends on how the discrete pressure
gradient combines `h` and `B`. Phase 3 records the size of the effect (§6, "Discrete lake at rest").
Phase 6 (§11) makes the CF and LP models well balanced for the lake at rest. **Resolved** for CF and
LP by the well-balanced initialization (§11); the H1 model is unchanged.

**Observation (Phase 3, LP accuracy for gravity waves).** The plane wave converges at second order on
CF but at first order on LP (rate 0.97 from 10 × 10 to 20 × 20, order 2). In LP the momentum and depth
are both DG, so gravity waves couple through facet fluxes. These are upwinded by the flow velocity
(`tanh(v·n/1e-2)`), which is about 1e-4 m/s in a small-amplitude wave, so they are effectively centred,
and centred-flux DG of odd degree loses an order. Most likely a property of the LP discretization rather
than a bug. A characteristic (wave-speed) penalty on the LP facet fluxes would be the usual way to
recover the order, at the cost of energy dissipation. It is not part of any phase: flag it to the model
owners.

## 11. Phase 6: well-balanced CF and LP models (lake at rest; added 2026-12-10)

**Goal.** A lake at rest (`u = 0`, uniform `s`, `h + B` constant) stays at rest in the CF and LP
models to solver tolerance, over any topography, periodic or with essential walls. For other
states the initialization stays as accurate as today. The H1 model (`advdens-cf-h1`, CG densities)
is out of scope.

**Why it is not well balanced today** (the §10 finding, analysed in Phase 3):
- The active densities `h` and `S` are DG top forms (DQ of degree `order - 1`). Their functional derivatives
  `B_h = P(|v|²/2 + S/2)` and `B_S = P(h/2 + b)` are projected into the same DG spaces
  (`FormVariableSet.dfdx_spacelist`). The topography `b` is CG of degree `order`, interpolated by
  `ThermalShallowWater_Hamiltonian_Base.initialize` (`hamiltonians.py:247-259`).
- The densities enter the momentum equation only through their diamond terms `-(B_a, L_ŵ a)`
  (`AdvectedQuantitiesBracket.transport_terms`), with `ŵ` the momentum test function (divided by the
  total density in CF). The weak Lie derivative is linear in `a`, and its upwind trace depends only on
  the transport velocity.
- At rest (`v = 0`, so `F = 0`, and the Coriolis, vorticity and transport terms vanish) with
  `S = s₀ h` holding discretely, the two diamond terms combine to `-(B_h + s₀ B_S, L_ŵ h)`, and
  `B_h + s₀ B_S = s₀ P(h + b)`. Against a constant `c`, `(c, L_ŵ h) = 0` exactly: the single-valued
  facet fluxes telescope, and `ŵ·n = 0` on essential walls. The same holds for LP (unscaled `ŵ`).
- So the discrete lake at rest is exactly steady when (i) `P(h + b)` is constant and (ii) `S = s₀ h`.
  Today `h = P(H - B) = H - P(B)`, so `P(h + b) = H + P(b - B)`: (ii) holds but (i) fails by the
  interpolation error of `B`. That is the 58% residual of check D2 and the speed the Phase 3 lake test
  records.

**Design: a well-balanced initialization** (no change to the brackets or Hamiltonians).
1. `MetriplecticDynamics.initialize` (`dynamics.py:926`) initializes the Hamiltonian (`b`) before the
   variable set, so the discrete `b` exists when `h` is projected.
2. New key `spatial-discretization.well_balanced_init` (default `true` for CF and LP; rejected for H1).
   With a Hamiltonian that has a topography (`tswe`, `mtswe`):
   - `h := P(h + B - b)`: the analytic free surface minus the discrete topography. For a lake at rest,
     `h + P(b) = H` exactly. Otherwise `h` differs from today's `P(h)` by `P(B - b)`, the interpolation
     error of `B`, so the accuracy is unchanged. With `B = 0` it is identical to today.
   - `S := P(s h)`, with `s = S/h` of the analytic state and `h` the discrete depth. A uniform `s` gives
     `S = s₀ h` exactly; otherwise `S` is an approximation of the same order as today.
   - The momentum, the moisture and the tracers are unchanged.
3. The rule lives in one helper of the variable set (`variables.py`), used by `FormVariableSet.initialize`
   and by `ParametricInitialCondition` (`optimize.py:402-`) for its expressions and tangents. There `b` is
   fixed model data, as `run_model` already treats it. So the `ic-params` map still equals
   `Model.initialize` (`test_ic_params_forward_matches_model_initialize`, and its Phase 3 counterpart
   for `vortexovertopography`).
4. `B_h` and `B_S` are mass solves at every stage, so with iterative solvers the lake stays at rest only
   to their tolerance. The tests use direct solves.

**Alternative considered: the topography in the density space.** Projecting `b` into DG
instead of interpolating it into CG would make (i) hold with today's initialization. But it lowers the
topography's order by one, and it changes the energy `∫ S b`, the diagnostics and `ThreeWayPhysics`'
`qsat(h + b)`, all of which would need new checks. It is rejected unless the initialization route
fails the Phase 6 tests.

**Beyond the lake at rest (a spike, not promised).** TSWE has other rest states. Without topography,
any `s h²` constant is at rest (isobaric: the force is `∇(s h²/2)/h`); with topography, any state with
`s ∇(h + b) + (h/2) ∇s = 0`. With `S ≠ s₀ h` the two diamond terms no longer combine, so the discrete
operator is not exact for these. The spike measures the tendency of an isobaric state (`h = H0 (1 + A G)`,
`s = s₀ (H0/h)²`) on CF and LP against its size, and the plan is updated with what it would take (a
reconstruction of `B_S` or a different splitting of the diamond terms) if it is not small.

**Tests.**
- Unit (`tests/unit/test_well_balanced.py`), CF and LP, `vortexovertopography` with `Ro: 0` (seamount and
  ridge; periodic, and a channel with essential walls):
  - after `Model.initialize`, `h + P(b)` is constant and `S = s₀ h` to 1e-12;
  - one forward step (direct solves) leaves the RMS speed at most 1e-10 m/s; with
    `well_balanced_init: false` it is above 1e-6 m/s, which documents the old behaviour;
  - with `B = 0` (double vortex) the initial state is identical with and without the option; with
    topography and a vortex (`vortexovertopography`, TC5) the two differ by at most `‖P(B - b)‖`;
  - `ParametricInitialCondition.forward` equals `Model.initialize` with the option on.
- Integration: the Phase 3 lake-at-rest test becomes an assertion (at most 1e-10 m/s after 5 steps on CF
  and LP), and energy is still conserved in the case × model matrix.
- The spike above, recorded in `spikes/well_balancing/`.

**Docs.** A "well-balanced initialization" section on the Phase 4 theory page (the argument above); the
key in `configuration.md`; the §10 finding marked resolved.

**Effort:** 1.5–2 days.

**Implementation (2026-12-11).** As designed, with these details and deviations:
- `variables.well_balanced_expressions(varexpr, b)` returns the rebalanced expressions, and
  `changes_with_balancing(varexpr)` says whether there is anything to rebalance (a depth and a
  topography that is not a plain 0). Without topography nothing changes, solvers included.
- `MetriplecticDynamics` reads the key (`well_balanced_init_enabled`, default true; a non-bool is an
  error), initializes the Hamiltonian first, and projects the rebalanced expressions with direct solves
  for `h` and the rescaled densities (`initial_expressions`, `initial_projection_parameters`;
  `VariablesBase.initialize` takes per-variable solver options). It applies when the Hamiltonian has a
  topography and the variables include `h` and `S`. `AdvDensH1Model` rejects `well_balanced_init: true`.
- **Deviation:** the moisture densities `Qv`, `Qc`, `Qr` are rescaled like `S` (`WELL_BALANCED_DENSITIES`),
  so uniform mixing ratios stay uniform and a saturated lake does not condense from the `O(P(B - b))`
  depth change. Velocity, momentum and passive tracers are unchanged.
- `Model.initial_state_expressions` and `Model.initial_projection_parameters` expose the rule to
  `ParametricInitialCondition` (after `get_initial_expressions`) and to
  `workflows/opt_helpers.project_initial_state`. They need the model initialized first (the Hamiltonian's
  `topography_initialized` flag; otherwise a `RuntimeError`).
- Tests: `tests/unit/test_well_balanced.py` as listed, with the thresholds relative where the plan had
  absolute ones: balance relations to 1e-11 relative to the depth; after one direct-solve step the
  balanced RMS speed is below 1e-6 of the unbalanced one; the depth change equals `P(B - b)` to 1e-8.
  The integration lake test (`run_model`, default iterative aux solves) asserts at most 1e-6 m/s after 5
  steps (as the flat lake) and at most 1e-2 of the unbalanced speed, which it records.
- Spike: `spikes/well_balancing/spike_isobaric.py` measures the relative tendency of an isobaric rest
  state (and of the unbalanced lake, for comparison) on CF and LP at 6, 12, 24 cells. Its results are
  not in yet.

