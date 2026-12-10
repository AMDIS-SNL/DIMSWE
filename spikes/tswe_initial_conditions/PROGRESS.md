# Phase 0 progress (TODO-thermal-sw-initial-conditions.md, §7 Phase 0)

| # | check | where | status |
|---|---|---|---|
| A | closed forms verified symbolically (sympy) | here, `spike_formulas.py` | **done: 24/24 pass** |
| B | UFL lowering, `ic-params` derivatives, Fourier-mode scaling (fenics-ufl 2026.2.1) | here, `spike_ufl.py` | **done: 16/16 pass** |
| C | napkin numbers for the *(P0)* defaults | here, `spike_defaults.py` | **done** |
| D | Firedrake: compile/projection time, explicit quadrature degree, balance after projection, compile time vs modes, spurious condensation at ζ = 0, `ic-params` derivative through `grad` | Firedrake, `spike_firedrake.py` | **written, to be run by the project** (serial and `mpiexec -n 2`) |
| E | short runs to fix the *(P0)* defaults | Firedrake | **moved to Phase 2**: the cases have to exist first; check C sets the starting values |

Results: project doc `plans/thermal-sw-initial-conditions-phase0-results.md`.

## Phase 1 (§2 shared pieces): done

- `dimswe/tswe_ic_helpers.py` (helpers; a separate module so `initial_conditions.py` can use
  `moist_fields` without an import cycle) and `dimswe/tswe_initial_conditions.py`
  (`ThermalShallowWaterIC`).
- `DoubleVortex`, `TC2`, `TC5`, `DensityWave`, `Gaussian`: `subsaturation`, `q0`, `PARAMETER_BOUNDS`.
- `tests/unit/test_tswe_ic_helpers.py` (needs Firedrake; runs in CI).
- `check_phase1.py`: 38/38 without Firedrake, including "every field unchanged at the defaults"
  against `main`.
- Finding: on the periodic box the gradient-wind vortex is exact only up to O(Ro (2πr/L)²) from the
  sine-mapped coordinates (3.5% of f|u| within 2R at R = 500 km, 0.9% at 250 km); exact in the plane.

## Phase 2 (§3, the five cases): done, except running check E

- `dimswe/tswe_initial_conditions.py`: `IsolatedVortices`, `Galewsky`, `GravityWave`,
  `GeostrophicTurbulence`, `VortexOverTopography`; stubs removed; factory updated.
- `check_phase2.py` (with `ufl_harness.py`): 60/60 without Firedrake. `check_phase1.py` still 38/38.
- Example cfgs at the repository root; `spike_short_runs.py` (check E) needs Firedrake:
  `python spikes/tswe_initial_conditions/spike_short_runs.py [num_steps | full]`.
- Findings: the vortex pair's superposition error is about 1.1% within 2R; mean depths are now
  exact on the torus (Bessel `i0e`); the ridge needs the squared π form (no phantom ridge).

Waiting on the project's Firedrake environment: `spike_firedrake.py` (check D) and
`spike_short_runs.py` (check E). Next: Phase 3 (tests), Phase 4 (docs), Phase 5 (`ic-params` bounds).

## pyop3 (Firedrake main) compatibility

The first check E run on Firedrake `main` failed at setup for every case, the unchanged
double vortex included: `exterior_facets.unique_markers` raises `TypeError` under pyop3. These
PyOP2-only calls were ported, based on reading Firedrake `main` (1b4224e) and release 2026.10.0:

- `boundary_conditions._boundary_markers`: `mesh.facet_markers` (pyop3) → `exterior_facets.unique_markers` (PyOP2).
- `numpy_helpers.component_dats`: block Dats via `func.subfunctions` (pyop3 has no `dat.split`, and a mixed `dat.data` is one array).
- `assembly.zero_bc_nodes`: `target.zero(subset=bc.node_set)`, as Firedrake's own `bc.zero` does in both versions.
- `assembly.bc_row_mask`: a probe instead of `dat.dataset.size`/`dat.cdim`/`bc.nodes`.

The elliptic and harmonic modules still write `dat.data[bc.nodes]`. They are not on the TSWE path
and are left for a separate port.

## Checks D and E: done (2026-12-10, Firedrake main, serial and 2 ranks)

Results: `results_firedrake_np1.json`, `results_firedrake_np2.json`, `results_short_runs.json`.
Summary and consequences: plan §10. In brief, no explicit quadrature degree is needed;
`max_modes` stays 64; `ζ ≥ 1e-3` avoids projection-induced supersaturation; the `ic-params`
derivative matches finite differences to 4e-10; all seven example cfgs run with energy drift ≤
1.3e-10; and there is a follow-up finding on the discrete lake at rest (CG-interpolated `B` vs L2-projected `h`).

## Phase 3 (tests): written 2026-12-10, to run in CI

- `tests/unit/test_tswe_initial_conditions.py`: contract (keys, finite projections, positivity, mean
  depth), balance (geostrophic to round-off; gradient-wind thresholds from D2), lake at rest, periodic
  seams, seed determinism, MPI projection (`mpiexec -n 2 pytest -m mpi`), plane-wave linear residual,
  saturation (Qv fraction, range/warning, q0, rh diagnostic).
- `tests/unit/test_tswe_ic_params.py`: ic-params Taylor tests (ζ on the double vortex; Ro and ζ on
  vortexovertopography) and the parametric map vs Model.initialize.
- `tests/integration/test_tswe_initial_condition_runs.py`: example cfgs, case × model matrix, spurious
  condensation (root mtswe-cf-physics.cfg, as check E), discrete lake at rest (flat asserted, seamount
  recorded), plane-wave convergence (CF, LP).
- `check_phase3.py`: the gradient-wind thresholds evaluated without Firedrake (grid L2 norms).
- Code fixes found while writing them: smooth azimuthal mode in `isolatedvortices`;
  `thermal_pressure_force` with a constant depth; a flat `vortexovertopography` bottom is the number 0.

Next: Phase 4 (docs), Phase 5 (ic-params bounds), Phase 6 (well-balanced CF/LP, plan §11), Phase 7
(β-plane, plan §9).
