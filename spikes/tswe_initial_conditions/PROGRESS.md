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

Next: Phase 2 (§3, the five cases), when asked.
