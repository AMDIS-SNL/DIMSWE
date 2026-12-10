# Phase 0 progress (TODO-thermal-sw-initial-conditions.md, §7 Phase 0)

Checks, and where they run:

| # | check | where | status |
|---|---|---|---|
| A | closed forms (gradient-wind vortex with λ, Bickley depth, plane wave, thermo-geostrophic helper, lake at rest, β-plane Galewsky integral) verified symbolically | here, `spike_formulas.py` (sympy) | pending |
| B | UFL: `grad` of IC expressions, `apply_derivatives`, `ufl.derivative` w.r.t. an R Coefficient through `grad`, `perp`/`atan2`/`tanh`/`erf`/`ln`/`cosh`, expression size vs number of Fourier modes | here, `spike_ufl.py` (fenics-ufl) | pending |
| C | napkin numbers for the *(P0)* defaults (Ro, V0, deformation radius, qsat range, wave speeds, dt) | here, `spike_defaults.py` | pending |
| D | TSFC compile time vs Fourier modes; projection of every prototype; momentum residual after projection; spurious condensation at ζ = 0 | Firedrake, `spike_firedrake.py` (run by the project) | pending |
| E | short runs to fix the *(P0)* defaults | Firedrake (run by the project) | pending |

Results go to the project doc `plans/thermal-sw-initial-conditions-phase0-results.md`.
