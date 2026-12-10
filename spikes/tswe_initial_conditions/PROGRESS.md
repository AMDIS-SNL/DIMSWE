# Phase 0 progress (TODO-thermal-sw-initial-conditions.md, §7 Phase 0)

| # | check | where | status |
|---|---|---|---|
| A | closed forms verified symbolically (sympy) | here, `spike_formulas.py` | **done: 24/24 pass** |
| B | UFL lowering, `ic-params` derivatives, Fourier-mode scaling (fenics-ufl 2026.2.1) | here, `spike_ufl.py` | **done: 16/16 pass** |
| C | napkin numbers for the *(P0)* defaults | here, `spike_defaults.py` | **done** |
| D | Firedrake: compile/projection time, explicit quadrature degree, balance after projection, compile time vs modes, spurious condensation at ζ = 0, `ic-params` derivative through `grad` | Firedrake, `spike_firedrake.py` | **written, to be run by the project** (serial and `mpiexec -n 2`) |
| E | short runs to fix the *(P0)* defaults | Firedrake | **moved to Phase 2**: the cases have to exist first; check C sets the starting values |

Results: project doc `plans/thermal-sw-initial-conditions-phase0-results.md`.

Next: Phase 1 (§2 shared pieces), on this branch.
