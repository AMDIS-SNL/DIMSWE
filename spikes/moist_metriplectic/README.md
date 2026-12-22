# Phase 0 spikes: metriplectic moist TSWE (`threewaymetric`)

Plan: project doc `plans/metriplectic-moist-tswe-plan.md`, phase 0. Results and conclusions: project doc
`plans/metriplectic-moist-tswe-phase0-results.md`.

| script | needs | measures | output |
|---|---|---|---|
| `spike_stiffness.py` | numpy, scipy | time-step limits of the phase-change ODE (RK4, SSPRK33, ...), absolute vs relative condensate switch; Newton iterations of `saturation_adjustment` | `results_stiffness.json` |
| `spike_quadrature.py` | numpy | 1D analogue: energy pairing of the `B_S`-ratio weak form at every quadrature degree; quadrature error at `2r`, `2r+2`, `3r` | `results_quadrature.json` |
| `spike_firedrake.py` | Firedrake | energy exactness of prototype `threewaymetric` forms on the CF, LP, H1 test models with and without `lump_mass`; cost of the aux projections of both forms | `results_firedrake.json` |

Run from the repository root, e.g. `python spikes/moist_metriplectic/spike_stiffness.py`. The two numpy
spikes load `dimswe/thermodynamics.py` (and `dimswe/rk_tableaux.py`) by path, so they run without Firedrake.
