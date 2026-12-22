# Phase 0 spike: viscosity, conduction and diffusion as a metric bracket (`thermoviscousmetric`)

Plan: project doc `plans/thermoviscous-metric-plan.md` (phase 0). The numpy prototype of the discretization and its
results (convergence, stiffness, penalty controls) are in the project doc `plans/thermoviscous-metric-prototype.md`.
The structure of the Firedrake forms is checked by `tests/unit/test_dissipative_forms.py`.

| script | needs | measures | output |
|---|---|---|---|
| `spike_firedrake.py` | Firedrake (part 2: Firedrake main) | first (compile) and later assembly times of the bracket's forward, adjoint and second-order forms on LP, CF and H1; networks evaluated at the facet points: values, structure, weight and state gradients | `results_firedrake.json` |

Run from the repository root: `python spikes/thermoviscous_metric/spike_firedrake.py`.
