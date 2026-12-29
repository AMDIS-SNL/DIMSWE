# Phase 0 spike: CF and `thermoviscousmetric` on embedded surfaces

Plan: project doc `plans/embedded-manifolds-plan.md`. The CF forms are in the package and tested by `tests/unit/test_surface_transport.py`. The viscous
forms are here until phase 3 of the plan moves them into `dimswe/dissipative_forms.py`.

| script | needs | measures | output |
|---|---|---|---|
| `prototype_rotation.py` | numpy, scipy, FIAT | the shear dissipation on both spheres with H(div) velocities: solid-body rotation, a smooth flow, positivity | printed |
| `spike_viscous.py` | Firedrake | the same forms in Firedrake with heat: friction of solid-body rotation, energy, positivity, convergence, and the cost of the forward, adjoint and second-order forms | `results_viscous.json` |
| `run_sphere.py` | Firedrake, MPI | the spherical cases of Wimmer et al. (2020) with their upwinding choices: energy, mass, depth error | one JSON per run |

Run from the repository root, for example `python spikes/embedded_surfaces/spike_viscous.py`.
