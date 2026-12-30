# Phase 0 spike: CF and `thermoviscousmetric` on embedded surfaces

Plan: project doc `plans/embedded-manifolds-plan.md`. The CF forms are in the package and tested by `tests/unit/test_surface_transport.py`. The viscous
forms are here until phase 3 of the plan moves them into `dimswe/dissipative_forms.py`.

| script | needs | measures | output |
|---|---|---|---|
| `prototype_rotation.py` | numpy, scipy, FIAT | the shear dissipation on both spheres with H(div) velocities: solid-body rotation, a smooth flow, positivity | printed |
| `spike_viscous.py` | Firedrake | the same forms in Firedrake with heat: friction of solid-body rotation, energy, positivity, convergence, and the cost of the forward, adjoint and second-order forms | `results_viscous.json` |
| `stiffness_sphere.py` | Firedrake | the constants of the explicit time-step rule on both spheres | printed; below |
| `spike_h1_lp.py` | Firedrake | H1 and LP on spheres (plan: `plans/embedded-manifolds-h1-lp-plan.md`): the constrained mass solve, structure, convergence, viscosity, hyperviscosity, cost | `results_h1_lp.json` |
| `run_sphere.py` | Firedrake, MPI | the spherical cases of Wimmer et al. (2020) with their upwinding choices: energy, mass, depth error | one JSON per run |

Run from the repository root, for example `python spikes/embedded_surfaces/spike_viscous.py`.

## Results of `spike_viscous.py`

Firedrake release and main give the same numbers (`results_viscous.json`, from CI on this branch). Cubed and icosahedral spheres, coordinate degrees 1 and 2.

- **Rotation.** The friction of solid-body rotation is at most 2e-15 and the heating 1e-29. Without the correction the force is 1 % (icosahedral, degree 2)
  to 27 % (cubed, degree 1), and with `F/h` in place of `v` 4 % to 23 %. So both parts are needed.
- **Structure.** Symmetric, energy-conserving and positive semi-definite to round-off, with exactly three zero eigenvalues for the velocity: the rotations.
  A penalty of 0.05 makes it indefinite, as it should (control).
- **Accuracy.** The dissipation of a smooth flow converges at second order, as without the correction.
- **Time step.** The largest eigenvalue grows by at most 2 % on curved cells and by 77 % on the cubed sphere with flat cells.
- **Cost.** About 2 to 2.5 times the plain form: later assemblies 23 against 11 ms (1536 quadrilaterals), first assembly with compilation 41 against 18 s forward and
  154 against 71 s for the second-order adjoint, peak memory at most 1.1 GB.

## Results of `stiffness_sphere.py`

Largest eigenvalue of shear relative to the constant of flat meshes (CI, Firedrake release). The other processes are below theirs, except bulk on 6 curved cells (1.05).

| sphere, order | cells | flat cells | curved cells |
|---|---|---|---|
| cubed, 2 | 6 / 24 / 96 | 5.5 / 2.7 / 1.18 | 1.9 / 1.5 / 1.07 |
| cubed, 3 | 6 / 24 | 0.87 / 0.94 | 1.7 / 1.3 |
| icosahedral, `P-` and `P+` | 20 to 320 | 0.57 to 0.99 | 0.47 to 0.67 |

`dimswe.thermoviscous.surface_shear_factor` bounds the values above 1 by `1 + 4 Δx²` (flat cells) and `1 + Δx²` (curved).

## Results of `spike_h1_lp.py`

H1 and LP keep three velocity components that are tangential at the nodes. All 70 checks pass with Firedrake release and main (`results_h1_lp.json`: release; the
convergence errors of main agree to 3e-11). The solver and structure parts also ran on 2 MPI ranks.

- **Constrained solve.** `T (T^T M T)^-1 T^T` from PETSc `PtAP`: division (H1 with lumping), inverse cell blocks (LP) and a factorization (other H1) agree to 4e-16,
  also in a mixed space. A solve takes 0.1 to 0.3 ms on 1300 to 1500 cells.
- **Structure.** Energy, mass and tangency to round-off for random states. Without the constraint 2 % (H1) and 12 % (LP) of the velocity is normal after 50 steps.
- **LP converges to the exact tendencies** of a sheared, divergent flow with the order of its degree (1.0, 2.4 to 2.9, 2.9), so its connection terms are right.
  Without `P(x)` in the forms it drops to first order for equispaced nodes. Firedrake's default DG nodes hide most of this: 2.4 at degree 2, 2.6 instead of 2.9 at degree 3.
- **Viscosity.** No friction and no heating for solid-body rotation (1e-16), without any correction; positive semi-definite; three zero eigenvalues.
  With a mesh degree above the velocity degree the friction is 3e-3 (control). The weight must be positive at the quadrature points: with a random field of degree 2 that is
  positive only at the nodes the bracket is indefinite.
- **Hyperviscosity** with the trace-free strain damps rotation at the rate 1e-28; today's componentwise form at 4.0 to 4.2.
- **Cost of `P(x)`** (release): later assemblies 1.1 to 1.8 times for the forward form, 1.3 to 1.4 for the adjoint; compilation at most 1.6 times.
