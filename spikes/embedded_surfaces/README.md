# Phase 0 spike: CF and `thermoviscousmetric` on embedded surfaces

Plan: project doc `plans/embedded-manifolds-plan.md`. The CF forms are in the package and tested by `tests/unit/test_surface_transport.py`. The viscous
forms are here until phase 3 of the plan moves them into `dimswe/dissipative_forms.py`.

| script | needs | measures | output |
|---|---|---|---|
| `prototype_rotation.py` | numpy, scipy, FIAT | the shear dissipation on both spheres with H(div) velocities: solid-body rotation, a smooth flow, positivity | printed |
| `spike_viscous.py` | Firedrake | the same forms in Firedrake with heat: friction of solid-body rotation, energy, positivity, convergence, and the cost of the forward, adjoint and second-order forms | `results_viscous.json` |
| `stiffness_sphere.py` | Firedrake | the constants of the explicit time-step rule on both spheres | printed; below |
| `spike_h1_lp.py` | Firedrake | H1 and LP on spheres (plan: `plans/embedded-manifolds-h1-lp-plan.md`): the constrained mass solve, structure, convergence, viscosity, hyperviscosity, cost | `results_h1_lp.json` |
| `run_models_sphere.py` | Firedrake, MPI | the same cases with the H1 and LP models: what `hyperviscosity` should smooth on a sphere (H1), upwinding (LP) | one JSON per run; `results_h1_sphere.json`, `results_lp_sphere.json` |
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

`dimswe.thermoviscous.surface_stiffness_factors` bounds the ratios above 1 (shear: `1.02 + 4 Δx²` with flat cells, `1.02 + Δx²` with curved ones; finer meshes in `results_h1_lp_viscosity.json`).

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

## Results of `run_sphere.py`: coarse runs

`results_sphere_runs.json`; CI, Firedrake release, 4 processes on one hosted runner. The spaces of Wimmer et al. (DG1, BDM2, CG3), SSPKG64, with the time step of the cfgs scaled with the
cell size. Viscosity 0 or 1e5 m²/s. All 16 runs are stable to the end.

| case, end | cells | largest relative energy change | seconds per step, without / with viscosity |
|---|---|---|---|
| `tc2`, 5 days | 320 / 1,280 / 5,120 | 9e-10 / 5e-11 / 4e-12 | 0.11 / 0.17, 0.16 / 0.25, 0.44 / 0.70 |
| `tc5`, 25 days | 1,280 / 5,120 | 2e-9 / 3e-10 | 0.18 / 0.29, 0.42 / 0.68 |
| `galewsky`, 6 days | 5,120 / 20,480 | 9e-10 / 5e-11 | 0.42 / 0.65, 1.06 / 2.47 |

- **Mass** is constant to 1e-12 or better. Energy is conserved up to the time stepping, with viscosity too: the dissipated kinetic energy heats (`S` grows by 6e-4 in `tc5` and `galewsky`).
- **`tc2` is as steady with viscosity as without**: after 5 days the depth has moved by 9.2e-5, 1.2e-5 and 1.6e-6 (relative, L2) without and by 9.1e-5, 1.2e-5 and 1.6e-6 with viscosity, third order.
  This is the drift from the projected initial state.
- **`tc5`**: the free surface on 1,280 cells differs from that on 5,120 by 3 % (of its variation); with viscosity by 2.3 %. Maps of these runs show wiggles over the mountain where the cubic mountain was added
  to the linear depth; the script now projects the mountain first.
- **`galewsky`**: on 5,120 cells the mesh sets off waves all along the jet. On 20,480 cells it is quiet away from the initial bump. Viscosity prevents the roll-up. The vorticity is not converged:
  the two meshes differ by 100 % without and 37 % with viscosity.
- **Depth upwinding or not** (`velocity`): 1 % in the free surface of `tc5` (1,280 cells), 2.6 % in that of `galewsky` (5,120 cells), 21 % in its vorticity. The energy change is 1.5 to 3 times larger without.
- The time per step differs between runners (the last viscous `galewsky` run was slow), so the factor for viscosity is 1.5 to 2.3.

## Results of `run_models_sphere.py` for H1

H1 of order 3 with lumped mass on the cubed sphere, `c0: 0.0178`, `s: 3.2`. Summary of all runs in `results_h1_sphere.json`. "Thermal" is the buoyancy `1 + 0.05/h^2`.
The noise of a field is `|grad a|^2 Delta^2 / |a - mean a|^2`; the exact range of `S/h` cannot grow.

| case | cells, days | smoothed | noise of the vorticity | range of `S/h`: start, end | |
|---|---|---|---|---|---|
| tc2, tilted, thermal | 384, 25 | `v, h, S` | 0.008 | | depth error 5e-4 and growing, angular momentum -2.3e-3 |
| | | `v` | 0.008 | | depth error 4e-6, constant; angular momentum -3e-7 |
| | | `v`, split form | 0.009 | 1.050 to 1.108, unchanged | depth error 3e-5; angular momentum -2e-6 |
| galewsky | 1536, 6 | nothing | **6.4** | | vorticity full of grid-scale noise |
| | | `v, h, S` | 0.144 | | |
| | | `v` | 0.145 | | |
| galewsky, thermal | 1536, 6 | `v, h, S` | 0.144 | 1.048 to 1.061, 1.048 to 1.061 | |
| | | `v` | 0.145 | 1.048 to 1.061, **1.031 to 1.089** | noise of `S/h` 0.57 and growing |
| | | `v`, split form | 0.146 | 1.048 to 1.061, 1.047 to 1.063 | noise of `S/h` 0.019 |
| galewsky, thermal | 1536, 15 | `v`, split form | 0.087 | 1.048 to 1.061, 1.044 to 1.064 | noise of `S/h` 0.085, still growing slowly |
| tc5, thermal | 384, 25 | `v, h, S` | 0.23 | 1.050 to 1.125, 1.049 to 1.071 | |
| | | `v` | 0.23 | 1.050 to 1.125, **1.009 to 1.123** | noise of `S/h` 3.9 and growing |
| | | `v`, split form | 0.23 | 1.050 to 1.125, 1.041 to 1.100 | noise of `S/h` 0.4 to 0.6 from day 5 on |
| tc5, thermal | 1536, 15 | `v`, split form | 0.06 | 1.050 to 1.126, 1.041 to 1.098 | noise of `S/h` 0.33 to 0.37 from day 6 on |

- **No run blew up.** Smoothing `v` alone keeps `v` and `h` as smooth as smoothing everything, and does not touch a balanced rotation.
- **It leaves a varying buoyancy without dissipation.** The split form controls the noise there, but does not remove it.
- **The split form changed the mass** in these runs by 1e-9 (1536 cells) to 1e-7 (384 cells) of its value. It is exact since the cell means are taken out
  (`dimswe/split_form.py`): tc2 on 384 cells, 25 days, `v` in split form: mass 3e-16, depth error 8e-6.
- `divergence: 1` changes little in these cases.
- Not run: moist cases, finer meshes, long climate-like runs, a reference solution for accuracy.

## Results of `run_models_sphere.py` for LP

LP of order 3 (momentum and densities of degree 2) on the cubed sphere, thermal, RK4, no limiter, no viscosity. All runs in `results_lp_sphere.json`.

| case | cells, days | upwinding | noise of the vorticity: start, end | range of `S/h`: start, end | |
|---|---|---|---|---|---|
| tc2, tilted | 384, 25 | depth and velocity | 0.008, 0.009 | 1.050 to 1.108, unchanged | depth error 8e-6; angular momentum +2e-6 |
| tc5 | 384, 25 | depth and velocity | 0.008, 0.45 | 1.050 to 1.114, 1.049 to 1.079 | |
| galewsky | 1536, 6 | depth and velocity | 0.28, **1.6** | 1.048 to 1.061, 1.046 to 1.063 | the same in split form |
| | | velocity only | 0.28, 1.8 | 1.048 to 1.061, 1.039 to 1.067 | |

- **No run blew up,** energy changes by 2e-8 or less and mass by round-off.
- **The vorticity gets noisier than that of H1 with `hyperviscosity`** (galewsky 0.145, tc5 0.23, by the same measure), although much less than that of H1 without it (6.4).
  Upwinding dissipates enstrophy (30 % in 6 days of galewsky, H1 with `hyperviscosity` about 50 %), but not enough to remove the grid scale. See the viscosity below.
- Upwinding the depth as well as the velocity keeps `S/h` in its range; `alpha_m: 1` equals the default there, as all weights are 1.
- `tswe-lp-sphere-galewsky.cfg` with its limiter and SSPKG64, before it got the eddy viscosity: 6 days, energy -5e-9, mass to round-off, the limiter never active.

## Viscosity of H1 and LP: `run_models_sphere.py --C_s`

`thermoviscousmetric` with the eddy viscosity `(C_s Delta)^2 S` and `Pr_t: 1`, in a stage of its own (SSPRK33), thermal; H1 in split form, without `hyperviscosity`.
All runs and the stiffness constants in `results_h1_lp_viscosity.json`.

| case | cells, days | model | noise of the vorticity: start, end | change of the energy | enstrophy | range of `S/h` at the end |
|---|---|---|---|---|---|---|
| galewsky | 1536, 6 | LP, no viscosity, split form | 0.28, 1.63 | -2e-8 | -30 % | 1.046 to 1.063 |
| | | LP, `C_s: 0.1` | 0.28, 0.77 | -9e-9 | -38 % | 1.047 to 1.063 |
| | | LP, `C_s: 0.2` | 0.28, **0.41** | -3e-9 | -46 % | 1.048 to 1.065 |
| | | H1, `C_s: 0.2` | 0.28, **0.28** | -6e-10 | -41 % | 1.047 to 1.066 |
| | | H1, `hyperviscosity` on `v` | 0.28, 0.146 | -5e-4 | -51 % | 1.047 to 1.063 |
| tc5 | 384, 25 | LP, `C_s: 0.2` | 0.008, 0.31 (without: 0.45) | -1e-10 | | 1.050 to 1.076 |
| tc2, tilted | 384, 25 | LP, `C_s: 0.2` | 0.008, 0.009 | -7e-14 | | depth error 8e-6, angular momentum +2e-6 |
| | | H1, `C_s: 0.2` | 0.008, 0.010 | -2e-12 | | depth error 2e-5, angular momentum +9e-7 |

- **A rotating flow is not slowed down,** and the energy that viscosity takes from the flow comes back as heat, so the total stays constant. `hyperviscosity` loses it.
- **The noise of LP goes down by a factor of 4** with `C_s: 0.2`. H1 needs no `hyperviscosity` then, but keeps a little more small-scale vorticity than with it.
- The range of `S/h` (initially 1.048 to 1.061) widens slightly. Viscous heating and conduction, which acts on the temperature and so on the depth as well, both change `S/h`.
- `tswe-lp-sphere-galewsky.cfg` (`C_s: 0.2`, limiter, SSPKG64 and SSPRK33): 6 days, energy -3e-10, mass -1e-15, the limiter never active.
- **Time step:** `stiffness_sphere.py` gives the largest eigenvalues for all spaces. On the cubed sphere the skewed cells at the corners of the cube raise those of a lumped mass by
  about 30 % on fine meshes and by more on coarse ones; the factors are in `dimswe.thermoviscous.surface_stiffness_factors`.

## CF, H1 and LP side by side: `run_models_sphere.py --maps`, `compare_models_sphere.py`

The same cubed spheres (96 to 6144 cells) and order 3 for all: CF upwinded, LP upwinded, H1 in split form with `hyperviscosity` on `v`; each also with the eddy viscosity `C_s: 0.2`
(H1: instead of `hyperviscosity`). RK4, uniform buoyancy except in tc2. All numbers in `results_models_sphere.json`. No run blew up; mass is constant to round-off, and energy to 2e-8, except
with `hyperviscosity` (up to 1e-3, less on finer meshes).

**tc2**, tilted and thermal, 5 days: relative error of the depth against the exact steady state.

| cells | CF | H1 | LP |
|---|---|---|---|
| 96 | 2.9e-5 | 1.4e-4 | 1.2e-4 |
| 384 | 2.1e-6 | 8.3e-6 | 6.1e-6 |
| 1536 | 1.9e-7 | 5.1e-7 | 4.6e-7 |

**tc5**, day 15: root-mean-square difference from the CF run on 6144 cells, relative to the variation of the field.

| | free surface: 384, 1536, 6144 cells | vorticity: 384, 1536, 6144 cells |
|---|---|---|
| CF | 0.9 %, 0.2 %, - | 8 %, 2.3 %, - |
| LP | 3.1 %, 0.3 % | 16 %, 3.9 % |
| CF, `C_s: 0.2` | 3.7 %, 0.9 % | 15 %, 4.7 % |
| H1, `C_s: 0.2` | 4.0 %, 0.9 % | 16 %, 4.5 % |
| LP, `C_s: 0.2` | 5.1 %, 0.9 %, 0.2 % | 20 %, 5.6 %, 1.4 % |
| H1, `hyperviscosity` | 10.9 %, 1.4 %, 0.2 % | 36 %, 10 %, 3.4 % |

**galewsky**: the same against the H1 run on 6144 cells (which favours H1 a little).

| | cells | free surface: day 3, 6 | vorticity: day 3, 6 |
|---|---|---|---|
| CF | 6144 | 0.5 %, 12 % | 8 %, 84 % |
| LP, `C_s: 0.2` | 6144 | 0.6 %, 9 % | 7 %, 60 % |
| CF, `C_s: 0.2` | 1536 | 2.5 %, 20 % | 18 %, 86 % |
| H1, `C_s: 0.2` | 1536 | 2.6 %, 19 % | 19 %, 79 % |
| H1, `hyperviscosity` | 1536 | 2.8 %, 25 % | 31 %, 91 % |
| CF | 1536 | 3.4 %, 28 % | 31 %, 116 % |
| LP, `C_s: 0.2` | 1536 | 5.5 %, 33 % | 35 %, 112 % |
| LP | 1536 | 12 %, 33 % | 73 %, 121 % |

- **The models converge to the same solution.** In tc5 the finest runs of all three agree to 0.2 % in the free surface and 1 to 3 % in the vorticity.
- **Galewsky's jet is not converged at day 6,** in any model: where the vortices are depends on the errors of the mesh. At day 3, before it breaks up, the finest runs agree.
- **CF is the most accurate** per cell. LP without viscosity is close to it in tc5 on 1536 cells, but needs the eddy viscosity in the jet and is the least accurate one there.
- **For H1 the eddy viscosity is the better choice** in these cases: closer to the fine runs than `hyperviscosity` on the coarser meshes, and it conserves energy.
- In flows that are resolved (tc5) a viscosity costs accuracy, in the jet it gains some.
