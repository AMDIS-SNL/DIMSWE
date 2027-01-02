# Which velocity should transport the densities and the vorticity in the CF bracket?

Full runs of the options of `spatial-discretization` (theory: "Transport by the recovered velocity (U forms)" in `docs/sphinx/theory/metriplectic.md`):

| variant | `density_velocity` | `vorticity_velocity` |
|---|---|---|
| F (the default at the time of the runs) | `F` | `F` |
| Uh | `U` | `F` |
| Uv | `F` | `U` |
| Uhv (the default since) | `U` | `U` |
| Fq, Uhq | `F`, `U` | the q variant (`upwind_v: false`) |

F, Uh and Uhv also with `use_split_form: true` (`F-split`, `Uh-split`, `Uhv-split`). The structure (energy, mass) is checked by `tests/unit/test_density_advection.py`.

| script | needs | measures | output |
|---|---|---|---|
| `compare_transport.py` | Firedrake (`run`), numpy (`compare`) | errors, noise, conservation, enstrophy, time per step and survival, on the cases of Wimmer, Cotter and Bauer | `results_transport.json`, `results_bores.json` |
| `scheme_comparison.py` | numpy | the same runs against references of two schemes, and the distance from the limit of vanishing viscosity (last section) | `results_schemes.json` |

Run from the repository root, with the repository on `PYTHONPATH`; the runs below used 4 MPI ranks:

    mpiexec -n 4 python3 spikes/density_advection/compare_transport.py run --case tc5 --cells 64 --variant Uhv --rtol 1e-10
    python3 spikes/density_advection/compare_transport.py compare runs/*.npz

The survival table is `run --case densitywave --cells <n> --variant <v> --rtol 1e-10 --until-output 20`.

## Result (2026-12-26): U for both

In smooth flows F and U are equally good and F is cheaper. After bores form, runs with F in the upwinded vorticity term break down (last section). CF is usually run without
hyperviscosity, so U became the default of both options.

## All cases, with F, Uh and Uhv

Cases of J. Comput. Phys. 401 (2020) 109016, section 3. Only the density wave (Bu = Ro = 0.2) is the paper's own setup: on quadrilaterals, and on triangles
with the paper's DG1/BDM2/CG3 spaces. Williamson 2 and 5 and Galewsky are on the sphere in the paper, and planar and thermal here.
All with SSPKG64, a time step of about 0.8 node spacings over the wave speed, full upwinding, the positivity limiter, and stage solves to 1e-10.
Errors are relative to the field's standard deviation, against the finest run of the case.

| case (cells, end) | field | F | Uh | Uhv | Uhv minus F |
|---|---|---|---|---|---|
| density wave before the bores (64, t = 0.5) | h | 7.91e-4 | 7.88e-4 | 7.88e-4 | 3.9e-5 |
| | velocity | 7.08e-4 | 7.05e-4 | 7.07e-4 | 3.2e-5 |
| the same on triangles (32) | h | 2.71e-3 | 2.69e-3 | 2.69e-3 | 1.5e-4 |
| | velocity | 7.05e-4 | 6.53e-4 | 6.53e-4 | 1.7e-4 |
| Williamson 2 (32, 50 days): drift from the steady state | h | 3.43e-5 | 3.58e-5 | 3.45e-5 | 2.5e-6 |
| Williamson 5 (64, 25 days) | h | 7.47e-3 | 7.50e-3 | 7.51e-3 | 1.8e-4 |
| | velocity | 2.72e-2 | 2.73e-2 | 2.73e-2 | 6.4e-4 |
| Galewsky (128 × 64, 6 days) | velocity | 0.1073 | 0.1075 | 0.1072 | 1.2e-3 |
| | vorticity | 0.286 | 0.286 | 0.286 | 3.3e-3 |

- **Accuracy:** the variants differ from each other much less than from the reference. The reference is an F run; errors against a Uhv reference are the same.
  The under-resolved Galewsky run on 64 × 32 cells is the exception: there the variants drift apart, all with errors of order 1.
- **Conservation:** mass and `S` to round-off. The energy change comes from the time stepper and is the same for all (Galewsky: -2.4e-7 of the kinetic
  energy on 128 × 64 cells, -1.2e-8 on 256 × 128). The enstrophy is the same too.
- **Cost per step** (runs of one CI job): Uh and Uhv 1.2 to 1.5 times F, more on finer meshes. The vorticity option adds nothing on top of the density option.
- **Split form:** equal to the plain form to round-off or nearly so, as expected with exact quadrature. About 10 % dearer with F.

### After the bores

The waves of the density wave steepen into bores at t of about 0.8, and nothing in the model dissipates them. Runs to t = 4.47, twice the paper's end time, on quadrilaterals:

| cells | 48 | 64 | 80 | 96 | 112 | 128 | 144 | 160 |
|---|---|---|---|---|---|---|---|---|
| F | ok | ok | fails | fails | fails | fails | fails | fails |
| Uh | ok | fails | fails | fails | fails | fails | fails | fails |
| Uhv | ok | ok | ok | fails | ok | ok | ok | ok |

- The failures come at t = 1.8 to 2.1. On triangles (32 and 64 cells) and on 32 × 32 quadrilaterals every variant survives to t = 11.2.
- On 128 cells F also fails with a third of the time step and without the limiter, so neither is the cause.
- Surviving is not converging: at t = 2.24 the error of `h` stays at 0.1 to 0.15 on every mesh. Bores need dissipation.

### Which term matters: all pairings, and the paper's time step

Runs to t = 4.47 as above, once more with the paper's time step (0.001 in its units on 32 cells, scaled with the cell size: `--steps-factor 3.8462`, on triangles 1.9231, `--label small`).
Broken-down runs on quadrilaterals:

| density | vorticity | paper's step, 32 to 128 cells (7 meshes) | step of the table above, 48 to 160 cells (8 meshes) | final over initial enstrophy (paper's step, surviving runs) |
|---|---|---|---|---|
| F | F | 5 | 6 | 1.0 to 1.2 |
| F with the paper's `avg(F/h)` on facets | F | 2 | 3 | 1.0 to 2.2 |
| U | F | 6 | 7 | 1.0 |
| F | U | 1 | 1 | 1.1 to 2.3 |
| U | U | 0 | 1 | 1.0 to 2.8 |
| F | q | 0 | 1 | 71 to 1360 |
| U | q | 0 | 0 | 77 to 1220 |

- **The upwinded vorticity term in F form is what breaks down:** 29 of 45 runs, against 3 of 30 with U there. The form of the density transport makes no clear difference.
- **The q variant** survives, but its vorticity fills with grid-scale noise, because nothing upwinds the velocity.
- **The paper calls the facet flux with `avg(F/h)` unstable** (its eq. 2.3.5, without a test). Here it broke down less often than DIMSWE's `avg(F)/avg(h)` (5 against 11 of 15 runs, which can still be chance).
  It needs a change of `TransportVelocity.from_field`, so it is not a variant of the script.
- On triangles (32, 48 and 64 cells, paper's step) all seven survive.
- **The damping by the time stepper is not the reason:** at the paper's step the energy changes by about 1e-4 of the kinetic energy (4 % at the other step), and F breaks down as often.
- A possible reason: in F form the vorticity is advected by `F/h`. `F` is in H(div), but `h` is discontinuous, so the normal component of `F/h` jumps with `h` across facets and the upwind flux
  is not single valued. With U it is `v`. The section on the F hypothesis below tests this.
- Survival after a bore is partly chance: with F and q on 128 cells an earlier run with a slightly different time step broke down, and the one counted here did not.

### Limits

- `alpha_s: 0` centres the velocity in the vorticity term along with the densities. With it (runs labelled `centred`) the vorticity noise grows for F and U alike. The weights are separate
  since 2026-12-28 (below).
- Bores were tested with one initial state, and without forcing or moisture.

## Bores with dissipation, separate weights, LP and tracers (2026-12-28)

All on the density wave, to t = 4.47, quadrilaterals. `results_bores.json` holds the numbers. Further options of the script: `--nu`, `--nu-cells` (viscosity of the thermoviscous bracket, fixed or
over the number of cells N), `--smagorinsky`, `--alpha-density`, `--alpha-velocity`, `--alpha-m`, `--tracer`, `--fluxes`, and the variant `LP`. Viscous runs use Lie splitting, with the
dissipation in substeps that its eigenvalues allow.

### Dissipation

| dissipation | F | Uhv | LP | enstrophy left on 128 cells (Uhv) |
|---|---|---|---|---|
| none | 6 of 8 break down | 1 of 8 | 0 of 8 | |
| viscosity 0.01/N, 48 to 160 cells | none (8) | none (8) | none (6, to 128 cells) | 0.84 |
| viscosity 0.03/N, to 128 cells | none (6) | none (6) | not run | 0.79 |
| viscosity 5e-4, to 128 cells | none (4) | none (4) | none (4) | 0.72 |
| viscosity 2e-3 | none (2) | none (5) | none (5) | 0.44 |
| Smagorinsky 0.2, to 128 cells | none (6) | none (6) | none (6) | 0.87 |

With dissipation F no longer breaks down, and F and Uhv give nearly the same errors.

**At a fixed viscosity all three converge behind the bore**, unlike without dissipation. Errors at t = 2.24 with viscosity 5e-4, against Uhv on 192 cells of the same viscosity:

| cells | 48 | 64 | 96 | 128 |
|---|---|---|---|---|
| h, Uhv | 3.4e-3 | 1.7e-3 | 7.5e-4 | 2.6e-4 |
| h, LP | 2.3e-2 | 1.6e-2 | 9.8e-3 | 6.8e-3 |
| velocity, Uhv | 1.2e-3 | 6.4e-4 | 2.6e-4 | 1.2e-4 |
| velocity, LP | 1.2e-2 | 8.0e-3 | 4.2e-3 | 2.6e-3 |

- Uhv and F converge with order about 2, LP with order 1.2 to 1.6 and larger errors. (The last column is flattered: the reference has only 1.5 times the cells.)
- LP and Uhv converge towards the same solution: on 192 cells `h` of LP differs by 0.5 % from that of Uhv on 128 cells.
- **Without dissipation they do not:** at t = 4.47 `h` of Uhv on 128 cells differs from that of LP on 160 cells by about its own variation (0.96). The runs survive, but the result depends on the
  scheme. A bore dissipates mechanical energy, which these runs do not, and nothing here decides which of the two is closer to the right solution.
- Smagorinsky 0.2 leaves this dependence: `h` of LP on 112 cells differs from that of Uhv on 128 by half its variation.

### Which velocity: the F hypothesis

Three changes of the F vorticity term, with nothing else changed (`vorticity_test.patch`), without dissipation. Broken-down runs:

| vorticity transport | step of the first table (8 meshes) | paper's step (7 meshes) |
|---|---|---|
| F | 6 | 5 |
| Fc: `F / h_c` with the continuous projection `h_c` of `h`, in cells and on facets | 3 | 2 |
| Fs: `1 / avg(h)` on the facets only | 0 | 0 |
| Fn: advection by `F/h` replaced by `v`, tested with the plain test function (does not conserve energy) | 1 | 0 |
| U | 1 | 0 |

- Fc is the clean test: a continuous normal component and the same division in cells and on facets.
- Fs is not: `1/h` in the cells and `1/avg(h)` on the facets do not match, so even a uniform `v` gives a spurious vorticity term of the size of the jump of `1/h`.
- **The jump of `F/h` may be part of the reason, but it is not all of it.** Making it single valued in the consistent way (Fc) lowers the failures from 11 to 5 of 15 runs, which can still be chance (p = 0.07). Fs never fails, but its form is not consistent.
  Advection by `v` itself (Fn and U) fails in 2 of 30, less than Fc (p = 0.03, Fisher's exact test, not corrected for the number of comparisons).
- So what helps most is the velocity: `F` is the projection of `h v`, and dividing it by `h` or `h_c` does not give back `v` where `h` jumps. U does: `U(F) = v`. The test function (plain in Fn, weighted in U)
  makes no difference to the survival, but only U conserves energy.

### Separate weights, and alpha_m on LP

`alpha_density` and `alpha_velocity` 0 or 1 on CF (Uhv) and LP, and on LP `alpha_m` (the momentum upwinded as a whole, without the split of its jump), 32 to 128 cells without dissipation.
Every run survives. Enstrophy left on 64, 96 and 128 cells (1 at the start):

| | density 1, velocity 1 | density 0, velocity 1 | density 1, velocity 0 | density 0, velocity 0 |
|---|---|---|---|---|
| Uhv | 0.95 to 1.1 (64, 128 cells, t = 11.2) | 0.87, 0.88, 0.88 | 183, 399, 673 | not run to this time |
| LP, split | 1.15, 1.18, 1.20 | 1.49, 1.73, 1.78 | 15.6, 16.7, 18.2 | 21.1, 20.1, 19.3 |
| LP, `alpha_m` | the same | 1.71, 2.27, 2.80 | 15.9, 18.6, 18.9 | the same |

With `alpha_density: 0.5` and full upwinding of the velocity or momentum, LP leaves 1.43, 1.49, 1.54 with the split and 1.21, 1.17, 1.22 with `alpha_m: 1`.

- **The upwinding of the velocity (or of `m`) controls the noise, not that of the depth.** Without it the vorticity fills with grid-scale noise.
- **The split and `alpha_m` differ little,** and neither is better throughout: the split is less noisy at `alpha_density: 0`, `alpha_m` at 0.5. Equal weights, where they are the same, are the least noisy on LP.
- A uniform velocity stays uniform with the split for any weights, with `alpha_m` for equal ones only (tested).

### Tracers with a constant mixing ratio

T1 = c h at the start, 64 cells, largest relative change of T1/h at t = 2.24 (after the bores), for c = 0.5:

| transport of T1 | Uhv, weight 1 | LP, weight 1 | Uhv, `alpha_density: 0` | LP, `alpha_density: 0` |
|---|---|---|---|---|
| no limiter | 1e-16 | 1e-16 | 1e-16 | 1e-16 |
| limited, `flux: sign` | 4e-14 | 2e-14 | not run | not run |
| limited, `flux: llf` (the default then) | 5e-7 | 6e-7 | 9e-3 | 2.7e-2 |
| limited, `flux: consistent` (the default since 2026-12-28) | 2e-15 | 2e-15 | 3e-15 | 3e-15 |

- An unlimited tracer has the trace of the depth, so its ratio is kept for any weight.
- `llf` is always fully upwinded. With a fully upwinded depth the difference is of the size of `upwind_width`; with a reduced weight of the depth the ratio is lost.
- `consistent` uses the flux of the depth and limits the ratio, so it keeps the ratio for any weight, like an unlimited tracer.

## A common mass flux for the depth and the potential vorticity

`shared_flux.py` tabulates the runs of the q variant (`Fq`). Density wave without limiter to t = 4.47, order 2, SSPKG64, solver tolerance 1e-10. "Common" is
`--alpha-density 0 --no-limiter`: h is transported by the mass flux F that q sees.

Variance of q left at the end (1: conserved):

| cells | 32 | 48 | 64 | 96 | 128 |
|---|---|---|---|---|---|
| squares, common | 0.999993 | 0.999997 | 0.999998 | 0.999999 | 0.999999 |
| squares, upwinded depth | 26 | 72 | 125 | 308 | 510 |
| squares, default (`Uhv`) | 1.04 | 1.07 | 1.12 | 1.21 | |
| triangles, common | 0.999999 | 0.999999 | 1.000000 | | |
| triangles, upwinded depth | 6.4 | 13 | 26 | | |
| triangles, default (`Uhv`) | 1.18 | 1.23 | 1.32 | | |

- With half the time step the loss on 32 squares falls from 7e-6 to 1e-6: it is that of the time stepping.
- The gravity waves are not damped: at t = 2.24 the depth has 2.6 times (squares) and 12 to 15 times (triangles) the variance of the default runs at wavelengths below two cells.
- So the noise in q that the runs above show for the q variant comes from the different mass fluxes of h and q, not from the missing upwinding of the velocity.

### With the stabilized potential vorticity, and in a flow without bores

`Fq-projected` and `Fq-apvm` are the q variant with `pv_stabilization`. `doublevortex` has merging vortices with a small buoyancy anomaly and no bores. Without limiter, to t = 14, constant 0.5.
"Noise" is the share of the variance at wavelengths below two cells.

| 32 / 64 cells | variance of q left | noise of q | noise of the buoyancy | seconds per step |
|---|---|---|---|---|
| default (`Uhv`) | 0.894 / 0.960 | 0.023 / 0.0062 | 0.008 / 0.003 | 0.049 / 0.173 |
| q variant, upwinded densities | 1.000 / not run | 0.020 / not run | 0.008 / not run | 0.061 / not run |
| q variant, common flux | 1.094 / 1.110 | 0.082 / 0.067 | 0.33 / 0.21 | 0.057 / 0.215 |
| common flux, `projected` | 0.963 / 0.980 | 0.0017 / 0.0011 | 0.31 / 0.20 | 0.070 / 0.242 |
| common flux, `apvm` | 0.817 / 0.891 | 0.0002 / 0.0002 | 0.29 / 0.17 | 0.056 / 0.205 |

- `projected` removes the noise of q and keeps more of its variance than the default and than `apvm`.
- **In these runs the common flux needs `alpha_density: 0`, which also centres the buoyancy. That gets noisy**, and as a source of potential vorticity it adds to the noise of q. The
  variance form (below) upwinds the buoyancy alone.
- The constant hardly matters for `projected`: 0.25, 0.5 and 1 leave 0.967, 0.963 and 0.960 of the variance, with the noise 0.0026, 0.0017 and 0.0010 (32 cells).
- Density wave, common flux, t = 4.47: `projected` leaves 0.998 (32 cells) and 0.9998 (64) of the variance of q. The noise of the depth is unchanged.
- The runs of a mesh shared a runner. `projected` takes 12 to 23 % longer per step than the q variant with a common flux, and 40 % longer than the default.

### With the variance form: an upwinded buoyancy

`Fqb` and `Fqb-projected` have `variance_form: true` and `alpha_depth: 0`: the common mass flux with an upwinded buoyancy. Double vortex as above, t = 14:

| 32 / 64 cells | variance of q left | noise of q | noise of the buoyancy | variance of the buoyancy left | seconds per step |
|---|---|---|---|---|---|
| default (`Uhv`) | 0.894 / 0.960 | 0.023 / 0.0062 | 0.0083 / 0.0025 | 0.49 / 0.61 | 0.063 / 0.095 |
| common flux, `projected`, `alpha_density: 0` | 0.963 / 0.980 | 0.0017 / 0.0011 | 0.31 / 0.20 | 0.99 / 0.99 | 0.089 / 0.123 |
| variance form | 1.000 / 1.005 | 0.020 / 0.014 | 0.0077 / 0.0020 | 0.50 / 0.63 | 0.086 / 0.126 |
| variance form, `projected` | 0.964 / 0.978 | 0.0012 / 0.0007 | 0.0066 / 0.0021 | 0.51 / 0.63 | 0.107 / 0.154 |

- **The noise of the buoyancy is that of the default runs**, and the variance of q is kept as well as with a centred buoyancy.
- The noise of the depth is that of the default runs too (2e-4 and 5e-5; 1e-2 and 6e-3 with a centred buoyancy). There are no bores here.
- The density wave (uniform buoyancy) gives the results of the common flux without the variance form: 0.9977 (32 cells) and 0.9998 (64) of the variance of q left at t = 4.47, and the same noise of the depth,
  which is still undamped behind the bores.
- The runs of a mesh shared a runner. With `projected` and the variance form a step takes 60 to 70 % longer than with the default options, and 20 to 25 % longer than without the variance form.

### With depth damping: a common mass flux behind bores

`--damping` adds the metric bracket `depthdamping` (both forms, with heat) to `Fqb-projected`. Density wave, t = 2.24 / 4.47; noise is the share of the variance at wavelengths below two cells.

| | noise of the depth, 32² squares | 64² squares | 32² triangles (order 3, P+) | noise of q, t = 2.24, squares 32² / triangles |
|---|---|---|---|---|
| default (`Uhv`) | 0.0085 / 0.054 | 0.0046 / 0.022 | 0.0041 / 0.014 | 0.016 / 0.12 |
| common flux, no damping | 0.023 / 0.055 | 0.012 / 0.028 | 0.051 / 0.16 | 1e-5 / 1e-5 |
| `divergence`, 0.05 | 0.0025 / 0.0072 | | 0.0029 / 0.0083 | 1e-5 / 2e-5 |
| `divergence`, 0.1 | **0.0014 / 0.0045** | **0.0007 / 0.0021** | **0.0015 / 0.0042** | 1e-5 / 2e-5 |
| `divergence`, 0.2 | 0.0009 / 0.0034 | | 0.0007 / 0.0029 | 1e-5 / 2e-5 |
| `massflux`, 0.1 | 0.0049 / 0.017 | | 0.0051 / 0.018 | 1e-5 / 2e-5 |
| `massflux`, 0.2 | 0.0031 / 0.0088 | 0.0017 / 0.0049 | 0.0033 / 0.0090 | 1e-5 / 2e-5 |

- With half the time step the noise is the same with damping (0.0015 / 0.0048 on 32² squares for `divergence`, 0.1). Without damping it is three times as large (0.063 / 0.19): there the time stepping did part of the work.
- The variance of q stays within 0.1 % of its start. It can grow slightly, because the heat makes the buoyancy vary (by up to 4 %), which is a source of potential vorticity.
- Energy lost by t = 4.47 over the initial kinetic energy, 32² squares: 4.2 % (default), 6.9 % (no damping), 0.26 % (`divergence`, 0.1), 0.64 % (`massflux`, 0.2); with half the step 0.006 % and 0.02 %. It is that of the time stepping.
- Double vortex, 32² cells, t = 14: neither form changes the variance or the noise of q or of the buoyancy.

Smooth density wave, t = 0.5, error against `Uhv` on 192² cells, 16² / 32² / 64² cells:

| | velocity | depth |
|---|---|---|
| default (`Uhv`) | 1.24e-2 / 3.1e-3 / 7.3e-4 | 1.38e-2 / 3.6e-3 / 8.8e-4 |
| common flux, no damping | 1.09e-2 / 2.5e-3 / 5.9e-4 | 1.46e-2 / 3.7e-3 / 8.8e-4 |
| `divergence`, 0.1 | 1.22e-2 / 3.0e-3 / 6.7e-4 | 1.60e-2 / 4.2e-3 / 1.03e-3 |
| `massflux`, 0.2 | 1.06e-2 / 2.5e-3 / 5.9e-4 | 1.44e-2 / 3.7e-3 / 8.8e-4 |

- All are second order. `massflux` adds no error, `divergence` about 15 %.
- **Cost** on one runner, double vortex on 32² cells, seconds per step: 0.085 without damping, 0.094 with `divergence`, 0.192 with `massflux`.

## Which scheme for which flow (2027-01-02)

The options of the sections above against each other and against the default, in all cases, with references from **both** sides: the default (`Uhv`) and the common mass flux (`Fqb-projected` with damping),
each on a mesh twice as fine. `scheme_comparison.py` makes the tables, `results_schemes.json` has all runs.

| name below | options (`spatial-discretization`) |
|---|---|
| default | `Uhv` |
| **q variant, stabilized** | `Uhq-projected`: `upwind_v: false`, `pv_stabilization: projected`. Upwinded densities, which the positivity limiter can limit |
| common flux, stabilized | `Fqb-projected`: also `density_velocity: F`, `variance_form: true`, `alpha_depth: 0`, `positivity_limiter: {densities: []}` |
| damped | with the metric bracket `depthdamping` (`divergence`, `c_d: 0.1`) |

    mpiexec -n 4 python3 spikes/density_advection/compare_transport.py run --case turbulence --cells 64 --variant Uhq-projected --label qstabdivlim --damping '{"c_d": 0.1}' --rtol 1e-10
    python3 spikes/density_advection/scheme_comparison.py runs/*.npz --json comparison.json

### Flows without bores

Error of the velocity at the end, in %, against the fine run of the default / of the common flux (128² cells, jet: 256×128). The last column is how far the two fine runs are from each other: smaller errors
than that cannot be told apart.

| | default | q variant, stabilized, damped | common flux, stabilized, damped | q variant as it was (`Uhq`) | fine default / fine common flux |
|---|---|---|---|---|---|
| Galewsky, 128×64 | 10.7 / 12.9 | **2.4 / 1.2** | 2.6 / 1.1 | | 2.7 |
| double vortex, 32² | 24.0 / 28.2 | 7.6 / 13.1 | 7.6 / 13.2 | 6.5 / 7.2 | |
| double vortex, 64² | 12.0 / 17.1 | **1.9 / 5.6** | 1.9 / 5.6 | | 6.6 |
| turbulence, 32² | 43.4 / 43.4 | 17.3 / 21.1 | 17.2 / 21.0 | | |
| turbulence, 64² | 17.6 / 20.7 | **3.7 / 10.4** | 3.8 / 10.4 | 13.2 / 12.8 | 9.9 |
| turbulence with a random buoyancy, 64² | 18.4 / 23.3 | **5.2 / 13.3** | 5.4 / 13.6 | | 12.5 |
| Williamson 5, 32² | 3.3 / 4.3 | 3.2 / 4.1 | 3.2 / 4.1 | 3.8 / 4.6 | |
| Williamson 5, 64² | 2.7 / 3.8 | **1.3 / 2.8** | 1.2 / 2.7 | | 2.1 |

- **The stabilized q variant is worth about one refinement of the mesh.** On 64² cells it is close to the default on 128² (1.3 to 5.2 %), and about as far from the fine common flux run (5.6, 10.4, 13.3 and 2.8 %) as the default
  on 128² is (6.6, 9.9, 12.5 and 2.1 %). On the same mesh it is better against both references: 1.4 to 11 times against the common flux. Williamson 5 on 32² cells is the exception, with equal errors.
- Williamson 2 stays steady with all schemes (drift of the depth 3e-5 on 32² cells).
- **The common mass flux and the variance form add nothing here.** Their errors are within 0.3 percentage points of those of the q variant with upwinded densities. The gain has two sources: the velocity is not upwinded,
  and the stabilization removes the noise of q (turbulence, 64²: 22 % of its variance below two cells without it, 1 % with it).
- Neither the damping nor the limiter changes these errors. The damping raises those of the depth by up to a tenth. The limiter had little to do: no case is nearly dry.
- In the double vortex on 32² cells the plain q variant has an even smaller velocity error, but 2 % of the variance of its q is below two cells (0.1 % with the stabilization).
- The result is insensitive to `pv_stabilization_c`: 5.1, 3.8 and 4.4 % in turbulence (64²) for 0.25, 0.5 and 1.

### Bores

Density wave, distance of the depth in % from the solution of vanishing viscosity at t = 4.47. That solution is extrapolated from runs with the viscosity 0.01/N on N = 128 and 192 cells. Extrapolated from 64 and 128 it
differs by 6.4 %, so smaller distances mean nothing.

| | 32 | 64 | 96 | 128 | 192 | triangles 48 | triangles 64 |
|---|---|---|---|---|---|---|---|
| default | 59 | 51 | 45 | 42 | | 37 | |
| q variant, stabilized, no damping | 59 | 52 | 46 | 43 | | | |
| **q variant, stabilized, damped** | 14 | 9.4 | 8.5 | 7.5 | 7.9 | 16 | 15 |
| common flux, stabilized, damped | 16 | 14 | 15 | 16 | 16 | 14 | 13 |
| default, viscosity 0.01/N | 23 | 15 | | 9.4 | | | |
| default, fourth-order viscosity (`c_nu4: 0.0178`) | 16 | 13 | 12 | 11 | | 14 | |

- **Damping is what matters.** The default and the undamped q variant stay far away, and their variance of q grows (to 1.26 and 1.73 times the initial value on 128² cells). So the stabilization does not replace the damping.
- On squares the damped q variant comes close to the uncertainty of the limit, and the damped common flux does not. **On triangles there is no such difference.** So where the bores end up depends on the scheme,
  and these runs do not settle which limit is right.
- Half the time step changes the damped q variant by less than 0.1 % (64² cells), and the limiter does not change it at all.
- On triangles the q of the damped q variant keeps some noise (1 % of its variance below two cells, 0.01 % with the common flux).

### Viscosity instead

- Fourth-order viscosity and conduction (`hyperthermoviscousmetric`) at the strength of its H1 configurations (0.0178) is too strong for CF on these meshes: velocity errors of 18 to 35 % on the finer meshes of the flows without bores
  (Williamson 5: 3.2 %), for any scheme, and 3.4 times the time per step of the default.
- A tenth of it helps the default in the Galewsky jet (10.7 to 4.6 %) and not in the other flows (double vortex 13.2 %, turbulence 17.7 %). It makes the stabilized q variant worse (Galewsky 2.9, double vortex 6.7,
  turbulence 12.9 %), and behind bores it is too weak (39 % on 64² cells).

### Cost

Seconds per step with four processes, all runs of a column on one machine:

| | turbulence 32² | 64² | 128² | double vortex, triangles 32² | 64² |
|---|---|---|---|---|---|
| default | 0.050 | 0.118 | 0.386 | 0.112 | 0.415 |
| q variant | 0.073 | 0.184 | 0.680 | | |
| q variant, stabilized | 0.089 | 0.222 | 0.911 | | |
| q variant, stabilized, damped | 0.108 | 0.244 | 0.943 | 0.196 | 0.744 |

- A step takes 2.1 to 2.4 times as long as with the default on squares, 1.8 times on triangles.
- **For a given error it is cheaper**: in turbulence its error on 32² cells is that of the default on 64² cells, for 46 % of the time.
- `massflux` damping takes another factor of about 2 and is no better. At `c_d: 0.2` its runs of Williamson 2 and 5 and of the jet failed: the damping exceeded the limit of the time step there. At 0.1 they all finish.

### Flows without bores on triangles

Order 3, family `P+`, against the same references on squares:

| | default | q variant, stabilized, damped | common flux, stabilized, damped | q variant as it was |
|---|---|---|---|---|
| double vortex, 32² | 8.5 / 12.7 | 4.3 / 7.0 | 4.3 / 6.6 | 4.9 / 4.4 |
| double vortex, 48² | 3.3 / 8.9 | 4.4 / 4.0 | 4.4 / 3.8 | 6.1 / 3.6 |
| double vortex, 64² | 2.5 / 6.2 | 5.3 / 2.8 | | |
| turbulence, 32² | 30.9 / 32.8 | 13.7 / 18.5 | | |

- **The gain is about a factor of two**, against the common flux. Against the default the finer meshes say the opposite. But that reference is itself 6.6 % from the other one, more than these errors, and the default's own
  runs get closer to the common flux with every refinement (squares 28, 17, 6.6 %; triangles 12.7, 8.9, 6.2 %). So it is the coarser of the two. A run on a still finer mesh would be needed to be sure.
- q is less clean than on squares: in the turbulence 5 % of its variance is below two cells (default 3 %).

### What this does not cover

- Runs on the sphere, moist runs, thin layers (where the limiter works) and order above 2 on squares. Only the structure (energy, mass) is tested there.
- One set of initial data for the turbulence.
