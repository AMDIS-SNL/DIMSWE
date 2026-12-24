# Phase 0 spike: viscosity, conduction and diffusion as a metric bracket (`thermoviscousmetric`)

Plan: project doc `plans/thermoviscous-metric-plan.md` (phase 0). The numpy prototype of the discretization and its
results (convergence, stiffness, penalty controls) are in the project doc `plans/thermoviscous-metric-prototype.md`.
The structure of the Firedrake forms is checked by `tests/unit/test_dissipative_forms.py`.

| script | needs | measures | output |
|---|---|---|---|
| `spike_firedrake.py` | Firedrake (part 2: Firedrake main) | first (compile) and later assembly times of the bracket's forward, adjoint and second-order forms on LP, CF and H1; networks evaluated at the facet points: values, structure, weight and state gradients | `results_firedrake.json` |
| `undershoot.py` | Firedrake | how far diffusion takes a block of cloud or vapour below zero, with and without `positivitylimiter` (phases 2 and 3; `--model h1`), and what `ratiolimiter` and `Euler` steps change (`--methods`), by model and order (`--model`, `--order`) | `results_undershoot.json`, `results_undershoot_h1.json`, `results_undershoot_euler.json`, `results_undershoot_orders.json` |
| `identifiability.py` | Firedrake | which coefficients and cross effects a short LP trajectory determines (phase 5) | `results_identifiability.json` |
| `stiffness.py` | Firedrake | the constants of the explicit time-step rule on triangles (phase 6) | printed; they are in `dimswe.thermoviscous.STIFFNESS_CONSTANTS` |

Run from the repository root: `python spikes/thermoviscous_metric/spike_firedrake.py`.

## What a trajectory determines (phase 5, 2026-12-23)

The double vortex on 25 × 25 LP cells, 20 steps, states compared every other step (the setup of
`workflows/examples/optimize_thermoviscous_cross.cfg`), with every cross effect on. `loss without` is the normalized loss when the
coefficient is 0 (the first four: halved); the errors are those that independent noise of 1 % of each variable's size would cause.

| coefficient | loss without | error alone | error when all are fitted |
|---|---|---|---|
| `nu` | 9.0e-2 | 0.01 % | 0.01 % |
| `kappa` | 4.6e-4 | 0.2 % | 0.4 % |
| `D_v` | 6.3e-4 | 0.1 % | 0.7 % |
| `D_c` | 2.3e-4 | 0.2 % | 0.4 % |
| `s_v_theta` | 6.3e-3 | 0.07 % | 0.3 % |
| `s_c_theta` | 5.6e-4 | 0.3 % | 1.1 % |
| `s_c_v` | 1.0e-4 | 0.6 % | 3 % |
| `o_v_theta` | 4.0e-4 | 0.2 % | 0.6 % |
| `a_cv` | 3.6e-5 | 1.1 % | 1.2 % |
| `D_r`, `a_cr` | 0 | – | – |

- **All of them can be recovered, except those of rain**, of which there is none in this window. Noise in real data is correlated, and
  model error is worse than noise, so these errors are lower bounds.
- `D_v`, `s_v_theta` and `o_v_theta` are hard to tell apart (correlations 0.85 to 0.93): the air is saturated, so vapour follows
  the buoyancy and their fluxes look alike. The same holds for `s_c_theta` and `s_c_v` (−0.92). Fix one of a pair, or use subsaturated air.
- `a_cv` has the smallest effect, but one unlike the others (correlations below 0.3).
- The example learns `s_v_theta`, the strongest coupling, and `a_cv`, the most independent one. From a start at 0 it recovers both to 2e-7
  in 14 iterations; `optimize_thermoviscous.cfg` recovers `nu`, `kappa` and `D_v` to 1e-8 in at most 23.
- `optimize_nn_transport.cfg` (H1, starts at half the truth's viscosity and conductivity) lowers the loss from 4.1e-2 to 6.7e-7, most of which is
  the weight decay. Without a bound on the factors its second line search left the stable range of the explicit step and ended in NaN;
  hence `max_factor`.

## Undershoots at a sharp cloud edge (phase 2, 2026-12-22)

A block of `Qc` or `Qv` on 16 × 16 LP cells at order 2, only the diffusive stage acting, until `D t = (2 Δx)²`. Smallest
values relative to the height of the block:

| | time step / stability limit | smallest cell mean | smallest value in a cell |
|---|---|---|---|
| no limiter | 0.05 – 0.8 | −1.3 % | −11 to −12 % |
| `positivitylimiter` after the stage | 0.05 | −0.004 % | −0.007 % |
| | 0.2 | −0.045 % | −0.086 % |
| | 0.8 | −0.28 % | −0.54 % |

The DG1 water of H1 at order 3 (`--model h1`):

| | time step / stability limit | smallest cell mean | smallest value in a cell |
|---|---|---|---|
| no limiter | 0.05 – 0.8 | −2.7 % | −14 % |
| `positivitylimiter` after the stage | 0.05 | −0.009 % | −0.020 % |
| | 0.2 | −0.087 % | −0.21 % |
| | 0.8 | −0.46 % | −0.89 % |

- Cloud (`D_c`) and vapour in buoyancy form (`D_v`) behave the same.
- The limiter cannot raise a negative cell mean, so what remains is what one step produces: it shrinks with the step.
- In entropy form vapour is an active density, which `positivitylimiter` does not touch: its undershoot stays at −1.3 %
  and −11 %. `ratiolimiter` after the stage repairs it:

### One Euler step and the limiter (2026-12-24)

The same block, on LP (`results_undershoot_euler.json`). The fractions are those of each method's own limit; the range is over the fractions.

| | method of the stage | fraction | smallest cell mean | smallest value |
|---|---|---|---|---|
| vapour, entropy form, no limiter | `Euler` | 0.2 – 0.8 | −1.4 to −1.7 % | −12 to −16 % |
| vapour, entropy form, `ratiolimiter` | `SSPRK33` | 0.05 / 0.2 / 0.8 | −0.003 / −0.043 / −0.28 % | the same |
| vapour, entropy form, `ratiolimiter` | `Euler` | 0.2 – 0.8 | **−2e-8** | **−3e-7** |
| cloud, `positivitylimiter` | `Euler` | 0.2 – 0.8 | **0** | **0** |

- **One Euler step per stage keeps the cell means non-negative**, because it starts from a limited state. The later stages of `SSPRK33` start from
  states that are not limited, and what they produce remains.
- The price in entropy form is the time error of the energy, 2e-5 of the total at 0.8 of the limit against 5e-6 with `SSPRK33`. In buoyancy form
  diffusion conserves the energy exactly with either.
- `ratiolimiter` also keeps the upper edge: the largest cell mean is 1.0009 of the block's height, 1.03 without it.

### The same on CF, on H1 and at order 3 (2026-12-24)

One `Euler` step per stage at 0.2, 0.4, 0.6 and 0.8 of its limit (`results_undershoot_orders.json`): the lowest value of the four runs. H1 has only
the buoyancy form.

| | limiter | smallest cell mean | smallest value | without a limiter: cell mean, value |
|---|---|---|---|---|
| CF, order 2: cloud, vapour in buoyancy form | `positivitylimiter` | 0 | 0 | not run |
| CF, order 2: vapour, entropy form | `ratiolimiter` | −2e-8 | −3e-7 | not run |
| LP, order 3: cloud, vapour in buoyancy form | `positivitylimiter` | 0 | 0 | −0.04 %, −5.6 % (at 0.4) |
| LP, order 3: vapour, entropy form | `ratiolimiter` | −5e-17 | −4e-9 | −0.04 %, −5.6 % (at 0.4) |
| H1, order 2: cloud, vapour | `positivitylimiter` | 0 | 0 | −1.7 %, −16 % |
| H1, order 3: cloud, vapour | `positivitylimiter` | 0 | 0 | −2.9 %, −18 % |

- Water is conserved to 2e-15, and in buoyancy form so is the energy. In entropy form the time error of the energy is at most 2.2e-5.
- On LP at order 3 `SSPRK33` at 0.8 of its limit also leaves no negative cell mean.
- `positivitylimiter` has no upper bound: the largest cell mean is 1.04 of the block's height on CF and on H1 at order 2, and 1.07 on H1 at order 3
  (1.03 and 1.06 on H1 without the limiter). `ratiolimiter` keeps it below 1.001.

## Findings (GitHub runners, 2026-12-22)

- **Cost: no need to split the bracket.** With every channel and cross effect, order 2, the first assembly (mostly
  compilation, once per kernel cache) takes 11–24 s forward, 17–37 s adjoint and 30–65 s second order on the Firedrake
  release, and 8–20, 15–30 and 23–46 s on main. Kernels shared with sets timed earlier in the run are not compiled again,
  so a cold single form can take somewhat longer. Later assemblies on 32 × 32 cells take 6–8, 10–12 and 19–23 ms on the
  release (8–11, 12–16 and 23–32 ms on main); the cross effects account for 44–76 % of that.
- **Networks on facets work** (main). Evaluated at the nodes of the broken Gauss–Lobatto element, their values on both
  sides of a facet are exact to round-off. The bracket stays symmetric, energy-exact and positive semidefinite (all to
  about 1e-16, relative) for random weights, and the weight and state gradients agree with central differences (1e-10
  and 3e-9). The fallback of one value per cell is not needed.
- **Compiler warning.** With GCC 13.3 and `-march=native` on an AVX-512 runner (AMD EPYC 9V45), the matrix of the H1
  order 3 bracket had wrong entries in one velocity–water block (relative size 2e-2, no error message). The same kernel
  is right with `-march=x86-64-v3` (what this repository's CI uses), `-O0` or `-fno-tree-vectorize`, and which block is
  wrong changes with TSFC's mode, so the fault is in the compiled code, not in the form. On such a CPU set
  `PYOP2_CFLAGS=-march=x86-64-v3` (Firedrake release).
