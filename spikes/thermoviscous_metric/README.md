# Phase 0 spike: viscosity, conduction and diffusion as a metric bracket (`thermoviscousmetric`)

Plan: project doc `plans/thermoviscous-metric-plan.md` (phase 0). The numpy prototype of the discretization and its
results (convergence, stiffness, penalty controls) are in the project doc `plans/thermoviscous-metric-prototype.md`.
The structure of the Firedrake forms is checked by `tests/unit/test_dissipative_forms.py`.

| script | needs | measures | output |
|---|---|---|---|
| `spike_firedrake.py` | Firedrake (part 2: Firedrake main) | first (compile) and later assembly times of the bracket's forward, adjoint and second-order forms on LP, CF and H1; networks evaluated at the facet points: values, structure, weight and state gradients | `results_firedrake.json` |

Run from the repository root: `python spikes/thermoviscous_metric/spike_firedrake.py`.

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
