# Phase 0 spikes for the optimization backends

These scripts answer the Phase 0 questions of `TODO-optimization-backends.md` (section 9) before
any backend code is written. Each one is standalone, prints one `[PASS|FAIL|INFO|SKIP]` line per
check (labelled with the plan item it answers, for example `TAO 2`), and writes
`results/<spike>[_npN]_results.json`. Findings and what they change in the plan are in
[`RESULTS.md`](RESULTS.md).

| script | plan items | needs |
|---|---|---|
| `spike_tao.py` | TAO 1–6, sections 3.6, 4.2–4.4 | petsc4py (mpi4py for the parallel layout check) |
| `spike_pyrol.py` | PyROL 1–6, sections 5.1, 5.3, 5.4 | `rol-python` (petsc4py for the PETSc-backed vector) |
| `spike_optax.py` | optax 1–5, section 7.2 | `jax`, `optax`, `scipy` |
| `spike_optax_precond.py` | optax 6, section 7.6 | `jax`, `optax`, `flax`, `chex`, `soap-jax`, and the patched Shampoo from `patch_shampoo.py` |
| `patch_shampoo.py` | section 7.6 | `git`: fetches Google Research's optax Shampoo at a pinned commit into `third_party/` (git-ignored) and patches it to keep its state in float64 |
| `spike_firedrake_shared.py` | Shared 1–2 | Firedrake (run with `mpiexec -n 2`) |
| `spike_common.py` | — | helpers: report, quadratic stand-in for `ReducedProblem`, C-level stdout capture |

None of the scripts imports `dimswe`, except `spike_firedrake_shared.py`, which uses
`dimswe.ml.weights` when it is available (the `jax_physics` branch) and falls back otherwise.

## Running

In the project's Firedrake `main` environment, from this directory:

```bash
pip install --pre rol-python            # PyROL
pip install optax soap-jax@git+https://github.com/haydn-jones/SOAP_JAX@a7c92f1
pip install flax chex                   # Shampoo's dependencies (optax already brings chex)
python patch_shampoo.py --fetch         # patched Shampoo into third_party/ (run_spikes.sh does this if missing)
bash run_spikes.sh mpi                  # serial spikes, then the 2-rank ones
```

`run_spikes.sh` without `mpi` runs only the serial spikes. A spike whose packages don't import is
reported and skipped; the others still run.

## What is still to run

The results in `results/` come from a workspace without Firedrake or MPI (a serial PETSc 3.26.2
built from PyPI, `rol-python` 2026.11.09.dev1945, JAX 0.12.1, optax 0.2.9). Still to run in the
Firedrake environment (`spike_firedrake_shared.py` has been run there, serial and on 2 ranks;
its results are in `RESULTS.md`):

- `mpiexec -n 2 python spike_tao.py` (section 3.6 layout with TAO);
- `mpiexec -n 2 python spike_pyrol.py` (PETSc-backed ROL vector, SPMD);
- `spike_tao.py` and `spike_pyrol.py` once more in serial, to confirm the results with
  Firedrake's own PETSc build.
