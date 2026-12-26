# Which velocity should transport the densities and the vorticity in the CF bracket?

Full runs of the options of `spatial-discretization` (theory: "Transport by the recovered velocity (U forms)" in `docs/sphinx/theory/metriplectic.md`):

| variant | `density_velocity` | `vorticity_velocity` |
|---|---|---|
| F (default) | `F` | `F` |
| Uh | `U` | `F` |
| Uhv | `U` | `U` |

each also with `use_split_form: true` (`F-split`, `Uh-split`, `Uhv-split`). The structure (energy, mass) is checked by `tests/unit/test_density_advection.py`.

| script | needs | measures | output |
|---|---|---|---|
| `compare_transport.py` | Firedrake (`run`), numpy (`compare`) | errors, noise, conservation, enstrophy, time per step and survival, on the cases of Wimmer, Cotter and Bauer | `results_transport.json` |

Run from the repository root, with the repository on `PYTHONPATH`; the runs below used 4 MPI ranks:

    mpiexec -n 4 python3 spikes/density_advection/compare_transport.py run --case tc5 --cells 64 --variant Uhv --rtol 1e-10
    python3 spikes/density_advection/compare_transport.py compare runs/*.npz

The survival table is `run --case densitywave --cells <n> --variant <v> --rtol 1e-10 --until-output 20`.

## Result (2026-12-26): keep F; use U for both when bores form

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
- Why U helps only with both options is not explained.

### Limits

- `alpha_s: 0` centres the velocity in the vorticity term along with the densities, so the paper's comparison with and without upwinding of the depth alone
  cannot be made with the present keys. With it (runs labelled `centred`) the vorticity noise grows for F and U alike.
- Bores were tested with one initial state, and without forcing, dissipation or moisture.
