# Fourth-order viscosity and conduction: the space of the auxiliary Laplacian (2026-12-31)

`spaces.py` (Firedrake, serial; run from the repository root) solves $(M + \tau B^T M_Y^{-1} B)\,u = f$ on uniform meshes, with the weak Laplacian $B: V \to Y$ of `hyperthermoviscousmetric`, for
different spaces $Y$ of the auxiliary variable and mass matrices $M_Y$. Last observed rates between 12² and 24² (or 8² and 16²) squares, penalty 1, the rule's mass matrix:

| velocity space V | full order | Y = V | Y = broken V | Y = DG of the densities |
|---|---|---|---|---|
| RTCF, order 2, squares | 2 | 1.99 | 1.97 | 1.98, but 18 modes undamped |
| RT, order 2, triangles | 2 | 1.90 to 1.96 | **0.01 to 0.04** | 0.04 to 0.13 |
| RT, order 3, triangles | 3 | 3.22 | 1.62 | 1.79 |
| BDM, order 2, triangles | 3 | 3.06 | 1.92 | none, 51 modes undamped |
| DG (LP), order 2 and 3, triangles | 2, 3 | 1.89, 3.23 | the same space | |
| CG (H1), order 2 and 3, triangles | 3, 4 | 3.03, 4.04 | | |

- **Y = V is the only choice with full order everywhere.** Then the operator is the square of the weak Laplacian, and only the uniform fields are undamped.
- **Why richer spaces fail:** the weak Laplacian of a discrete field, tested with functions that V does not have, contains its interpolation error undiminished.
- A numpy prototype had shown the same for the space whose nodes are the quadrature points (rate 0 on LP and CF at order 2 on squares).
- An exact $M_Y$ changes the errors on the finest mesh by 2 % at most and raises the largest eigenvalue of CF and H1 up to 2.5 times. So the rule's is used.
- Penalty 2 does not improve the errors and raises the largest eigenvalue of DG and H(div) 2.7 to 5 times.

`spaces.py --constants` measures the largest eigenvalues on triangles (`FOURTH_ORDER_CONSTANTS` in `dimswe/hyperthermoviscous.py`).

# The unstable jet on the sphere: which processes (2027-01-01)

`sphere_jet.py` (Firedrake, serial or MPI) runs the jet of Galewsky et al. for 6 days with H1 at order 3 on the cubed sphere, with `hyperviscosity` or this bracket, all with the strength 0.0178 and the
exponent 3.2. "Energy" is the relative change of the total energy, "fine vorticity" the share of the vorticity that a filter of the spacing of the nodes removes, and the differences are
those of the final states from `hyperviscosity` on the same mesh (L2, relative).

| cells | dissipation | energy | largest speed | largest vorticity | fine vorticity | difference v / h / S |
|---|---|---|---|---|---|---|
| 1536 | `hyperviscosity` | −5.2e-4 | 0.2105 | 1.557 | 0.142 | |
| 1536 | viscosity | 2e-9 | 0.2100 | 1.556 | 0.142 | 1.0 / 0.07 / 0.11 % |
| 384 | `hyperviscosity` | −1.3e-3 | 0.1416 | 0.715 | 0.202 | |
| 384 | viscosity | 2e-7 | 0.1413 | 0.723 | 0.202 | 1.7 / 0.13 / 0.23 % |
| 384 | viscosity, conduction | 2e-7 | 0.1411 | 0.720 | 0.202 | 1.7 / 0.09 / 0.20 % |
| 384 | viscosity, depth smoothing | 3e-8 | 0.1375 | 0.708 | 0.200 | 5.5 / 0.14 / 0.25 % |
| 384 | all three | 3e-8 | 0.1376 | 0.703 | 0.200 | 5.6 / 0.11 / 0.23 % |
| 384 | none | −2e-7 | 0.3342 | 13.557 | 0.870 | 90 / 0.89 / 0.89 % |

- The viscosity of the bracket does what `hyperviscosity` does, with the energy conserved. Without dissipation the jet breaks down into noise.
- **Depth smoothing takes speed out of the balanced jet** (3 % at the coarse resolution) and is not needed for stability here. Conduction changes little, as the buoyancy is uniform at the start.
- On 4 ranks 1536 cells take about 6 minutes.
