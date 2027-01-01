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
