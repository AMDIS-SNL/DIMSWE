# Known bugs and limitations

% Collected while writing the API docstrings, the configuration reference and the theory pages. Each
% entry was checked against the code. Remove an entry when it is fixed, and update the docstrings and
% pages that mention it (they are listed under "Mentioned in").

This page lists the known problems in the code that are not fixed yet. Every entry was checked against
the source. They are grouped by how they affect a user: options that fail when used, and functionality that
is not implemented. No option is currently known to give silently wrong results.

## Options that fail when used

| Option or call | Where | Error |
| --- | --- | --- |
| `model.type: maxwell` (`cfg/maxwell.cfg`) | not accepted by {py:func}`~dimswe.models.get_model` | `ValueError` |
| `model.hamiltonian: ce` | accepted by `MetriplecticModel.create_initcond`, but not by the CF and LP branches. The 1D compressible-Euler Riemann problems (`RP1`–`RP3`, `ModifiedSod`, `ToroTest3`, …) are constructed, but set `rho` rather than `h`, so they need this Hamiltonian. | `ValueError` |
| `plot_maxwell` | {py:func}`~dimswe.plotting.plot_maxwell.plot_maxwell` calls `get_initial_condition` and `get_dynamics`, which are not imported | `NameError` |

Mentioned in: {ref}`cfg-limitations` and the docstrings of the objects listed.

## Not implemented

These raise `NotImplementedError` (or do nothing) by design, until they are implemented.

- **Linearized dynamics:** `linear_rhs` of {py:class}`~dimswe.dynamics.AdvDensCF_H1_Dynamics`,
  {py:class}`~dimswe.dynamics.MetriplecticDynamics`, {py:class}`~dimswe.dissipation.Hyperviscosity`,
  {py:class}`~dimswe.transport_operators.DG1LimiterTransport` and {py:class}`~dimswe.physics.ThreeWayPhysics`
  (the last two are marked `#THIS IS BROKEN!`), and `compute_dfdx_linear` of the shallow-water Hamiltonians.
- **Metric brackets:** the moist phase change (`threewaymetric`) and viscosity, conduction and diffusion (`thermoviscousmetric`) are
  implemented on CF, LP and H1 ({ref}`metri-threewaymetric`, {ref}`metri-thermoviscousmetric`). What `thermoviscousmetric` does not cover:
  - the entropies do not depend on cloud and rain, so these diffuse by separate coefficients (`D_c`, `D_r`) that produce no entropy;
  - it needs the families `Q`, `P-` or `P+`, not the serendipity ones, and `order` 2 or more on CF and LP (3 with `P+`).

  The fourth-order bracket `hyperthermoviscousmetric` ({ref}`metri-hyperthermoviscousmetric`) has the same limits on families and orders.
  Its time step is checked up to order 3 (`P+`: 4). Its diffusion of water can make cell means negative at sharp edges. With its depth smoothing CF and H1 conserve the
  momentum (on spheres the angular momentum) only up to the projection of $hv$.

  The wave-speed penalties `wavespeedmetric` ({ref}`metri-wavespeedmetric`) are for LP and off by default.
- **3D:** the H1 dynamics are 2D only, and the 3D branch of the H1 diagnostics
  (`AdvDensDiagnostics_CF_H1.create_diagnostics`) is empty, so 3D H1 diagnostics fail. The CF and LP brackets
  and diagnostics work in 1D, 2D and 3D, but there is no 3D initial condition yet, so 3D CF/LP models cannot be
  run (1D runs use the `gaussian` initial condition).
- **Lie derivatives of vector-valued forms:** {py:func}`~dimswe.transport_operators.VVLieDerivative` (and the
  `VV` bundle of {py:func}`~dimswe.transport_operators.lie_derivative`) raise `NotImplementedError` for every degree.
- **Boundaries:** natural and open essential faces reflect gravity waves from inside; characteristic faces let them out, but only those near right angles without reflection, and they need a
  subcritical flow ({ref}`metri-boundaries`). H1 has no natural faces, walls cannot move, and there are no absorbing layers.
- **`mesh.scale_center_meshfile_coords`** has no effect.
- **Ignored cfg keys:** some example cfgs set `model.thermo`, `model.class`,
  `timestepping.avf_solver`, `timestepping.num_avf_quad` and `timestepping.kgrk2_name`, which no code reads.
