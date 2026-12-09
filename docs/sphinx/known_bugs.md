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
| `model.type: maxwell` (`maxwell.cfg`) | not accepted by {py:func}`~dimswe.models.get_model` | `ValueError` |
| `model.hamiltonian: ce` | accepted by `MetriplecticModel.create_initcond`, but not by the CF and LP branches. The 1D compressible-Euler Riemann problems (`RP1`–`RP3`, `ModifiedSod`, `ToroTest3`, …) are constructed, but set `rho` rather than `h`, so they need this Hamiltonian. | `ValueError` |
| `initial-conditions.name: isolatedvortices` | {py:meth}`~dimswe.initial_conditions.IsolatedVortices.get_value` uses attributes the constructor never sets (`H0`, `a`, `f`, `u0`, `g`, `c`, `zeta`, `q0`) | `AttributeError` |
| `initial-conditions.name`: `geostrophicturbulence`, `gravitywave`, `galewsky` | the classes have no `get_value` (`Galewsky` also sets no domain size) | `AttributeError` |
| `plot_maxwell` | {py:func}`~dimswe.plotting.plot_maxwell.plot_maxwell` calls `get_initial_condition` and `get_dynamics`, which are not imported | `NameError` |
| `KGRK2`, `KGRK3`, `SOMEDIRK`, `SOMEIMPLICITRK` | {py:mod}`dimswe.timestepping`: the Butcher tableaux are the undefined name `SOMETHING` (not selectable from a cfg) | `NameError` |

Mentioned in: {ref}`cfg-limitations` and the docstrings of the objects listed.

## Not implemented

These raise `NotImplementedError` (or do nothing) by design, until they are implemented.

- **Linearized dynamics:** `linear_rhs` of {py:class}`~dimswe.dynamics.AdvDensCF_H1_Dynamics`,
  {py:class}`~dimswe.dynamics.MetriplecticDynamics`, {py:class}`~dimswe.dissipation.Hyperviscosity`,
  {py:class}`~dimswe.transport_operators.DG1LimiterTransport` and {py:class}`~dimswe.physics.ThreeWayPhysics`
  (the last two are marked `#THIS IS BROKEN!`), and `compute_dfdx_linear` of the shallow-water Hamiltonians.
- **Metric brackets:** the classes in {py:mod}`dimswe.metric_brackets` are placeholders, and the metriplectic
  models use no metric bracket and {py:class}`~dimswe.entropies.EmptyEntropy`.
- **3D:** the H1 dynamics are 2D only, and the 3D branch of the H1 diagnostics
  (`AdvDensDiagnostics_CF_H1.create_diagnostics`) is empty, so 3D H1 diagnostics fail. The CF and LP brackets
  and diagnostics work in 1D, 2D and 3D, but there is no 3D initial condition yet, so 3D CF/LP models cannot be
  run (1D runs use the `gaussian` initial condition).
- **Lie derivatives of vector-valued forms:** {py:func}`~dimswe.transport_operators.VVLieDerivative` (and the
  `VV` bundle of {py:func}`~dimswe.transport_operators.lie_derivative`) raise `NotImplementedError` for every degree.
- **Open essential CF faces:** essential faces are walls only; an initial condition with normal velocity on an
  essential face (now or later) raises `NotImplementedError` (see {ref}`metri-boundaries`).
- **Auxiliary variables with a left-hand side that is nonlinear in them** raise `NotImplementedError` in
  {py:class}`~dimswe.timestepping.GeneralRK` (state-dependent linear ones, like the CF potential vorticity, work).
- **`mesh.scale_center_meshfile_coords`** has no effect.
- **Ignored cfg keys:** some example cfgs set `model.metric_bracket`, `model.thermo`, `model.class`,
  `timestepping.avf_solver`, `timestepping.num_avf_quad` and `timestepping.kgrk2_name`, which no code reads.
