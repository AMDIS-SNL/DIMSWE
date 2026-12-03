# Known bugs and limitations

% Collected while writing the API docstrings, the configuration reference and the theory pages. Each
% entry was checked against the code. Remove an entry when it is fixed, and update the docstrings and
% pages that mention it (they are listed under "Mentioned in").

This page lists the problems found in the code while writing this documentation. Every entry was checked
against the source, but none of them has been fixed yet. They are grouped by how they affect a user:
results that are silently wrong, options that fail when used, and functionality that is not implemented.

## Silently wrong results

These run without an error but do not compute what the cfg asks for.

| Problem | Where | Effect |
| --- | --- | --- |
| The Hamiltonian's bottom topography is never initialized: `Hamiltonian.initialize` is not called by any model. | {py:class}`~dimswe.hamiltonians.ThermalShallowWater_Hamiltonian_Base` | The topography $b$ in $H$ and in $B_S = \tfrac12 h + b$ is zero in every CF, LP and H1 run. With `TC5`, the initial depth is built around the mountain, but the mountain is missing from the dynamics. |
| CG tracers of the H1 model are never transported. | {py:class}`~dimswe.dynamics.AdvDensCF_H1_Dynamics` | Tracers in `model.tracer_names` keep their initial values. Use `model.dg_tracer_names` instead. |

Mentioned in: {doc}`theory/metriplectic`, {doc}`theory/advdens_h1`.

## Options that fail when used

| Option or call | Where | Error |
| --- | --- | --- |
| `timestepping.dt_type: cfl` | {py:meth}`~dimswe.models.Model.get_max_wavespeed` passes the undefined name `name` | `NameError` |
| `model.type: advection` | {py:func}`~dimswe.models.get_model` returns the undefined class `AdvectionModel` | `NameError` |
| `model.type: maxwell` (`maxwell.cfg`) | not accepted by {py:func}`~dimswe.models.get_model` | `ValueError` |
| `model.hamiltonian: ce` | accepted by `MetriplecticModel.create_initcond`, but not by the CF and LP branches | `ValueError` |
| `model.forcing_terms: [cgtransport]` | {py:func}`~dimswe.models.get_forcing_terms` refers to a class that is commented out | `NameError` |
| `initial-conditions.name`: `ModifiedSod`, `ToroTest3`, `ToroTest4`, `StationaryContact`, `SlowShock`, `PeakProblem`, `LeBlanc`, `StreamCollision`, `RCVCR`, `VaccumExpansionLeft`, `VaccumExpansionRight` | {py:func}`~dimswe.initial_conditions.get_advdens_initcond` passes the undefined name `params` | `NameError` |
| an unknown `initial-conditions.name` | the error message of `get_advdens_initcond` and `get_maxwell_initcond` reads `parameters['initial-condition']` (missing "s") | `KeyError` instead of the intended `ValueError` |
| `initial-conditions.name: isolatedvortices` | {py:meth}`~dimswe.initial_conditions.IsolatedVortices.get_value` uses attributes the constructor never sets (`H0`, `a`, `f`, `u0`, `g`, `c`, `zeta`, `q0`) | `AttributeError` |
| `initial-conditions.name`: `geostrophicturbulence`, `gravitywave`, `galewsky` | the classes have no `get_value` (`Galewsky` also sets no domain size) | `AttributeError` |
| `plot_maxwell` | {py:func}`~dimswe.plotting.plot_maxwell.plot_maxwell` calls `get_initial_condition` and `get_dynamics`, which are not imported | `NameError` |
| `EmptyEntropy().compute_total_entropy()` | {py:meth}`~dimswe.entropies.EmptyEntropy.compute_total_entropy` is defined without `self` | `TypeError` |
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
