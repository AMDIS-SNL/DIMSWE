# Configuration reference

% Written from the code that reads each key (dimswe/, run_model.py, plot_model.py) and the commented
% example cfgs in cfg/. When adding or changing a cfg key, update this page too.

Every simulation is described by one YAML file (a *cfg*), passed to `run_model.py` and `plot_model.py`.
The file is a set of top-level **blocks**, each a mapping of keys:

```yaml
model:
 type: metriplectic
 poisson_bracket: cf
 hamiltonian: mtswe
 forcing_terms: []
 tracer_names: []
 dg_tracer_names: []

mesh:
 type: rectangle-periodic
 nx: 32
 ny: 32
```

The example cfgs in `cfg/` (see {doc}`../getting_started`) are good starting points; their
comments list the common alternatives.

In the tables below:

- **Default** is the value used when the key is absent. *required* means the code reads the key without a
  default whenever that code path runs, so leaving it out raises a `KeyError`.
- The shallow-water models are nondimensional: lengths are in units of the domain length, times of the time a gravity wave takes
  to cross it, and so on ({ref}`cfg-units`). The other models use the units of the chosen initial condition or problem.

Workflow specs (parameter sweeps, batch runs, comparisons, optimization jobs) are separate YAML files with
their own blocks (`runs`, `fixed`, `parameters`, `optimizer`, `truth`, …); they are documented in
{doc}`workflows`.

## Which blocks a model uses

| Block | Shallow-water models (`advdens-cf-h1`, `metriplectic`) | Advection (`advection`) | Elliptic models (`elliptic`, `elliptic-eigen`) |
| --- | --- | --- | --- |
| {ref}`cfg-model` | yes | yes ({ref}`cfg-advection`) | yes (only `type`) |
| {ref}`cfg-mesh` | yes | yes | yes |
| {ref}`cfg-spatial-discretization` | yes | yes | yes |
| {ref}`cfg-timestepping` | yes | yes | no |
| {ref}`cfg-output` | yes | yes | yes |
| {ref}`cfg-plot` | `plot_model.py` only | `plot_model.py` only | no |
| {ref}`cfg-initial-conditions` | yes | yes ({ref}`cfg-advection-ics`) | no |
| {ref}`cfg-hyperviscosity`, {ref}`cfg-threewayphysics`, {ref}`cfg-neuralthreewayphysics`, {ref}`cfg-blackboxphysics` | when listed in `model.forcing_terms` | no | no |
| {ref}`cfg-neural-hamiltonian` | with `model.hamiltonian` `tswe-nn` or `mtswe-nn` | no | no |
| {ref}`cfg-elliptic` | no | no | yes |
| {ref}`cfg-elliptic-problem` | no | no | yes (optional) |

(cfg-units)=
## Units of the shallow-water models

Every value of a cfg with `model.type` `advdens-cf-h1` or `metriplectic`, and of its output files, is in gravity-wave units:
lengths in units of the domain length $L$, velocities of $c=\sqrt{gH_0}$, times of $L/c$, depths of $H_0$, buoyancies
of $g$ and humidities of $q_0$. The theory page {doc}`../theory/shallow_water_scaling` has the table of units and typical values.

A cfg in SI units is refused when its `timestepping.dt` is 1 or more or its `thermodynamics.L` is above 100, and its keys `q0`,
`H0`, `f0`, `u0`, `U_rms` and `Lx` of `initial-conditions` raise an error that names the replacement.
`workflows/nondimensionalize_cfg.py` converts such a cfg.

(cfg-flow-numbers)=
### Flow numbers

The flow is specified in `initial-conditions` by two of

$$
\mathrm{Bu} = \Big(\frac{c}{f\ell}\Big)^2, \qquad \mathrm{Ro} = \frac{V}{f\ell}, \qquad \mathrm{Fr} = \frac{V}{c},
\qquad \mathrm{Ro} = \mathrm{Fr}\sqrt{\mathrm{Bu}},
$$

with $\ell$ and $V$ the flow length and velocity scale of the case. They set the Coriolis parameter
$f = 1/(\sqrt{\mathrm{Bu}}\,\ell/L)$ and the speed of the flow, which is $\mathrm{Fr}$ in model units.

| Case | Flow length $\ell/L$ | Velocity scale $V$ | Default `Bu`, `Ro` |
| --- | --- | --- | --- |
| `doublevortex` | Gaussian width, 0.075 | peak speed of one vortex | 13.8, 0.84 |
| `isolatedvortices`, `vortexovertopography` | `radius` | peak speed | 7.79, 0.3 and 31.1, 0.3 |
| `galewsky` | `jet_width` | jet maximum | 21.4, 1.18 |
| `geostrophicturbulence` | $1/(2\pi k_0)$ | RMS geostrophic speed | 27.7, 0.307 |
| `TC2`, `TC5` | $1/(2\pi)$ | jet maximum | 0.381, 0.0511 |
| `sphere-tc2`, `sphere-tc5`, `sphere-galewsky` | 1, the radius (with $f = 2\Omega$) | largest zonal speed | 0.0677, 0.0416; 0.0677, 0.0215; 0.114, 0.0861 |
| `densitywave` | 1 | velocity amplitude | 0.2, 0.2 |
| `gravitywave` | `width`, or $1/\lvert k\rvert$ of the plane wave | none (`Bu` only) | 31.1 or 3.07 |
| `gaussian` | none | none | no rotation |

- `Ro` or `Fr` alone uses the default `Bu`, and `Bu` alone the default `Ro`. Giving all three is an error.
- `Bu: .inf` is a flow without rotation, which needs `Fr`.
- As `ic-params`, `Ro` or `Fr` can be optimized at a fixed `Bu`. `Bu`, the pair (`Ro`, `Fr`) and the flow length set the Coriolis
  parameter, which is fixed when the model is built, so they raise. `Ro` and `Fr` raise too when `thermoviscousmetric.Re` gives the
  viscosity, which would change with them: give `nu` instead. For the same reason, truth runs with different `Fr` and one `Re`
  cannot be optimized jointly.

`run_model.py` logs `Ro`, `Fr`, `Bu` and the gravity-wave crossing time, inertial period and turnover time, in units of
$L/c$ and in time steps. The checkpoint's HDF5 group `nondimensional` has the attributes `Ro`, `Fr`, `Bu`, `flow_length` and
`coriolis`.

(cfg-physical-scales)=
### `physical_scales`

An optional top-level block that says what the units are in SI. Only the plots read it: `plot_model.py`,
`workflows/plot_validation.py` and `workflows/compare_runs.py` then show metres, kilometres, m/s, hours or days. The run and
its files do not change, and without the block the plots are in model units.

```yaml
physical_scales: {length: 5.0e6, depth: 750., gravity: 9.80616, humidity: 0.002}
```

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `length` | float | *required* | Domain length $L$ (m). |
| `depth` | float | *required* | Mean depth $H_0$ (m). |
| `gravity` | float | *required* | $g$ (m/s²). |
| `humidity` | float | *required* (`mtswe`) | Reference saturation humidity $q_0$. |

The example cfgs have it as a comment. Tracers stay in model units, and so does the constant of the
ideal-gas entropy $c\ln\theta$ (`Eta` is relative to $\theta = g$). The other models reject the block.

(cfg-model)=
## `model`

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `type` | string | *required* | `advdens-cf-h1`: H1 curl-form formulation (CG velocity). `metriplectic`: CF or LP formulation, chosen by `poisson_bracket`. `advection`: linear advection of differential forms by a prescribed velocity ({ref}`cfg-advection`). `elliptic`: Hodge Laplacian problem. `elliptic-eigen`: Hodge Laplacian eigenproblem. |
| `hamiltonian` | string | *required* (time-dependent) | `tswe` (thermal shallow water) or `mtswe` (moist thermal shallow water). `tswe-nn` and `mtswe-nn` (Firedrake main): the same with a learned potential or internal energy, configured by {ref}`cfg-neural-hamiltonian`; on `advdens-cf-h1` the learned parts of $B_h$, $B_S$ are projected into CG ({ref}`h1-learned-hamiltonians`). |
| `poisson_bracket` | string | *required* (`metriplectic`) | `cf` (curl form, $H(\mathrm{div})$ velocity) or `lp` (Lie–Poisson, DG momentum). Ignored by `advdens-cf-h1`. |
| `thermo_variable` | string | `buoyancy` | `tswe`, `mtswe`: the prognostic thermodynamic density, `buoyancy` ($S = h\theta$) or `entropy` ($\eta$-density `Eta` $= h\eta(\theta, q_v)$; `metriplectic` only, analytic Hamiltonians only). The other density is a diagnostic. In entropy form $Q_v$ is an active density of the Poisson bracket. Initial conditions may supply either density; the prognostic one is computed when missing. |
| `metric_bracket` | string or list | `none` | The metric brackets, one name or a list: `threewaymetric` (`mtswe`; `metriplectic` CF/LP, and `advdens-cf-h1` in buoyancy form), the metriplectic phase change ({ref}`cfg-threewaymetric`), the finite-rate counterpart of `threewayphysics` (not together with `threewayphysics`, `neuralthreewayphysics` or `blackboxphysics`); `thermoviscousmetric` (`tswe` and `mtswe` on `metriplectic` CF/LP, and `advdens-cf-h1`; nondimensional runs), viscosity, conduction and diffusion ({ref}`cfg-thermoviscousmetric`); `wavespeedmetric` (LP), energy-conserving wave-speed penalties that give gravity waves their full order ({ref}`cfg-wavespeedmetric`); `hyperthermoviscousmetric` (`tswe` and `mtswe` on CF, LP and H1), fourth-order viscosity, heat conduction, water diffusion and depth smoothing as an energy-conserving filter ({ref}`cfg-hyperthermoviscousmetric`); `depthdamping` (CF in 2D), energy-conserving damping of grid-scale gravity waves ({ref}`cfg-depthdamping`). Each is selected by its name in `timestepping.termlist` (they are not part of `model`). |
| `entropy` | string | `dimswe` | `tswe`, `mtswe`: the entropy $\eta(\theta, q_v)$, `dimswe` (reproduces DIMSWE's saturation curve, {ref}`cfg-thermodynamics`) or `idealgas`. |
| `forcing_terms` | list of strings | *required* (time-dependent) | Terms outside the geometric-mechanics framework, in any combination: `hyperviscosity`, `threewayphysics` (moist physics, `mtswe` only), `neuralthreewayphysics` (moist physics with learned rates, `mtswe` only, Firedrake main), `blackboxphysics` (moist physics with free learned sources, `mtswe` in buoyancy form only, Firedrake main), `dg1limiter` (upwind DG transport of the DG densities and tracers, with the positivity limiter where it is on; H1 formulation), `positivitylimiter` (the positivity limiter applied to the state, {ref}`cfg-positivity-limiter`), `ratiolimiter` (entropy form of CF/LP: bounds on `Eta/h` and `Qv/h` of the state, {ref}`pl-ratio`). Each needs its block below. |
| `tracer_names` | list of strings | *required* (time-dependent) | Names of additional advected tracers (for example `[T1, T2]`). Each needs an entry in `initial-conditions.tracer_init_conds`. |
| `dg_tracer_names` | list of strings | *required* (time-dependent) | Names of additional DG tracers (H1 formulation; use `[]` otherwise), with entries in `initial-conditions.dg_tracer_init_conds`. |
| `tracer_degrees` | mapping | `{}` | CF/LP only. Form degree `k` (0 to the dimension) of tracers in `tracer_names`; tracers not listed are densities (degree = dimension, DG). Other degrees live in the conforming space of `k`-forms: CG for 0-forms, H(div) or H(curl) for 2D 1-forms, H(curl)/H(div) for 3D 1-/2-forms. 0-forms are transported by centred Galerkin advection (no upwinding). Non-density tracers get an `l2norm_<name>` statistic instead of `total_<name>` and positivity. Rejected by `advdens-cf-h1`. |
| `tracer_complexes` | mapping | `{}` | CF/LP only, 2D 1-form tracers only: `curl-div` (default, H(div)) or `grad-curl` (H(curl)). |
| `boundary_conditions` | mapping | `{}` | Non-periodic meshes: one entry per mesh face (`left`, `right`, `bottom`, `top`, `back`, `front`; `inner`/`outer` on radial meshes) with `natural`, `essential` or `characteristic`. Every face needs one; fully periodic meshes take none. `natural` faces get weak inflow/outflow terms with data from the initial condition (no normal velocity in the data = wall). `essential` faces prescribe the normal velocity of the initial condition, which may depend on time: a wall where there is none, an open face otherwise. It is exact on CF and H1, and weak on LP, where an open essential face equals a natural one. Densities, tracers and the tangential velocity enter with the flow. `characteristic` faces let gravity waves out: the incoming wave comes from the initial condition, the outgoing one from inside (subcritical flow only). Use them where waves must not be reflected. The setup log lists the kinds. `advdens-cf-h1` takes `essential` and `characteristic`, on the faces of a box. See {ref}`metri-boundaries`. |
| `boundary_data` | string | `initial-condition` | Data of the natural, the open essential and the characteristic faces: `initial-condition` (the initial condition at the current time) or `homogeneous` (natural faces: the interior state, extrapolation; essential faces must then be walls, and characteristic ones are not possible). |

(cfg-advection)=
### `model` keys of the advection model

`model.type: advection` ({doc}`../theory/advection`) ignores the shallow-water keys above
(`hamiltonian`, `poisson_bracket`, `tracer_*`) and reads:

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `quantities` | list | *required* | One mapping per advected form: `name` (an identifier, not `u`, `velocity`, `div_velocity` or `t`), `degree` (0 to the dimension; default the dimension, a density), `complex` (2D 1-forms: `curl-div` = H(div), default, or `grad-curl` = H(curl)), `index_set` (the directions of the constant form $dx^I$ that shapes a `0 < k < dim` form; default the first `k`), `bundle` (`S`, default, or `CV` for a covector-valued top form in DGV; `VV` is not implemented) and `direction` (the constant covector of a `CV` form; default $e_x$). A bare string is a density. |
| `velocity_space` | string | `hdiv` | `hdiv` (H(div)) or `dgv` (vector DG). |
| `velocity_mode` | string | `auto` | `fixed` (one projection at $t_0$, steady velocities only), `aux` (an auxiliary variable: the velocity at every stage time) or `auto` (`fixed` if the velocity is steady). |
| `forcing_terms` | list | `[]` | Empty, or `[positivitylimiter]`: applies the positivity limiter to the state ({ref}`cfg-positivity-limiter`). It needs its own `LieSplit` entry with `Euler` and one substep, for example `timestepper_list: [SSPRK33, Euler]`, `termlist: [[model], [positivitylimiter]]`, `subcycle_list: [1, 1]`. |
| `boundary_conditions` | mapping | `{}` | Non-periodic meshes: every face `natural` (inflow data from the initial condition at the current time, outflow the interior value); `essential` is rejected. |
| `boundary_data` | string | `initial-condition` | `initial-condition` or `homogeneous` (the interior values). |

(cfg-mesh)=
## `mesh`

`type` selects the mesh. The size of a box mesh is **not** set here: it comes from the initial condition
(time-dependent models, see {ref}`cfg-initial-conditions`) or from `elliptic-problem.Lx`,
`Ly`, `Lz` (elliptic models). The `unit-*` types always use the unit box.

| `type` | Dim | Notes |
| --- | --- | --- |
| `line`, `rectangle`, `box` | 1, 2, 3 | Bounded boxes. Bounded lines and rectangles are centred on the domain centre; boxes and anything periodic start at the origin. |
| `line-periodic`, `rectangle-periodic`, `box-periodic` | 1, 2, 3 | Periodic in every direction (override with `periodic_directions`). |
| `unit-interval`, `unit-square`, `unit-cube`, `periodic-unit-interval`, `periodic-unit-square`, `periodic-unit-cube` | 1, 2, 3 | Unit boxes (Firedrake's convenience meshes). |
| `square`, `periodic-square`, `cube` | 2, 3 | Aliases of the box types. |
| `tensor-rectangle`, `tensor-box` | 2, 3 | Graded boxes from explicit coordinates `x_coords`, `y_coords`, `z_coords` (each ≥ 2 strictly increasing values). |
| `unit-disk`, `unit-ball` | 2, 3 | Simplicial only (`simplicial_cells: true`); face `outer`. |
| `annulus` | 2 | Faces `inner`, `outer`. |
| `icosahedral-sphere`, `octahedral-sphere` | 2 (in 3D) | Immersed surfaces; simplicial only. |
| `cubed-sphere` | 2 (in 3D) | Immersed surface; quadrilateral only. |
| `torus`, `cylinder-surface` | 2 (in 3D) | Immersed surfaces; the cylinder has faces `bottom`, `top`. |
| `file` | from file | Reads `meshfile`. |

Disks, annuli, balls, surfaces and file meshes are mainly used by the elliptic models. Of the shallow-water models CF ({ref}`metri-surfaces`), LP ({ref}`metri-lp-sphere`) and H1 ({ref}`h1-sphere`)
work on spheres, with the initial conditions for spheres (`sphere-tc2`, `sphere-tc5`, `sphere-galewsky`, {ref}`cfg-tswe-ics`); the planar cases raise an error.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `type` | string | *required* | See the table above. |
| `nx`, `ny`, `nz` | int | *required* (box types, by dimension) | Cells per direction. With `refinement_levels`, the coarsest level. |
| `periodic_directions` | list or string | from `type` | Box meshes only. Overrides the periodicity of `type`: a list such as `[x]`, a single name, `all`/`both`, or `none`/`[]`. Partial periodicity is not available in 1D. |
| `simplicial_cells` | bool | `false` | Triangles/tetrahedra instead of quadrilaterals/hexahedra. Must match the FEEC family (`P-`, `P+` need `true`; `Q`, `S` need `false`). 3D `Q` meshes are extruded hexahedra. |
| `diagonal` | string | Firedrake's default | Diagonal direction of simplicial box meshes, passed to Firedrake (for example `crossed`). |
| `refinement_levels` | int | `0` | Builds a mesh hierarchy with this many uniform refinements (needed by the elliptic solver `riesz-gmg`). Curved and surface meshes snap refined vertices to the exact geometry. Not for `tensor-*` or `file`. |
| `x_coords`, `y_coords`, `z_coords` | list of floats | *required* (`tensor-*`) | Vertex coordinates per direction. |
| `refinement` | int | `3` (disk, spheres), `2` (ball) | Firedrake refinement level of disks, balls and spheres. |
| `radius` | float | `1.0` | Sphere and cylinder radius. |
| `degree` | int | `1`; H1: `order`; LP: `order - 1` | Coordinate degree of sphere meshes. For CF use 2 with `spatial-discretization.order` 2 or higher: flat cells limit the accuracy to second order. |
| `inner_radius`, `outer_radius` | float | `0.5`, `1.0` | Annulus radii. |
| `nr`, `nt` | int | `nx` or 4, `4 * nr` | Annulus: radial and angular cells. |
| `R`, `r`, `nR`, `nr` | float, float, int, int | `2.0`, `0.5`, `16`, `8` | Torus: major and minor radius, cells around each. |
| `nr`, `nl`, `height` | int, int, float | `16`, `4`, `1.0` | Cylinder surface: angular cells, layers, height. |
| `meshfile` | path | *required* (`file`) | Mesh file read by Firedrake's `Mesh`. |
| `scale_center_meshfile_coords` | bool | `false` | Currently has no effect. |

`mesh.dim` is set by the code from the mesh type; do not set it in the cfg.

(cfg-spatial-discretization)=
## `spatial-discretization`

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `order` | int | *required* | Polynomial order $r$ of the finite element spaces. |
| `family` | string | *required* | FEEC family: `Q` (tensor product), `P-` / `P+` (simplicial trimmed / full polynomials), `S-` / `S` (serendipity trimmed / full, 2D quadrilaterals; `S` needs $r\ge2$, `S-` needs Firedrake main). See [the discrete spaces](../theory/hodge_laplacian.md#discrete-spaces) for the elements. |
| `lump_mass` | bool | `false` | Lumped (Gauss–Lobatto–Legendre) mass matrices; `Q` family only, and not for elliptic models. |
| `quadrature_degree` | int | $3r$ | Without `lump_mass`: the one quadrature degree of every cell and facet integral of the model (brackets, functional-derivative projections, mass matrices, energy). A single rule for all forms keeps the brackets' energy conservation exact; the default is exact for the cubic polynomial terms. Ignored with `lump_mass: true` (the GLL rule is used). |
| `alpha_s` | float | *required* (CF, LP, `dg1limiter`) | Upwinding weight of the facet terms in the transport operators, and for CF with `upwind_v: true` also of the velocity in the vorticity term: `1` is full upwinding, `0` central fluxes. |
| `alpha_density` | float in [0, 1] | `alpha_s` | CF/LP: the upwinding weight of the advected quantities (depth, buoyancy, water, tracers), the same for all of them. Energy is conserved for any value. Limited tracers and water follow it with `positivity_limiter.flux: consistent` (the default). With `llf` or `sign` their flux stays fully upwinded, so below 1 their mixing ratios are not transported consistently with the depth (a warning says so); see {ref}`metri-upwind-weights`. |
| `alpha_depth` | float in [0, 1] | `alpha_density` | CF with `variance_form: true`: the upwinding weight of the depth alone. `0` gives the depth and the potential vorticity a common mass flux, while `alpha_density` still upwinds the buoyancy ({ref}`metri-variance-form`). |
| `alpha_velocity` | float in [0, 1] | `alpha_s` | CF (with `upwind_v: true`): the upwinding weight of the velocity in the vorticity term. LP: that of the velocity part of the momentum; its depth part has `alpha_density`, so a uniform velocity stays uniform. |
| `alpha_m` | float in [0, 1] | none | LP, instead of `alpha_velocity`: the upwinding weight of the momentum $m = hu$ as a whole. A uniform velocity then stays uniform only if it equals `alpha_density`. |
| `upwind_switch` | string | `tanh` | CF/LP: the switch $s$ of the upwind weight $\alpha_s\, s(v\cdot n)$: `tanh` ($\tanh(x/\delta)$), `algebraic` ($x/\sqrt{x^2+\delta^2}$), or `sign` (classical, non-differentiable upwinding). The smooth switches make the adjoints and Hessian-vector products exact also where $v\cdot n$ vanishes. See {ref}`metri-upwind-switch`. (`dg1limiter` always uses `sign`.) |
| `upwind_width` | float | `1e-4`; advection `0.01` | The fixed velocity scale $\delta > 0$ of the smooth switches, in the model's velocity units (the gravity-wave speed for the shallow-water models). Ignored for `sign`. |
| `upwind_v` | bool | *required* (CF) | `true`: the vorticity term uses the upwinded velocity on facets. `false`: the potential vorticity `q` is an auxiliary variable (2D and 3D), with a state-dependent left-hand side whose solves are reassembled every time (slower). With the default, upwinded depth its vorticity fills with grid-scale noise after bores form, because the depth and `q` see different mass fluxes ({ref}`metri-pv-stabilization`). The statistic `potential_enstrophy` is recorded. |
| `pv_stabilization` | string | `none` | CF in 2D with `upwind_v: false`: removes grid-scale potential vorticity and conserves energy ({ref}`metri-pv-stabilization`). `projected`: high order, with one more CG mass solve per stage. `apvm`: the anticipated potential vorticity method, first order and more dissipative. The potential enstrophy cannot grow (for uniform buoyancy) only if the depth has the mass flux of `q`: `density_velocity: F`, `variance_form: true`, `alpha_depth: 0` and `positivity_limiter: {densities: []}`; otherwise a warning says so, and the results are about as accurate ({ref}`metri-which-options`). |
| `pv_stabilization_c` | float | `0.5` | The constant $c > 0$ of the stabilization's time scale $\tau = c\,\Delta/(k\,\lvert F/h\rvert)$, with the cell size $\Delta$ and the order $k$. Needs `pv_stabilization`. |
| `boundary_quadrature_degree` | int | `2 * order + 2` | CF/LP with `model.boundary_conditions`: quadrature degree of the natural-face integrals. It is fixed (not estimated) so that every boundary term, inside the bracket or in the `boundary_flux_<dens>` statistics, uses the same rule; the statistics then equal the bracket's mass rate to round-off. |
| `well_balanced_init` | bool | `true` (CF, LP) | CF/LP with `tswe` or `mtswe`: initialize $h$ from the analytic free surface minus the discrete (CG-interpolated) topography, $h + B - b$, and rescale $S$, `Qv`, `Qc` and `Qr` with the new depth, so a lake at rest is discretely steady to round-off (to the solver tolerance with iterative auxiliary solves). It changes $h$ by $P(B - b)$ and nothing without topography. `false` projects the analytic fields as before. Rejected for `advdens-cf-h1`. See {ref}`tswe-well-balanced`. |
| `use_split_form` | bool or mapping | `false`; *required* (`advdens-cf-h1`) | The densities whose transport uses the split form: `true` or `false` for all, or one bool per density. CF, LP and advection ({ref}`metri-split-form`): densities without an entry use the plain form, and the active densities of CF/LP must be split together; energy and mass are conserved either way. H1 ({ref}`h1-split`): a mapping needs an entry for every CG density (`h`, `S`, `tracer_names`); the DG tracers (`Qv`, `Qc`, `Qr`, `dg_tracer_names`) default to `false`. |
| `density_velocity` | string | `U` | CF only: the velocity that transports the densities. `F`: the mass flux over the density, $F/h$. `U`: the velocity recovered from the mass flux by a density-weighted projection, with the matching momentum term ({ref}`metri-u-form`); it needs one more $H(\mathrm{div})$ solve per stage, whose matrix depends on $h$. Energy and mass are conserved with both. |
| `variance_form` | bool | `false` | CF with `density_velocity: F`: every density but the depth is transported by the depth's mass flux times its ratio to the depth, in a form that cannot increase the variance of that ratio ({ref}`metri-variance-form`). Needs `positivity_limiter: {densities: []}` and `use_split_form: false`, and periodic meshes or walls; not for the entropy form. The statistics `buoyancy_variance` and `buoyancy_min` are recorded. |
| `vorticity_velocity` | string | `U`; `F` with `upwind_v: false` or in 1D | CF only: the same choice for the vorticity and Coriolis terms ({ref}`metri-u-form`). `U` needs `upwind_v: true`. It shares the one extra solve of `density_velocity: U`. With `F` and `upwind_v: true` runs tend to break down after bores form. Set both options to `F` to save the solve in smooth flows, or to reproduce CF runs made before `U` became the default. |
| `positivity_limiter` | mapping | on (see below) | The positivity limiter of the DG densities ({ref}`cfg-positivity-limiter`). |

(cfg-positivity-limiter)=
### `spatial-discretization.positivity_limiter`

A differentiable positivity-preserving limiter for DG densities: a smoothed Zhang–Shu scaling
$\Lambda(q) = \bar q + \theta_K (q - \bar q)$ per cell, with $\theta_K$ from a smooth bound of the
density's negative part. It conserves each cell's mass, and with an SSP integrator (under the
positivity CFL condition) it keeps the cell means non-negative.

**On by default.** Without this block every eligible density is limited, and the integrator that
advances them must be SSP: `RK4` and the Kinnmark–Gray methods are rejected with a message that names
an SSP replacement (`SSPKG64` for `RK4`) and `densities: []`. The eligible densities are:

- advection: every density; the shipped advection cfgs use `LieSplit` with `[SSPRK33, Euler]` over
  `[[model], [positivitylimiter]]`;
- H1 (`advdens-cf-h1`): the DG tracers (`Qv`, `Qc`, `Qr`, `model.dg_tracer_names`), transported by
  `dg1limiter` (which must then be SSP, as the default `SSPRK43` is);
- CF and LP: every density; in entropy form `Eta` and `Qv` by bounds on their ratios to `h` (`ratio_bounds`). The active densities (`h`, `S`) are limited together, with
  one width, so the lake at rest stays balanced. Inactive densities get the smooth local
  Lax–Friedrichs flux; active ones keep a trace-form flux in both their transport and their diamond
  term, so the energy still cancels exactly (`active_flux`). The model integrator must be SSP, for
  example `SSPKG64`.

The settings are pure numbers in model units, so one default width serves every density. The example cfgs of the CF and LP models
use `SSPKG64` for this reason, and a `positivitylimiter` step after the model step when the model is moist.

`ratiolimiter` (model.forcing_terms) limits `Eta` and `Qv` of the state after the transport and returns the released energy
as heat ({ref}`pl-ratio`). It needs its own `LieSplit` entry, `Euler` with one substep, right after the model's. Runs in entropy form should
have it; the setup log says so when it is missing.

**Checks and diagnostics.** With natural faces, the boundary data of limited densities must be non-negative (otherwise
leave the density out, or use `model.boundary_data: homogeneous`). The run writes the activity of the limiter and the
positivity Courant number, and warns when the step is too large for the guarantee ({ref}`pl-diagnostics`).

`positivitylimiter` (model.forcing_terms) applies the limiter to the state in its own `LieSplit`
entry (`Euler`, one substep): to the limited densities of the advection model, the limited DG tracers
of H1, and the limited inactive densities of CF/LP (never to active ones, which would change the
energy).

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `densities` | string or list | `auto` | `auto`: every eligible density. A list: those densities. `[]`: no limiter, the unlimited forms (any integrator). |
| `bound` | string | `bernstein` | `bernstein`: Bernstein coefficients, so $\Lambda(q) \ge 0$ on the whole cell. `zhang-shu`: the Zhang–Shu point set (the facet quadrature points and interior points), less limiting of smooth solutions for degree $\ge 2$. |
| `width` | float or mapping | `1e-6` | Width $\delta$ of the smooth negative part, a pure number (densities are of order 1), or `{name: number}`. |
| `exponent` | `auto` or int | `auto` | Exponent of the smooth maximum: `auto` grows with the number of bound values (at most `bound_slack` overestimate; with `zhang-shu` it is also limited by the floating-point range, 31 at the default width), or an integer from 2 to 64. |
| `bound_slack` | float | `0.1` | The overestimate allowed for the smooth maximum (`exponent: auto`). |
| `kind` | string | `smooth` | `smooth`, or `exact` (classical Zhang–Shu scaling, not differentiable; `bernstein` only). |
| `flux` | string | `auto` | The facet flux of limited densities without a diamond term (tracers and water). `auto` is `consistent` on CF and LP if `h` is limited with `bound: bernstein` and `kind: smooth` (all defaults), and `llf` otherwise; the setup output names the choice. `llf` (smooth local Lax–Friedrichs, monotone and differentiable) or `sign` (exact upwinding). CF/LP only: `consistent`, the depth's own mass flux times the upwinded ratio $A/h$, with the limiting done on that ratio; a tracer or water density that is a constant multiple of `h` then stays one to round-off ({ref}`metri-consistent-tracers`). It needs `h` limited, `bound: bernstein` and `kind: smooth`. |
| `active_flux` | string | `smooth` | CF/LP active densities: `smooth` (the switch of `upwind_switch`, differentiable, positivity up to a small defect where the normal velocity is below `upwind_width`) or `sign` (exact upwinding, exactly positive, not differentiable where the normal velocity vanishes). |
| `extra_points` | list | `[]` | `zhang-shu` only: `[volume]` adds the cell quadrature points to the bound. |
| `ratio_bounds` | string | `relaxed` | Entropy form of CF/LP: local bounds of `Eta/h` and `Qv/h` ({ref}`pl-ratio`). `relaxed` keeps smooth extrema, `strict` allows no new extrema, `none` limits `Qv` by positivity and `Eta` not at all. Needs `bound: bernstein` and `kind: smooth`. |
| `ratio_limits` | mapping | none | Fixed limits on top of the local bounds, for example `{Eta: [0, 0.05]}`. Only for runs without entropy or moisture sources. |
| `initial_condition` | bool | `true` | Limit the projected initial state once, so it is non-negative where the bound applies already at step 0. The IC-parameter optimization (`ic-params`) maps its parameters through the same limiter, with exact first and second derivatives. The `ics` / `ic-field` targets optimize the initial state itself and are not limited. |

(cfg-timestepping)=
## `timestepping`

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `method` | string | *required* | An explicit Runge–Kutta method — classical `Euler`, `RK4`; SSP `SSPRK22`, `SSPRK33`, `SSPRK43`, `SSPRK53`, `SSPRK63`, `SSPRK93`, `SSPRK54`, `SSPRK104`; Kinnmark–Gray `KG32`, `KG52`, `KG53`, `KG64`; SSP Kinnmark–Gray `SSPKG32`, `SSPKG32P`, `SSPKG52`, `SSPKG52P`, `SSPKG53`, `SSPKG53P`, `SSPKG64`, `SSPKG64P` (stability and SSP limits: {ref}`ts-stability`) — or `LieSplit` (composition, configured by the three lists below). `SSPRK3` was renamed `SSPRK33`; the old name is an error. |
| `dt_type` | string | *required* | `direct`: use `dt`. `cfl` computes `dt = cfl_const * spacing / max wave speed` once, from the initial condition (see {ref}`cfg-cfl`). |
| `dt` | float | *required* | Time step (also the step over which `threewayphysics` turns its increments into rates). |
| `num_steps` | int | *required* | Number of time steps. |
| `cfl_const` | float | *required* (`cfl`) | CFL number (of the cells for `advection`, of the nodes for the shallow-water models; see {ref}`cfg-cfl`). |
| `timestepper_list` | list of strings | *required* (`LieSplit`) | One Runge–Kutta method per split stage (any `method` name except `LieSplit`). |
| `termlist` | list | *required* (`LieSplit`) | The terms each stage advances: `model` (the Hamiltonian dynamics) or forcing-term names, one name or a list per stage. |
| `subcycle_list` | list of ints | *required* (`LieSplit`) | Substeps per stage within one step. |
| `reuse_stages` | bool | `true` | `LieSplit`: keep stage values for the adjoint and second-order sweeps instead of solving them again. |

Example (from `cfg/mtswe-h1.cfg`): dynamics with two RK4 substeps, then hyperviscosity, then DG1 transport with
two SSPRK43 substeps.

```yaml
timestepping:
 method: LieSplit
 dt_type: direct
 dt: 400
 num_steps: 1000
 termlist: [[model,], [hyperviscosity,], [dg1limiter,]]
 timestepper_list: [RK4, Euler, SSPRK43]
 subcycle_list: [2, 1, 2]
```

(cfg-cfl)=
### CFL time step

With `dt_type: cfl`, `run_model.py` sets `dt = cfl_const * spacing / max wave speed` once, before the
time loop, from the initial condition at $t_0$ (the step is fixed for the whole run, so leave room for
faster flow later). The cell spacing is the uniform spacing of a rectangle or a periodic box mesh, or the smallest cell
diameter otherwise. The models choose the spacing and the speed:

| Model | Spacing | Maximum wave speed |
| --- | --- | --- |
| `advection` | cell spacing | $\max\lvert u\rvert$ of the prescribed velocity (sampled over its period) |
| `advdens-cf-h1`, `metriplectic` (`tswe`, `mtswe`) | node spacing: cell spacing / `order` (as for `hyperviscosity`) | $\max(\lvert v\rvert + \sqrt{S})$, the fastest characteristic speed of thermal shallow water |

For the shallow-water models, $S = hs$ is the depth-weighted buoyancy, so $\sqrt{S} = \sqrt{s h}$ is the
gravity-wave speed (see {py:mod}`dimswe.wavespeeds`). The speeds are sampled at the equispaced nodes (including the vertices) of
a DG space of the model's order and reduced over all MPI ranks. The computed `dt` also replaces `dt` in
`threewayphysics`. The checkpoint stores it (attribute `dt` of the HDF5 group `timestepping`, for every time-dependent run), and
the optimization workflow takes it from there. For example, the double vortex of `cfg/mtswe-h1.cfg` (50 × 50 cells, order 3,
$\max\lvert v\rvert \approx 0.22$, $\max\sqrt{S} \approx 1.01$, together
$\approx 1.2$) with `cfl_const: 0.5` gets `dt` ≈ 0.0028. (Its `dt: 6.86e-3` with two RK4 substeps for the
dynamics is a node CFL number of about 0.62 per substep.) Note that `dt` is the step of the whole
`LieSplit` composition, so with `subcycle_list` the substeps are smaller than `dt`.

(cfg-output)=
## `output`

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `outfile_name` | path | *required* | Output path without extension, relative to the working directory: writes `<outfile_name>.h5` (checkpoint, read by `plot_model.py` and the workflows; a shallow-water run also stores its flow numbers, {ref}`cfg-flow-numbers`) and `<outfile_name>.pvd` (VTK). |
| `output_freq` | int | *required* (time-dependent) | Write fields every this many steps. |
| `stat_freq` | int | *required* (time-dependent) | Compute statistics (energy, mass, …) every this many steps. |
| `output_aux_vars` | bool | *required* | Also write (and plot) the auxiliary variables. |
| `loglevel` | int | *required* | `0` prints setup and progress messages, `1` or more also prints every time step. |

(cfg-plot)=
## `plot`

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `static_plots` | bool | *required* (time-dependent, `plot_model.py`) | Also write a PNG of every field at every output step (movies are always written). |

(cfg-initial-conditions)=
## `initial-conditions`

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `name` | string | *required* | The initial condition, which also fixes the domain size (table below). |
| `ox`, `oy` | float | *required* (`doublevortex`) | Vortex offsets of the double vortex (also read, with defaults, by `isolatedvortices` and `vortexovertopography`). |
| `subsaturation` | float | `0.0` | Thermal shallow-water cases: initial vapour `Qv = (1 - subsaturation) h qsat`, so the initial relative humidity is `1 - subsaturation`. Must be in [-0.1, 1); above 0.1 a warning says it is no longer slightly subsaturated. Negative values start supersaturated, also with a warning: the excess condenses everywhere in the first physics steps, an artificial start that tests condensation. Use at least 0.001 for a cloud-free start: at 0 the projected vapour slightly exceeds saturation and the first physics step condenses ({ref}`tswe-saturation`). Default bounds [0, 1] for the `ic-params` target. |
| `Bu`, `Ro`, `Fr` | float | per case | Thermal shallow-water cases: two of the Burger, Rossby and Froude numbers ({ref}`cfg-flow-numbers`). |
| `beta` | float | `0.0` | The five cases of {py:mod}`dimswe.tswe_initial_conditions`: β-plane Coriolis parameter `f = f0 + beta (y - y_mid)`, in units of $c/L^2$, with `y_mid` the middle of the domain. Needs walls in `y` (`mesh.periodic_directions: [x]`); `geostrophicturbulence` and the `gravitywave` plane wave refuse it. See {ref}`tswe-beta-plane`. |
| `thermo_input` | string | `buoyancy` | The five cases of {py:mod}`dimswe.tswe_initial_conditions`: `entropy` reads the case's buoyancy profile $s$ as a dry entropy profile $\eta = \eta_d(s)$ and supplies the entropy density `Eta` instead of `S`; the vapour is the one at relative humidity `1 - subsaturation` at that entropy, and the model computes `S` with its entropy. Works with both `model.thermo_variable` values and on H1. See {ref}`tswe-entropy-input`. |
| other keys | | | `isolatedvortices`, `galewsky`, `gravitywave`, `geostrophicturbulence`, `vortexovertopography` and the cases on the sphere take their own keys ({ref}`cfg-tswe-ics`). |
| `tracer_init_conds` | list of strings | *required* (with tracers) | One entry per `model.tracer_names`: `block` or `gaussian`. |
| `dg_tracer_init_conds` | list of strings | *required* (with DG tracers) | One entry per `model.dg_tracer_names`: `block` or `gaussian`. |
| `tracer_index_sets` | mapping | `{}` | For tracers of degree `0 < k < dim` (`model.tracer_degrees`): the directions of the constant form $dx^I$ that multiplies the profile, for example `{T1: [y]}`; defaults to the first `k` directions. 0-form tracers are the profile itself (not multiplied by `h`). |

| `name` | Dim | Domain |
| --- | --- | --- |
| `doublevortex`, `isolatedvortices`, `geostrophicturbulence`, `gravitywave`, `vortexovertopography`, `densitywave` | 2 | unit square |
| `TC2`, `TC5` | 2 | unit square (planar analogues of the Williamson test cases, whose domain is $2\pi$ Earth radii long) |
| `galewsky` | 2 | 1 × `Ly` from `initial-conditions` (default 0.5) |
| `sphere-tc2`, `sphere-tc5`, `sphere-galewsky` | 2 (in 3D) | sphere of radius 1 (`mesh.radius`), CF, LP and H1 models |
| `gaussian`, `RP1`, `RP2`, `RP3` | 1 | unit interval |

(cfg-tswe-ics)=
### Thermal shallow-water initial conditions

The five cases of {py:mod}`dimswe.tswe_initial_conditions` read the keys below from `initial-conditions`,
besides `Bu`, `Ro`, `Fr`, `subsaturation` and `beta`. Every key is optional; `null` means the default. Positions, offsets and
sizes are fractions of the domain, so a case works on the periodic box and on a
channel (`mesh.periodic_directions: [x]`). Every numeric key can be swept and optimized with the
`ic-params` target, except the integer and list settings marked *(not optimizable)*. The formulas and the
balance they satisfy are on the theory page, {ref}`tswe-cases`.

**`isolatedvortices`**: one or two vortices in gradient-wind balance ({ref}`tswe-vortex`).

| Key | Default | Description |
| --- | --- | --- |
| `n_vortices` | `2` | 1 (at the centre plus the offset) or 2 (at the centre minus and plus the offset) *(not optimizable)*. |
| `ox`, `oy` | `0.25`, `0.0` | Offsets, as for `doublevortex` (the default pair is half a domain length apart). |
| `signs` | `[1, -1]` | `+1` cyclone, `-1` anticyclone, per vortex *(not optimizable)*. |
| `Bu`, `Ro` | `7.79`, `0.3` | Flow numbers with the peak speed $V_0$ and the radius $R$. |
| `radius` | `0.1` | $R / L_x$ *(not optimizable: it sets $f$)*. |
| `lambda` | `0.9` | Depth/buoyancy split: 1 = depth anomaly only, 0 = buoyancy anomaly only. |
| `mode_n`, `mode_amplitude` | `3`, `0.0` | Azimuthal mode $\Phi\,(r/R)^n \cos n\theta$ added to each depth anomaly, relative amplitude, to seed the instability (`mode_n` not optimizable). |

**`galewsky`**: balanced Bickley jets with Galewsky's bump; two opposite jets on a periodic box, one in a
channel.

| Key | Default | Description |
| --- | --- | --- |
| `Ly` | `0.5` | Domain length in $y$ *(not optimizable)*. |
| `Bu`, `Ro` | `21.4`, `1.18` | Flow numbers with the jet maximum and the jet width; Galewsky's 80 m/s at 45°, with $H_0$ = 10 km. |
| `jet_width` | `0.0232` | Bickley width $L_j / L_x$ (657 km on the 45° latitude circle) *(not optimizable: it sets $f$)*; a warning appears below $L_y/L_j = 10$, where the two jets are no longer periodic. |
| `c` | `0.05` | Buoyancy amplitude of the `TC2` construction; 0 gives a uniform buoyancy. |
| `perturbation_height` | `0.012` | Depth bump relative to $H_0$ (120 m), unbalanced, as in Galewsky. |
| `perturbation_buoyancy` | `0.0` | Relative buoyancy bump (warning above 0.05). |
| `perturbation_x` | `0.5` | Bump centre on the first jet, as a fraction of `Lx`. |
| `perturbation_width_x`, `perturbation_width_y` | `0.0531`, `0.0150` | Bump half-widths, as fractions of `Lx`. |

**`gravitywave`**: a pulse released from rest, or an exact linear plane wave.

| Key | Default | Description |
| --- | --- | --- |
| `mode` | `pulse` | `pulse` or `plane-wave` *(not optimizable)*. |
| `height_amplitude` | `0.1` | Pulse: depth amplitude relative to $H_0$. |
| `buoyancy_amplitude` | `0.0` | Pulse: buoyancy amplitude relative to $g$ (warning above 0.05). |
| `width`, `aspect` | `0.05`, `1.0` | Pulse: Gaussian width $\sigma / L_x$ and x/y aspect ratio. |
| `wave_numbers` | `[1, 0]` | Plane wave: integer wave numbers $(n_x, n_y)$, not both 0 *(not optimizable)*. |
| `amplitude` | `1e-3` | Plane wave: $A / H_0$. Keep it small for convergence studies (the error has an $O(A^2)$ nonlinear floor). |
| `Bu` | `31.1`, plane wave `3.07` | Burger number with the width $\sigma$, or with $1/\lvert k\rvert$; `.inf`: no rotation. No `Ro` or `Fr`. |

**`geostrophicturbulence`**: a seeded, balanced random field. Needs a doubly periodic mesh.

| Key | Default | Description |
| --- | --- | --- |
| `seed` | `0` | Random seed *(not optimizable)*. |
| `Bu`, `Ro` | `27.7`, `0.307` | Flow numbers with the RMS geostrophic speed of the depth field and the length $1/(2\pi k_0)$. |
| `k_min`, `k0`, `k_max` | `2`, `3`, `6` | Shell of integer wave vectors and the spectral peak (52 modes) *(not optimizable)*. |
| `max_modes` | `64` | Cap on the number of modes; above it the shell is thinned at random (seeded) *(not optimizable)*. |
| `buoyancy` | `balanced` | `uniform` ($s = g$), `balanced` (the `TC2` construction) or `random` (an independent field) *(not optimizable)*. |
| `c` | `0.05` | `balanced`: buoyancy amplitude. |
| `buoyancy_amplitude` | `0.02` | `random`: maximum of $|s/g - 1|$. |

**`vortexovertopography`**: a vortex next to a seamount or ridge, over a lake at rest.

| Key | Default | Description |
| --- | --- | --- |
| `topography` | `seamount` | `seamount` or `ridge` (a diagonal ridge; needs `Lx = Ly`) *(not optimizable)*. |
| `topography_height` | `0.1` | $B_0 / H_0$, in [0, 1). |
| `topography_width` | `0.05` | Gaussian width $\sigma / L_x$. |
| `topography_x`, `topography_y` | `0.5`, `0.5` | Topography centre. |
| `ox`, `oy` | `0.1`, `0.0` | Vortex offset from the topography centre. |
| `Bu`, `Ro` | `31.1`, `0.3` | Flow numbers with the peak speed and the radius $R$; `Ro: 0` gives a lake at rest. |
| `radius` | `0.05` | $R / L_x$ *(not optimizable: it sets $f$)*. |
| `lambda`, `sign` | `1.0`, `1` | Depth/buoyancy split (1 is balanced at any offset); `+1` cyclone, `-1` anticyclone (`sign` not optimizable). |
| `balance` | `gradient-wind` | `gradient-wind`, or `geostrophic` (exact thermo-geostrophic balance for any `lambda`, without the curvature term) *(not optimizable)*. |

**`sphere-tc2`**, **`sphere-tc5`**, **`sphere-galewsky`**: Williamson's tests 2 and 5 and Galewsky's jet on a sphere of radius 1
({ref}`tswe-sphere`). They need `mesh.type` `icosahedral-sphere`, `octahedral-sphere` or `cubed-sphere` and the CF, LP or H1 model, and refuse `beta`.

| Key | Default | Description |
| --- | --- | --- |
| `Bu`, `Ro` | table in {ref}`cfg-flow-numbers` | Flow numbers with the radius as length and $2\Omega$ as rotation. |
| `tilt` | `0.0` | Angle in radians between the axis of the flow and of the rotation and the $z$ axis of the mesh *(not optimizable for `sphere-galewsky`)*. |
| `c` | `0.0` | Buoyancy $s = 1 + c/h^2$, with the same balanced flow (not over the mountain of `sphere-tc5`). 0 is the classical, uniform buoyancy. |
| `mountain_height` | `0.336` | `sphere-tc5`: height of the mountain relative to $H_0$ (2000 m). |
| `perturbation_height`, `perturbation_buoyancy` | `0.012`, `0.0` | `sphere-galewsky`: depth bump relative to $H_0$ (120 m) and relative buoyancy bump. |

Example cfgs in `cfg/`: `tswe-isolatedvortices.cfg`, `tswe-galewsky.cfg`,
`tswe-galewsky-channel.cfg`, `tswe-gravitywave.cfg`, `tswe-gravitywave-planewave.cfg`,
`tswe-gravitywave-open.cfg` (the same wave through open essential faces), `tswe-gravitywave-radiation.cfg` (the pulse leaves through characteristic faces), `tswe-geostrophicturbulence.cfg`, `mtswe-vortexovertopography-physics.cfg` (moist, `subsaturation: 0.01`),
`tswe-isolatedvortices-betachannel.cfg` (one cyclone in a CF channel on a β-plane), and `tswe-sphere-tc2.cfg`, `tswe-sphere-tc5.cfg` and
`tswe-sphere-galewsky.cfg` (large runs: 20 480 and 81 920 cells). `tswe-h1-sphere-galewsky.cfg` and `tswe-lp-sphere-galewsky.cfg` are the jet with the H1 and the LP model on 1536 cells.

(cfg-advection-ics)=
### Advection initial conditions

The advection model (`model.type: advection`) has its own initial conditions
({py:mod}`dimswe.advection_initial_conditions`, {ref}`adv-ics`). The domain is $[0, L_x]\times[0, L_y]\times[0, L_z]$
for box meshes (centred at the origin for the disk, annulus and ball).

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `name` | string | *required* | `advection-translation`, `advection-rotation`, `advection-affine`, `advection-deformation` or `advection-compression`. |
| `Lx`, `Ly`, `Lz` | float | `1` | Domain lengths. |
| `profiles` | mapping | `gaussian` | Per quantity: `gaussian`, `cosine-bell`, `slotted-cylinder` or `constant`. |
| `centers` | mapping | off-centre by $L_x/4$ (2D/3D) | Per quantity: the profile centre. |
| `cx`, `cy`, `cz` | float | `0` | An offset added to every centre (IC-parameter optimization). |
| `width` | float | `0.125` | Profile width relative to the smallest length. |
| `amplitude_value`, `background` | float | `1`; `0` (`1` for densities and CV forms) | Profile peak and background. |
| `u0`, `direction` | float, list | `1`, $e_x$ | Translation speed and direction; `u0` also scales the deformation and compression flows. |
| `period` | float | `1` | Rotation period, deformation period, or the time scale of the amplitude. |
| `axis` | list | `[1, 1, 1]` | 3D rotation axis. |
| `amplitude` | string | `constant` | `constant`, `cosine` (reversing) or `ramp`: the time dependence of the rotation and affine flows. |
| `translation_velocity` | list | none | A moving centre $c(t) = c_0 + v t$ (rotation and affine flows). |
| `flow`, `lambdas`, `gamma` | string, list, float | `shear`, `[1, -1, 0]`, `1` | `advection-affine`: strain rates or shear rate. |

(cfg-hyperviscosity)=
## `hyperviscosity`

Needed when `model.forcing_terms` contains `hyperviscosity` (required for stability of the H1 formulation).
It is a biharmonic (fourth-order) term with coefficient $c_0\,h^{s}$, where
$h = \max(\Delta x, \Delta y)/r$ in units of the domain length (on a sphere of the radius, with the size of the largest cell). See {ref}`h1-forcing`. As an optimization target, `c0` has the scale 0.018 and the default
bounds 0.0025 and 0.5, and `s` the bounds 2 and 4.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `c0` | float | *required* | Coefficient $c_0$. |
| `s` | float | *required* | Exponent $s$. |
| `treat_as_coeffs` | bool | *required* | `true` makes `c0` and `s` model coefficients (optimization parameters); the values above are then their initial values. |
| `fields` | list | `[v, h, S]`; spheres: `[v]` | The variables it acts on. On a sphere with varying buoyancy use `use_split_form: true` with `[v]` ({ref}`h1-forcing`). |
| `divergence` | float | `0` | Spheres only: weight of the additional damping of divergent flow. |

(cfg-thermodynamics)=
## `thermodynamics`

Required for `mtswe` (optional for `tswe`): the constants of the entropy of `model.entropy`. The energy of
`mtswe` is $\int \tfrac12 h|v|^2 + \varpi S - L Q_v$ with $\varpi = h/2 + b$, i.e. the latent energies are
$L_v = -L$, $L_c = L_r = 0$. With the `dimswe` entropy,
$\eta = \tfrac{g}{\alpha}\big(1 - e^{-\alpha(\theta - g)/g}\big) - L q_v^2/(q_0 H_0)$, whose saturation curve is
$q_\mathrm{sat} = q_0 H_0 e^{\alpha(1 - \theta/g)}/(h + 2b)$ (the former DIMSWE curve $q_0 H_0 e^{20(1-s/g)}/(h + b)$
without topography). Unknown keys are rejected.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `L` | float | *required* (`mtswe`) | Latent energy $L_v q_0/(g H_0)$. The former `threewayphysics.L` ($L_D$, heating $\beta^2 = g L_D$) converts as $q_0 L_D/2$: 0.01 for $L_D = 10$ and $q_0 = 0.002$. |
| `alpha` | float | `20` | Saturation exponent of the `dimswe` entropy. |
| `entropy_scale` | float | `1` | Overall factor of $\eta$ (changes only the unit of the temperature $T = \varpi/\eta_\theta$). |
| `c`, `R_v`, `q_star` | float | `1`, —, — | Constants of the `idealgas` entropy $c\ln\theta - R_v q_v(\ln(q_v/q_*) - 1)$; `R_v` and `q_star` are required for `mtswe`. |
| `treat_as_coeffs` | bool | `false` | `true` makes `L` (moist models) and `alpha` (`dimswe` entropy) model coefficients, bounded below by 1e-6. |
| `coeffs` | list | all | The subset of `L`, `alpha` to optimize when `treat_as_coeffs` is true. |

(cfg-threewaymetric)=
## `threewaymetric`

The metric bracket of `model.metric_bracket: threewaymetric` (CF and LP in buoyancy or entropy form; H1 in buoyancy
form, as a forcing term): the phase
change cloud ⇌ vapour (`cv`) and rain → vapour (`rv`) at finite rates, with mobility
$\Lambda_\rho = \bar\Lambda k_\rho h\, m_\rho$ and the affinities of the model's entropy, plus autoconversion
$h k_r (q_c - q_p)_+$ as a neutral source (see {ref}`metri-threewaymetric`). Before time discretization it conserves
the moist energy and water to round-off and never decreases the entropy. List it in its own `LieSplit` stage
(`termlist: [[model], [threewaymetric]]`). The phase change is stiff: keep
$k_{cv}\,\Delta t_\mathrm{sub} \max(16/(9\gamma), 1/\kappa) \le z$, with $\gamma$ the moist-adiabatic factor
(0.71 for $q_0 = 0.002$, 0.42 for $q_0 = 0.007$) and $z$ = 1.6 (`SSPRK33`), 2.8 (`RK4`), 7.2 (`SSPRK63`); the model
warns when the cfg exceeds it. With $k_{cv} = 1/(600\,\mathrm{s})$ and `dt: 400`, two `SSPRK33` substeps suffice for the
double vortex (`cfg/mtswe-cf-threewaymetric.cfg`, `cfg/mtswe-h1-threewaymetric.cfg`). The statistic `entropy_production`
records the bracket's entropy production $\sum_\rho \int \Lambda_\rho A_\rho^2 \ge 0$, computed with the same
projected derivatives as the dynamics, next to `total_entropy`. Unknown keys are rejected.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `k_cv` | float | `100` | Condensation/evaporation rate, in $c/L$ (1/(600 s) for the double vortex is 97). |
| `k_rv` | float | `0` | Rain-evaporation rate ($c/L$); 0 switches it off. |
| `k_r` | float | `0.15` | Autoconversion rate ($c/L$). |
| `q_p` | float | `0.05` | Autoconversion threshold ($q_0$). |
| `s_rv_cv`, `s_cr_cv`, `s_cr_rv` | float | `0` | Couplings between the reactions (any real number): what drives condensation (`cv`) also runs rain evaporation (`rv`) and autoconversion (`cr`) in these ratios, and what drives rain evaporation runs autoconversion. |
| `coupling_scale` | float | `0.01` | $q_s$ ($q_0$) of the factors $q/(q + q_s)$ of both species of a coupled reaction: the coupling stops where one is missing. The species a coupled reaction consumes is emptied at a relative rate of up to $\lvert s\rvert k \lvert q_\mathrm{sat} - q_v\rvert/q_s$. The time-step check does not include this, because it depends on the state; far from saturation use more substeps. |
| `switch` | string | `rational` | Condensate factor of the mobility switch: `rational` ($q_x/(q_x + s)$) or `tanh` ($\tanh(q_x/s)$). Both vanish without condensate, so evaporation stops with the cloud. |
| `switch_scale` | float | `5e-5` | $q_\varepsilon$ ($q_0$): width of the condensing weight and floor of the condensate scale $s$. |
| `switch_relative` | float | `1` | $\kappa \ge 0$: condensate scale $s = \kappa (q_\mathrm{sat} - q_v)_+ + q_\varepsilon$, with $q_\mathrm{sat} - q_v$ from the discrete affinity. A cloud thinner than $\kappa\Delta$ evaporates with e-folding time $\kappa/k_{cv}$; this bounds the stiffness. $\kappa = 0$ is a fixed scale, whose stiffness $k\Delta/q_\varepsilon$ needs very small steps. |
| `quadrature_degree` | int | $2r+2$ | Degree of the single quadrature rule of all terms (ignored with `lump_mass: true`). |
| `treat_as_coeffs` | bool | `false` | `k_cv`, `k_rv`, `k_r`, `q_p` and the nonzero slopes (or the subset `coeffs`) are model coefficients, with bounds $[0, \infty)$ (none for the slopes) and optimizer scales 100, 16, 0.15, 0.05 (1 for the slopes). |
| `coeffs` | list | all, without slopes that are 0 | The optimizable subset. |
| `networks` | mapping | none | `{mobility: {...}}`: a learned mobility factor (below); without it the mobilities are analytic. |

`networks.mobility` multiplies each reaction's mobility by a positive learned factor,
$\Lambda_\rho = \bar\Lambda k_\rho h\, m_\rho f_\rho$ (see {ref}`metri-learned-mobility`). Since $f_\rho > 0$ and
the force is unchanged, the energy, water and the second law hold for any weights. One network with two outputs
($f_{cv}$, $f_{rv}$) takes the pointwise state; its weights are trained with the coefficients, as the other learned
components ({doc}`workflows`: the learned block is `threewaymetric`). The factors are evaluated on the bracket's
quadrature points, which become its measure. Needs Firedrake main with JAX ({doc}`../install_firedrake_main`).

| `networks.mobility` key | Type | Default | Description |
| --- | --- | --- | --- |
| `mode` | string | `residual` | `residual`: $f = \exp(\mathrm{NN}_\theta)$ with a zero last layer, starting exactly at the analytic bracket. `rates`: $f = \mathrm{softplus}(\mathrm{NN}_\theta)$. |
| `hidden` | list of ints | `[16, 16]` | Hidden-layer widths. |
| `activation` | string | `tanh` | Activation (`tanh`, `softplus`, `swish`, `sigmoid`). |
| `seed` | int | `0` | Seed of the weight initialization. |
| `weights_file` | string | none | `.npz` weights saved by the bracket's `save_weights` (or `save_params`); must match the network configuration. |

(cfg-thermoviscousmetric)=
## `thermoviscousmetric`

The metric bracket of `model.metric_bracket: thermoviscousmetric`: viscosity, heat conduction and vapour diffusion of the
CF and LP models in buoyancy or entropy form and of the H1 model (buoyancy form), for `tswe` (viscosity and conduction) and `mtswe`, the cross effects between them and with the reactions, and a neutral
diffusion of cloud and rain (see {ref}`metri-thermoviscousmetric`). Before time discretization it conserves energy, total
water and, on LP, momentum to round-off, and never decreases the entropy, for any viscosities and diffusivities $\ge 0$ and any slopes and couplings. It works
with the families `Q`, `P-` and `P+` and, on CF and LP, needs `order` $\ge 2$ (`P+`: $\ge 3$). Viscosities and diffusivities have the unit $cL$.

List it in its own `LieSplit` stage, before `positivitylimiter` where that is used:
`termlist: [[model], [thermoviscousmetric], [positivitylimiter], [threewaymetric]]` (an example is
`tests/mtswe-lp-thermoviscous.cfg`); on H1 after `dg1limiter`:
`[[model], [hyperviscosity], [dg1limiter], [thermoviscousmetric], [positivitylimiter], [threewaymetric]]`. The stage is explicit, so its step is limited by
$\Delta t_\mathrm{sub}\,\lambda_\max \le \beta_R$ with $\beta_R$ the real-axis limit of the method (2.51 for `SSPRK33`) and
$\lambda_\max = \max(c_\nu \nu + c_\lambda \lambda,\; c_\kappa \kappa,\; c_D \max(D_v, D_c, D_r))/\Delta x^2$:

| Model | Order | $c_\nu$ | $c_\lambda$ | $c_\kappa$ | $c_D$ |
| --- | --- | --- | --- | --- | --- |
| LP | 2 / 3 | 180 / 655 | 72 / 288 | 120 / 437 | 120 / 437 |
| CF | 2 / 3 | 274 / 875 | 120 / 341 | 120 / 437 | 120 / 437 |
| H1, `lump_mass: true` | 2 / 3 | 72 / 223 | 26.1 / 90 | 48 / 149 | 120 / 264 |
| H1, `lump_mass: false` | 2 / 3 | 450 / 1186 | 150 / 397 | 300 / 791 | 120 / 264 |
| LP, `P-` (`P+`: order 3 / 4) | 2 / 3 | 365 / 1309 | 173 / 655 | 202 / 755 | 202 / 755 |
| CF, `P-` | 2 / 3 | 539 / 1507 | 129 / 338 | 202 / 755 | 202 / 755 |
| CF, `P+` | 3 / 4 | 540 / 1508 | 169 / 423 | 202 / 755 | 202 / 755 |
| H1, `P-` and `P+` | 2 / 3 | 242 / 681 | 120 / 341 | 158 / 401 | 202 / 415 |

On triangles $\Delta x$ is the leg of a right isosceles triangle of the area of the smallest cell, which is the spacing of a square mesh cut
along one diagonal.

No-slip walls raise $c_\nu$ on H1 to 98.5 / 348 with `lump_mass` and to 290 / 825 on triangles, by up to 4 % on LP and not on CF.

On the icosahedral sphere the constants hold too. On the cubed sphere they are multiplied by the factors below ($\Delta x$ in units of the radius), because of the curved cells
on coarse meshes and of the skewed cells at the corners of the cube on all.

| Model | $c_\nu$ | $c_\lambda$ | $c_\kappa$ | $c_D$ |
|---|---|---|---|---|
| CF | $1.02 + \Delta x^2$ (flat cells: $1.02 + 4\Delta x^2$) | 1.05 | $1.05 + 0.15\Delta x^2$ | $1.05 + 0.15\Delta x^2$ |
| LP | 1.2 | 1.3 | $1.05 + 0.15\Delta x^2$ | $1.05 + 0.15\Delta x^2$ |
| H1, `lump_mass` | $\max(1.35, 1.2 + 1.5\Delta x)$ | as $c_\nu$ | as $c_\nu$ | $1.05 + 0.15\Delta x^2$ |
| H1 | 1.15 | 1.25 | $1.05 + 0.6\Delta x^2$ | $1.05 + 0.15\Delta x^2$ |

So on H1 lumping allows a viscous step five to six times larger. The setup log reports the ratio, and a step beyond the limit warns with the substeps needed.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `nu` or `Re` | float | `0` | Shear viscosity $\nu$, or the Reynolds number $\mathrm{Re} = \mathrm{Fr}\,\ell_*/\nu$ (for initial conditions with a velocity scale). |
| `lam` | float | $2\nu$ | Bulk viscosity $\lambda$. By default it follows $\nu$, also while $\nu$ is optimized (an isotropic three-dimensional parent). |
| `kappa` or `Pr` | float | `0` | Diffusivity $\kappa$ of buoyancy, or $\mathrm{Pr} = \nu/\kappa$. Conduction acts on the temperature $\varpi/\eta_\theta$, which contains the depth, so it moves a lake at rest over topography. |
| `D_v` or `Sc` | float | `0` | Diffusivity of vapour, or $\mathrm{Sc} = \nu/D_v$ (`mtswe`). `Pr` and `Sc` are relative to $\nu$, so they raise when `nu` is an optimized coefficient; give `kappa` and `D_v` then. |
| `D_c`, `D_r` | float | `0` | Neutral diffusion of cloud and rain (`mtswe`). |
| `s_v_theta`, `s_c_theta`, `s_r_theta` | float | `0` | Slopes (any real number, unit $q_0$ per unit of $\theta$; `mtswe`): the heat flux of conduction carries vapour, cloud or rain in this ratio. By symmetry the vapour gradient then also drives heat. They act through `kappa`. |
| `s_c_v`, `s_r_v` | float | `0` | The vapour flux of diffusion carries cloud or rain in this ratio. They act through `D_v`. |
| `o_v_theta`, `o_c_theta`, `o_r_theta`, `o_c_v`, `o_r_v` | float | `0` | The rotation-odd partner of each slope: the same flux, turned by a right angle. In two dimensions with rotation only. Odd transport is proportional to the Coriolis parameter; give the values at the Coriolis parameter of the run. |
| `a_cv`, `a_rv`, `a_cr` | float | `0` | Reactions driven by the viscous pressure (unit $q_0/(cL)$): cloud to vapour, rain to vapour, cloud to rain. The rate per unit of convergence is $a\lambda$, so a negative `a_cv` makes convergence condense. They act through `lam`. |
| `C_s` | float | `0` | Smagorinsky constant: adds the eddy viscosity $\nu_t = (C_s\Delta)^2 S$ to $\nu$, see below. Typical values are 0.1 to 0.2. |
| `Pr_t`, `Sc_t` | float | none | Turbulent Prandtl and Schmidt numbers: add $\nu_t/\mathrm{Pr}_t$ to $\kappa$, and $\nu_t/\mathrm{Sc}_t$ to $D_v$, $D_c$ and $D_r$ (`mtswe`). Without them $\nu_t$ acts on the velocity only. |
| `velocity` | string | `F`, on surfaces `U` | CF (and H1 on spheres): what the stress is made from. `F`: $F/h$ with the projected mass flux $F$, so a uniform flow over varying depth has a little friction. `U`: the velocity $v$ itself, which has none, for one more solve per stage. On surfaces only `U` is available ({ref}`metri-viscosity-surfaces`). LP reads its velocity $u$ and needs no choice. |
| `walls` | string | `free-slip` | At walls (`essential` faces without normal flow): `free-slip`, no viscous stress; `no-slip`, the velocity along the wall is 0 as well, imposed weakly. The friction becomes heat. |
| `coupling_scale` | float | `0.01` | $q_s$ ($q_0$) of the factors $q/(q + q_s)$ that switch a cross effect off with the water it moves. |
| `penalty` | float | `1` | Interior-penalty factor $C \ge 1$. Larger values only reduce the stable time step. |
| `treat_as_coeffs` | bool | `false` | The nonzero coefficients (or the list `coeffs`) are model coefficients. Viscosities, diffusivities and `C_s` have the bounds $[0, \infty)$, `Pr_t` and `Sc_t` $[0.05, \infty)$, slopes and couplings none. |
| `coeffs` | list | the nonzero ones | The optimizable subset of the coefficients above; it may contain coefficients that are 0 (not `Pr_t`, `Sc_t`; and $\nu_t \propto C_s^2$ has no gradient at `C_s: 0`). |

**Water at sharp edges.** Diffusion takes the edge of a cloud or of moist air below zero: about 1.5 % of the jump in cell means and 12 % at single
points at order 2, and 3 % and 18 % on H1 at order 3. A limiter of the state in its own `Euler` entry after this stage repairs it: `positivitylimiter` for cloud, rain and the vapour of
buoyancy form, `ratiolimiter` for the vapour of entropy form. With one `Euler` step for this stage, the cell means then stay non-negative
as well (measured on LP and H1 at orders 2 and 3 and on CF at order 2, up to 0.8 of the stability limit); `SSPRK33` leaves up to 0.5 %. For entropy form:

```yaml
model:
  forcing_terms: [ratiolimiter, positivitylimiter]
timestepping:
  termlist: [[model], [thermoviscousmetric], [ratiolimiter], [positivitylimiter], [threewaymetric]]
  timestepper_list: [SSPKG64, Euler, Euler, Euler, SSPRK33]
  subcycle_list: [1, 1, 1, 1, 2]
```

The setup log says when a limiter is missing. `Euler` is stable up to $\beta_R = 2$ and of first order, like the splitting; where no water diffuses, `SSPRK33`
keeps the energy more accurately.

**What conduction does.** The heat flux follows the gradient of the temperature $T = \varpi/\eta_\theta$, which grows with the depth, not that of the
buoyancy:

- a layer at rest with uniform buoyancy over topography, or a balanced vortex, is not in conductive equilibrium. Conduction moves buoyancy
  from deep to shallow places, until $T$ is uniform. In numbers: a relative change of $\varpi$ drives the same flux as a relative change of
  the buoyancy that is $\alpha$ (20) times smaller;
- plain diffusion of the buoyancy, $-\kappa h\nabla\theta$, is not available: its entropy production has no sign;
- the heat of the viscous friction raises the buoyancy, which lowers the saturation mixing ratio. The effect is of relative order
  $\nu t/\ell^2$ and visible in long viscous runs only.

With $\kappa = 0$ a layer at rest over topography stays at rest.

**Eddy viscosity.** $\nu_t = (C_s\Delta)^2 S$ grows with the deformation rate of the flow, $S^2 = (\partial_x u - \partial_y v)^2 + (\partial_y u + \partial_x v)^2$
($S = \lvert\partial_x u\rvert$ in one dimension), so it acts where the flow is sheared and is small in smooth regions.
$\Delta$ is the spacing of the nodes, $\sqrt{\text{cell area}}$ over the order, as for `hyperviscosity`.

- It adds to `nu`, and the bulk viscosity follows the sum when `lam` is not given. With `lam` given, the bulk viscosity has no eddy part.
- Energy, water and the second law hold as before: the coefficients of the bracket may depend on the state.
- $S$ is taken inside the cells; the jumps of the velocity between cells do not add to it.
- The time-step check uses $\nu_t$ at the strain rate $\mathrm{Fr}/\ell_*$ of the initial flow. The statistic `eddy_viscosity_max` records the largest value
  of a run. For $C_s$ up to about 0.2 it limits the step only if $S\,\Delta t$ is of order one, which the advective limit excludes.
- **Instead of `hyperviscosity` on H1:** `C_s: 0.2` with `Pr_t: 1`, `Sc_t: 1` kept the full-length double vortex stable at the accuracy of `hyperviscosity`
  (50² and 100² cells, order 3), with the lost energy returned as heat. It leaves small ripples in the divergence, which a small constant `lam`
  (4e-5 on 50² cells) reduces. `C_s: 0.1` was too weak and `0.4` less accurate.
  `cfg/mtswe-h1-thermoviscous.cfg` is set up this way. Numbers: `spikes/thermoviscous_metric/README.md`.

**Cross effects.** The viscosities and diffusivities are what remains without coupling: a slope also adds to the coefficient of the
species it moves, so with `s_v_theta` vapour diffuses faster than `D_v`. The setup log prints the full matrices and the reaction rates
per unit of convergence. Cross effects raise the largest eigenvalue: the time-step check then uses the largest eigenvalue of the
full matrix, and with `a_*` the sum of the viscous and diffusive parts. A coupling whose viscosity or diffusivity is 0 does nothing; this
gives a warning, and an error when the coupling is optimized.

**Learned coefficients.** `networks.transport` makes coefficients functions of the state, from one network with an output per coefficient
(see {ref}`metri-learned-transport`). It multiplies viscosities and diffusivities by a positive factor and adds to slopes and couplings,
so energy, water and the second law hold for any weights. The weights are trained with the coefficients ({doc}`workflows`: the
learned block is `thermoviscousmetric`). It works with the families `Q`, `P-` and `P+`. Needs Firedrake main with JAX
({doc}`../install_firedrake_main`).

| `networks.transport` key | Type | Default | Description |
| --- | --- | --- | --- |
| `outputs` | list | every coefficient that is on | The coefficients to learn, any of those above. Viscosities, diffusivities, `C_s`, `Pr_t` and `Sc_t` need a positive value in the block, slopes and couplings may start at 0. Without `lam` in the list the bulk viscosity follows $\nu$ as before. |
| `mode` | string | `residual` | `residual`: the factor is $\exp(\mathrm{NN}_\theta)$, limited by `max_factor`, and the last layer starts at zero, so the bracket starts at the scalar coefficients. `rates`: the factor is $\mathrm{softplus}(\mathrm{NN}_\theta)$. |
| `max_factor` | float | `10` | $r > 1$: in residual mode the factors stay between $1/r$ and $r$ (`C_s` enters squared). An optimizer's trial steps can otherwise raise a viscosity beyond the stability limit of the explicit step, and the run breaks off. The model warns when the time step is not stable for $r$ times the scalar values, and names an $r$ that is. Learned slopes and couplings are not limited, and the check uses their scalar values; if they grow in training and a run breaks off, use more substeps or `weight_decay`. |
| `strain_features` | bool | `false` | The invariants $\ln(1 + \lvert D\rvert^2)$ and $\ln(1 + (\nabla\cdot u)^2)$ of the strain rate are inputs too (needs viscosity). |
| `hidden`, `activation`, `seed`, `weights_file` | | | As for `threewaymetric.networks.mobility`. |

The statistic `entropy_production` is the total over all metric
brackets; with more than one process, `entropy_production_shear`, `_bulk`, `_heat`, `_water` and `_phase_change` record
the parts, each $\ge 0$. With viscosity in buoyancy form `dSdS_min` is the smallest value of the projected $\eta_\theta$: if it becomes negative, the
buoyancy is so badly under-resolved that the viscous stress has the wrong sign there.

(cfg-hyperthermoviscousmetric)=
## `hyperthermoviscousmetric`

The metric bracket of `model.metric_bracket: hyperthermoviscousmetric`: fourth-order viscosity and heat conduction that remove noise at the scale of the mesh, as
{ref}`cfg-hyperviscosity` does, and return the energy they take as heat ({ref}`metri-hyperthermoviscousmetric`). Diffusion of water, the cross effects of heat and water, and a smoothing of the free surface are
options. It works on CF, LP and H1, in buoyancy and entropy form, on the
families `Q`, `P-` and `P+`, for `order` 2 or more on CF and LP (3 with `P+`), on flat meshes and on spheres. Give it a `LieSplit` stage of its own:

```yaml
model:
  metric_bracket: hyperthermoviscousmetric     # or in a list with threewaymetric and others
hyperthermoviscousmetric:
  c_nu4: 0.0178
  c_kappa4: 0.0178
timestepping:
  termlist: [[model], [hyperthermoviscousmetric]]
  timestepper_list: [RK4, SSPRK33]
  subcycle_list: [2, 1]
```

The coefficients are $\nu_4 = c_\nu \Delta^s$, $\kappa_4 = c_\kappa \Delta^s$ and so on with the node spacing $\Delta = \max(\Delta x, \Delta y)/r$ in units of the domain length (on a sphere of its radius, and with
the largest cell), the same as for `hyperviscosity`, so `c0` and `s` can be taken over.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `c_nu4` | float | `0` | Strength $c_\nu \ge 0$ of the hyperviscosity. |
| `c_kappa4` | float | `0` | Strength $c_\kappa \ge 0$ of the conduction; $\kappa_4$ is the hyperdiffusivity of buoyancy. It acts on the temperature, which contains the depth, so it moves a lake with uniform buoyancy over topography ({ref}`metri-thermoviscousmetric`). The viscosity does not. |
| `c_Dh4` | float | `0` | Strength of the depth smoothing, $\partial_t h = -D_4\Delta^2(h + b)$: a mass flux that carries momentum, buoyancy, water and tracers with it and leaves a lake at rest alone. |
| `c_Dv4` | float | `0` | Strength of the diffusion of vapour (`mtswe`). |
| `c_Dc4`, `c_Dr4` | float | `0` | Strengths of the diffusion of cloud and rain (`mtswe`), which has no effect on energy and entropy. |
| `s4_v_theta`, `s4_c_theta`, `s4_r_theta`, `s4_c_v`, `s4_r_v` | float | `0` | Cross effects (`mtswe`): `s4_a_b` lets the water $a$ be carried by the flux of channel $b$, heat or vapour, as the slopes `s_a_b` of `thermoviscousmetric`. Any sign. They act only with `c_kappa4` or `c_Dv4`. |
| `coupling_scale` | float | `0.01` | $q_s$ of the factors $q/(q + q_s)$ that switch the cross effects off with the water. |
| `divergence` | float | `0` | $\beta \ge 0$: divergent flow is damped $(1 + \beta)^2$ times as strongly as rotational flow. |
| `velocity` | string | `F` on flat meshes, `U` on surfaces | What the viscosity acts on, as for `thermoviscousmetric`: the derivative $F/h$ of the energy, or the velocity itself (`U`, CF), at the cost of one more solve. |
| `exponent` | float | `3.2` | $s \ge 0$. With 3 the damping rate at the scale of the mesh is proportional to $c/\Delta$. |
| `penalty` | float | `1` | $C \ge 1$ of the interior-penalty terms of discontinuous variables. |
| `treat_as_coeffs` | bool | `false` | `true` makes the coefficients in `coeffs` optimizable. |
| `coeffs` | list | the nonzero ones without `exponent` | Which, from the strengths, the slopes, `divergence` (bounds $[0, \infty)$, none for the slopes) and `exponent` ($[2, 4]$). On one mesh a strength and the exponent have the same effect, so optimize the exponent only with data from several meshes, or with fixed strengths. |
| `networks.transport` | mapping | `null` | Coefficients that depend on the state, from a network (Firedrake main with JAX): the keys of `thermoviscousmetric.networks.transport` ({ref}`cfg-thermoviscousmetric`), with `outputs` from the strengths and slopes and without `strain_features`. Energy and the second law hold for any weights. The learned block in {doc}`workflows` is `hyperthermoviscousmetric`. |

**Time step.** The stage is explicit, and its largest eigenvalue grows like $c\,\Delta^s/\Delta x^4$. The model warns when the step is too large and names the substeps that the
stage needs; the setup log has the numbers. For `dt` = 6.86e-3 on 50 × 50 cells and the strengths above `SSPRK33` needs one step on H1 at order 3 with
`lump_mass`, two on LP and four on CF at order 2. Vapour on H1 needs more than the other variables there, three steps for the same strength, because DG1 has a larger eigenvalue
than the lumped continuous spaces. On spheres the rule is that of flat meshes with the factors of `thermoviscousmetric`, squared.

**Water** can fall below zero next to sharp edges, which fourth-order diffusion does not prevent ({ref}`metri-hyperthermoviscousmetric`). An `Euler` entry of `positivitylimiter` (and `ratiolimiter` in entropy form) after the
stage removes undershoots inside the cells; the setup log says when it is missing.

The statistics are `entropy_production` and its parts `entropy_production_hyperviscosity`, `_hyperconduction`, `_hyperdiffusion` and `_depth_smoothing`, and `dSdS_min` in buoyancy form: where it is
negative the buoyancy is badly under-resolved, and the viscous heating counts as an entropy loss there.

(cfg-wavespeedmetric)=
## `wavespeedmetric`

The metric bracket of `model.metric_bracket: wavespeedmetric`: the penalties of an upwind flux for gravity waves on the facets of LP, with the energy they take from the
jumps returned as heat ({ref}`metri-wavespeedmetric`). Without it the gravity waves of LP are one order less accurate than those of CF at order 2. The block is optional.

It acts at the speed of the waves, so advance it with the dynamics: every method other than `LieSplit` does, and with `LieSplit` list it in the model's stage,
`termlist: [[model, wavespeedmetric], ...]`. **The largest stable time step is about half of that without it.** With `dt_type: cfl` and `SSPKG64` use `cfl_const` up to about 0.5 at order 2. The
model warns when the step is too large.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `alpha_depth` | float | `1` | Weight $\alpha_h \ge 0$ of the mass flux that the jump of the pressure drives; 1 is the upwind flux. |
| `alpha_velocity` | float | `1` | Weight $\alpha_u \ge 0$ of the pressure that the jump of the normal velocity causes. |

Smaller weights allow larger steps, but the full order needs both. The statistic `entropy_production` (`entropy_production_waves` next to other brackets) records the heating.

(cfg-depthdamping)=
## `depthdamping`

The metric bracket of `model.metric_bracket: depthdamping`: damps grid-scale gravity waves of CF in 2D without touching the transport of the potential vorticity, and returns their energy
as heat ({ref}`metri-depthdamping`). It is meant for runs with bores: those with a common mass flux ({ref}`metri-pv-stabilization`), whose depth nothing else damps, and the stabilized q variant
({ref}`metri-which-options`). It needs the buoyancy form. The block is optional.

It acts at the speed of the waves, so advance it with the dynamics: every method other than `LieSplit` does, and with `LieSplit` list it in the model's stage,
`termlist: [[model, depthdamping], ...]`. The model warns when the step is too large for the damping alone.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `form` | string | `divergence` | `divergence`: a force against the unresolved divergence of the mass flux (order 2 or higher; any CF options). `massflux`: an anticipated mass flux in all equations, which needs `upwind_v: false`, `density_velocity: F` and `variance_form: true`, and more solves per stage. |
| `c_d` | float | `0.1` | The constant $c_d > 0$ of the time scale $\tau = c_d\,\Delta/(k c)$, with the cell size $\Delta$, the wave speed $c = \sqrt{S}$ and $k$ the degree of the densities plus 1. |
| `heat` | bool | `true` | Return the energy as buoyancy. With `false` the total buoyancy is conserved and the energy decreases. |

With `form: divergence` and heat the statistic `entropy_production` (`entropy_production_waves` next to other brackets) records the heating.

(cfg-threewayphysics)=
## `threewayphysics`

Needed when `model.forcing_terms` contains `threewayphysics`: the moist physics of `mtswe` (vapour, cloud and
rain), as the fast-relaxation limit of the metriplectic phase change. Each physics step

1. adjusts to saturation by `newton_iterations` Newton steps of the energy-conserving projection: condensation
   or evaporation heats by $L/B_S$ with the discrete $B_S$ (the projected derivative on CF/LP, $h/2 + b$ on H1), so
   the moist energy $\int B_S S - L Q_v$ and water are conserved to round-off; evaporation stops when the cloud is
   gone;
2. converts cloud to rain at the rate $k_r (q_c - q_p)_+$ (capped by the cloud left).

In entropy form the `Eta` source is the entropy change of the same step. The increments are turned into rates over
`timestepping.dt`, so integrate the term with `Euler` and one subcycle in its own `LieSplit` stage. Unknown
keys are rejected; the former keys `L`, `gamma_r` and `qprecip` stop with their replacement.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `newton_iterations` | int | `1` | Newton steps per physics step (any integer ≥ 1). 1 has the structure of the former physics; 3 reaches the exact projection to about 1e-14 $q_\mathrm{sat}$ for supersaturations up to 10 %. |
| `k_r` | float | *required* | Autoconversion rate ($c/L$). The former `gamma_r` per step converts as $k_r$ = `gamma_r`/`dt` (0.146 for 0.001 at `dt` = 6.86e-3). |
| `q_p` | float | *required* | Cloud-water threshold of autoconversion, in $q_0$ (the former `qprecip`). |
| `r_c`, `r_e` | float | `1` | Fractions of the saturation adjustment made per step when condensing and when evaporating, in [0, 1]. With 1 the physics is the fast limit; smaller values imitate a finite rate, for example $1 - e^{-\Delta t/(\gamma\tau)}$ for the relaxation time $\tau$ = 1/`k_cv` of `threewaymetric` ({ref}`moist-threewayphysics`). They depend on the time step. |
| `treat_as_coeffs` | bool | `false` | `true` makes `k_r` and `q_p` model coefficients (bounds $[0, \infty)$); the values above are then their initial values. |
| `coeffs` | list | `[k_r, q_p]` | The coefficients to optimize, from `k_r`, `q_p`, `r_c` and `r_e` (the last two bounded to [0, 1]). |
| `quadrature_degree` | int | $2r+2$ | Quadrature degree shared by all physics source terms, so water and the moist energy are conserved. Ignored with `lump_mass: true`. |

(cfg-neuralthreewayphysics)=
## `neuralthreewayphysics`

Needed when `model.forcing_terms` contains `neuralthreewayphysics`: the moist physics of
{ref}`cfg-threewayphysics` with learned condensation, evaporation and autoconversion rates (see
{ref}`metri-learned-physics`). List it in place of `threewayphysics` (also in `timestepping.termlist`). It works in
both thermodynamic forms on CF/LP (in entropy form the `Eta` source is the entropy change of the step, as in
`threewayphysics`) and on H1. Learned components need Firedrake main with JAX ({doc}`../install_firedrake_main`).
Unknown keys are rejected.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `mode` | string | `residual` | `residual`: the analytic rates of one `threewayphysics` Newton step times $\exp(\mathrm{NN}_\theta)$, starting exactly at `threewayphysics` with `newton_iterations: 1`. `rates`: the network gives the rates, `rate_scale` $\cdot$ softplus. |
| `k_r`, `q_p` | float | *required* (`residual`) | As in `threewayphysics`; not used in `rates` mode. The latent energy is `thermodynamics.L`. |
| `treat_as_coeffs` | bool | `true` | `k_r` and `q_p` (`residual` mode) are model coefficients. The network weights are always trainable parameters. |
| `hidden` | list of ints | `[32, 32]` | Hidden-layer widths. |
| `activation` | string | `tanh` | Activation (`tanh`, `softplus`, `swish`, `sigmoid`). |
| `seed` | int | `0` | Seed of the weight initialization. |
| `weights_file` | string | none | `.npz` weights saved by `save_params` (or the term's `save_weights`); must match the network configuration. |
| `features` | string | `plain` | The network's inputs: `plain`, or `scaled`, with the supersaturation $q_v - q_\text{sat}$ in place of $q_v$ and every input divided by its typical size ({ref}`nn-rate-architectures`). Use `scaled` for new networks in `rates` mode. A weights file loads only into a network with the same features. |
| `rate_scale` | float | $q_0/\Delta t$ | Scale of the learned rates in `rates` mode. The default is the largest rate the caps allow, usually far above the actual rates; set it to their size (about 0.1 for the shallow-water test cases). |
| `quadrature_degree` | int | $2r+2$ | Quadrature degree of all physics sources. Ignored with `lump_mass: true` (the GLL rule is used). |

(cfg-blackboxphysics)=
## `blackboxphysics`

Needed when `model.forcing_terms` contains `blackboxphysics`: moist physics whose sources of `S`, `Qv`, `Qc` and `Qr` are
four free outputs of a network ({ref}`metri-black-box`). **It conserves neither water nor energy**, and nothing keeps the
water variables nonnegative. It exists to be compared with the learned physics that has this structure built in. List it in
place of `threewayphysics` (also in `timestepping.termlist`). It works on H1, CF and LP in buoyancy form and needs Firedrake
main with JAX ({doc}`../install_firedrake_main`). Unknown keys are rejected.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `hidden` | list of ints | `[32, 32]` | Hidden-layer widths. |
| `activation` | string | `tanh` | Activation (`tanh`, `softplus`, `swish`, `sigmoid`). |
| `seed` | int | `0` | Seed of the weight initialization. The last layer starts at zero, so an untrained black box does nothing. |
| `weights_file` | string | none | `.npz` weights; must match the network configuration. |
| `features` | string | `scaled` | The network's inputs, as in {ref}`cfg-neuralthreewayphysics`. |
| `rate_scale` | float | `0.1` | Scale of the water sources per unit mass. |
| `heating_scale` | float | `0.02` | Scale of the buoyancy source relative to `rate_scale`. The default is $L/B_S$ at rest for $L = 0.01$. |
| `quadrature_degree` | int | $2r+2$ | Quadrature degree of the sources. Ignored with `lump_mass: true`. |

(cfg-neural-hamiltonian)=
## `neural_hamiltonian`

Needed when `model.hamiltonian` is `tswe-nn` or `mtswe-nn` (a learned potential or internal energy, see
{ref}`metri-learned-hamiltonians`). Learned components need Firedrake main with JAX
({doc}`../install_firedrake_main`); other installs raise `IncompatibleFiredrakeError` when the model is
built. Unknown keys are rejected: the network only sees $h$ and $S$ (and $b$ for `potential`) in buoyancy form,
and the specific entropy and vapour (and $h$, $b$ for `potential`) in entropy form; never the velocity.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `energy_part` | string | `internal` (buoyancy form), `equation_of_state` (entropy form) | Buoyancy form (CF, LP, H1): `internal` learns $\tfrac12 hS$ (keeps $S b$ analytic); `potential` learns $\tfrac12 hS + S b$, with $b$ as an input. Entropy form (`model.thermo_variable: entropy`, CF and LP): `equation_of_state` learns the buoyancy $\vartheta(\eta, q_v)$ in $\varpi h \vartheta$ (Ripa's structure kept; `icnn` is convex in $\eta$); `potential` learns the whole $\varpi h\vartheta(h, \eta, q_v; b)$. `internal` is rejected in entropy form and `equation_of_state` in buoyancy form. See {ref}`metri-learned-entropy`. |
| `architecture` | string | `residual` | `residual`: analytic term $+ \varepsilon\,\mathrm{NN}_\theta$, starting exactly at the analytic model. `mlp`: the whole learned term is an MLP. `icnn`: an input-convex network, convex in $(h, S)$. |
| `hidden` | list of ints | `[32, 32]` | Hidden-layer widths. |
| `activation` | string | `tanh` | MLP activation (`tanh`, `softplus`, `swish`, `sigmoid`); the ICNN uses softplus. |
| `seed` | int | `0` | Seed of the weight initialization. |
| `residual_scale` | float | `0.01` | $\varepsilon$ of the residual architecture. |
| `treat_as_coeffs` | bool | `true` | With `residual`, `residual_scale` is a model coefficient (the value above is its initial value). The network weights are always trainable parameters. |
| `weights_file` | string | none | `.npz` weights saved by `save_params` (or the Hamiltonian's `save_weights`); must match the network configuration. |
| `quadrature_degree` | int | $2r+2$ | Degree of the quadrature points the network is evaluated at. Ignored with `lump_mass: true` (the GLL points are used). |
| `reference_depth`, `reference_buoyancy` | float | the initial condition's `H0`, `g` | Scales $H_0$, $g$ of the features ($h/H_0$, $S/(g h)$; the ICNN uses $S/(g H_0)$, $b/H_0$) and of the energy ($g H_0^2$). Needed when the initial condition does not define them. |
| `feature_scale` | float | `0.1` | Spread of the normalized features around their centres. |
| `reference_entropy` | float | $c\,g/\alpha$ (DIMSWE entropy), $c$ (ideal gas) | Entropy form: the scale $\eta_s$ of the entropy feature $\eta/\eta_s$. |
| `reference_moisture` | float | the initial condition's `q0` | Entropy form, moist: the scale of the vapour feature $q_v/q_0$. |

(cfg-elliptic)=
## `elliptic`

Configures the Hodge Laplacian problems ({doc}`../theory/hodge_laplacian`). All values are validated when
the model is built.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `form_degree` | int | *required* | Form degree $k$, $0 \le k \le n$. |
| `complex` | string | *required* (2D) | `grad-curl` or `curl-div`; ignored in 1D and 3D. |
| `boundary_conditions` | mapping | `{}` | One entry per bounded face, `essential` or `natural`. Faces: `left`/`right` ($x$), `bottom`/`top` ($y$), `back`/`front` ($z$); `inner`/`outer` on disks, annuli and balls; `bottom`/`top` on the cylinder surface. Every bounded face needs a type; periodic faces must not have one. |
| `boundary_data` | string | `exact` | `exact` (from the exact solution), `problem` (the problem's own boundary data) or `homogeneous` (zero). |
| `harmonic_forms` | string | `auto` | `auto` (Künneth rule on box meshes, computed numerically elsewhere), `none` or `numerical`. |
| `harmonic_constraint` | string | `lagrange` | `lagrange` (multipliers) or `nullspace` (PETSc nullspace). |
| `solver` | string | `elliptic-direct` | Direct: `elliptic-direct`, `elliptic-direct-singular`, `elliptic-minres`. Iterative: `riesz-amg`, `riesz-gmg` (needs `mesh.refinement_levels` ≥ 1), `riesz-pmg` (needs order ≥ 2), `schur-mass` (needs $k = n$). With `harmonic_constraint: lagrange` and harmonic forms, use `elliptic-direct` (or switch to `nullspace`). |
| `block_solvers` | mapping | `{}` | Iterative solvers: variant per space type. `H1`: `auto`, `hypre`, `gamg`, `lu`; `Hcurl`, `Hdiv`: `auto`, `lu`; `L2`: `auto`, `bjacobi`, `lu`. |
| `ksp_rtol`, `ksp_max_it` | float, int | `1e-10`, `2000` | Tolerance and iteration limit of the iterative solvers. |
| `solver_options` | mapping | `{}` | Extra PETSc options merged on top of the selected solver. |
| `quadrature_degree` | int | $2r+2$ | Quadrature degree of all forms. |
| `error_quadrature_degree` | int | $2r+4$ | Quadrature degree of the error norms. |
| `lagrange_regularization` | float | `1.0` | $\varepsilon > 0$ of the regularized preconditioner $a + \varepsilon(u, v)$. |
| `harmonic_method` | string | `eigen` | Numerical harmonic forms: `eigen` or `kernel`. |
| `harmonic_forms_count` | int | computed | Known number of harmonic forms (otherwise the Betti number is computed). |
| `harmonic_zero_tolerance` | float | `1e-8` | Relative threshold for zero eigenvalues, in $(0, 1)$. |
| `coefficients` | mapping | $\mu=\kappa=1$, $c=0$ | Variable coefficients, see below. |
| `eigen` | mapping | see below | Eigenproblem options (`elliptic-eigen` only). |

### `elliptic.coefficients`

The weighted problem is $\dd(\mu^{-1}\cod u)+\cod(\kappa\,\dd u)+c\,u=f$. Each of `mu`, `kappa`, `c` is an
optional mapping. `mu` does not exist for $k=0$, and `kappa` does not exist for $k=n$.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `kind` | string | `constant` | `constant` (from `value`), `problem` (an expression supplied by the problem data) or `field` (a Function in `space`). |
| `rank` | string | `scalar` | `scalar` or `tensor` (SPD, on vector-proxy forms). |
| `value` | number or matrix | `1.0` (`mu`, `kappa`), `0.0` (`c`) | Constant value, or a dim × dim list for tensors. $\mu,\kappa > 0$, $c \ge 0$. |
| `space` | string | `DG0` | Function space of `field` coefficients. |
| `init` | string | `value` | `field` initialization: `value` or `problem`. |
| `treat_as_coeff` | bool | `false` | Make it a model coefficient (optimization parameter); scalars only, not for `problem`. |
| `log_parametrization` | bool | `false` | Optimize $\theta$ with coefficient $e^\theta$ (stays positive). |
| `bounds` | list | none | Optimizer bounds in coefficient units. |
| `scaling` | float | `1.0` | Optimizer scaling factor. |

```yaml
elliptic:
 coefficients:
  kappa: {kind: constant, value: 1.0, treat_as_coeff: true, bounds: [0.1, 10.0]}
  mu: {kind: field, space: DG0, init: problem, treat_as_coeff: true, log_parametrization: true}
```

### `elliptic.eigen`

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `nev` | int | `20` | Number of eigenpairs to report. |
| `ncv` | int | automatic | Krylov subspace size. |
| `target` | float | `-1.0` | Shift-and-invert target (just below the non-negative spectrum, so zero eigenvalues are found too). |
| `tolerance` | float | `1e-10` | SLEPc convergence tolerance. |
| `max_it` | int | SLEPc default | SLEPc iteration limit. |
| `deflate_harmonic` | bool | `false` | Deflate the known harmonic forms instead of computing them. |
| `zero_tolerance` | float | `1e-6` | $\lvert\lambda\rvert$ below this counts as zero. |
| `bc_shift` | float | `1e8` | Eigenvalue given to essential-BC rows when the problem is not restricted to the free dofs. |
| `inner_solver` | string | `direct` | `direct` or `iterative` solve inside shift-and-invert. |
| `inner_rtol`, `inner_max_it` | float, int | `1e-12`, `1000` | Tolerance and iteration limit of the iterative inner solve. |

(cfg-elliptic-problem)=
## `elliptic-problem`

The problem data (exact solution, source and boundary data) and the box size of elliptic models. The whole
block is optional.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `name` | string | `sine` | See the table below. |
| `Lx`, `Ly`, `Lz` | float | `1.0` | Box lengths. |
| `xc`, `yc`, `zc` | float | half the length | Box centre (used by bounded lines and rectangles). |

| `name` | Description | Extra keys |
| --- | --- | --- |
| `sine` | Manufactured trigonometric solution, valid for every dimension, form degree, complex and BC set. | `modes` (one per direction, default `[1, 1, 1]`) |
| `polynomial` | Low-degree polynomial solution for exactness tests on bounded meshes. | `degree` (`2`) |
| `incompatible-source` | `sine` with a harmonic component added to $f$, so the multiplier $p$ is non-zero. | `modes`, `amplitude` (`1.0`) |
| `variable-coefficient-sine` | `sine` with smooth, non-constant (anisotropic for tensors) coefficients, for `kind: problem`. | `modes` |
| `two-material-sine` | `sine` with a piecewise-constant coefficient: 1 on the left half, `contrast` on the right. | `modes`, `contrast` (`1000.0`) |
| `gaussian-source` | Gaussian bump source, homogeneous BCs, no exact solution. | `center` (domain centre), `width` (`0.1`) |
| `boundary-driven` | $f = 0$ with non-zero data on one face only; no exact solution. | `face` (`left`), `amplitude` (`1.0`) |
| `radial` | Manufactured solution for disks, annuli and balls. | `mode` (`2.0`) |
| `spherical-harmonic` | Exact solutions on a sphere. | `radius` (`mesh.radius`) |

(cfg-limitations)=
## Known limitations

These values are recognized by the code but do not currently work, or are ignored. The full list of known
problems, including ones not tied to a cfg key, is in {doc}`../known_bugs`.

- **Model types.** `model.type: maxwell` is not available: `cfg/maxwell.cfg` is not accepted by `get_model`.
  The `ce` Hamiltonian is not implemented by the CF and LP brackets. `model.type: advection` supports
  natural faces only, and no vector-valued forms (see {ref}`adv-output` and its limitations).
- **Initial conditions.** The 1D Riemann problems (`RP1`–`RP3`, `ModifiedSod`, `ToroTest3`, `ToroTest4`,
  `StationaryContact`, `SlowShock`, `PeakProblem`, `LeBlanc`, `StreamCollision`, `RCVCR`,
  `VaccumExpansionLeft`, `VaccumExpansionRight`) are compressible-Euler states and need the `ce`
  Hamiltonian.
- **Ignored keys.** `mesh.scale_center_meshfile_coords` has no effect yet. Some example cfgs contain keys
  that no code reads: `model.thermo`, `model.class`, `timestepping.avf_solver`,
  `timestepping.num_avf_quad`, `timestepping.kgrk2_name`.
