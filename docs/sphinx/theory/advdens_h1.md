# The H1 advected-density model

% Written from dimswe/dynamics.py (AdvDensCF_H1_Dynamics), dimswe/variables.py (AdvDensVariables_CF_H1),
% dimswe/hamiltonians.py, dimswe/dissipation.py, dimswe/transport_operators.py (DG1LimiterTransport) and
% dimswe/models.py (AdvDensH1Model). Keep in sync with them. Labels are prefixed with "h1-".

The `advdens-cf-h1` model type ({py:class}`~dimswe.models.AdvDensH1Model`) discretizes the curl form of the
(moist) thermal shallow water equations with **continuous** finite elements: the velocity and the active
densities are all in $H^1$ (CG). Together with hyperviscosity, the DG1 tracer transport and LieSplit time
integration, it mimics the spatial and temporal numerics of the HOMME dynamical core.

Unlike the {doc}`metriplectic models <metriplectic>`, it does not use bracket objects: the dynamics class
{py:class}`~dimswe.dynamics.AdvDensCF_H1_Dynamics` writes the curl-form equations directly, using the curl-form
thermal shallow water Hamiltonian ({py:class}`~dimswe.hamiltonians.ThermalShallowWater_Hamiltonian_CF`,
{ref}`metri-hamiltonians`). The formulation is two-dimensional; 1D and 3D raise `NotImplementedError`.

(h1-variables)=
## Variables and spaces

{py:class}`~dimswe.variables.AdvDensVariables_CF_H1` (with the shallow-water subclasses
`ThermalShallowWaterVariables_CF_H1` and `MoistThermalShallowWaterVariables_CF_H1`), for order $r$:

| Variable | Space | Role |
| --- | --- | --- |
| $v$ | vector $\mathrm{CG}_r$ | velocity |
| $h$, $S$ | $\mathrm{CG}_r$ | active densities: depth and depth-weighted buoyancy |
| `model.tracer_names` | $\mathrm{CG}_r$ | CG tracers, transported by the dynamics like $S$ (no momentum term) |
| $Q_v$, $Q_c$, $Q_r$ (moist), `model.dg_tracer_names` | spectral $\mathrm{DG}_1$ | DG tracers, transported by the `dg1limiter` term |

The DG tracers always use degree 1, independent of `spatial-discretization.order`. With
`spatial-discretization.lump_mass: true` (family `Q`), the integrals use Gauss–Lobatto–Legendre quadrature
at the CG nodes, so the CG mass matrices are diagonal, as in a spectral element method.

The CG tracers of `model.tracer_names` are transported by the dynamics themselves (the `model` term,
{eq}`h1-density`), while the DG tracers are transported by the `dg1limiter` forcing term. Each CG
tracer needs an entry in `spatial-discretization.use_split_form`.

(h1-equations)=
## Equations

The functional derivatives of the curl-form Hamiltonian, $F = hv$, $B_h = \tfrac12 v\cdot v + \tfrac12 S$
and $B_S = \tfrac12 h + b$, are **projected** into the CG spaces of $v$, $h$ and $S$, as on CF and LP, so they are the
derivatives of the discrete energy. $F$ and $B_h$ are auxiliary variables of `model` (`F`, `B_h`; diagonal solves with
`lump_mass`). $B_S$ needs no projection, since $h$ and $b$ are in the space of $S$. A learned energy adds two more, see
{ref}`h1-learned-hamiltonians`. With the same
sign convention as the other models, $\ip{\hat x}{\partial_t x} = -\mathrm{rhs}(x; \hat x)$, and with
$F^\perp = k\times F$, $\zeta = \curltwo v$ and Coriolis parameter $f$:

```{math}
:label: h1-momentum

\ip{\hat v}{\partial_t v} = -\ip{\hat v}{\frac{f + \zeta}{h}\,F^\perp}
\;-\; \sum_{a\in\{h, S\}} \ip{\hat v}{\frac{a}{h}\,\nabla B_a},
```

```{math}
:label: h1-density

\ip{\hat a}{\partial_t a} = \Big\langle \nabla\hat a,\, \frac{a}{h}\,F\Big\rangle, \qquad a \in \{h, S\} \cup \texttt{tracer\_names}.
```

{eq}`h1-density` is the weak form of $\partial_t a + \div(aF/h) = 0$. Since every field is continuous there are no facet
terms. For $a = h$ it is the continuity equation $\partial_t h + \div F = 0$.

**Conservation.** Both equations use one form, $T(u, a, b) = -\ip{\tfrac{a}{h}u}{\nabla b}$: the density equations have
$T(F, a, \hat a)$ and the momentum equation $-T(\hat v, a, B_a)$. So, before time discretization and for any quadrature
rule:

- the **energy** is conserved: with $\hat v = F$ and $\hat a = B_a$ the terms cancel, and $F\cdot F^\perp = 0$;
- the **total of every density** is conserved, since $T(F, a, 1) = 0$.

(h1-learned-hamiltonians)=
### Learned Hamiltonians

With `tswe-nn` or `mtswe-nn` ({ref}`cfg-neural-hamiltonian`, energy parts `internal` and `potential`) part of the
energy is a network $\varepsilon e_\theta(h, S[, b])$ evaluated at the quadrature points of a point space (measure
$\mathrm{d}x_P$). Its derivatives exist only there, so on H1 each $B_a$ ($a = h, S$) is split:

$$
B_a = B_a^\mathrm{analytic} + \mathrm{d}B_a, \qquad
\ip{q}{\mathrm{d}B_a} = \int \varepsilon\,\partial_a e_\theta\, q\,\mathrm{d}x_P \quad \text{for all } q \in \mathrm{CG}_r .
$$

$B_a^\mathrm{analytic}$ is computed as above (from the kinetic part, and the analytic potential parts the
architecture keeps), and the learned part $\mathrm{d}B_a$ is its CG projection, an auxiliary variable of `model`
(`dB_h`, `dB_S`; diagonal with `lump_mass`). For CG states, $\ip{q}{\mathrm{d}B_a}$ is exactly the derivative of the
discrete learned energy in the direction $q$, so the learned part enters with its exact discrete variational derivative
and the analytic part is discretized as before. The `residual` architecture at zero correction is the analytic H1 model
exactly. The moist physics (`threewayphysics`, `neuralthreewayphysics`, `threewaymetric`) heats with the learned
$B_S = B_S^\mathrm{analytic} + \mathrm{d}B_S$, which lies in the $S$ space, so its stages read `dB_S` and keep the moist
energy budget to round-off. Weights trained on CF or LP load on H1 (same network and features).

The passive CG tracers ($a$ in `model.tracer_names`) obey the same equation {eq}`h1-density` but are not in
the Hamiltonian, so they have no term in {eq}`h1-momentum`. Transporting them with the mass flux $F$ (rather
than with $v$) makes their equation the continuity equation times the mixing ratio $a/h$: if $a = c\,h$ with
a constant $c$, both the plain and the split form reduce to $c$ times those of $h$, so the `model` term keeps
$a = c\,h$ exactly. (The `hyperviscosity` term acts on $v$, $h$ and $S$ only, so its stage does not.)

(h1-split)=
### Split form

For each density, `spatial-discretization.use_split_form` selects between the form above and a split
form, which averages the conservative and the advective form of the transport. It uses the **discrete ratio** $s_a$, the projection
of $a/h$ into the CG space (with `lump_mass` its nodal values), instead of the pointwise one:

$$
T^{\mathrm{split}}(u, a, b) = \tfrac12\Big[\ip{b}{\div(s_a u)} - \ip{s_a u}{\nabla b}\Big], \qquad
\ip{\hat s}{s_a} = \ip{\hat s}{a/h} \quad \forall\hat s \in \mathrm{CG}_r .
$$

The split form replaces $T$ in both equations, so the energy is conserved for any quadrature. The totals are conserved because $s_a F$ is
a polynomial, for which the quadrature of $\int\div(s_a F)$ is exact (on affine cells also with `lump_mass`); with the pointwise ratio
it is not. For $a = h$, $s_h = 1$. The ratios are dependent auxiliary variables ({ref}`ts-dependent`), on spheres ordinary ones. See also {ref}`metri-split-form`.

(h1-walls)=
### Walls and open faces

A non-periodic box needs `essential` or `characteristic` in `model.boundary_conditions` for each of its faces; there are no natural faces. Essential faces prescribe the normal velocity of the initial
condition, $v\cdot n = g\cdot n$: a face where it vanishes at all times is a wall, any other one is open ({ref}`metri-boundaries`,
{py:class}`~dimswe.metriplectic_bcs.H1Boundary`). On either the component of $v$ normal to the face is imposed strongly on the CG field.

**Walls.** $v\cdot n = 0$. The same condition is imposed on $F$, so no equation needs a boundary term:
energy and mass are conserved as on periodic meshes. $F_v$ of
`thermoviscousmetric` gets the same condition. The velocity along the wall slips freely, unless
`thermoviscousmetric.walls` is `no-slip`. The DG1 water is transported by $v$, so none crosses a wall.

**Open faces.** $v\cdot n$ is the projection of $g\cdot n$ onto the CG traces, also when it depends on time ({ref}`time stepping <ts-open-faces>`). $F$ and $F_v$ are not constrained. The equations get the
boundary terms of CF and LP, with the data of the initial condition at the current time and the switches of `upwind_switch`:

- each density, CG or DG tracer: the flux $\oint \hat a\,\tilde a_b\, g\cdot n\,\dd s$ in the place of $\oint \hat a\,\tfrac{a}{h} F\cdot n\,\dd s$, with $\tilde a_b$ the interior value
  where the flow leaves and the data where it enters. The momentum equation has no such term, as its test functions have no normal component there;
- the velocity: $\zeta$ becomes $\zeta$ plus the jump from the upwinded boundary value to $v$ on the face, so that the tangential velocity of the data enters with the flow. Without this
  term the CG transport of the tangential velocity would have no inflow condition.

The totals then change by the reported `boundary_flux_<dens>` only, for the plain and the split form.

**Characteristic faces** let gravity waves out ({ref}`metri-boundaries`). No component of $v$ is constrained. The equations get the same boundary terms, with the normal velocity $u_b\cdot n$ of the two waves
that meet at the face in the place of $g\cdot n$, and the momentum equation gets the pressure term $\oint (p_b - p)/h\;\hat v\cdot n\,\dd s$.

The Laplacian $Q_v$ of `hyperviscosity` has no normal component on walls and on open faces. It is the second condition that a fourth-order term needs, and it suits data
whose normal velocity has a small Laplacian.

(h1-sphere)=
### Spheres

The model also runs on the cubed and the icosahedral sphere, with the initial conditions of {ref}`tswe-sphere`. The velocity then has three Cartesian
components. Tangential forces alone do not keep it tangential: every cell of a polynomial mesh has its own tangent plane, and the mass solve mixes the cells.

- **Space.** The velocity, $F$ and the other velocity-like fields are constrained to $v_i \cdot x_i = 0$ at every node $x_i$. With two orthonormal tangent
  vectors per node in the columns of a matrix $T$, every mass solve $M v = b$ becomes $v = T\,(T^\top M\, T)^{-1} T^\top b$, in the adjoint and second-order
  solves as well ({py:mod}`dimswe.tangency`). With `lump_mass` it is a division and a projection.
- **Forms.** Between the nodes such a field has a small normal part. So $v$, $F$ and the velocity test function enter as $P(x)\,v$ with
  $P = I - x x^\top/|x|^2$. $\nabla^\perp\cdot v$ and $F^\perp$ use the normal $k$ of the cell. Both arguments of $T(u, a, b)$ are replaced alike, so energy is conserved.
- **Totals.** The totals of all densities are conserved to round-off. In split form the quadrature of the divergence theorem is not exact in the curved
  cells, so the cell means are taken out of the split terms ({ref}`metri-split-curved`).
- **DG tracers.** The two cells of a facet have different normals. Both see the normal velocity $v\cdot(n^+ - n^-)/2$, so nothing is lost between them.
- **Mesh degree.** `mesh.degree` is the degree of the velocity by default. A lower one reduces the order of accuracy. With a higher one a solid-body
  rotation is not in the velocity space, and `hyperviscosity` damps it slightly.

`thermoviscousmetric` leaves solid-body rotation without friction, with the stress of $v$ itself ({ref}`metri-viscosity-cartesian`). When the initial velocity itself is optimized, the state, the gradient and the Hessian-vector products are
projected, so that it stays tangential.

(h1-forcing)=
## Forcing terms

The H1 model needs hyperviscosity for stability, and usually the DG1 tracer transport. Both are forcing
terms listed in `model.forcing_terms`, typically advanced in their own LieSplit stages.

**Hyperviscosity** ({py:class}`~dimswe.dissipation.Hyperviscosity`, `hyperviscosity`) acts on $v$, $h$ and
$S$. For each of them it adds an auxiliary variable $Q_q$ in the same CG space, a weak Laplacian,

$$
\ip{\hat Q}{Q_q} = -\ip{\nabla\hat Q}{\nabla q},
$$

and the biharmonic (fourth-order) term

$$
\ip{\hat q}{\partial_t q} \mathrel{+}= \ip{\nabla\hat q}{\nu\,\nabla Q_q}, \qquad \nu = c_0\,\delta^{s},
\quad \delta = \max(\Delta x, \Delta y)/r,
$$

which integrates by parts to $-\nu\,\Delta^2 q$ (dissipative). `hyperviscosity.c0` and `hyperviscosity.s`
set $c_0$ and $s$; with `treat_as_coeffs: true` they are optimizable model coefficients. `hyperviscosity.fields` selects the variables.

On a sphere each Cartesian component of a solid-body rotation is a spherical harmonic, so the form above would damp it at the rate $4\nu$. The velocity therefore
uses, in both steps, the trace-free part $D'$ of the strain rate $D$ of $P(x)\,v$ in the plane of the cell,

$$
a_\beta(v, \hat v) = \int 2\, D'(v) : D'(\hat v) + \beta\, (\div v)(\div \hat v)\,\dd x, \qquad
\ip{\hat Q}{Q_v} = -a_\beta(v, \hat Q), \quad \ip{\hat v}{\partial_t v} \mathrel{+}= \nu\, a_\beta(Q_v, \hat v).
$$

$D$ vanishes at every point for a rotation, so this is exact for any $\nu$, and the term exerts no torque on any flow. In the plane $a_0$ is the vector Laplacian; on the
sphere it adds twice the curvature to it, as in HOMME. $\beta$ is `hyperviscosity.divergence`. The spacing $\delta$ is that of the largest cell, from its area.

**What to smooth on a sphere.** Smoothing $h$ and $S$ slows a balanced rotation down, because its depth varies with latitude. So `hyperviscosity.fields` is `[v]`
there by default. Without any hyperviscosity the vorticity fills with grid-scale noise. With `[v]` the test cases run stably and $v$ and $h$ are as smooth as with all
three. But nothing then removes noise from a buoyancy $S/h$ that varies. In plain form it grows, and the range of $S/h$ with it. The **split form**
(`use_split_form: true`) keeps it bounded or slowly growing, so use it with `[v]`; a warning reminds of this. If the buoyancy must be as smooth as possible and the
slow loss of angular momentum does not matter, use `fields: [v, h, S]`. The runs are in `spikes/embedded_surfaces/README.md`.

**DG1 tracer transport** ({py:class}`~dimswe.transport_operators.DG1LimiterTransport`, `dg1limiter`)
transports every DG tracer $d$ with the velocity $v$ in upwinded DG form,

$$
\ip{\hat d}{\partial_t d} = -\sum_e\int_e \tilde d\,(\hat d^+ v^+\cdot n^+ + \hat d^- v^-\cdot n^-)\,\dd s
+ \int_\Omega \nabla\hat d\cdot d\,v\,\dd x,
$$

a weak form of $\partial_t d + \div(d\,v) = 0$, with the upwinded facet value $\tilde d$ of
{ref}`metri-transport` ($\alpha_s$ = `spatial-discretization.alpha_s`). The DG
tracers are limited by default: the term then transports $\Lambda(d)$ with the smooth local Lax–Friedrichs flux, and
the `positivitylimiter` step can limit the state after it ({doc}`positivity_limiter`). Unlimited tracers
(`positivity_limiter.densities: []`) keep the form above. A DG tracer with a `true` entry in `use_split_form` uses the
split form of {ref}`metri-split-form`.

**Moist physics** ({py:class}`~dimswe.physics.ThreeWayPhysics`, `threewayphysics`, moist model only)
exchanges water between $Q_v$, $Q_c$ and $Q_r$ and adds the matching source to $S$, heating by $L/B_S$ with the
pointwise $B_S = h/2 + b$. On H1, $h$, $b$ and $S$ are CG of one degree, so this $B_S$ lies in the $S$ space and
is the discrete energy derivative: one physics step conserves the moist energy $\int B_S S - L Q_v$ to
round-off, with or without `lump_mass`. All its source terms use one quadrature rule
(`threewayphysics.quadrature_degree`, default $2r + 2$, or the GLL rule with `lump_mass`), so that total water
and the moist energy are conserved. H1 is buoyancy form only (`model.thermo_variable: buoyancy`): the water
species keep their own DG1 transport.

**Metriplectic phase change** ({py:class}`~dimswe.metric_brackets.ThreeWayMetricPhysics`, `model.metric_bracket:
threewaymetric`) is the bracket of {ref}`metri-threewaymetric` as a forcing term in its own `LieSplit` stage
`[threewaymetric]`. It uses the pointwise $B_S = h/2 + b$, which is the discrete energy derivative on H1, and owns
the entropy derivatives $\mathtt{dSdS} = P(\eta_\theta)$ (CG, the $S$ space) and $\mathtt{dSdQv} = P(\eta_{q_v})$
(DG1, the $Q_v$ space) as aux variables. So, as on CF/LP, the energy is conserved to round-off (with or without
`lump_mass`), water too, and the entropy production is $\sum_\rho\int\Lambda_\rho A_\rho^2 \ge 0$; its tendencies
touch only $S$, $Q_v$, $Q_c$, $Q_r$. A learned mobility (`threewaymetric.networks.mobility`,
{ref}`metri-learned-mobility`) keeps all of this for any weights.

**Viscosity, conduction and diffusion** ({py:class}`~dimswe.metric_brackets.ThermoViscousMetricPhysics`,
`model.metric_bracket: thermoviscousmetric`) is the bracket of {ref}`metri-thermoviscousmetric` in the same way, in the
stage `[thermoviscousmetric]`. It shares `dSdS` and `dSdQv` with `threewaymetric` and adds the aux variable
$F_v = P(hv)$ (CG vector; on spheres `momentum_viscous` instead), so that the kinetic energy lost to viscosity returns as heat to round-off. Its tendencies
touch $v$, $S$, $Q_v$ and, with `D_c` and `D_r`, $Q_c$ and $Q_r$. Unlike `hyperviscosity`, which stabilizes the model
and is not part of the thermodynamics, it conserves energy and never decreases the entropy.

**Fourth-order viscosity and conduction** ({py:class}`~dimswe.hyperthermoviscous.HyperThermoViscousMetricPhysics`, `model.metric_bracket: hyperthermoviscousmetric`) is the
bracket of {ref}`metri-hyperthermoviscousmetric` in its own stage: a filter like `hyperviscosity`, with the same coefficients, that returns the energy it takes as heat. It shares $F_v$ and
the entropy's derivatives with `thermoviscousmetric`. Options are the diffusion of water, its cross effects with heat, and a smoothing of the free surface, which reads $B_h$ and `dSdh` as well. On spheres it
acts on $v$ itself.

**Learned moist physics** (`neuralthreewayphysics`) is `threewayphysics` with learned rates
(see {ref}`metri-learned-physics`); on H1 it uses the same pointwise $B_S$ and measure, so it conserves water and
the moist energy for any weights too.

(h1-time)=
## Time integration

`cfg/mtswe-h1.cfg` advances the dynamics, the hyperviscosity, the DG1 transport and the positivity limiter in four LieSplit
stages, with two RK4 substeps for the dynamics, one Euler step for the hyperviscosity, two SSPRK43 substeps for the
tracers and one Euler step for the limiter ({ref}`pl-units`):

```yaml
timestepping:
 method: LieSplit
 termlist: [[model,], [hyperviscosity,], [dg1limiter,], [positivitylimiter,]]
 timestepper_list: [RK4, Euler, SSPRK43, Euler]
 subcycle_list: [2, 1, 2, 1]
```

See {ref}`cfg-timestepping` for the options.

## Limitations

- The linearized dynamics (`linear_rhs`) are not implemented for the H1 dynamics, the hyperviscosity, the
  DG1 transport or the moist physics.
- The 3D diagnostics of the H1 model are not implemented.
