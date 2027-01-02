# Metriplectic models: CF and LP formulations

% Written from dimswe/variables.py, dimswe/hamiltonians.py, dimswe/poisson_brackets.py, dimswe/metric_brackets.py,
% dimswe/transport_operators.py and dimswe/dynamics.py (MetriplecticDynamics). Keep in sync with them.
% Labels are prefixed with "metri-" because Sphinx labels are global.

The `metriplectic` model type ({py:class}`~dimswe.models.MetriplecticModel`) builds the evolution equations
from the geometric-mechanics objects of a fluid model: a **variable set**, a **Hamiltonian**, one or more
**Poisson brackets**, and (eventually) **metric brackets** with an **entropy**, plus forcing terms that fall
outside that framework. Two Poisson brackets are implemented, selected by `model.poisson_bracket` (see
{doc}`../user_guide/configuration`):

- **LP** (`lp`): the Lie–Poisson bracket in the momentum $m$, discretized with $m$ in a DG vector space;
- **CF** (`cf`): the curl-form bracket in the velocity $v$, discretized with $v$ in $H(\mathrm{div})$.

This page first states both brackets at the continuous level for general advected quantities, in terms of
Lie derivatives and the diamond operator ({ref}`metri-continuous`). It then specializes them to advected
densities, the case the code implements ({ref}`metri-densities`), and describes the discretization
({ref}`metri-discrete`).

```{note}
Three metric brackets are implemented, selected by `model.metric_bracket` (a name or a list): the moist phase change
`threewaymetric` ({ref}`metri-threewaymetric`), and viscosity, conduction and diffusion, `thermoviscousmetric`
({ref}`metri-thermoviscousmetric`); their fourth-order counterpart, the filter `hyperthermoviscousmetric` ({ref}`metri-hyperthermoviscousmetric`); and the wave-speed penalties of LP, `wavespeedmetric` ({ref}`metri-wavespeedmetric`). All use the entropy {py:class}`~dimswe.entropies.MoistEntropy`, whose
thermodynamics is derived in {doc}`moist_thermodynamics`. Without them the models use {py:class}`~dimswe.entropies.EmptyEntropy` and are Hamiltonian dynamics plus forcing terms.
```

Both formulations work in 1D, 2D and 3D: the brackets and diagnostics are written with the differential-forms
operators for any dimension. The Coriolis term exists only in 2D, and the CF vorticity term only in 2D and 3D
(it is $(\hat v, i_F(\omega)/\rho)$ with the vorticity 2-form $\omega = dv$: $\zeta F^\perp$ in 2D,
$\omega\times F$ in 3D). The shallow-water variable sets take the dimension of the mesh; 1D models run with the
`gaussian` initial condition, while 3D models still lack an initial condition. On the extruded 3D boxes the
interior-facet measure is $dS_h + dS_v$.

(metri-continuous)=
## Continuous formulation: general advected quantities

(metri-lie)=
### Advected quantities, Lie derivative and diamond

A fluid is described by its momentum and a set of **advected quantities** $a$: differential forms of some
degree, possibly vector- or covector-valued (a density, a tracer, a magnetic field, …). An advected quantity
is carried by the flow of the velocity $u$:

$$
\partial_t a + \mathcal{L}_u a = 0,
$$

where $\mathcal{L}_u$ is the **Lie derivative** along $u$. Its dual is the **diamond operator**: for an
advected quantity $a$ and a quantity $b$ in the dual space (in practice $b = \delta H/\delta a$),
$b \diamond a$ is the momentum-like quantity (a one-form density) defined by

```{math}
:label: metri-diamond

\big\langle b \diamond a,\, w\big\rangle = -\big\langle b,\, \mathcal{L}_w a\big\rangle
\qquad \text{for every vector field } w .
```

The momentum $m$ is a one-form density. The coadjoint action of the vector fields on it is again a Lie
derivative, $\operatorname{ad}^*_u m = \mathcal{L}_u m$.

(metri-lp-continuous)=
### The Lie–Poisson bracket

For the state $(m, a_1, a_2, \dots)$ and functionals $\mathcal{A}$, $\mathcal{B}$, the Lie–Poisson bracket of a
fluid with advected quantities, with the Coriolis parameter $f$ and the total density $\rho$ (2D,
$w^\perp = k\times w$), is

```{math}
:label: metri-lp-bracket

\{\mathcal{A}, \mathcal{B}\} =
- \Big\langle \frac{\delta\mathcal{A}}{\delta m},\, \mathcal{L}_{\delta\mathcal{B}/\delta m}\, m \Big\rangle
+ \sum_a \Big[ \Big\langle \frac{\delta\mathcal{B}}{\delta a},\, \mathcal{L}_{\delta\mathcal{A}/\delta m}\, a \Big\rangle
             - \Big\langle \frac{\delta\mathcal{A}}{\delta a},\, \mathcal{L}_{\delta\mathcal{B}/\delta m}\, a \Big\rangle \Big]
- \int f\rho\; \frac{\delta\mathcal{A}}{\delta m}\cdot\Big(\frac{\delta\mathcal{B}}{\delta m}\Big)^\perp .
```

Each term is antisymmetric in $\mathcal{A}$ and $\mathcal{B}$. With the Hamiltonian $H$, $u = \delta H/\delta m$ and
$B_a = \delta H/\delta a$, the equations of motion $\dot{\mathcal{A}} = \{\mathcal{A}, H\}$ are, using
{eq}`metri-diamond` on the second term,

```{math}
:label: metri-lp-equations

\partial_t m + \mathcal{L}_u m + \sum_a B_a \diamond a + f\rho\,u^\perp = 0,
\qquad
\partial_t a + \mathcal{L}_u a = 0 .
```

Only *active* quantities (those $H$ depends on) have a diamond term; *inactive* ones are just transported.

(metri-cf-continuous)=
### The curl-form bracket

The curl form uses the velocity $v = m/\rho$ instead of the momentum, where the total density $\rho$ is itself
one of the advected densities. Its functional derivative $F = \delta H/\delta v$ is the mass flux, and the
transporting velocity is $\delta H/\delta m = F/\rho$. Changing variables in {eq}`metri-lp-bracket`, the
momentum Lie derivative and the diamond term of $\rho$ combine into the vorticity term. In 2D, with
the potential vorticity $q = (\zeta + f)/\rho$, $\zeta = \curltwo v$:

```{math}
:label: metri-cf-bracket

\{\mathcal{A}, \mathcal{B}\} =
- \int q\, \frac{\delta\mathcal{A}}{\delta v}\cdot\Big(\frac{\delta\mathcal{B}}{\delta v}\Big)^\perp
+ \sum_a \Big[ \Big\langle \frac{\delta\mathcal{B}}{\delta a},\, \mathcal{L}_{\rho^{-1}\delta\mathcal{A}/\delta v}\, a \Big\rangle
             - \Big\langle \frac{\delta\mathcal{A}}{\delta a},\, \mathcal{L}_{\rho^{-1}\delta\mathcal{B}/\delta v}\, a \Big\rangle \Big],
```

with the equations of motion

```{math}
:label: metri-cf-equations

\partial_t v + q\,F^\perp + \frac{1}{\rho}\sum_a B_a \diamond a = 0,
\qquad
\partial_t a + \mathcal{L}_{F/\rho}\, a = 0,
```

where now $B_a = \delta H/\delta a$ at fixed $v$.

(metri-densities)=
### Specialization to advected densities

All advected quantities the code implements are **densities**: top-degree forms ($n$-forms, 2-forms in 2D),
represented by scalar proxies. For a density $a$ and a vector field $w$,

$$
\mathcal{L}_w a = \div(a\,w), \qquad b\diamond a = a\,\nabla b,
$$

the second following from {eq}`metri-diamond` by integration by parts. For the momentum density,

$$
\mathcal{L}_u m = (u\cdot\nabla)\,m + (\nabla u)^T m + m\,\div u .
$$

With these, {eq}`metri-lp-equations` and {eq}`metri-cf-equations` become

$$
\begin{aligned}
\text{LP:}\quad & \partial_t m + \mathcal{L}_u m + \sum_a a\nabla B_a + f\rho\,u^\perp = 0,
  && \partial_t a + \div(a\,u) = 0,\\
\text{CF:}\quad & \partial_t v + q\,F^\perp + \sum_a \frac{a}{\rho}\nabla B_a = 0,
  && \partial_t a + \div\!\big(a\,F/\rho\big) = 0 .
\end{aligned}
$$

For the shallow-water Hamiltonians below, with $\rho = h$, the CF equations are the vector-invariant thermal
shallow water equations, $\partial_t v + q F^\perp + \nabla B_h + (S/h)\nabla B_S = 0$, and the continuity
equation $\partial_t h + \div F = 0$.

(metri-variables)=
## Variable sets

A variable set ({py:mod}`dimswe.variables`) fixes the state variables, their spaces and the names of their
functional derivatives. The CF and LP sets are {py:class}`~dimswe.variables.FormVariableSet`s: lists of
{py:class}`~dimswe.variables.FormVariable`, each a named differential form
({py:class}`~dimswe.differential_forms.FormType`) with a role (the momentum, or an active or inactive advected
quantity) and the names of its functional derivatives. The form type is a **bundle**, a **form degree** and,
in 2D, a complex; together they select the conforming finite element space
({py:func}`~dimswe.differential_forms.get_diff_form_space`): bundle `S` is a scalar-valued form, `VV` and `CV` are
vector- and covector-valued forms. The densities are `S` forms of degree $n$ (DG); the LP momentum is a `CV`
form of degree $n$ (DG vectors); the CF velocity is an `S` form of degree $n-1$, which in 2D is the 1-form space
of the curl-div complex, $H(\mathrm{div})$. *Active* densities enter the Hamiltonian, *inactive* ones are only
advected. All the name lists and the spaces of the functional derivatives are derived from the variables.

| Formulation | Class | State | Spaces | Functional derivatives |
| --- | --- | --- | --- | --- |
| CF | {py:class}`~dimswe.variables.AdvDensVariables_CF` | $v$, densities | $v \in H(\mathrm{div})$, densities in DG | $F = \delta H/\delta v$, $B_a = \delta H/\delta a$ |
| LP | {py:class}`~dimswe.variables.AdvDensVariables_LP` | $m$, densities | $m$ in DG vectors, densities in DG | $u = \delta H/\delta m$, $B_a = \delta H/\delta a$ |

The shallow-water variable sets name the densities:

| Class | Active densities | Inactive densities |
| --- | --- | --- |
| `ThermalShallowWaterVariables_CF`, `_LP` | $h$ (depth), $S$ | `model.tracer_names` |
| `MoistThermalShallowWaterVariables_CF`, `_LP` | $h$, $S$ | `model.tracer_names`, $Q_v$, $Q_c$, $Q_r$ |

Here $h$ is the fluid depth, the total density $\rho$ (`get_total_density_expr`), and $S = h\,s$ is the
depth-weighted buoyancy. The moist variables $Q_v$, $Q_c$, $Q_r$ (vapour, cloud and rain water) are
inactive densities: the dynamics only advect them, and they are coupled to $h$ and $S$ by the
`threewayphysics` forcing term ({py:class}`~dimswe.physics.ThreeWayPhysics`).

With `model.thermo_variable: entropy` the prognostic thermodynamic density is the entropy density
$\mathrm{Eta} = h\eta(\theta, q_v)$ instead of $S$ ({py:mod}`dimswe.moist_thermodynamics`): the active densities
are $h$, $\mathrm{Eta}$ and, for `mtswe`, $Q_v$, since the energy then depends on the vapour through
$\theta = \vartheta(\eta, q_v)$. The derivatives are $B_\mathrm{Eta} = T = \varpi/\eta_\theta$,
$B_{Q_v} = \mu_v = -L - T\eta_{q_v}$ and $B_h = (\text{kinetic}) + (h + b)\theta - T\eta + T\eta_{q_v} q_v$
({py:class}`~dimswe.hamiltonians.ThermalShallowWaterEntropy_Hamiltonian_CF`, `_LP`). The energy is the same as in
buoyancy form, written in other variables.

(metri-hamiltonians)=
## Hamiltonians

Both shallow-water models, thermal (`tswe`) and moist (`mtswe`), use the **thermal shallow water
Hamiltonian**: moisture changes the dynamics only through the physics forcing. For `mtswe` the energy also
contains the latent energy $-L\,Q_v$ ({ref}`cfg-thermodynamics`); in buoyancy form it is a Casimir of the Poisson
bracket (constant derivative), so it changes no dynamics, and it makes `total_energy` the moist energy that the
physics conserves. With bottom topography
$b$ (a CG function):

| Formulation | Class | $H$ | Functional derivatives |
| --- | --- | --- | --- |
| CF | {py:class}`~dimswe.hamiltonians.ThermalShallowWater_Hamiltonian_CF` | $\int \tfrac12 h\,v\cdot v + \tfrac12 h S + S b$ | $F = h v$, $B_h = \tfrac12 v\cdot v + \tfrac12 S$, $B_S = \tfrac12 h + b$ |
| LP | {py:class}`~dimswe.hamiltonians.ThermalShallowWater_Hamiltonian_LP` | $\int \frac{m\cdot m}{2h} + \tfrac12 h S + S b$ | $u = m/h$, $B_h = -\frac{m\cdot m}{2h^2} + \tfrac12 S$, $B_S = \tfrac12 h + b$ |

In CF, $F$ is the mass flux and lives in $H(\mathrm{div})$; in LP, $u$ is the velocity and lives in the
DG vector space of $m$. $B_h$ and $B_S$ are DG functions in both. In LP, the term $-h\nabla\tfrac12\lvert u\rvert^2$
from $B_h$ cancels against $(\nabla u)^T m$ in $\mathcal{L}_u m$, which recovers the usual momentum equation.

The topography $b$ is interpolated from the initial condition's `bottom_topography` by
`Hamiltonian.initialize`, which the dynamics call from `Model.initialize` (it is zero for initial conditions
without topography, and for the 1D ones, which do not set it). Before this was fixed, $b$ stayed zero in every
run, so results for initial conditions with topography such as `TC5` changed with the fix.

(metri-learned-hamiltonians)=
### Learned potential or internal energy

`tswe-nn` and `mtswe-nn` use the same variables with
{py:class}`~dimswe.neural_hamiltonians.NeuralThermalShallowWater_Hamiltonian_CF` or `_LP`, configured by the
{ref}`cfg-neural-hamiltonian` block. A pointwise network $e_\theta$ (JAX, evaluated at the quadrature
points of the physics measure $\mathrm{d}x_P$) replaces part of the energy, and **never the kinetic
energy**:

| `energy_part` | $H$ (CF; LP uses $\frac{m\cdot m}{2h}$ for the kinetic term) | learned functional derivatives |
| --- | --- | --- |
| `internal` | $\int \tfrac12 h\,v\cdot v + S b \,\mathrm{d}x + \int e_\theta(h, S)\,\mathrm{d}x_P$ | $B_h \mathrel{+}= \partial_h e_\theta$, $B_S \mathrel{+}= \partial_S e_\theta$ |
| `potential` | $\int \tfrac12 h\,v\cdot v\,\mathrm{d}x + \int e_\theta(h, S; b)\,\mathrm{d}x_P$ | the same, with $b$ a fixed input |

With `architecture: residual`, $e_\theta$ is the analytic term plus $\varepsilon\,\mathrm{NN}_\theta$, with a
zero-initialized last layer, so the model starts exactly at the analytic one. The network sees $h$ and $S$
only, so $F = h v$ (CF) and $u = m/h$ (LP) stay analytic. The learned terms of $B_h$ and $B_S$ are projected
with the same measure $\mathrm{d}x_P$ as the energy, so the projected $B$ is the exact discrete variational
derivative of the discrete $H$, and the Poisson bracket conserves the learned energy as it does the analytic
one. On `advdens-cf-h1` only the learned parts are projected, into CG ({ref}`h1-learned-hamiltonians`). How the
network enters the forms and is differentiated is described in {doc}`neural_operators`.

(metri-learned-entropy)=
### Learned energy in entropy form

With `model.thermo_variable: entropy` (CF, LP), {py:class}`~dimswe.neural_hamiltonians.NeuralThermalShallowWaterEntropy_Hamiltonian_CF`
or `_LP` learns the thermodynamic energy $\varpi h \vartheta$, $\varpi = h/2 + b$, and keeps the kinetic and latent
($-L Q_v$) energies analytic:

| `energy_part` | learned density | features |
| --- | --- | --- |
| `equation_of_state` (default) | $\varepsilon\,\varpi h\, g\,\mathrm{NN}_\theta$: the buoyancy $\vartheta(\eta, q_v)$ (Ripa's structure kept) | $\eta/\eta_s$, $q_v/q_0$ |
| `potential` | $\varepsilon\, g H_0^2\,\mathrm{NN}_\theta$: the whole $\varpi h\vartheta$ | $h/H_0$, $\eta/\eta_s$, $q_v/q_0$, $b/H_0$ |

with $\eta = \mathrm{Eta}/h$, $q_v = Q_v/h$ and $\eta_s = c\,g/\alpha$, the natural scale of the DIMSWE entropy ($\eta$
itself may vanish). `residual` adds the network to the analytic term ($\vartheta_\theta = \vartheta + \varepsilon g\,
\mathrm{NN}$ for `equation_of_state`), `mlp` and `icnn` replace it; the `icnn` equation of state is convex in $\eta$, as
$\vartheta$ is ($\vartheta_{\eta\eta} = -\eta_{\theta\theta}/\eta_\theta^3 > 0$), and the `icnn` potential is convex in
$(h, \mathrm{Eta}, Q_v)$ (affine features). The learned parts of $B_h$, $B_\mathrm{Eta}$ and $B_{Q_v}$ are derivatives
of the one pointwise density with respect to $h$, $\mathrm{Eta}$ and $Q_v$, projected on the point-space measure, so the
projected derivatives are the discrete variational derivatives and the Poisson bracket conserves the learned energy.

In entropy form the energy fixes the thermodynamics: $T = B_\mathrm{Eta}$ and $\mu_v = B_{Q_v}$ come from the learned
energy, so learning $H$ learns the saturation curve too. `threewaymetric` reads these projected derivatives and keeps
all its guarantees (energy, water, $\dot{\mathcal S} \ge 0$), relaxing to the learned saturation. The fast limit
`threewayphysics` (and `neuralthreewayphysics`) converts with the analytic equation of state, so it is rejected with a
learned entropy-form energy. An initial condition that supplies $S$ is converted to $\mathrm{Eta}$ with the analytic
entropy: the learned energy changes $H$, not the definition of the state.

(metri-discrete)=
## Discrete formulation

(metri-structure)=
### Weak form and discrete functional derivatives

In the code every term is a weak form: {py:meth}`MetriplecticDynamics.rhs
<dimswe.dynamics.MetriplecticDynamics.rhs>` sums `rhs(x; x̂)` of every bracket and forcing term, and the time
steppers solve

```{math}
:label: metri-weak

\ip{\hat x}{\frac{\partial x}{\partial t}} = -\,\mathrm{rhs}(x;\hat x) \qquad \forall \hat x,
```

with the mass matrix of the state space on the left. The functional derivatives are **auxiliary
variables**: they are not evaluated pointwise but computed at every stage by an $L^2$ projection into the space
of the corresponding state variable,

$$
\ip{\hat F}{F} = \ip{\hat F}{\tfrac{\delta H}{\delta x}(x)} \qquad \forall \hat F,
$$

so that the bracket sees discrete functional derivatives in the same spaces as the state.

(metri-transport)=
### Discrete Lie derivative and diamond

The continuous pairings $\langle \hat a, \mathcal{L}_w a\rangle$ are replaced by upwinded DG forms, computed by
{py:func}`~dimswe.transport_operators.lie_derivative` for a form type
({py:class}`~dimswe.differential_forms.FormType`: degree, dimension, bundle, complex) and a
{py:class}`~dimswe.transport_operators.TransportVelocity`. It is built from Cartan's formula with the cellwise
weak exterior derivative of {py:mod}`dimswe.dg_forms`. Implemented are `S` forms of every degree in their
conforming spaces and `CV` forms of degree $n$ (the momentum); `CV` forms of lower degree and `VV` forms (any
degree) raise `NotImplementedError`. For an `S` form, $d(i_u a)$ is the cellwise weak exterior derivative of the
flux $i_u a$ with its upwinded facet value (this is where upwinding enters; for densities it is the upwind DG
scheme below), and $i_u(d a)$ is a strong volume term, because the conforming space makes the trace of $a$ that $d$
needs continuous. 0-forms (CG) have only the second term, so they are transported by centred Galerkin advection
$(u\cdot\nabla a, \hat a)$ without upwinding. Tracers of these degrees are selected with `model.tracer_degrees`. The brackets still call the previous per-bundle
interface ({py:func}`~dimswe.transport_operators.SVLieDerivative`,
{py:func}`~dimswe.transport_operators.CVLieDerivative`), which now wraps `lie_derivative`;
{py:func}`~dimswe.transport_operators.VVLieDerivative` always raises `NotImplementedError`.

For a density $a$, transported by a vector field $w$ with a weight $\phi$ (the total density $h$ in CF, $1$ in LP):

$$
\mathcal{T}(w, a, \hat a; \phi) = \sum_{e} \int_e \tilde a\,\frac{\{w\}\cdot [\![\hat a\, n]\!]}{\{\phi\}}\,\dd s
\;-\; \int_\Omega \nabla\hat a \cdot \frac{a}{\phi}\, w \,\dd x
\;\approx\; \Big\langle \hat a,\, \mathcal{L}_{w/\phi}\, a\Big\rangle,
$$

where $\{\cdot\}$ is the facet average, $[\![\hat a n]\!] = \hat a^+ n^+ + \hat a^- n^-$, and the facet value
is upwinded with the velocity $v$ (CF) or $u$ (LP):

$$
\tilde a = \tfrac12\left[(1+\alpha)\,a^+ + (1-\alpha)\,a^-\right], \qquad
\alpha = \alpha_s\, s(v^+\cdot n^+).
$$

`spatial-discretization.alpha_s` interpolates between central ($\alpha_s=0$) and full upwind
($\alpha_s=1$) fluxes. For order 1 (DG0 densities) the volume term vanishes and is skipped.

(metri-upwind-weights)=
#### Separate weights for the densities and the velocity

`alpha_density` ($\alpha_h$) and `alpha_velocity` ($\alpha_v$) replace $\alpha_s$ in the two places where the brackets upwind:

- $\alpha_h$ in the facet value of every advected quantity, in its transport and in its diamond term;
- $\alpha_v$ in the tangential trace $\tilde v$ of the vorticity term (CF), and in the velocity part of the momentum trace (LP).

The energy cancels for any facet values, so for any weights. On LP the momentum $m = h u$ holds the depth, and its jump is split exactly,
$[m] = \{u\}[h] + \{h\}[u]$ with $[x] = x^+ - x^-$ ({py:func}`~dimswe.dg_forms.product_trace`):

$$
\tilde m = \{m\} + \tfrac12\left(\alpha_h\,\{u\}[h] + \alpha_v\,\{h\}[u]\right)s .
$$

Equal weights give the upwind trace of $m$. For any weights a uniform velocity gives $\tilde m = u\,\tilde h$, so it stays uniform while the depth is transported.

`alpha_m` ($\alpha_m$) is the alternative without the split, $\tilde m = \{m\} + \tfrac12\alpha_m\,s\,[m]$. The energy cancels as well, but with $\alpha_m \ne \alpha_h$ a uniform
velocity gives $\tilde m - u\,\tilde h = \tfrac12(\alpha_m - \alpha_h)\,s\,u\,[h]$, so the jumps of the depth accelerate the flow.

**Consistency with the depth.** A quantity $a = c\,h$ with constant $c$ stays $c\,h$ if its facet value is $c\,\tilde h$, which holds when it has the
switch and the weight of the depth. That is the case for the active densities and for unlimited tracers. *Limited* tracers and water have a
monotone flux instead ({ref}`cfg-positivity-limiter`). By default it is consistent with the depth too (next section). `flux: llf` is not: it is that of the density alone, which has the dissipation speed $\sqrt{u_n^2 + \delta^2}$ rather than $u_n\tanh(u_n/\delta)$. With
$\alpha_h = 1$ the two differ by at most $\delta\,|[a]|/2$, and only where $|u_n|$ is of the order of $\delta$ (`upwind_width`, $10^{-4}$). With $\alpha_h < 1$ they differ by
$(1 - \alpha_h)|u_n|\,[a]/2$, and a constant mixing ratio does not stay constant. The limited value differs too: $\Lambda(c\,h) \ne c\,\Lambda(h)$ in general, by an amount of the
order of the limiter's `width`, and by more where the depth itself is limited.

(metri-consistent-tracers)=
#### Consistent limited tracers

`positivity_limiter.flux: consistent`, the default where the depth is limited with the Bernstein bound, removes both differences for the limited inactive densities $A$ (tracers and water). With the ratio $\bar\varphi = \bar A/\bar h$ of the cell
means and the limited depth $h_L$ that the bracket transports, the transported value and the facet flux are

$$
A_L = \bar\varphi\,h_L + \theta\,(A - \bar\varphi\,h), \qquad
\widehat{A u_n} = \tilde h \left( u_n \{r\} + \tfrac12 \sqrt{u_n^2 + \delta^2}\;[r] \right), \qquad r = A_L/h_L,
$$

where $\tilde h\,u_n$ is the flux of the depth itself, with its switch and its weight. The factor $\theta \in [0, 1]$ is the smooth scaling of {ref}`pl-ratio` with the lower bound 0 only.

- $A = c\,h$ gives $A_L = c\,h_L$ and the flux $c\,\tilde h\,u_n$, so it stays $c\,h$ to round-off, for any weights, any widths and also where the depth is limited.
- $A_L$ has the cell mean of $A$ and is non-negative on the whole cell where $\bar A \ge 0$.
- The flux is monotone in $r$, since $\tilde h > 0$. So the cell means stay non-negative under a time-step condition: the usual one times $\tilde h/h_L$ on the outflow side, which is 1
  for full upwinding. With $\alpha_h < 1$ it is stricter where the depth rises steeply downstream. The positivity Courant number of the statistics includes this factor ({ref}`pl-cfl`).
- The densities stay independent of the energy: they have no diamond term.
- A time step takes 2 to 5 % longer than with `llf` (one tracer, 64 x 64 cells, CF and LP). The first gradient takes longer to compile: with every density of the moist LP model limited, about 1.7
  times the work of `llf`, and 6.7 GB of memory instead of 4.7 GB. Later runs use the cached kernels.

The `positivitylimiter` step uses the same formula with the depth of the state in place of $h_L$, because the depth itself is never changed there. The initial state is limited density by density
as with `llf`. A tracer must use the split form if the depth does, and the plain form if it does not.

(metri-upwind-switch)=
#### Upwind switch

The switch $s$ is chosen by `spatial-discretization.upwind_switch`
({py:class}`~dimswe.dg_forms.UpwindSwitch`):

| `upwind_switch` | $s(x)$ |
| --- | --- |
| `tanh` (default) | $\tanh(x/\delta)$ |
| `algebraic` | $x/\sqrt{x^2+\delta^2}$ |
| `sign` | $\operatorname{sign}(x)$ (the classical upwinding) |

with the fixed velocity scale $\delta$ = `spatial-discretization.upwind_width` (default $10^{-4}$ of the
gravity-wave speed). The sign switch is not differentiable where $v\cdot n$ vanishes or changes sign
along a facet, so the discrete adjoints and Hessian-vector products are only exact away from such facets (UFL
differentiates $\operatorname{sign}$ as zero). The smooth switches make the whole discrete operator
differentiable. They change neither conservation property: mass and energy are conserved for any $\alpha$, since
the transport and diamond terms share the same trace (see {ref}`metri-properties`). The upwind dissipation, proportional to
$\alpha\,(v\cdot n)\,[a]^2$, stays non-negative because $x\,s(x) \ge 0$; it is only weaker, tending to central
fluxes, where $|v\cdot n| \lesssim \delta$. For $|v\cdot n| \gg \delta$ the smooth switches equal
$\operatorname{sign}$ up to exponentially (tanh) or algebraically small terms. Second derivatives scale like
$1/\delta$, so Taylor tests need perturbations of the velocity small compared with $\delta$. The
width is a fixed constant: choose it small compared with the typical normal velocities of the flow (the default
suits flows with velocities of order 1 or larger in the model's units), and set `upwind_switch: sign` to
reproduce the classical upwinding exactly.

The **discrete diamond** is defined from $\mathcal{T}$ exactly as {eq}`metri-diamond` defines the continuous one,
by exchanging the roles of the test function and the transporting field:

```{math}
:label: metri-discrete-diamond

\big\langle b \diamond_h a,\, \hat w \big\rangle := -\,\mathcal{T}(\hat w, a, b; \phi) .
```

So the code never discretizes $a\nabla B_a$ separately: the pressure terms are the same forms as the transport
terms, with arguments exchanged. The momentum operator $\mathcal{T}_m(u, m, \hat m) \approx \langle \hat m, \mathcal{L}_u m\rangle$ of
LP is the analogous upwinded form for the `CV` $n$-form $m$: facet terms with the upwinded $\tilde m$ and the volume terms
$-\int (m\otimes u):\nabla\hat m + \int (m\otimes\hat m):\nabla u$.

**Positivity limiter.** Every density except `Eta` is limited by default
({doc}`positivity_limiter`). The limited value $\Lambda(a)$ replaces $a$ in $\mathcal{T}$; for an active density
it does so in both the transport and the diamond term, with the same trace, so the energy still cancels exactly.
Inactive limited densities use the smooth local Lax–Friedrichs flux instead of the trace form. Limited densities
decide the upwind side on the transport velocity's own facet normal component, $\{u\}\cdot n$ (LP) or
$\{F\}/\{\rho\}\cdot n$ (CF), rather than on $v^+\cdot n^+$ or $u^+\cdot n^+$.

(metri-split-form)=
#### Split form

With `spatial-discretization.use_split_form` ({py:mod}`dimswe.split_form`) the volume term of $\mathcal{T}$ is the average
of the conservative form above and of the advective form, which is not integrated by parts:

$$
-\int_\Omega \nabla\hat a\cdot g\,\dd x \;\longrightarrow\;
\tfrac12\sum_K\Big[\int_K \hat a\,\div g - \nabla\hat a\cdot g\,\dd x - \int_{\partial K}\hat a\, g\cdot n\,\dd s\Big],
\qquad g = \begin{cases} s_a\, w & \text{CF, F form}\\ a\, w & \text{CF, U form; LP; advection.}\end{cases}
$$

The facet fluxes between the cells, with their upwinding and the limiter, are those of the plain form. In the F form of CF the pointwise
ratio $a/h$ is replaced by the **discrete ratio** $s_a$, its projection into the space of $a$,
$\ip{\hat s}{s_a} = \ip{\hat s}{a/h}$ (with the limited value $\Lambda(a)$ of a limited density), a dependent auxiliary variable
({ref}`ts-dependent`).

- **Energy.** The split terms are linear in $w$ and in $\hat a$, and the diamond term gets the same ones with $\hat v$ and $B_a$. So
  {eq}`metri-discrete-diamond` holds, the bracket stays antisymmetric, and the energy is conserved for any quadrature rule.
- **Mass.** With $\hat a = 1$ the split terms are half the defect of the divergence theorem in a cell. $g$ is a polynomial, for which the
  quadrature is exact, so the mass of a cell changes only through the facet fluxes, as in the plain form, and the limiter keeps its
  bounds on the cell means. With the pointwise ratio $a/h$ it would not be exact, and $S$ and the tracers would lose mass.
- **Where it matters.** With exact quadrature the two halves are equal. So the split form of a polynomial flux (U form, LP, advection) equals
  the plain form to round-off with the default `quadrature_degree` on affine cells, and differs with `lump_mass` at order 3 and above. In the F form
  it always differs from the plain form, through the discrete ratio.
- **Lake at rest.** The active densities must use the split form together, so that their diamond terms still combine
  ({ref}`tswe-well-balanced`).

(metri-split-curved)=
#### Split form in curved cells

On spheres LP and H1 use Cartesian velocities, so $g$ is not a polynomial in the reference cell, and the defect of the divergence
theorem does not vanish. (The Piola-mapped velocities of CF have no such defect.) With $\mathcal{S}(w, a, \hat a)$ for the split terms above, the
models use

$$
\mathcal{S}(w, a, \hat a) - \mathcal{S}(w, a, \bar{\hat a}),
$$

where the bar is the mean over the cell. This vanishes for $\hat a = 1$, so the mass of every cell again changes only through the facet fluxes, to round-off.
In the momentum equation $\bar B_a$ is a cellwise constant field. In the density equation the second term is $\ip{\hat a}{D_a}$ with the cellwise constant
defect $D_a$, $\ip{\phi}{D_a} = \mathcal{S}(w, a, \phi)$ for all cellwise constant $\phi$. With the same measure in all pairings
$\ip{B_a}{D_a} = \ip{\bar B_a}{D_a} = \mathcal{S}(w, a, \bar B_a)$, so the energy is still conserved exactly. A constant $B_a$ exerts no force, as in the plain
form. $D_a$ and $\bar B_a$ are dependent auxiliary variables ({ref}`ts-dependent`), two numbers per cell for an active density and one for a tracer.

(metri-cf)=
### CF: discrete curl-form bracket

{py:class}`~dimswe.poisson_brackets.CurlForm_AdvectedQuantities_Bracket` discretizes {eq}`metri-cf-equations` as

$$
\ip{\hat v}{\partial_t v} = -\,\mathcal{Q}(\hat v; v, F)
\;-\; \sum_{a\ \text{active}} \big\langle B_a \diamond_h a,\, \hat v\big\rangle,
\qquad
\ip{\hat a}{\partial_t a} = -\,\mathcal{T}(F, a, \hat a; h),
$$

in the F form (the default U form is {ref}`below <metri-u-form>`), with the discrete diamond and Lie derivative of weight $\phi = h$ (so $\langle b\diamond_h a, \hat v\rangle \approx \langle (1/h)\, b\diamond a, \hat v\rangle$).

- **Vorticity term.** $\mathcal{Q}(\hat v; v, F) \approx \ip{\hat v}{q F^\perp}$, split into a Coriolis part
  $\ip{\hat v}{(f/h) F^\perp}$ and a vorticity part in which $\zeta = \curltwo v$ is not formed explicitly. With
  $\psi = \hat v\cdot F^\perp/h$, the pairing $\ip{\psi}{\zeta}$ is written in broken weak form,
  $-\int_\Omega \skewgrad\psi\cdot v\,\dd x$ plus facet terms
  $\int_e (\psi^+ n^{\perp +} + \psi^- n^{\perp -})\cdot\tilde v\,\dd s$ with the upwinded velocity $\tilde v$ (same
  $\alpha$ as above). In the code this is the cellwise weak codifferential of $v$ with the upwind trace
  ({py:func}`~dimswe.dg_forms.cellwise_weak_codifferential`, since $\zeta = -\delta v$ in the curl-div complex),
  and $F^\perp$, $f F^\perp$ are interior products of the 2-forms $1$ and $f$ with $F$
  ({py:func}`~dimswe.differential_forms.interior_product`; the velocity components are grad-curl 1-form proxies).
  This is the `upwind_v: true` path. With `upwind_v: false` the potential vorticity
  $q = (\zeta + f)/h$ is instead an auxiliary variable in the $(n-2)$-forms (CG in 2D, $H(\mathrm{curl})$ in 3D;
  1D has none), from $\ip{\hat q}{h\,q} = \ip{v}{\delta\hat q} + \ip{\hat q}{f}$ plus the boundary terms of the
  weak curl (natural faces, open essential faces and walls, see {ref}`metri-boundaries`), and the vorticity term is
  $\ip{\hat v}{i_F q}$ (in 2D $\ip{\hat v}{q F^\perp}$). Since $F\cdot i_F q = 0$ pointwise, this conserves energy
  for any $q$. Its auxiliary left-hand side depends on the state through $h$, which the time steppers support by
  reassembling the operator and differentiating it in the adjoint steps ({doc}`time_stepping`).
- **Densities** are transported by the mass flux, $\partial_t a + \div(aF/h) = 0$, with the upwinded facet value
  of $a$ divided by the facet average of $h$. For $a = h$ this is the continuity equation $\partial_t h + \div F = 0$
  up to the facet ratio $\tilde h/\{h\}$.
- **Inactive densities** are transported the same way but have no diamond term.

(metri-u-form)=
#### Transport by the recovered velocity (U forms)

With `spatial-discretization.density_velocity: U` the densities, and with `vorticity_velocity: U` the vorticity and the Coriolis term, are
not transported by $F/h$ but by the flow velocity that is recovered from the mass flux, as in Wimmer, Cotter and Bauer (*J. Comput. Phys.* 401 (2020) 109016).
$U(w)\in H(\mathrm{div})$ is the density-weighted projection

$$
\ip{h\,z}{U(w)} = \ip{z}{w} \qquad \forall z \in H(\mathrm{div}),
$$

a discrete division by $h$. $U(F)$ replaces $F/h$ and $U(\hat v)$ replaces $\hat v/h$. With both options:

$$
\ip{\hat a}{\partial_t a} = -\,\mathcal{T}(U(F), a, \hat a; 1), \qquad
\ip{\hat v}{\partial_t v} = -\,\big\langle \zeta + f,\; h\,U(\hat v)\cdot U(F)^\perp\big\rangle
+ \sum_{a\ \text{active}} \mathcal{T}(U(\hat v), a, B_a; 1),
$$

with $\zeta$ in the same upwinded weak form as in $\mathcal{Q}$.

- **The transport velocity is $v$.** $F$ is the projection of $h v$ with the same measure, so $U(F) = v$ to round-off, and no
  solve is needed. The normal component of $v$ is single valued, so the facet flux of a density is $\tilde a\, v\cdot n$ without averages, and
  the fluxes are polynomials: the default quadrature integrates them exactly.
- **The momentum equation needs one solve per stage.** Let $-G(z)$ be its U-form terms with $z$ for $U(\hat v)$, and let
  $P\in H(\mathrm{div})$ solve $\ip{h\,z}{P} = G(z)$ for all $z$. Then $G(U(\hat v)) = \ip{h P}{U(\hat v)} = \ip{P}{\hat v}$. $P$ is the
  dependent auxiliary variable `momentum_U` ({ref}`ts-dependent`), with $P\cdot n = 0$ on walls. Both options share it. Its mass matrix
  depends on $h$, so it is assembled at every stage (and solved with Jacobi-preconditioned CG). A step costs 1.2 to 1.5 times as much as with the F form.
- **Energy.** Testing with $\hat v = F$ and $\hat a = B_a$ gives $\ip{P}{F} = \ip{h P}{v} = G(v)$. Its density part cancels the transport
  terms, and its vorticity part vanishes since $v\cdot v^\perp = 0$.
- `vorticity_velocity: U` needs `upwind_v: true`: the $q$ variant has no division by $h$ to replace.

The U forms can be combined with the split form.

**Which form to use.** `U` is the default of both options (the vorticity uses `F` with `upwind_v: false` and in 1D). In full runs of the test cases of Wimmer,
Cotter and Bauer (the density wave, and planar versions of Williamson 2 and 5 and of the Galewsky jet) both forms are equally accurate while the flow is smooth,
with the same conservation and enstrophy. They differ once gravity waves steepen into bores. Over two time steps and 7 or 8 quadrilateral meshes of the density wave:

- **the vorticity term decides.** With `vorticity_velocity: F` 29 of 45 runs break down, for any form of the density transport, and with `U` 3 of 30, where
  `density_velocity` makes no difference. On triangles no run breaks down;
- `density_velocity: U` with `vorticity_velocity: F` has the cost of the extra solve without the gain (13 of 15 break down);
- the $q$ variant (`upwind_v: false`) survives (1 of 30), but with an upwinded depth its vorticity fills with grid-scale noise after the bores
  (see {ref}`metri-pv-stabilization` for the reason and the remedy);
- `U` makes these runs robust, not accurate: without dissipation no variant converges behind a bore;
- `F` for both is cheaper, and as good for smooth flows.

More accurate than both is the {ref}`stabilized q variant <metri-which-options>`, at about twice the cost per step.

Numbers and script: `spikes/density_advection/README.md`.

(metri-pv-stabilization)=
#### The q variant: a common mass flux, and stabilization

With `upwind_v: false` the vorticity term is $\ip{\hat v}{q F^\perp}$. Testing the momentum equation with $\hat v = \skewgrad\hat q$ gives the transport of the potential
vorticity by $F$. It is consistent with the depth equation, so that a uniform $q$ stays uniform and the potential enstrophy

$$
Z = \tfrac12 \ip{q}{h\,q}
$$

is conserved for uniform buoyancy, only if the depth is transported by the same flux, $\partial_t h = -\div F$. The upwinded depth of the default options is not: its flux differs from
$F$ by a multiple of the jump of $h$. $Z$ then grows, and after bores have formed $q$ fills with grid-scale noise.

**A common mass flux** needs `density_velocity: F`, a centred depth and no limited depth (`positivity_limiter: {densities: []}`). The depth alone is centred by `alpha_depth: 0` with the
{ref}`variance form <metri-variance-form>`, or all densities by `alpha_density: 0`. Density wave with bores
($t = 4.47$, order 2): the variance of $q$ grows by a factor of 26 (32² squares) to 510 (128²) with an upwinded depth, and keeps its initial value to $10^{-5}$ with a common flux. The price is
that nothing damps the gravity waves: behind bores the depth has 2.6 times (squares) to 15 times (triangles) as much variance at wavelengths below two cells as with the default options.
`alpha_density: 0` also centres the buoyancy, which gets noisy where it varies: in a double vortex (64² cells, $t = 14$) a fifth of its variance is at wavelengths below two
cells, against 0.3 % with the default options. The variance form avoids this.

**Stabilization** (`pv_stabilization`, 2D). In vortex flows enstrophy cascades to the grid scale also with a common flux. The stabilized term uses, in place of $q$,

$$
q^* = q - \tau\,(r - \pi), \qquad r = \frac{F\cdot\nabla q}{h}, \qquad \tau = \frac{c\,\Delta}{k\sqrt{|F/h|^2 + \delta^2}},
$$

with the cell size $\Delta$ ($\sqrt{\text{area}}$, on triangles $\sqrt{2\,\text{area}}$), the order $k$, the constant $c$ (`pv_stabilization_c`, default 0.5) and the width $\delta$ of the
{ref}`upwind switch <metri-upwind-switch>` (`upwind_width`).

- `apvm`: $\pi = 0$, the anticipated potential vorticity method. It is first order and removes more enstrophy than needed; meant as a reference.
- `projected`: $\pi$ in CG solves $\ip{\hat q}{\tau h\,\pi} = \ip{\hat q}{\tau h\, r}$ for all $\hat q$. Only the part of $r$ that CG cannot represent acts, so the term keeps the order of
  the scheme. $\pi$ is the dependent auxiliary variable `q_advection` ({ref}`ts-dependent`), one more CG mass solve per stage, with a matrix that depends on the state.

Properties of the semi-discrete equations:

- **Energy** is conserved for both, since $F\cdot F^\perp = 0$ pointwise for any $q^*$.
- **Potential enstrophy**, with a common mass flux and uniform buoyancy: $\mathrm{d}Z/\mathrm{d}t = -\ip{\tau h\, r}{r - \pi} = -\int_\Omega \tau h\,(r-\pi)^2\,\dd x \le 0$, by the
  equation of $\pi$. This holds on affine cells; on curved ones $\div F$ is not in the space of $h$. With varying buoyancy $q$ has a physical source and $Z$ may grow, but not because of the stabilization.
- With different mass fluxes for $h$ and $q$ (`density_velocity: U`, or an upwinded depth) the stabilization works as well, but without this guarantee, and the model warns. In flows without bores
  its results are as accurate as with a common flux ({ref}`metri-which-options`), and the densities can be limited.

In the double vortex `projected` with a common flux leaves 0.98 of the variance of $q$ and 0.1 % of it below two cells, against 0.96 and 0.6 % with the default options. A step takes about 40 % longer
than with the default options. Numbers: `spikes/density_advection/README.md`.

The statistic `potential_enstrophy` records $Z$ in every run with `upwind_v: false`.

(metri-variance-form)=
#### Variance form of the buoyancy transport

With `variance_form: true` ({py:mod}`dimswe.variance_form`) the densities other than $h$ are transported by the mass flux of the depth times their ratio to the depth. It needs
`density_velocity: F`. Let $w = F$ be this flux in the cells and $w_n$ on the facets, where the depth has the weight `alpha_depth`, and $[x] = x^+ - x^-$, $\{x\} = (x^+ + x^-)/2$:

$$
\ip{\phi}{\partial_t h} = M(w;\phi) = \sum_K \ip{w}{\nabla\phi}_K - \sum_\Gamma \langle w_n, [\phi]\rangle .
$$

The ratio $b$, in the space of $S$, solves $\ip{\phi}{h\,b} = \ip{\phi}{S}$ for all $\phi$. With its upwinded facet value $\tilde b = \{b\} + \alpha\,[b]/2$ (weight `alpha_density`)

$$
\ip{\phi}{\partial_t S} = \tfrac12\sum_K\left(\ip{b\,w}{\nabla\phi}_K - \ip{\phi}{w\cdot\nabla b}_K\right) + \tfrac12\ip{\phi\,b}{\partial_t h}
 - \sum_\Gamma\left\langle w_n,\ \tilde b\,[\phi] - \tfrac12\{b\}[\phi] - \tfrac12\{\phi\}[b]\right\rangle ,
$$

the average of the conservative and the advective form. The momentum equation gets the same terms with the test function $\hat v$ for $w$ and $B_S$ for $\phi$, where
$\ip{B_S\,b}{\partial_t h}$ becomes $M(\hat v; Y)$ with the projection $Y$ of $b\,B_S$. Tracers and water have the same transport terms. Properties of the semi-discrete equations, for
any quadrature rule and also on curved cells:

- **Energy** and the totals of all densities are conserved.
- **Variance:** $\frac{\mathrm{d}}{\mathrm{d}t}\tfrac12\ip{h\,b}{b} = -\tfrac12\sum_\Gamma\langle w_n\,\alpha, [b]^2\rangle \le 0$, and $0$ with `alpha_density: 0`. The plain and the split form have no such bound.
  A Runge–Kutta method keeps it up to its truncation error.
- **Uniform ratios:** $S = s_0 h$ gives $\partial_t S = s_0\,\partial_t h$ for any weight of the depth. So `alpha_depth` may differ from `alpha_density`, and a lake at rest with uniform buoyancy
  stays at rest. Linear relations such as $T = a S + c\,h$ between a tracer and the buoyancy are kept too.

Its main use is the {ref}`common mass flux <metri-pv-stabilization>` of $h$ and $q$ with an upwinded buoyancy, for runs that need the budgets of potential enstrophy or of the buoyancy variance. For
accuracy alone it is not needed ({ref}`metri-which-options`):

```yaml
spatial-discretization:
  upwind_v: false
  density_velocity: F
  variance_form: true
  alpha_depth: 0
  pv_stabilization: projected
  positivity_limiter: {densities: []}
```

In a double vortex (64² cells, $t = 14$) these options leave 0.98 of the variance of $q$, with 0.07 % of it at wavelengths below two cells, and 0.2 % of the variance of the buoyancy there. The
default options give 0.96, 0.6 % and 0.3 %. A step takes 60 to 70 % longer. Behind bores the depth stays noisy, since nothing damps the gravity waves ({ref}`metri-depthdamping` does).

- Nothing keeps $b$ positive: the limited densities do not work with this form yet. The statistic `buoyancy_min` is the smallest nodal value of $b$, and `buoyancy_variance` is $\tfrac12\ip{h\,b}{b}$.
- $b$ is the auxiliary variable `S_b` (`Qv_b`, ...), with a cellwise mass matrix that depends on $h$. $\partial_t h$ (`h_dot`) and $Y$ (`S_Y`) are
  dependent ones ({ref}`ts-dependent`).
- Walls work. Natural and open boundary faces, the entropy form and `density_velocity: U` do not yet.

(metri-surfaces)=
### CF on immersed surfaces

The CF bracket also works on surfaces in 3D, such as the cubed and the icosahedral sphere. The velocity space $H(\mathrm{div})$ is tangential to
the cells by construction, and $k \times$, the scalar curl and the skew gradient use the cell normal $k$ ({py:mod}`dimswe.differential_forms`).

Two neighbouring cells of a discrete surface have different tangent planes, so their outward normals are not opposite: $n^- \neq -n^+$. The facet
terms take this into account:

- The facet value of a velocity $w$ is $w_n\, m + \{w - (w\cdot n)\, n\}$ with the shared normal flux $w_n = (w^+\cdot n^+ - w^-\cdot n^-)/2$ and

  $$m = \frac{n^+ - n^-}{1 - n^+\cdot n^-}, \qquad m\cdot n^+ = 1, \quad m\cdot n^- = -1 .$$

  Both cells see the flux of $w$ itself, with opposite signs ({py:func}`~dimswe.dg_forms.facet_velocity`). The average $\{w\}$, which it is on flat
  meshes, would give a flux too small by the factor $(1 - n^+\cdot n^-)/2$.
- The dissipation of the local Lax–Friedrichs flux acts along $m$ instead of $n^+$ ({py:func}`~dimswe.dg_forms.facet_normal_vector`). With $n^+$ limited
  tracers would lose mass.
- In the vorticity term each side uses the normal of its own cell.

The same facet values stand in the transport and in the diamond terms, so energy and the totals of all densities are conserved as on flat meshes. On
flat meshes the forms are unchanged.

**What is available.** The CF model with densities and 0-form tracers; 1-form tracers and the planar initial conditions raise an error. Viscosity and diffusion are described in {ref}`metri-viscosity-surfaces`. The cases for the sphere are in {ref}`tswe-sphere`. LP and H1 on spheres: {ref}`metri-lp-sphere`, {ref}`h1-sphere`. Use curved cells
(`mesh.degree: 2`) from order 2 on: flat cells limit the accuracy to second order.

(metri-lp)=
### LP: discrete Lie–Poisson bracket

{py:class}`~dimswe.poisson_brackets.LiePoisson_AdvectedQuantities_Bracket` discretizes {eq}`metri-lp-equations` as

$$
\ip{\hat m}{\partial_t m} = -\,\mathcal{T}_m(u, m, \hat m)
\;-\; \sum_{a\ \text{active}} \big\langle B_a \diamond_h a,\, \hat m\big\rangle
\;-\; \ip{\hat m}{h f\, u^\perp},
\qquad
\ip{\hat a}{\partial_t a} = -\,\mathcal{T}(u, a, \hat a; 1),
$$

with weight $\phi = 1$ and the facet values upwinded with $u$. Inactive densities are transported by $u$ and
have no diamond term.

**Gravity waves.** All variables of LP are discontinuous, so these waves couple the cells only through the facet values, and upwinding with $u$ does
nothing for a wave with $|u| \ll c$. With averaged facet values DG loses an order for odd polynomial degrees: at order 2 a plane wave converges at first order,
where CF has second order. The metric bracket `wavespeedmetric` gives the order back ({ref}`metri-wavespeedmetric`).

(metri-lp-sphere)=
### LP on spheres

On the cubed and the icosahedral sphere the momentum has three Cartesian components. As for the H1 model ({ref}`h1-sphere`), $m$ and $u$ are constrained to
$m_i\cdot x_i = 0$ at every node by the mass solves, which stay cellwise, and $u$ and the test function $\hat m$ enter the forms as $P(x)\,u$ and $P(x)\,\hat m$ with
$P = I - x x^\top/|x|^2$ ({py:mod}`dimswe.tangency`).

**Connection.** The Lie derivative of the momentum needs no connection, but the code computes it as two terms that each do,
$L_u m = \nabla\cdot(u\otimes m) + (\nabla u)^\top m$. On a curved surface each contains Christoffel symbols, which cancel in the sum only. With Cartesian components the
transport of each component uses the flat connection of $\mathbb R^3$. It differs from that of the sphere by a normal vector: on the unit sphere

$$
(u\cdot\nabla)\, m = \nabla^{S}_u m - (u\cdot m)\, k .
$$

So the extra term is the normal part, and testing with $P(x)\,\hat m$ removes exactly it. In weak form the two terms are the commutator of two tangential vector fields,

$$
\mathcal T_m(u, m, \hat m) = -\sum_K \big( m,\ (u\cdot\nabla)\,\hat m - (\hat m\cdot\nabla)\, u \big)_K
  + \sum_F \int_F \tilde m\cdot\big( u_d\, [\hat m] - \hat m_d\, [u] \big)\,\dd S,
\qquad w_d = \{w\}\cdot d,\quad d = \tfrac12 (n^+ - n^-),
$$

which is the same on the sphere and in $\mathbb R^3$. It is antisymmetric in $(u, \hat m)$, so energy is conserved.

- **Facets.** Both values of $u$ (and of $m$, $\hat m$) on a facet lie in the tangent plane of the sphere at that point, so their jumps and averages need no transport between the
  cells. The normals of the cells differ, so all terms use the one normal flux $u_d$, for the densities too. It also decides the upwind side.
- **Initial momentum.** The model transports with $u$, the projection of $m/h$. The initial $m$ solves $\ip{z}{m/h} = \ip{z}{v}$ for all tangential $z$, with the
  discrete depth. Then $u$ is the projection of the given velocity, and a solid-body rotation is represented exactly. The projection of $hv$ would not give that.
- **Mesh degree.** `mesh.degree` is the degree of the momentum by default: `order - 1`, with the family `P+` `order - 2`. A lower one reduces the order of accuracy.
- **Order.** `spatial-discretization.order: 1` raises an error (`P+`: also 2): a constant vector per cell cannot be tangential to the sphere.
- The totals of all densities are conserved to round-off, in split form with the cell means of {ref}`metri-split-curved`.
- **Viscosity.** `thermoviscousmetric` leaves solid-body rotation without friction ({ref}`metri-viscosity-cartesian`). The spherical test cases run stably with upwinding alone, but in the
  unstable jet of `sphere-galewsky` the vorticity becomes noisy at the grid scale. The eddy viscosity `C_s: 0.2` lowers that noise by a factor of 4, and the energy stays
  constant (`spikes/embedded_surfaces/README.md`).

(metri-properties)=
### Discrete conservation properties

Because the diamond terms are built from the same forms as the transport terms, the semi-discrete equations
(before time integration) inherit the conservation properties of the brackets:

- **Energy.** The discrete functional derivatives are $L^2$ projections into the state spaces, so
  $\mathrm{d}H/\mathrm{d}t = \ip{F}{\partial_t v} + \sum_a \ip{B_a}{\partial_t a}$ (CF; $u$ and $m$ for LP), which is
  {eq}`metri-weak` tested with $\hat v = F$ and $\hat a = B_a$. In that test the transport and diamond terms cancel
  pairwise by {eq}`metri-discrete-diamond`, for any upwinding. The vorticity and Coriolis terms vanish pointwise since
  $F\cdot F^\perp = 0$, and the LP momentum operator is antisymmetric, $\mathcal{T}_m(u, m, u) = 0$, facet terms
  included. So $H$ is conserved by the semi-discrete Hamiltonian dynamics, with the stabilization of $q$
  ({ref}`metri-pv-stabilization`) as well. Discretely, this needs every integral
  to use one quadrature rule. The cancelling integrands are rational (for example $a/\rho$), so they are not
  integrated exactly, and they sit in different blocks of the mixed form, which Firedrake assembles separately.
  So the spaces' measures use the GLL rule with `lump_mass`, and otherwise one fixed degree
  (`spatial-discretization.quadrature_degree`, default $3r$), never a per-block estimate.
  The split form and the U form ({ref}`metri-split-form`, {ref}`metri-u-form`) keep this pairing.
- **Mass.** Testing a density equation with $\hat a = 1$ gives zero, since the facet terms cancel ($n^+ = -n^-$)
  and $\nabla 1 = 0$: the integral of every density, active or inactive, is conserved.

The explicit time integration conserves these only up to the time-discretization error (mass exactly, being
linear). Forcing terms (hyperviscosity, physics) change them by design. These statements hold on periodic meshes
and with walls; open boundaries exchange mass and energy, see below.

(metri-boundaries)=
### Boundary conditions

On non-periodic meshes every face of the mesh gets a type in `model.boundary_conditions` (the face names and
parser of the elliptic problems, {py:mod}`dimswe.boundary_conditions`); fully periodic meshes need none. The
boundary machinery is in {py:mod}`dimswe.metriplectic_bcs`.

- **Natural faces** get exterior-facet transport terms ({py:class}`~dimswe.dg_forms.BoundaryTrace`): the exterior
  state is taken from the initial condition at the current (stage) time, the transport velocity $u_b$ on the
  boundary is that of the exterior state ($u = m/\rho$ for LP, $F/\rho = v$ for CF), and the boundary value of
  every advected quantity is upwinded with $u_b\cdot n$: the interior value on outflow facets, the data on inflow
  facets. A density thus gets the flux $\tilde a_b\, u_b\cdot n$, and a $k$-form tracer of lower degree also the
  upwind correction of its conforming trace (for a 0-form, $(a_{\mathrm{ext}} - a)\, u_b\cdot n$ on inflow
  facets). The CF vorticity term gets the boundary part of its weak curl, with the exterior velocity as tangential
  data, and so do the vorticity diagnostics. With `model.boundary_data: homogeneous` the interior state and
  velocity are used instead (extrapolation).
- **Only the transport terms** have boundary terms. The diamond terms keep none, like their continuous
  counterparts (the force $a\nabla B_a$), so for continuous fields and exact data the discrete equations are the
  strong ones. The mass budget is $\mathrm{d}/\mathrm{d}t \int a = -\oint \tilde a_b\, u_b\cdot n$, reported as
  the statistic `boundary_flux_<dens>` (computed from the brackets' own boundary terms, on the natural-face
  measure with the fixed degree `spatial-discretization.boundary_quadrature_degree`, so it equals the bracket's
  mass rate to round-off), and the energy budget is $\mathrm{d}H/\mathrm{d}t = -\oint (\ldots)\, u_b\cdot n$.
  Faces where the data have no normal velocity are therefore **walls**: no mass, tracer or energy flux, and the
  semi-discrete energy is conserved exactly.
- **Essential faces** prescribe the normal velocity of the initial condition, $u\cdot n = g\cdot n$ with $g = v_{\mathrm{ic}}(t)$. A face where it vanishes at all
  times is a **wall**, any other one is **open**. (Data that depend on time are differentiated with `ufl.diff` and evaluated at a few times to tell them apart.)
  With `model.boundary_data: homogeneous` there are no data, so every essential face must be a wall.

**Walls.** For CF, $v\cdot n = 0$ and $F\cdot n = 0$ are imposed strongly with homogeneous
`DirichletBC`s on the normal traces of $v$ (in the stage solves) and of the mass flux $F$ (in its auxiliary solve), see
{doc}`time_stepping`. The LP variables are $n$-forms (DG) without a trace, so their walls are weak: the transport of the densities and of the
momentum has no boundary term, and neither have the diamond terms, its transposes. Nothing crosses the wall, mass and energy are conserved
exactly, and $u\cdot n = 0$ is the natural condition of this form, met up to the discretization error. The H1 model has walls too, see
{doc}`advdens_h1`. On walls:

- the weak curl of the vorticity term (both `upwind_v` variants) and of the vorticity diagnostics uses the
  interior velocity as the tangential boundary value (free slip);
- the transport of a $k$-form tracer with $0 < k < n$ gets the boundary part of its weak $d(i_u a)$ with the
  interior values; the density fluxes $a\, u\cdot n$ vanish exactly, since $F\cdot n = 0$ (CF) or because they are left out (LP);
- the diamond terms have no boundary terms, as on natural faces.

So walls conserve mass and, for densities and 0-forms, energy exactly.

**Open essential faces.** They have the terms of a natural face with data: densities, tracers and the tangential velocity enter with the upwinded flux
of $g\cdot n$, and the mass budget and the `boundary_flux_<dens>` statistics are those above. The difference is the normal velocity.

- **CF** (and H1): it is imposed strongly. The degrees of freedom of $v$ on these faces are the $L^2$ projection of $g\cdot n$ onto the normal traces of the
  velocity space ({py:class}`~dimswe.metriplectic_bcs.NormalVelocityData`),

  $$
  \int_{\Gamma} (v\cdot n)\,(w\cdot n)\,\dd s = \int_{\Gamma} (g\cdot n)\,(w\cdot n)\,\dd s \qquad\text{for all } w .
  $$

  So $v$ has the flux of the data through every facet. Since $v\cdot n - g\cdot n$ is orthogonal to the traces of the densities' test functions, the cell terms of the
  transport, which hold $v$, match the boundary fluxes, which hold $g$: a uniform state in a uniform flow stays uniform to round-off. Time-dependent data are carried by the
  stages, see {ref}`time stepping <ts-open-faces>`.
- **CF, mass flux.** $F$ has no condition on open faces. It is the projection of $h v$, as on natural faces. In the U forms (the default) the transport does not read $F$ at all. In the F forms the
  boundary fluxes hold the data and not $F$, so the mass budget is exact as well.
- **LP:** there is no trace to constrain, so an open essential face *is* a natural face. $u\cdot n = g\cdot n$ holds up to the discretization error, driven by the mass flux.

**Characteristic faces** let gravity waves out. Natural and essential faces give the boundary the normal velocity of the data, so a wave that arrives from inside is reflected as at a wall, and
the depth of an inflow and its normal velocity are prescribed together, although only one wave comes in. On characteristic faces (CF, LP and H1) the boundary values are those of the two gravity
waves that meet there: the outgoing one from the interior state, the incoming one from the data. With $c^2 = (S + S_{\mathrm{ic}})/2$ and the difference of the pressure $p = hS/2$ over the
depth, $D = \tfrac12\big[(S - S_{\mathrm{ic}}) + \tfrac12(\theta + \theta_{\mathrm{ic}})(h - h_{\mathrm{ic}})\big]$,

$$
u_b\cdot n = \tfrac12\,(u + g)\cdot n + \frac{D}{2c}, \qquad \frac{p_b - p}{h} = -\tfrac12 D + \tfrac{c}{2}\,(u - g)\cdot n .
$$

- Transport: everything enters or leaves with $u_b\cdot n$, upwinded between the interior value and the data as on natural faces. The mass budget and the statistics hold with this $u_b$.
- Momentum: the diamond terms contain the interior pressure on the face, so the equation gets the boundary term $\oint (p_b - p)/h\;\hat v\cdot n\,\dd s$ (LP: times $h$, with $\hat m$).
- Nothing is imposed strongly, also not on H1. Where the interior state is that of the data, $u_b = g$ and $p_b = p$, so exact data are still carried through.

For linear waves about rest the boundary takes the energy $\oint \tfrac{h}{2}\big(\tfrac{p'^2}{h^2 c} + c\,(u\cdot n)^2\big)\,\dd s \ge 0$ out of the box when no wave comes in. A wave at right angles to the face leaves without reflection. One at the angle $\vartheta$ to the normal is reflected with the relative amplitude
$(1 - \cos\vartheta)/(1 + \cos\vartheta)$: 7 % at 30°, 17 % at 45°, and more at grazing angles. The flow must be subcritical at the face, $|u\cdot n| < c$. Slow, balanced motion is not a gravity wave: a vortex that leaves
the box still meets the data there.

Which face type to use: a natural face prescribes the mass flux only and lets the normal velocity at the boundary adjust, an essential one fixes the normal velocity too, and a characteristic one
prescribes the incoming wave. Use characteristic faces where waves from inside must leave, and the others where the flow through the face is known. The types can be mixed.

**Boundary data and boundary values.** Two depths appear on the boundary, and they are different:

- $h_{\mathrm{ic}}$ is the **data**: the depth of the initial condition on the boundary at the current time. It is
  the exterior state of the natural, the open essential and the characteristic conditions and does not depend on the solution.
- $h_b$ is the **boundary value used in the fluxes**: the upwinded trace between the interior depth $h$ and the
  data ({py:func}`~dimswe.dg_forms.exterior_upwind_trace`),

  $$
  h_b = \tfrac12\left[(1+\alpha)\, h + (1-\alpha)\, h_{\mathrm{ic}}\right], \qquad
  \alpha = \alpha_s\, s(u_b\cdot n),
  $$

  with the upwind switch $s$ above, so with full upwinding ($\alpha_s = 1$) and the sign switch
  $h_b = h_{\mathrm{ic}}$ on inflow facets ($u_b\cdot n < 0$) and $h_b = h$, the interior value, on outflow
  facets ($u_b\cdot n > 0$); a smooth switch blends the two where $|u_b\cdot n| \lesssim \delta$. On walls ($u_b\cdot n = 0$) the flux
  $h_b\, u_b\cdot n$ vanishes whatever $h_b$ is. (Every advected quantity $a$ has its $a_b$ in the same way, written
  $\tilde a_b$ above.)

The mass flux through the boundary is $h_b\, u_b\cdot n$: outflow is set by the interior and only inflow by the
data, so the data never over-determine the depth on outflow facets.

Natural and essential faces have upwind, characteristic-free data: well suited to walls and to inflow/outflow of
advected quantities, but not guaranteed to be well-posed for subcritical open boundaries of the full shallow-water
system. A subcritical inflow takes one wave from outside but is given both the normal velocity and the depth, so it is over-determined. Data that are a solution
of the equations are carried through, and waves that reach the boundary from inside are reflected. Characteristic faces avoid both. The data are frozen at the model's own initial condition (they are not rebuilt when initial-condition
parameters are optimized).

(metri-threewaymetric)=
## The metric bracket `threewaymetric`

{py:class}`~dimswe.metric_brackets.ThreeWayMetricBracket` (`model.metric_bracket: threewaymetric`, `mtswe` on CF and
LP) is the dissipative part of the metriplectic moist model: the phase change between vapour, cloud and rain at
finite rates. Its continuous derivation (energy, entropy, affinities, fast limit) is in {doc}`moist_thermodynamics`;
this section describes the discrete bracket. For the reactions $\rho \in \{cv, rv\}$ (cloud ⇌ vapour, rain → vapour) with stoichiometry $\nu^\rho$
($\nu_v = 1$, $\nu_c = -1$ or $\nu_r = -1$) the bracket is

$$
(\mathcal F, \mathcal G) = \sum_\rho \int \Lambda_\rho\, X_\rho[\mathcal F]\, X_\rho[\mathcal G],
\qquad \Lambda_\rho = \bar\Lambda\, k_\rho\, h\, m_\rho \ge 0,
$$

with the force $X_\rho$ that annihilates the energy:

- buoyancy form: $X_\rho[\mathcal F] = \sum_\alpha \nu^\rho_\alpha \frac{\delta\mathcal F}{\delta Q_\alpha}
  + L\,\frac{\delta \mathcal F}{\delta S}\big/B_S$ (since $\sum_\alpha \nu^\rho_\alpha L_\alpha = -L$);
- entropy form: $X_\rho[\mathcal F] = \sum_\alpha \nu^\rho_\alpha \frac{\delta\mathcal F}{\delta Q_\alpha}
  - \frac{\sum_\alpha \nu^\rho_\alpha \mu_\alpha}{T}\,\frac{\delta \mathcal F}{\delta \mathrm{Eta}}$ with
  $T = B_\mathrm{Eta}$, $\mu_v = B_{Q_v}$, $\mu_c = \mu_r = 0$.

The evolution is $\dot x = (x, \mathcal S)$ with the entropy $\mathcal S = \int h\eta$
({py:class}`~dimswe.entropies.MoistEntropy`). The affinity $A_\rho = X_\rho[\mathcal S]$ uses the **discrete**
derivatives: the projected $B_S$ (or $B_\mathrm{Eta}$, $B_{Q_v}$) of the Hamiltonian, learned or analytic, and the
projected entropy derivatives $\mathtt{dSdS} = P(\eta_\theta)$, $\mathtt{dSdQv} = P(\eta_{q_v})$ in buoyancy form
($\delta\mathcal S/\delta\mathrm{Eta} = 1$ in entropy form). So, before time discretization and to round-off,
$(\mathcal H, \cdot) = 0$, $\dot{\mathcal S} = \sum_\rho \int \Lambda_\rho A_\rho^2 \ge 0$, and water is
conserved; all terms are one integrand on one quadrature rule. For the DIMSWE entropy
$\bar\Lambda A_{cv} = q_\mathrm{sat} - q_v$, so the condensation rate is $h k_{cv}(q_\mathrm{sat} - q_v) m$. The switch
$m = w + (1 - w) m_c$ is 1 when condensing and vanishes with the condensate when evaporating
({ref}`cfg-threewaymetric`). It reads the supersaturation from the same discrete affinity, $-\bar\Lambda A_\rho$, and not
from the pointwise $q_v - q_\mathrm{sat}$: near saturation the projections can make the two differ in sign, and the bracket
would then evaporate cloud that is not there. So every point evaporates at most $k_\rho/\kappa$ times its own condensate.
With the state limited before the stage ({doc}`positivity_limiter`) and the substeps of the example cfgs
($k_{cv}\,\Delta t_\mathrm{sub} \approx 0.3$), the cell means of cloud and rain stay non-negative (above $-10^{-7} q_0$ in runs of
these cfgs). At the largest substep that the stiffness rule allows, the Runge-Kutta stages can undershoot slightly.
Autoconversion $c \to r$ has zero affinity ($L_c = L_r$, $\eta$ independent of $q_c, q_r$)
and is added as the neutral source $h k_r (q_c - q_p)_+$.

The reactions can be coupled: with the slopes `s_rv_cv`, `s_cr_cv`, `s_cr_rv` the force of reaction $b$ becomes
$Z_b = X_b + \sum_{a > b} s_{ab}\chi_a X_a$ in the order cv, rv, cr, and the bracket is $\sum_b\int\Lambda_b Z_b[\mathcal F] Z_b[\mathcal G]$. It is
still a sum of squares of forces that annihilate the energy, so nothing above changes for any slopes. The factor $\chi_a$, the
product of $q/(q + q_s)$ over the two species of reaction $a$, stops a coupled reaction where there is nothing to convert.

Metric brackets are selected by name: a `LieSplit` stage `[threewaymetric]` solves exactly the aux variables the
bracket reads ($B_S$, `dSdS`, `dSdQv`; or $B_\mathrm{Eta}$, $B_{Q_v}$), and `model` does not include the bracket. Its
coefficients (`k_cv`, `k_rv`, `k_r`, `q_p`) are model coefficients with `treat_as_coeffs`. With a large $k_{cv}$ the
bracket relaxes to the saturation adjustment of `threewayphysics`, its fast-relaxation limit. The statistic
`entropy_production` is $\sum_\rho\int\Lambda_\rho A_\rho^2$ at each statistics step, with the derivatives projected
as in the dynamics. On the H1 model the same bracket is a forcing term, see {doc}`advdens_h1`.

(metri-learned-mobility)=
### Learned mobilities

With `threewaymetric.networks.mobility` ({ref}`cfg-threewaymetric`) the mobility of each reaction gets a positive
learned factor, $\Lambda_\rho = \bar\Lambda k_\rho h\, m_\rho\, f_\rho(z)$, from one network
({py:class}`~dimswe.ml.mobilities.MobilityFactor`) of the pointwise state
$z = (q_v, q_c, q_r, \theta, h, q_\mathrm{sat}, b)$. Only the rate at which each reaction relaxes is learned: the force
$X_\rho$, and with it the energy and water directions, are unchanged, and $\Lambda_\rho \ge 0$. So the learned
bracket still has $(\mathcal H, \cdot) = 0$, conserves water and produces entropy $\sum_\rho\int\Lambda_\rho A_\rho^2 \ge 0$
to round-off, for any weights; the switch $m_\rho$ still stops evaporation with the condensate. `mode: residual`
($f = \exp N$, zero last layer) starts at the analytic bracket. This is the metriplectic counterpart of
{ref}`metri-learned-physics`, which learns the rates of the fast limit and keeps energy and water but not the
second law.

(metri-thermoviscousmetric)=
## The metric bracket `thermoviscousmetric`

{py:class}`~dimswe.metric_brackets.ThermoViscousMetricBracket` is the dissipation that is not microphysics: viscosity, heat
conduction and vapour diffusion. With $R = \frac{\delta\mathcal F}{\delta S}/\frac{\delta\mathcal H}{\delta S}$, the velocity
derivative $\mathcal F_M$ in the momentum density ($\hat m$ on LP, $\hat v/h$ on CF) and the velocity $u$, the forces are

$$
D[\mathcal F] = \mathrm{sym}\nabla \mathcal F_M - R\,\mathrm{sym}\nabla u, \qquad
X_\theta[\mathcal F] = \varpi \nabla R, \qquad
X_v[\mathcal F] = \nabla \tfrac{\delta\mathcal F}{\delta Q_v} - R\,\nabla \tfrac{\delta\mathcal H}{\delta Q_v},
$$

which all vanish for $\mathcal F = \mathcal H$, and the bracket is the sum of squares

$$
(\mathcal F, \mathcal G) = \int 2\nu h T\, D[\mathcal F]:D[\mathcal G] + \lambda h T\, \mathrm{tr}D[\mathcal F]\,\mathrm{tr}D[\mathcal G]
+ \frac{h\kappa}{-\eta_{\theta\theta}} X_\theta[\mathcal F]\cdot X_\theta[\mathcal G]
+ \frac{h D_v}{-\eta_{q_v q_v}} X_v[\mathcal F]\cdot X_v[\mathcal G].
$$

With the entropy in the second slot this gives the stress $\tau = h(2\nu D(u) + \lambda (\nabla\cdot u) I)$, the heat flux
$J_\theta = -h\kappa(\nabla\theta - (\eta_\theta/\eta_{\theta\theta})\nabla\ln\varpi)$ and the vapour flux $J_v = -h D_v\nabla q_v$. The
viscous heating and the work of the heat flux against $\nabla\varpi$ follow from the projection. Conduction acts on the
temperature $T = \varpi/\eta_\theta$, not on $\theta$, so a lake at rest with uniform $\theta$ over topography is not in
conductive equilibrium.

**Entropy form.** The same operator is used: the pointwise chain rule $X_\theta \to \eta_\theta X_\theta$,
$X_v \to X_v + \eta_{q_v} X_\theta$ turns the forces of the entropy-form derivatives ($T = B_\mathrm{Eta}$, $\mu_v = B_{Q_v}$)
into those above, so $\kappa$ and $D_v$ mean the same in both forms.

**Discretization** ({py:mod}`~dimswe.dissipative_forms`). All variables may jump between cells, so each square
$w|Z|^2$ gets the facet terms of a symmetric interior-penalty method, with a jump $y$ that is projected against the energy
like its force:

$$
\int w Z[\mathcal F] Z[\mathcal G]\,dx - \int \sum_\pm \tfrac12 w^\pm (y^\pm[\mathcal F] Z^\pm[\mathcal G] + Z^\pm[\mathcal F] y^\pm[\mathcal G])\,dS
+ C \int \sum_\pm \frac{w^\pm}{4\hat h_\pm} y^\pm[\mathcal F] y^\pm[\mathcal G]\,dS .
$$

Both integrals use Gauss–Lobatto rules with `order + 1` points per direction, so every facet point is also a cell
point, and $\hat h_\pm = w_0|\det J|/(d|\det J_F|)$ is the part of the cell integral found there ($w_0$ the end weight of the rule, $d$
the dimension). Completing the square at each point then gives $(\mathcal F, \mathcal F) \ge 0$ for $C \ge 1$ and any weights: no
inverse inequality is used, which would not hold for these ratios and exponentials. The discrete derivatives $F$ or $u$,
$B_S$ (or $B_\mathrm{Eta}$, $B_{Q_v}$) and `dSdS`, `dSdQv` are the projected aux variables of {ref}`metri-threewaymetric`, so
energy, water and the second law hold to round-off before time discretization. Interior-penalty diffusion does not
keep densities non-negative at sharp edges: on LP at order 2 a block of cloud goes 11–12 % of its height below zero, its cell
means 1.3 % (14 % and 2.7 % on H1 at order 3). `positivitylimiter` after the stage, and in entropy form
`ratiolimiter` for the active $Q_v$, reduce this to below 1 %. If the stage is one `Euler` step, it always starts from a limited state, and the
cell means stay non-negative ({ref}`cfg-thermoviscousmetric`).

**Triangles.** The argument needs a cell rule with positive weights that contains the points of the facet rule. The rules of the
mass-lumping elements KMV have this property, with the exactness of the Gauss–Lobatto rules (degree $2\,$`order`$\,- 1$; 7 points at
order 2: vertices, midpoints and centroid). {py:mod}`~dimswe.simplex_rules` adds the weights on the edges and the smallest ratio $t$ of cell
to facet weight, and $\hat h_\pm = t\,|\det J|/|\det J_F|$. At order 2 it is $t = 3/40$, close to $1/12$ on quadrilaterals.

**H1** ({py:class}`~dimswe.metric_brackets.ThermoViscousMetricPhysics`, a forcing term). The same form is used with
$\mathcal F_M = \hat v/h$. The variables $v$, $h$ and $S$ are continuous, so viscosity and conduction have no facet terms;
the DG1 water keeps them. $B_S = h/2 + b$ lies in the space of $S$ and is used pointwise. The velocity is $F_v/h$ with
$F_v = P(hv)$, the projection into the CG velocity space, an aux variable of the term: $hv$ itself is not a member of
that space, and with it the viscous heating would match the loss of kinetic energy only up to the discretization error.
`dSdS` and `dSdQv` are shared with `threewaymetric`.

**Cross effects.** The general closure couples the fluxes of heat and water to each other's forces, with rotation-odd parts, and
the reactions to the viscous pressure. Its matrices must be symmetric (antisymmetric in the odd part) and positive semidefinite.
They are written in triangular factors ({py:mod}`~dimswe.onsager`), which makes this automatic: the forces in the squares
above are replaced by

$$
Z_\theta = X_\theta + \sum_{\alpha = v, c, r} \chi_\alpha (s_{\alpha\theta} + o_{\alpha\theta} J_\perp^\mathsf{T}) X_\alpha, \qquad
Z_v = X_v + \sum_{\alpha = c, r} \chi_\alpha (s_{\alpha v} + o_{\alpha v} J_\perp^\mathsf{T}) X_\alpha, \qquad
Z_b = \mathrm{tr}D + \sum_\rho a_\rho \chi_\rho N_\rho ,
$$

with $X_\alpha = \nabla\frac{\delta\mathcal F}{\delta Q_\alpha} - R\nabla\frac{\delta\mathcal H}{\delta Q_\alpha}$, the reaction forces
$N_\rho = \sum_\alpha \nu^\rho_\alpha (\frac{\delta\mathcal F}{\delta Q_\alpha} - R\frac{\delta\mathcal H}{\delta Q_\alpha})$, whose values at the entropy are the affinities $A_\rho$, and
the rotation by a right angle $J_\perp (x, y) = (-y, x)$. The slopes $s$, $o$ and the couplings $a$ may be any real numbers. Then

- the flux of a species is its own plus the carried ones, $J_v = \chi_v (s_{v\theta} + o_{v\theta}J_\perp) J_\theta - h D_v\nabla q_v$, and the heat flux
  $J_\theta$ gains the part driven by $\nabla q_v$ that symmetry requires (Soret and Dufour effects);
- the viscous pressure is $p = \lambda h(-\nabla\cdot u + T\sum_\rho a_\rho\chi_\rho A_\rho)$ and reaction $\rho$ runs at the rate $a_\rho\chi_\rho p$ (with $a_{cv} < 0$ convergence condenses).

The factors $\chi_\alpha = q_\alpha/(q_\alpha + q_s)$, and $\chi_\rho$ their product over the two species of a reaction, vanish with the water, so a cross
effect can grow or shrink a cloud but not start one, and it does not pull water out of dry air. This leaves out the
couplings among the reactions, which belong to {ref}`metri-threewaymetric`, and the slope of rain on the cloud channel, which has no
force.

**Eddy viscosity.** Positivity holds at each point for the values of the coefficients there, so they may depend on the state. With `C_s`
the viscosity gets the part $\nu_t = (C_s\Delta)^2 S$ of Smagorinsky, where $S^2 = 2D:D - (\mathrm{tr}D)^2$ is the squared deformation rate (twice the square of the
traceless strain rate in two dimensions) and $\Delta$ the spacing of the nodes, and with `Pr_t` and `Sc_t` the diffusivities get $\nu_t/\mathrm{Pr}_t$ and
$\nu_t/\mathrm{Sc}_t$. The kinetic energy that the closure takes from the resolved flow becomes heat. $S$ comes from the discrete velocity $u$ inside each
cell, with its own value on each side of a facet. For the adjoints it is smoothed at rest, $S \to \sqrt{S^2 + s_0^2} - s_0$ with $s_0 = 10^{-3}$
({py:func}`~dimswe.thermoviscous.eddy_viscosity`).

**Cloud and rain.** The entropy does not depend on $q_c$ and $q_r$, so their gradients drive no flux in the bracket. Their
diffusion $J = -hD\nabla q$ (`D_c`, `D_r`) is added outside it, with the same facet terms; it changes neither energy nor
entropy.

**Boundaries.** Walls are closed to heat and water, and there is no viscous or diffusive flux through natural faces: these are the natural
conditions, without a term. By default walls are free-slip in the same way. With `walls: no-slip` the velocity along the wall is 0 too. On CF and H1 the
normal velocity vanishes in the space. The conditions the space does not hold are imposed weakly by treating the wall as the other side of a facet, at
rest: the tangential one of no slip, and on LP the normal one with either choice. The jump
of the strain is $y[\mathcal F] = \mathrm{sym}(P(\mathcal F_M - R u)\otimes n)$ with $P$ the projection on these parts, and the shear channel gets

$$
-\int_\text{walls} w\,(y[\mathcal F]:D[\mathcal G] + D[\mathcal F]:y[\mathcal G])\,ds + C\int_\text{walls}\frac{w}{\hat h}\,y[\mathcal F]:y[\mathcal G]\,ds, \qquad w = 2\nu hT,
$$

and the bulk channel the same with the trace of $y$, which is not 0 on LP only.

Here one cell alone supplies the share of the cell integral, so its penalty is $w/\hat h$ instead of $w/4\hat h$ on each side, and completing the square works as
before. Since $y[\mathcal H] = 0$, energy is exact: the walls do no work, and their friction becomes heat. Momentum along the walls is lost
at the rate of the stress. On CF and LP the time-step rule hardly changes, because interior facets have the same kind of penalty; on H1, whose velocity
has none, the largest eigenvalue of shear grows by up to a half ({ref}`cfg-thermoviscousmetric`).

(metri-viscosity-surfaces)=
### The velocity itself, and spheres

**`velocity: U`** (CF). $F = P(hv)$ is a projection, so $F/h$ is not $v$ where the depth varies, and even a uniform flow has some friction. With this
option the stress is that of $v$, and the bracket is tested with $z$ in the place of $\hat v/h$. If $\mathcal B(z)$ is the result, the tendency $P$ of the velocity solves

$$
\ip{h z}{P} = \mathcal B(z) \qquad \text{for all } z \in H(\mathrm{div}),
$$

one solve per stage, like that of the U forms of the transport. Energy stays exact: $\ip{F}{P} = \ip{hv}{P} = \mathcal B(v)$ is what the heating returns.

**Surfaces.** The strain rate is $D(v) = \mathsf P\, \mathrm{sym}(\nabla v)\, \mathsf P$ with $\mathsf P = I - k k^\mathsf{T}$ and the normal $k$ of the cell. The other cell of a facet has
another tangent plane, so its velocity is turned about the common edge before it is subtracted: seen from side $s$, with $o$ the other side,

$$
J_s(v) = v_s - v_o + (v_o\cdot n_o)(n_s + n_o), \qquad y_s = \mathrm{sym}(J_s(v) \otimes n_s) .
$$

Scalars jump by $(a_s - a_o)\, n_s$. The form above holds for each side separately, so energy, water and the second law are as on flat meshes. The rotation of the
odd slopes is $k \times$, and they are multiplied by $f/2\Omega$, which changes sign across the equator.

**Solid-body rotation has no friction** on a sphere, about any axis, for any viscosities, depth and temperature, to round-off. The rotation $e_i \times x$ has no strain on the
sphere, but its projection $R_i$ into the velocity space does on a mesh. So the strain is measured relative to the local rotation of the flow. With

$$
w[v] = \frac{x\times v}{|x|^2} + \frac{x\,(x\cdot\nabla\times v)}{2|x|^2}, \qquad W_{ij} = w_i[R_j], \qquad c[v] = W^{-1} w[v],
$$

$w$ is the angular velocity of the flow at a point and $c[R_j] = e_j$ exactly, and the forces and jumps are

$$
D(v) - \sum_i c_i[v]\, D(R_i), \qquad J_s(v) - \sum_i \{c_i[v]\}\, J_s(R_i)
$$

({py:mod}`~dimswe.surface_viscosity`). $D(R_i)$ and $J_s(R_i)$ are discretization errors, so the order of convergence is unchanged, and the correction is linear in $v$ and pointwise, so the bracket
keeps its structure. As $R_i$ is a test function without strain, viscosity also conserves the discrete angular momentum $\int h\, v\cdot R_i$. The eddy viscosity and the features of a
network use the corrected strain. The mesh-dependent parts, $R_i$, $W^{-1}$ and $\sum_i (W^{-1})_{ik} D(R_i)$, are stored at the quadrature points.

- Only the viscous part is zero. Conduction and diffusion act on the gradients of temperature and vapour that a rotating flow has, and can set it in motion.
- The velocity must be a combination of the $R_i$. The initial velocities of `sphere-tc2` and `sphere-tc5` are; a velocity interpolated from elsewhere is one up to the discretization error.
- The forms are about twice as large as with the plain strain, so they take longer to compile when they are first used. For Hessian-vector products they are about four times those
  of a flat mesh, and the first one takes half an hour or more. The compiled kernels are cached.
- On a surface that is not a sphere about the origin the plain strain is used, whose friction for rigid motions vanishes as the mesh is refined. The setup log says which applies.

(metri-viscosity-cartesian)=
#### Viscosity of H1 and LP on spheres

Their velocities have three Cartesian components and are tangential at the nodes ({ref}`h1-sphere`, {ref}`metri-lp-sphere`). A solid-body rotation
$\Omega\times x$ is one of them, so no correction is needed. With $P(x) = I - x x^\mathsf{T}/|x|^2$ the strain rate and the jumps are

$$
D(v) = \mathsf P\, \mathrm{sym}(\nabla (P v))\, \mathsf P, \qquad J_s(v) = (P v)_s - (P v)_o .
$$

$P(\Omega\times x) = \Omega\times x$ has an antisymmetric gradient and is continuous, so both vanish at every point. The two values of a jump lie in one plane, that of the
sphere, and $y_s = \mathrm{sym}(J_s \otimes n_s)$ uses the normal of the side's own cell. H1 has no jumps of the velocity.

- **LP** reads $u$, which for the initial momentum of {ref}`metri-lp-sphere` is the given velocity, and is tested with $\hat m$ as on flat meshes.
- **H1** uses the stress of $v$, as with `velocity: U`: $\ip{h z}{P} = \mathcal B(z)$ for all tangential $z$ in the CG space. With `lump_mass` this is a division by the depth at the nodes.
  On triangles it is a linear solve per stage whose matrix changes with the depth, which makes the stage expensive.
- The rotation is exact if `mesh.degree` is not above the degree of the velocity, as by default. With a higher one there is a little friction, and the setup log says so.
- The angular momentum $\int h\, v\cdot(e_i\times x)$ (LP: $\int m\cdot(e_i\times x)$) is conserved by the viscosity.

(metri-learned-transport)=
### Learned viscosities, diffusivities and couplings

Since any diagonal coefficients $\ge 0$ and any slopes and couplings are admissible, all of them may be functions of
the state, without a constraint to enforce. `networks.transport` ({ref}`cfg-thermoviscousmetric`) takes them from a network of the pointwise
state $(h, \theta, q_v, q_c, q_r, q_\mathrm{sat}, b)$ and, optionally, of the invariants of the strain rate: $\nu \to \nu\,e^{N_\nu}$ (limited to
a range, for the explicit time step) for the viscosities and diffusivities, $s \to s + s_0 N_s$ for the slopes and couplings. The form needs the coefficients on facets, and positivity needs
their values there to be those in the cells. So the network is evaluated at the nodes of a discontinuous space, Gauss–Lobatto on quadrilaterals
and KMV on triangles, which are the quadrature points of both integrals ({py:class}`~dimswe.ml.point_spaces.NodalPointSpace`). Features that change
sign under a reflection, such as the vorticity, are left out: the coefficients must not.

(metri-hyperthermoviscousmetric)=
## The metric bracket `hyperthermoviscousmetric`

{py:class}`~dimswe.hyperthermoviscous.HyperThermoViscousMetricBracket` (CF, LP) and {py:class}`~dimswe.hyperthermoviscous.HyperThermoViscousMetricPhysics` (H1) are the
fourth-order counterpart of `thermoviscousmetric`: the first derivatives in its forces are replaced by Laplacians. The construction is that of the fourth-order dissipative
brackets of [GEMINA-DEC](https://github.com/celdredsandia/GEMINA-DEC) for the compressible Euler equations. With $R$, $\mathcal F_M$ and $u$ as in
{ref}`metri-thermoviscousmetric`, $B_S = \delta\mathcal H/\delta S$, $T = B_S/\eta_\theta$ and $X_a[\mathcal F] = \Delta\mathcal F_a - R\,\Delta\mathcal H_a$ for the water, the forces and their weights are

| | force | weight |
| --- | --- | --- |
| viscosity | $Z_v = \Delta\mathcal F_M - R\,\Delta u$ | $\nu_4\, h T$ |
| conduction | $Z_\theta = B_S\,\Delta R + s_{v\theta}X_v + s_{c\theta}X_c + s_{r\theta}X_r$ | $\kappa_4\, h/(-\eta_{\theta\theta})$ |
| diffusion of vapour | $Z_q = X_v + s_{cv}X_c + s_{rv}X_r$ | $D_4\, h/(-\eta_{vv})$ |
| depth smoothing | $Z_h = \sum_i c_i\,(\Delta\mathcal F_i - R\,\Delta\mathcal H_i)$ with $c = (1, u, \theta, q)$ for $i = (h, M, S, Q)$ | $D_4\, T/\theta$ |

and $(\mathcal F, \mathcal G)$ is the sum of the integrals of weight times $Z[\mathcal F]\,Z[\mathcal G]$. Every $Z[\mathcal H]$ is zero, so energy is conserved. Without the slopes $s$ the tendencies are

$$
\partial_t m = -\nu_4\,\Delta(h\Delta u), \qquad
B_S\,\partial_t S = \nu_4 h|\Delta u|^2 + \kappa_4\,\Delta\big(W\,\Delta T^{-1}\big), \qquad W = \frac{h B_S^2}{-\eta_{\theta\theta}}, \qquad
\partial_t Q_v = -D_4\,\Delta(h\Delta q_v) .
$$

At uniform depth $W\Delta T^{-1} \approx -hB_S\,\Delta\theta$, so $\kappa_4$ is the hyperdiffusivity of buoyancy. The Laplacian removes linear fields, so a linear velocity, a rigid rotation
included, has no friction.

**Depth smoothing.** $c$ is what a unit of mass carries: its momentum, buoyancy, water and tracers. In $Z_h[\mathcal H]$ the kinetic parts cancel up to products of gradients, and at uniform buoyancy
$Z_h[\mathcal S] = -(\theta/T)\,\Delta(h + b)$. So

$$
\partial_t h = -D_4\,\Delta^2(h + b):
$$

the free surface is smoothed, not the depth. A lake at rest over topography stays at rest, and uniform velocities, buoyancies (but for the heat) and tracers stay uniform. Conduction, on the other hand, acts on
the temperature, which contains the depth, and does move such a lake. The smoothing acts on gravity waves and on the balance of a vortex; it is off by default.

**Cross effects.** The slopes are those of {ref}`metri-thermoviscousmetric`, with the same factors $q/(q + q_s)$ that switch them off with the water they move. The other couplings of that
bracket have no counterpart. Its rotation-odd slopes turn a flux vector, but the forces of heat and water are scalars here; and the reactions are scalars, which no isotropic law can couple to the vector $Z_v$.

**Cloud and rain** have no part in the entropy. They diffuse outside the bracket, $\partial_t Q = -D_4\,\Delta(h\Delta q)$, without any effect on energy and entropy.

**Discretization.** As in `hyperviscosity` ({ref}`h1-forcing`) the Laplacians are auxiliary variables, here $L_v$, $L_T$, $L_q$, $L_h$, … (`lap_v`, `lap_T`, `lap_Qv`, `lap_h`, `lap_Qc`, `lap_Qr`), but the
weights are in the test functions. For viscosity and conduction

$$
\begin{aligned}
\ip{\hat Y}{L_v} &= -a_\beta(\sqrt h\,\hat Y, u), & \ip{\hat m}{\partial_t m} &= \nu_4\, a_\beta(\sqrt h\,L_v, \hat m), \\
\ip{\hat Z}{L_T} &= -a(\sqrt W\,\hat Z, R[\mathcal S]), & \ip{\hat S}{\partial_t S} &= \nu_4 \ip{\hat S/B_S}{|L_v|^2} - \kappa_4\, a(\sqrt W\,L_T, \hat S/B_S),
\end{aligned}
$$

on CF and H1 with $\hat v/h$ for $\hat m$ in $a_\beta$ and the discrete velocities $F/h$ and $F_v/h$. The weak Laplacians are

$$
a_\beta(u, \hat u) = \int 2 D'(u) : D'(\hat u) + \beta\,(\div u)(\div\hat u)\,\dd x, \quad D' = D - \tfrac12 (\mathrm{tr} D) I, \qquad a(q, \hat q) = \int \nabla q\cdot\nabla\hat q\,\dd x,
$$

with the interior-penalty facet terms of {ref}`metri-thermoviscousmetric` where the variables jump. $a_0$ is the vector Laplacian; $\beta$ damps divergent flow more strongly. Any scalar channel with the force
$Z = \sum_i c_i(\Delta\mathcal F_i - R\,\Delta\mathcal H_i)$ and the weight $k w$ is, with its auxiliary variable $L$,

$$
\ip{\hat Y}{L} = -z(\sqrt w\,\hat Y; \mathcal S), \qquad \ip{\hat x}{\partial_t x} = -k\,z(\sqrt w\,L; \hat x), \qquad
z(\phi; \mathcal F) = \sum_i a(\phi c_i, \mathcal F_i) - a\big(\phi R[\mathcal F] c_i, \mathcal H_i\big) .
$$

- **Energy is exact,** because $z(\phi; \mathcal H) = 0$ for every $\phi$. For the viscosity, test the first equation with $L_v$: $a_\beta(\sqrt h L_v, u) = -\|L_v\|^2$, which is minus the heating.
  All integrals of one identity have the same quadrature rule. Mass, water and tracers are exact because $a(\cdot, 1) = 0$, and so is the momentum of LP.
- **The entropy production is a sum of squares,** $\nu_4\int R[\mathcal S]\,|L_v|^2 + \sum k\int L^2$, for any weights and slopes. No inverse inequality and no
  penalty is needed for its sign. In buoyancy form $R[\mathcal S]$ holds the projection of $\eta_\theta$, whose smallest value is a statistic (`dSdS_min`).
- **The mass matrix is constant,** because the weights are not in it. On squares it is diagonal, so each auxiliary equation costs a division; on triangles it is inverted once for the whole run.
- **Order.** Each $L$ is in the space of its variable. Then the operator is the square of the weak Laplacian and has the full order of the space, and only uniform
  fields are undamped. A discontinuous space for $L_v$ on CF would avoid the global solve of triangles, but with RT velocities on triangles it does not converge
  (`spikes/hyperthermoviscous/README.md`).
- **Both thermodynamic forms are one operator.** The forces are written with the derivatives in $(M, h, S, Q)$. In entropy form these are $\mathcal F_S = \eta_\theta\mathcal F_\eta$,
  $\mathcal F_Q + \eta_{q_v}\mathcal F_\eta$ and $\mathcal F_h + (\eta - \theta\eta_\theta - q_v\eta_{q_v})\mathcal F_\eta$ at every point, and on CF and H1 $\mathcal F_M = \mathcal F_v/h$ and $\mathcal F_h - v\cdot\mathcal F_v/h$.
  They are formed before the Laplacian acts on them, which is not a derivation.

The $L$ depend on the projected derivatives ($F$, $B_S$, `dSdS`, …), so they are solved after them, as dependent auxiliary variables
({py:class}`~dimswe.timestepping.DependentAux`).

**The velocity itself, and spheres.** As in {ref}`metri-viscosity-surfaces`, `velocity: U` (CF, and the only choice on surfaces for CF and H1) takes the Laplacian of $v$ instead of $F/h$. $L_v$ then depends on the state
alone and is an ordinary auxiliary variable, so the solve for the tendency $P$ of the velocity,

$$
\ip{h z}{P} = \nu_4\, a_\beta(\sqrt h\,L_v, z) \quad\text{for all } z, \qquad\text{so that}\quad \ip{F}{P} = \ip{hv}{P} = -\nu_4\|L_v\|^2,
$$

can be on the level of the other Laplacians (`momentum_hyperviscous`). On spheres $a_\beta$ is made of the strain rates and jumps of {ref}`metri-viscosity-surfaces`. Solid-body rotation has none, so it has no
friction, to round-off, and the viscosity conserves the angular momentum. With $h = 1$ a harmonic of degree $l$ decays at the rate $\nu_4\,(l(l+1) - 2)^2$ if the flow is rotational and
$\nu_4\,(l(l+1) - 2 + \beta\,l(l+1))^2$ if it is divergent, and scalars at $(l(l+1))^2$ times their coefficient. Conduction, diffusion and depth smoothing do act on a rotating flow in balance, whose depth or buoyancy varies with
latitude. The momentum that the depth smoothing carries is made with $a_0$ on surfaces, so LP keeps its angular momentum then too. On CF and H1 that, like the momentum on flat meshes, holds only up to the projection of $hv$.

**Walls** let the velocity slip freely, with $\Delta u\cdot n = 0$ (weakly), and there is no flux of heat, water or mass through them. **Learned coefficients:** with `networks.transport` the strengths are multiplied by positive factors
of the state, whose square roots join the weights, and the network adds to the slopes. Nothing above depends on what the weights and slopes are, so it holds for any network.

**Undershoots.** Fourth-order diffusion has no maximum principle, in the continuous equations already. Next to a sharp edge it takes water from where there is little, so the cell means can fall
below zero, which no limiter repairs without adding water. For clouds with sharp edges the second-order `D_c`, `D_r` of `thermoviscousmetric` are safer.

(metri-wavespeedmetric)=
## The metric bracket `wavespeedmetric`

{py:class}`~dimswe.wave_speed_metric.WaveSpeedMetricBracket` (`model.metric_bracket: wavespeedmetric`, LP) adds the penalties of an upwind flux for gravity waves to the facets, in a
form that conserves the total energy. A Riemann solver dissipates the energy of the jumps. Here that energy becomes heat.

With $[a] = a^+ - a^-$, the average $\{a\}$, $R[\mathcal F] = \{\mathcal F_S\}/\{\mathcal H_S\}$, $T = 1/R[\mathcal S]$, $c = \sqrt{\{S\}}$ and the ratios $r_a = a/h$ of the densities other than $h$, the
bracket is

$$
(\mathcal F, \mathcal G) = \sum_F \int_F \Big( \alpha_h \frac{\{h\}}{2c}\, T\, X[\mathcal F]\, X[\mathcal G] + \alpha_u \frac{\{h\} c}{2}\, T\, Y[\mathcal F]\, Y[\mathcal G] \Big)\,\dd S,
\qquad X[\mathcal F] = x[\mathcal F] - R[\mathcal F]\, x[\mathcal H],\quad Y[\mathcal F] = y[\mathcal F] - R[\mathcal F]\, y[\mathcal H],
$$

$$
x[\mathcal F] = [\mathcal F_h] + \{u\}\cdot[\mathcal F_m] + \sum_a \bar r_a\,[\mathcal F_a], \qquad y[\mathcal F] = [\mathcal F_m\cdot n].
$$

- $x[\mathcal F]$ is the change of $\mathcal F$ when a unit of mass crosses the facet and takes its momentum, buoyancy and tracers along. For the energy the kinetic parts cancel, and
  $x[\mathcal H]$ is the jump of the pressure $p = hS/2$ over the depth. So the first term is a mass flux $\alpha_h\{h\}/(2c)\,x[\mathcal H]$ towards the lower pressure.
- The second term is the extra pressure $\alpha_u \{h\} c/2\, [u\cdot n]$ where two cells collide.
- $X[\mathcal H] = Y[\mathcal H] = 0$ pointwise, so the work of both fluxes returns as buoyancy (or entropy), half to each side.

Before time discretization, to round-off: energy, mass, water and tracers are conserved, and on flat meshes the momentum; the entropy production is non-negative; uniform velocities, buoyancies
and tracers stay uniform. **A lake at rest over topography stays at rest**, because $x[\mathcal H]$ is the jump of $s_0 P(h + b)$, not of the depth. For a small wave the heat is of
second order in the amplitude: the wave itself is damped like in an upwind scheme.

At order 2 the plane wave of `gravitywave` converges at second order instead of first, on quadrilaterals and triangles, and at order 3 at the third order of the scheme.
Both terms are needed: with only one of them the order stays at one on quadrilaterals. Facet values taken from alternating sides would need no dissipation at all,
but they give the order back on quadrilaterals only: on triangles the velocity stays at first order.

**Entropy.** In buoyancy form $x[\mathcal S]$ is of third order in the jumps. It is kept, with the projected derivative $\delta\mathcal S/\delta h = \eta - \theta\eta_\theta - q_v\eta_{q_v}$
(aux `dSdh`), so that the sign of the entropy production does not depend on the resolution. In entropy form it is zero for any ratios $\bar r_a$, which are upwinded there, as the
bounds of the ratio limiter need. In buoyancy form they are averages.

**Inactive densities** (tracers, and the water of the buoyancy form) follow the mass flux $j$ with an upwinded ratio, $j\{r\} + \lambda[r]/2$ with $\lambda \ge |j|$. So a constant ratio
stays constant, and limited densities keep non-negative cell means. The part with $\lambda$ mixes at constant energy and is outside the bracket.

**Walls** (LP has $u\cdot n = 0$ there only weakly) get the penalty of the mirrored state, the pressure $\alpha_u h c\,(u\cdot n)$. Open faces have no penalty.

**Time step.** The largest eigenvalue is $d\,(k+1)(k+2)\,c/\Delta x$ with $k = r - 1$ on squares and cubes, about twice that of the waves, and it is real. So the largest stable step is
about half of that without the bracket: $c\,\Delta t/\Delta x \le 0.23$ for `RK4` at order 2 in 2D, against $0.5$. The model checks it at rest and warns ({py:func}`~dimswe.wave_speed_metric.penalty_time_step`).

(metri-depthdamping)=
## The metric bracket `depthdamping`

{py:class}`~dimswe.depth_damping.DepthDampingBracket` (`model.metric_bracket: depthdamping`, CF in 2D) damps gravity waves at the grid scale.

**Why not by upwinding the depth.** Let $\partial_t h = -\Phi F$ with $\Phi$ linear in the mass flux. An antisymmetric bracket then has $\ip{B_h}{\Phi\hat v}$ in the momentum equation. The potential
vorticity sees the test functions $\hat v = \skewgrad\psi$, for which this must vanish for every $B_h$: a mass flux without divergence must leave the depth steady. An upwinded flux does not. So within the
Poisson bracket the depth cannot be upwinded without giving up the {ref}`common mass flux <metri-pv-stabilization>` of $h$ and $q$, and with it nothing damps the gravity waves. Two other forms
take energy from the unresolved waves and return it as heat. $\tau = c_d\,\Delta/(k c)$, $c = \sqrt{S}$.

**Divergence damping** (`form: divergence`):

$$
\ip{\hat v}{\partial_t v} = \dots - \ip{\div\hat v}{\nu\, r}, \qquad \ip{\hat S}{\partial_t S} = \dots + \ip{\hat S/B_S}{\nu\, r^2}, \qquad r = \div F - \Pi\div F, \quad \nu = \tau\,\frac{S}{h},
$$

with the cellwise projection $\Pi$ (weight $\nu$) onto one degree less than that of $\div F$.

- $\div\skewgrad\psi = 0$, so the potential vorticity does not see it. Neither do the depth and the tracers.
- It is the metric bracket $\int\nu\,T\,x[\mathcal F]\,x[\mathcal G]$ with $x[\mathcal F] = (1-\Pi)\div\mathcal F_v - (\mathcal F_S/B_S)\,r$ and $1/T = \mathcal S_S/B_S$: $x[\mathcal H] = 0$, and the entropy production
  $\int\nu\,r^2\,\mathcal S_S/B_S$ is not negative.
- Only the highest degree of the divergence in each cell is damped, so the order of the scheme is kept. At order 1 there is none, which is an error.

**Anticipated mass flux** (`form: massflux`): every equation sees $F + D$ in place of $F$,

$$
\ip{z}{D} = \ip{z}{\tau h\,(V - \Pi V)}, \qquad \ip{\hat S}{\partial_t S} = \dots + \ip{\hat S/B_S}{\tau h\,|V - \Pi V|^2},
$$

where $V$ is the tendency of the velocity from the Poisson bracket with $F$, and $\Pi$ the cellwise projection (weight $\tau h$) onto vectors of the densities' degree.

- $h$, $S$, the tracers and $q$ still see one mass flux. So the potential enstrophy is conserved for uniform buoyancy, and $S = s_0 h$ and linear relations between tracers and $S$ are kept (except for the heat).
- All terms of the Poisson bracket are linear in the mass flux and cancel in the energy for $D = F$, so $D$ changes the energy by $-\ip{D}{V} = -\int\tau h\,|V - \Pi V|^2$, which the heat returns.
- It needs the $q$ variant with the {ref}`variance form <metri-variance-form>`. $V$, $\Pi V$, $D$ and the $\partial_t h$ of $D$ are {ref}`dependent auxiliary variables <ts-dependent>` that depend on one another.
- It is not written as a metric bracket: energy is exact, but the sign of the entropy production is not known, and the statistics do not record it.

Both vanish for a lake at rest. Both conserve energy to round-off before time discretization, also on walls and on spheres. Without heat (`heat: false`) the energy falls by the loss and the total buoyancy is conserved.

**Which form.** Density wave with bores (order 2, $t = 2.24$), share of the variance of the depth below two cells on 32² squares: 2.3 % with a common mass flux and no damping, 0.85 % with the default options,
0.14 % with `divergence` (`c_d: 0.1`) and 0.31 % with `massflux` (`c_d: 0.2`). On triangles it is 5.1, 0.41, 0.15 and 0.33 %. On a smooth wave both keep second order. `massflux` leaves the errors as they are, `divergence`
raises them by about 15 %. `divergence` takes about 10 % more time per step, `massflux` more than twice the time. Numbers: `spikes/density_advection/README.md`.

**Time step.** The damping of divergence has the largest eigenvalue $\frac{c_d}{k}\,\Lambda\,c/\Delta x$, $\Lambda = 120$ on squares and $129$ (RT) on triangles at order 2, and it is real. At `c_d: 0.1` it is about 6 $c/\Delta x$, and the
step is still limited by the waves. The model checks it at rest and warns ({py:func}`~dimswe.depth_damping.damping_time_step`).

(metri-which-options)=
## Which options of the CF bracket

The options were compared in planar flows at order 2, each against fine runs of two different schemes: the density wave with bores, a double vortex, geostrophic turbulence with and without a buoyancy of its
own, and planar versions of Williamson 2 and 5 and of the Galewsky jet.

```yaml
spatial-discretization:
  upwind_v: false                # density_velocity stays U: upwinded densities, which the positivity limiter can limit
  pv_stabilization: projected
model:
  metric_bracket: depthdamping   # against the noise behind bores
```

| | default | the options above | with a {ref}`common mass flux <metri-variance-form>` |
|---|---|---|---|
| velocity without bores, 64² squares (jet: 128×64), error against a fine run with a common mass flux | 4 to 23 % | 1 to 13 % | the same |
| density wave, distance of the depth from the limit of vanishing viscosity, 128² cells, $t = 4.47$ | 42 % | 7 % (the limit is known to 6 %) | 16 % |
| time per step | 1 | 2.1 to 2.4 on squares, 1.8 on triangles | the same |
| positivity limiter | yes | yes | no |
| potential enstrophy cannot grow (uniform buoyancy) | no | no | yes |

- **Without bores they are worth about one refinement of the mesh** on squares: on 64² cells they are as accurate as the default on 128². On triangles (double vortex, order 3) the gain is about a factor of two
  in the error.
- The gain comes from not upwinding the velocity, and from the stabilization. Without the stabilization $q$ is noisy.
- **Bores need the damping.** Without it these options are no better than the default there. In flows without bores it changes the velocity by little.
- On triangles the bores of these options and of the common mass flux are equally far from the limit (15 and 13 % on 64² cells), so the advantage of the former is not general.
- Fourth-order viscosity (`hyperthermoviscousmetric`) at the strength of the H1 configurations is too strong for CF on these meshes.
- Not compared: spheres, moist runs, thin layers.

Numbers: `spikes/density_advection/README.md`, "Which scheme for which flow".

(metri-forcing)=
## Forcing terms

Forcing terms listed in `model.forcing_terms` add their own `rhs` to {eq}`metri-weak`:

- `threewayphysics` ({py:class}`~dimswe.physics.ThreeWayPhysics`, moist model): exchange between
  $Q_v$, $Q_c$, $Q_r$ and the source of $S$ (or `Eta`), the energy-conserving saturation adjustment of
  {ref}`cfg-threewayphysics`. On CF/LP in buoyancy form it reads the projected $B_S$, which the dynamics solves in
  its `LieSplit` stage too, so one physics step conserves $\int B_S S - L Q_v$ to round-off;
- `neuralthreewayphysics` ({py:class}`~dimswe.neural_physics.NeuralThreeWayPhysics`, moist model, Firedrake
  main): the same exchange with learned condensation, evaporation and autoconversion rates, see
  {ref}`metri-learned-physics`;
- `blackboxphysics` ({py:class}`~dimswe.black_box_physics.BlackBoxPhysics`, moist model, Firedrake main): four free
  learned sources, see {ref}`metri-black-box`;
- `hyperviscosity` and `dg1limiter` are written for the H1 formulation, see {doc}`advdens_h1`.
- `positivitylimiter` applies the positivity limiter to the inactive densities ({doc}`positivity_limiter`).

(metri-learned-physics)=
### Learned moist physics

{py:class}`~dimswe.neural_physics.NeuralThreeWayPhysics` keeps the structure of `threewayphysics`; a network
(JAX, evaluated at the quadrature points of the physics measure) only supplies the three rates, condensation
$C$, evaporation $E$ and autoconversion $A$, from the features $q_v, q_c, q_r, s, h, q_\mathrm{sat}$ and $b$
(or $q_v - q_\mathrm{sat}$ in place of $q_v$, with `features: scaled`).
With `mode: residual`, they are the analytic rates of one Newton step times $\exp(N_k)$ (a zero-initialized last
layer starts at the analytic physics); with `mode: rates`, they are $r_0\,\mathrm{softplus}(N_k)$. In both modes
the caps $C \le \max(0, q_v/\Delta t)$, $E \le C + q_c/\Delta t$ and $A \le q_c^+/\Delta t$, with
$q_c^+ = q_c + \Delta t(C - E)$, keep $q_v, q_c \ge 0$; the heating is $L/B_S\,(E - C)$ (in entropy form the
`Eta` source is the entropy change of the step $\Delta q_v = \Delta t(E - C)$, $\Delta\theta = L/B_S\,\Delta q_v$, as in
`threewayphysics`), so water and the moist energy are conserved for any network. The second law is not guaranteed by learned rates. The sources
$S_v = E - C$, $S_c = C - E - A$, $S_r = A$ and the $S$ source are one integrand on one quadrature rule, so
total water is conserved discretely.
See {doc}`neural_operators` for the rate networks and how they are differentiated.

(metri-black-box)=
### Black-box moist physics

{py:class}`~dimswe.black_box_physics.BlackBoxPhysics` is the counterpart without structure: a network with the same inputs
gives the sources $s_S, s_v, s_c, s_r$ of $S, Q_v, Q_c, Q_r$ themselves. Its defects at a point are

$$
d_w = s_v + s_c + s_r, \qquad d_e = B_S\, s_S - L\, s_v, \qquad \sigma = \eta_\theta\, s_S + \eta_{q_v} s_v .
$$

Water is conserved where $d_w = 0$, moist energy where $d_e = 0$, and the second law asks for $\sigma \ge 0$. Learned rates have
$d_w = d_e = 0$ for any weights. A black box can only be trained towards it, with the penalties of
{ref}`opt-penalties`.

## Time integration

The equations are advanced with the explicit Runge–Kutta or LieSplit integrators of
{py:mod}`dimswe.timestepping` ({doc}`time_stepping`); each stage solves {eq}`metri-weak` (one mass-matrix solve for
the state and one projection per auxiliary variable). The adjoint, tangent-linear and second-order adjoint steps
used by the optimization are derived from the same forms ({doc}`optimization`).
