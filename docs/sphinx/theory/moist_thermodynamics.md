# Moist thermal shallow water: thermodynamics and phase change

% Written from dimswe/thermodynamics.py, dimswe/moist_thermodynamics.py, dimswe/hamiltonians.py,
% dimswe/physics.py, dimswe/metric_brackets.py and dimswe/entropies.py. Keep in sync with them.
% Labels are prefixed with "moist-" because Sphinx labels are global.

This page derives the moist physics of the thermal shallow-water models (`hamiltonian: mtswe`): the energy and
entropy, the phase change between vapour, cloud and rain as a metric bracket (`threewaymetric`), and its
fast-relaxation limit, the saturation adjustment (`threewayphysics`). The discretization of the bracket is described
in {ref}`metri-threewaymetric` and {doc}`advdens_h1`, and the configuration in {ref}`cfg-thermodynamics`,
{ref}`cfg-threewaymetric` and {ref}`cfg-threewayphysics`.

Moist shallow-water models add water species to the shallow-water equations and couple them to the dynamics through a
latent-heating source in the buoyancy equation, with a saturation function that is exponential in the buoyancy
(Zerroukat and Allen, 2015; Bouchut et al., 2009). Hartney et al. (2024) write the convective, thermal
and convective-thermal variants in one general formulation, with the latent heating $\beta_2 (E - C)$ in the buoyancy
equation, $\beta_2 = gL$ the pseudo-latent heat, and the saturation function of Zerroukat and Allen (2015).
Hartney et al. (2026) rewrite the split-physics model with the equivalent buoyancy $\theta - \beta_2 q_v$ (their
$b - \beta_2 q_v$; here $b$ is the topography) and the total moisture as prognostic variables, so that the moist
processes sit inside the dynamics. Cotter, Holm and Street (2026) derive an
energy-conserving moist thermal rotating shallow-water model from a variational principle.

DIMSWE follows the metriplectic route (Morrison, 1986; Grmela and Öttinger, 1997): the ideal dynamics is
the Lie–Poisson system of Ripa's thermal shallow-water energy (Ripa, 1993; Dellar, 2003); a moist
entropy defines temperature, chemical potentials and the saturation curve; the phase change is a symmetric,
positive semidefinite bracket that annihilates the energy. Energy and water are then conserved and entropy is
produced, before and after spatial discretization. The DIMSWE entropy below is the one entropy whose saturation curve
is the Zerroukat and Allen (2015) function used by DIMSWE's moist test cases, so the analytic model keeps its
familiar saturation behaviour while becoming thermodynamically consistent.

(moist-notation)=
## Notation

| symbol | meaning (code name) |
| --- | --- |
| $h$, $\mathbf u$, $\mathbf M = h\mathbf u$ | depth, velocity, momentum density |
| $b$ | bottom topography (`bottom_topography`) |
| $\theta$, $\Theta = h\theta$ | buoyancy and buoyancy density (`s`, `S`) |
| $q_\alpha$, $Q_\alpha = h q_\alpha$, $\alpha \in \{v, c, r\}$ | mixing ratios and densities of vapour, cloud, rain (`Qv`, `Qc`, `Qr`) |
| $\varpi = \tfrac12 h + b$ | thermal potential, $\delta H/\delta\Theta$ (`B_S`) |
| $L_\alpha$; $L$ | latent energies, $L_v = -L$, $L_c = L_r = 0$, $L > 0$ (`thermodynamics.L`) |
| $\eta(\theta, q)$, $\mathcal S = h\eta$ | specific entropy and entropy density (`Eta`) |
| $\vartheta(\eta, q)$ | the inverse of $\eta$ in $\theta$ |
| $T = \varpi/\eta_\theta$, $\mu_\alpha = L_\alpha - T\eta_{q_\alpha}$ | temperature, chemical potentials (`B_Eta`, `B_Qv`) |
| $\rho \in \{cv, rv, cr\}$, $\nu^\rho$ | reactions cloud ⇌ vapour, rain → vapour, cloud → rain, and their stoichiometry |
| $\mathcal A_\rho$, $\Lambda_\rho$, $j_\rho$ | affinity, mobility, rate per unit area |
| $q_0$, $H_0$, $g$, $\alpha$ | saturation constants of the initial condition and the exponent (`thermodynamics.alpha`, 20) |

Functional derivatives are written $F_h = \delta F/\delta h$, $F_\Theta$, $F_{Q_\alpha}$, $F_{\mathbf M}$; in entropy
variables they are taken at fixed $(h, \mathbf M, \mathcal S, Q)$.

**Sign of $L$.** Condensation must lower the buoyancy (as in the moist shallow-water models, where $\theta$ falls by
$\beta_2$ per unit condensed and the saturation mixing ratio falls with $\theta$). With the energy-conserving heating
{eq}`moist-heating` this holds if and only if $L_c > L_v$. Constants added to every $L_\alpha$ change $H$ by a Casimir,
so DIMSWE sets $L_v = -L$, $L_c = L_r = 0$.

(moist-ideal)=
## The ideal model in Ripa's form

The adiabatic, inviscid moist thermal rotating shallow-water equations are
(Ripa, 1993; Dellar, 2003; Eldred et al., 2019)

$$
\partial_t\mathbf u + \omega_a \mathbf u^\perp + \nabla\tfrac12|\mathbf u|^2 + \theta\nabla(h + b) + \tfrac12 h\nabla\theta = 0,
\qquad \partial_t a + \nabla\cdot(a\mathbf u) = 0,\quad a \in \{h, \Theta, Q_v, Q_c, Q_r\},
$$

with $\omega_a = f + \nabla^\perp\cdot\mathbf u$. They are the Lie–Poisson dynamics of the energy

```{math}
:label: moist-energy

H = \int \Big[\frac{|\mathbf M|^2}{2h} + \varpi\,\Theta + \sum_\alpha L_\alpha Q_\alpha\Big]\,\mathrm dx,
\qquad \varpi = \tfrac12 h + b,
```

with $H_{\mathbf M} = \mathbf u$, $H_h = -\tfrac12|\mathbf u|^2 + \tfrac12\Theta$, $H_\Theta = \varpi$ and
$H_{Q_\alpha} = L_\alpha$. The latent terms are Casimirs of the ideal dynamics; they matter once the phase change
is switched on, and DIMSWE includes them in the energy and its statistics
({py:meth}`~dimswe.hamiltonians.ThermalShallowWater_Hamiltonian_CF.latent_energy_density`). The Casimirs of the
bracket are $\int h\,G(\theta, q_v, q_c, q_r)$ for every $G$, so an entropy must be of the form
$S = \int h\,\eta(\theta, q)$.

The datum of $b$ is a thermodynamic parameter: replacing $b$ by $b + c$ adds the Casimir $c\int\Theta$ to $H$ and
leaves the ideal dynamics unchanged, but shifts $\varpi$, and every irreversible term below depends on $\varpi$.
DIMSWE measures $b$ from the flat bottom, so $\varpi = \tfrac12 h + b > 0$ for $b \ge 0$.

(moist-buoyancy-entropy)=
## Buoyancy and entropy

For a concave entropy $\eta(\theta, q)$ with $\eta_\theta > 0$ define

$$
T = \frac{H_\Theta}{S_\Theta} = \frac{\varpi}{\eta_\theta}, \qquad \mu_\alpha = L_\alpha - T\,\eta_{q_\alpha}.
$$

The entropy density and its inverse are $\mathcal S = h\,\eta(\Theta/h, Q/h)$ and $\Theta = h\,\vartheta(\mathcal S/h, Q/h)$,
with $\vartheta_\eta = 1/\eta_\theta$ and $\vartheta_{q_\alpha} = -\eta_{q_\alpha}/\eta_\theta$. By the chain rule,
for any functional $F$,

$$
F_\Theta = \eta_\theta F_{\mathcal S}, \qquad F_{Q_\alpha} = F_{Q_\alpha}|_{\mathcal S} + \eta_{q_\alpha}F_{\mathcal S},
\qquad F_h = F_h|_{\mathcal S} + (\eta - \theta\eta_\theta - q\cdot\eta_q)F_{\mathcal S},
$$

so the energy in entropy variables, $H = \int |\mathbf M|^2/2h + \varpi h\vartheta(\mathcal S/h, Q/h) + \sum_\alpha L_\alpha Q_\alpha$, has

```{math}
:label: moist-entropy-derivatives

H_{\mathcal S} = T, \qquad H_{Q_\alpha} = \mu_\alpha, \qquad
H_h = -\tfrac12|\mathbf u|^2 + (h + b)\theta - T\eta + T\sum_\alpha\eta_{q_\alpha}q_\alpha .
```

These are `B_Eta`, `B_Qv` and the thermodynamic part of `B_h` of
{py:class}`~dimswe.hamiltonians.ThermalShallowWaterEntropy_Hamiltonian_CF` (`model.thermo_variable: entropy`). The
Lie–Poisson bracket keeps its form in entropy variables (the density terms combine into $\mathcal S\nabla G_{\mathcal S}$).
In summary:

- the ideal dynamics does not see $\eta$: every entropy gives the same reversible flow; in buoyancy form the entropy is
  the nonlinear Casimir $\int h\eta(\Theta/h, Q/h)$, in entropy form the linear Casimir $\int\mathcal S$;
- in buoyancy form $H$ is polynomial and only $h$, $\Theta$ are active densities; in entropy form $T$ and $\mu_v$ are
  functional derivatives and $Q_v$ is active (its $\mu_v$ is not constant);
- the irreversible dynamics fixes $\eta$: the saturation curve is the zero set of an affinity built from it.

(moist-dimswe-entropy)=
## The DIMSWE entropy

The default entropy (`model.entropy: dimswe`, {py:class}`~dimswe.thermodynamics.DimsweEntropy`) is

```{math}
:label: moist-dimswe-entropy

\eta(\theta, q_v) = c\,\frac g\alpha\Big(1 - e^{-\alpha(\theta - g)/g}\Big) - \frac{c\,L}{q_0H_0}\,q_v^2 ,
```

independent of $q_c$ and $q_r$, with the overall scale $c$ (`thermodynamics.entropy_scale`, default 1). It is
strictly concave, and

$$
\eta_\theta = c\,e^{-\alpha(\theta - g)/g}, \qquad T = \frac{\varpi}{c}\,e^{\alpha(\theta - g)/g}, \qquad
\mu_v = -L + \frac{2cLT}{q_0H_0}\,q_v, \qquad \mu_c = \mu_r = 0 .
$$

To first order about $\theta = g$, $\eta \simeq c(\theta - g)$: the entropy anomaly is the buoyancy anomaly, and the
curvature $\alpha/g$ produces the exponential in the saturation curve. The inverse has the closed form

$$
\vartheta(\eta, q_v) = g - \frac g\alpha\ln\Big(1 - \frac{\alpha}{c\,g}\big(\eta - \eta_m(q_v)\big)\Big),
\qquad \eta_m = -\frac{cL}{q_0H_0}q_v^2,
$$

defined for $\eta - \eta_m < c\,g/\alpha$ (the dry entropy is bounded above); an initial condition is checked against
this bound. The scale $c$ divides $T$ and leaves the saturation curve unchanged.

The condensation affinity of this entropy is linear in $q_v$ (see {ref}`moist-phase-change`), and its zero set is

```{math}
:label: moist-qsat

q_\mathrm{sat}(\theta, h, b) = \frac{q_0H_0}{2\varpi}\,e^{\alpha(1 - \theta/g)} = \frac{q_0H_0}{h + 2b}\,e^{\alpha(1 - \theta/g)} .
```

For $b = 0$ and $\alpha = 20$ this is the saturation function $q_0 H_0 (h + b)^{-1} e^{20(1 - \theta/g)}$ of
Zerroukat and Allen (2015), in the form written by Hartney et al. (2024). Within entropies of the form
$\eta_d(\theta) + \eta_m(q_v)$, requiring that the zero set be $\propto \varpi^{-1}e^{-\alpha\theta/g}$ for all $\theta$
and $\varpi$ forces {eq}`moist-dimswe-entropy` up to the scale $c$ and constants: at fixed $\theta$ the zero set is
proportional to $1/\varpi$, which makes $\eta_m'$ linear, and then $\eta_d'$ is exponential.

Over topography no entropy reproduces $h + b$: every affinity depends on $(h, b)$ only through $T$, hence through
$\varpi$, so the consistent curve has $h + 2b$. A lake at rest with uniform $\theta$ then has non-uniform $T$ and
$q_\mathrm{sat}$ over the topography, and orographic lifting enters condensation as $D_t(h + 2b)$. This changes the
initial vapour of the topography cases ({ref}`tswe-saturation`).

An ideal-gas-type entropy is available as `model.entropy: idealgas`
({py:class}`~dimswe.thermodynamics.IdealGasEntropy`): $\eta = c\ln\theta - R_vq_v(\ln(q_v/q_*) - 1)$, with
$T = \varpi\theta/c$ and $q_\mathrm{sat} = q_*\exp(cL/(R_v\varpi\theta))$.

(moist-phase-change)=
## Phase change

The reactions $\rho$ conserve water, $\sum_\alpha\nu^\rho_\alpha = 0$: condensation and evaporation $c \rightleftharpoons v$,
$\nu^{cv} = (1, -1, 0)$; rain evaporation $r \to v$, $\nu^{rv} = (1, 0, -1)$; autoconversion $c \to r$,
$\nu^{cr} = (0, -1, 1)$. With forward rates $j_\rho$,

```{math}
:label: moist-heating

\partial_t Q_\alpha = \sum_\rho \nu^\rho_\alpha j_\rho, \qquad
\partial_t\Theta = -\frac{1}{\varpi}\sum_\rho \Delta L_\rho\,j_\rho, \qquad
\Delta L_\rho = \sum_\alpha L_\alpha\nu^\rho_\alpha \;(\Delta L_{cv} = \Delta L_{rv} = -L,\ \Delta L_{cr} = 0).
```

The factor $1/\varpi$ is forced by energy conservation, $\dot H = \int\varpi\dot\Theta + \sum_\alpha L_\alpha\dot Q_\alpha = 0$:
evaporation raises $\theta$ at the rate $(L/\varpi)j/h$. With a constant heating factor, as $\beta_2$ in
Hartney et al. (2024), the energy {eq}`moist-energy` changes at the rate
$\int h(\varpi\beta_2 - L)(E - C)$, which no choice of constant latent energies removes. The entropy changes at the rate
$\int\sum_\rho j_\rho\mathcal A_\rho$, with the affinities

$$
\mathcal A_\rho = \sum_\alpha\nu^\rho_\alpha\Big(\eta_{q_\alpha} - \frac{L_\alpha}{T}\Big) = -\frac1T\sum_\alpha\nu^\rho_\alpha\mu_\alpha :
\qquad \mathcal A_{cv} = \eta_{q_v} - \eta_{q_c} + \frac LT, \quad \mathcal A_{cr} = \eta_{q_r} - \eta_{q_c}.
$$

For the DIMSWE entropy $\mathcal A_{cr} = 0$ and

$$
\mathcal A_{cv} = \mathcal A_{rv} = \frac{2cL}{q_0H_0}\big(q_\mathrm{sat} - q_v\big),
$$

linear in $q_v$ and zero on the saturation curve {eq}`moist-qsat`. Rates driven by their affinities,
$j_\rho = \Lambda_\rho\mathcal A_\rho$ with mobilities $\Lambda_\rho \ge 0$, produce entropy. With
$\bar\Lambda = q_0H_0/(2cL)$ the relaxation to saturation is exactly of this form:

$$
\Lambda_{cv} = \bar\Lambda\,k_{cv}\,h\,m \quad\Longrightarrow\quad j_{cv} = k_{cv}\,h\,m\,(q_\mathrm{sat} - q_v),
$$

with the rate $k_{cv}$ and a switch $m \in [0, 1]$: $m = 1$ when condensing, $m \to 0$ with the cloud when
evaporating. DIMSWE's switch is $m = w + (1 - w)\,m_c(q_c/s)$, with $w$ a smooth step that is 1 above saturation and
0 below, $m_c(x) = x/(1 + x)$ (`rational`) or $\tanh x$, and the condensate scale $s = \kappa(q_\mathrm{sat} - q_v)_+ + q_\varepsilon$
({ref}`cfg-threewaymetric`). The relative scale $\kappa$ bounds the stiffness of evaporation (below). Rain evaporation
is the same with $k_{rv}$ and $q_r$.

Autoconversion has zero affinity ($L_c = L_r$, and $\eta$ does not depend on $q_c$, $q_r$): it is energy- and
entropy-neutral, and enters as the nonnegative neutral source $j_{cr} = h\,k_r(q_c - q_p)_+$ (smoothed at the
threshold $q_p$), outside the bracket.

The same framework covers viscosity, conduction and diffusion of water (forces $\nabla(1/T)$, $\nabla\eta_{q_\alpha}$
and the strain rate, with a positive semidefinite transport matrix); DIMSWE implements the phase change only.

(moist-metric-bracket)=
## The metric bracket

For a functional $F(h, \mathbf M, \Theta, Q)$ define the energy-projected reaction force

$$
\mathcal N_\rho[F] = \sum_\alpha \nu^\rho_\alpha F_{Q_\alpha} - \frac{\Delta L_\rho}{\varpi}F_\Theta :
\qquad \mathcal N_{cv}[F] = F_{Q_v} - F_{Q_c} + \frac{L}{\varpi}F_\Theta ,
$$

and the bracket

```{math}
:label: moist-metric

(F, G) = \int \sum_{\rho \in \{cv, rv\}} \Lambda_\rho\,\mathcal N_\rho[F]\,\mathcal N_\rho[G]\,\mathrm dx .
```

It is symmetric and, for $\Lambda_\rho \ge 0$, positive semidefinite. It annihilates the energy,
$\mathcal N_\rho[H] = \Delta L_\rho - \Delta L_\rho = 0$, and total water, $\mathcal N_\rho[\int\sum_\alpha Q_\alpha] =
\sum_\alpha\nu^\rho_\alpha = 0$, and it does not act on $h$ or $\mathbf M$. For the entropy,
$\mathcal N_\rho[S] = \mathcal A_\rho$, so $\dot x = (x, S)$ is the phase change {eq}`moist-heating` with
$j_\rho = \Lambda_\rho\mathcal A_\rho$, and

$$
\dot H = (H, S) = 0, \qquad \dot S = (S, S) = \int\sum_\rho\Lambda_\rho\mathcal A_\rho^2 \;\ge\; 0 .
$$

In entropy variables, with derivatives at fixed $(h, \mathbf M, \mathcal S, Q)$,

$$
\hat{\mathcal N}_\rho[F] = \sum_\alpha\nu^\rho_\alpha\Big(F_{Q_\alpha} - \frac{\mu_\alpha}{T}F_{\mathcal S}\Big)
= \sum_\alpha\nu^\rho_\alpha F_{Q_\alpha} + \mathcal A_\rho F_{\mathcal S},
$$

and by the chain rule $\hat{\mathcal N}_\rho[F] = \mathcal N_\rho[F]$ for every $F$: the buoyancy- and entropy-form
brackets are one bracket in two coordinate systems. In entropy form $S = \int\mathcal S$ is linear,
$\hat{\mathcal N}_\rho[S] = \mathcal A_\rho$, and the projection divides by $T = H_{\mathcal S}$ where the buoyancy form
divides by $\varpi = H_\Theta$. (For transport processes the two forms agree only if the transport matrices are related
by the Jacobian of $(\theta, q) \mapsto (\eta, q)$, so a process that is diagonal in one form is coupled in the other.)

With the Lie–Poisson bracket $\{\cdot, \cdot\}$ the full system is metriplectic,
$\dot F = \{F, H\} + (F, S)$ with $\{S, \cdot\} = 0$ and $(H, \cdot) = 0$
(Morrison, 1986; Grmela and Öttinger, 1997): energy, mass and water are conserved and $S$ never decreases.

**In DIMSWE** this is `model.metric_bracket: threewaymetric`
({py:class}`~dimswe.metric_brackets.ThreeWayMetricBracket` on CF and LP,
{py:class}`~dimswe.metric_brackets.ThreeWayMetricPhysics` on H1). The force uses the **discrete** energy derivatives
(the projected $B_S$, or $B_\mathrm{Eta}$ and $B_{Q_v}$) and the affinity uses projected entropy derivatives, so the
properties above hold to round-off after spatial discretization ({ref}`metri-threewaymetric`). The statistic
`entropy_production` records $\sum_\rho\int\Lambda_\rho\mathcal A_\rho^2$.

(moist-fast)=
## Fast relaxation: saturation adjustment

Take the condensation rate large, $k_{cv} = 1/\tau$ with $\tau \to 0$, and keep every other process finite.

**The fast subsystem.** At fixed $(h, \mathbf M)$, hence fixed $\varpi$, the reaction $c \rightleftharpoons v$ alone is the
pointwise ODE ($r = j_{cv}/h$)

$$
\dot q_v = r, \qquad \dot q_c = -r, \qquad \dot\theta = \frac{L}{\varpi}r .
$$

It conserves the water $w = q_v + q_c$ and the energy per unit mass $e = \varpi\theta - Lq_v$, so trajectories lie on a
segment of constant $(e, w)$. Along it $\mathrm d\eta/\mathrm dq_c = -\mathcal A_{cv}$: the fast flow is a gradient ascent
of $\eta$ at constant energy and water. For the DIMSWE entropy the supersaturation $\delta = q_v - q_\mathrm{sat}$ obeys

```{math}
:label: moist-gamma

\dot\delta = -\frac{m\,\delta}{\gamma\tau}, \qquad \gamma = \Big(1 + \frac{\alpha L q_\mathrm{sat}}{g\varpi}\Big)^{-1} \in (0, 1):
```

latent heating moves $q_\mathrm{sat}$ towards $q_v$, so the effective relaxation time is $\gamma\tau$ ($\gamma$ is the
moist-adiabatic factor; 0.71 for $q_0 = 0.002$, 0.42 for $q_0 = 0.007$ in the double vortex).

**The limit is constrained entropy maximization.** For a strictly concave $\eta$, each segment has one maximizer of $\eta$,
characterized by the complementarity (KKT) conditions

```{math}
:label: moist-kkt

q_c \ge 0, \qquad q_v \le q_\mathrm{sat}, \qquad q_c\,(q_\mathrm{sat} - q_v) = 0 ,
```

and it is the global attractor of the fast flow, reached in time $O(\gamma\tau)$. This energy-conserving projection
$\Pi_E$ is the metriplectic content of instantaneous saturation adjustment. In the limit $j_{cv}$ stays finite while
$\mathcal A_{cv} = O(\tau)$, so the entropy production vanishes: cloudy air follows a reversible moist adiabat.

**The reduced system** (formally, by Tikhonov's theorem where the slow manifold attracts uniformly, i.e. away from cloud
edges) is the dynamics with the net condensation rate $\mathcal C$ as the multiplier that keeps {eq}`moist-kkt`. In cloud,

$$
\mathcal C = \gamma\,q_\mathrm{sat}\,D_t\ln\varpi = \gamma\,q_\mathrm{sat}\,\frac{-h\nabla\cdot\mathbf u + 2\mathbf u\cdot\nabla b}{h + 2b}:
$$

convergence and upslope flow condense. The ideal part of the limit is again Lie–Poisson, in the variables
$(h, \mathbf M, \mathcal S, Q_v + Q_c)$, with the equilibrium internal energy
$e_\mathrm{eq} = \min_{0 \le Q_c \le Q_T}[\varpi h\vartheta + \sum_\alpha L_\alpha Q_\alpha]$, which is $C^1$ across cloud edges; it is
softer in cloud, which lowers the gravity-wave speed in saturated regions, as in the convective moist shallow-water
models (Bouchut et al., 2009).

**One Newton step.** A Lie splitting "transport, then project with $\Pi_E$" is first order for the reduced system. The
projection solves $q_v - \varepsilon - q_\mathrm{sat}(\theta - (L/\varpi)\varepsilon, \varpi) = 0$ for the condensed amount
$\varepsilon$. Its first Newton iterate from $\varepsilon = 0$ is $\varepsilon_1 = \gamma(q_v - q_\mathrm{sat})$ with $\gamma$ of
{eq}`moist-gamma`, and evaporation is capped by the cloud, $\varepsilon \ge -q_c$ (the linearized KKT corner). The error is
quadratic in $\delta$, and the iteration converges quadratically to $\Pi_E$.

(moist-threewayphysics)=
## The fast limit in DIMSWE: `threewayphysics`

{py:class}`~dimswe.physics.ThreeWayPhysics` is this projection, as an `Euler` stage of a `LieSplit` scheme (rates are the
increments of one step over $\Delta t$):

1. `newton_iterations` unrolled Newton steps of $\Pi_E$ ({py:func}`~dimswe.thermodynamics.saturation_adjustment`):
   condensation or evaporation heats by $L/\varpi$ with the **discrete** $\varpi$ (the projected $B_S$ on CF/LP, the
   pointwise $\tfrac12 h + b$ on H1), so each step conserves $\int B_S\Theta - L\int Q_v$ and water to round-off; one
   step is the structure of the earlier scheme, three reach round-off on the test cases;
2. autoconversion at the physical rate $k_r(q_c^+ - q_p)_+$ on the cloud $q_c^+$ left after the adjustment, capped by it.

With `r_c` and `r_e` below 1 a step makes only a fraction of the adjustment, $\varepsilon \to r_c\varepsilon$ when condensing and
$r_e\varepsilon$ when evaporating. Energy and water are conserved as before, since the whole increment is scaled, and the
entropy does not decrease, since it is concave along the adjustment and largest at its end. This imitates a finite
rate: by {eq}`moist-gamma` with $m = 1$, the excess decays by $e^{-\Delta t/(\gamma\tau)}$ in a step, so

$$
r = 1 - e^{-\Delta t/(\gamma\tau)}
$$

({py:func}`~dimswe.thermodynamics.relaxation_factor`). It holds for condensation; evaporation from thin cloud is slower,
because of the switch $m$. The factors belong to the time step, so values fitted at one step do not carry over to another.

In entropy form the `Eta` source is the entropy change of the same step, $h[\eta(\theta + \Delta\theta, q_v + \Delta q_v) - \eta(\theta, q_v)]/\Delta t$,
so both forms give the same state. `threewaymetric` with growing $k_{cv}$ approaches the converged `threewayphysics`.

The earlier DIMSWE scheme followed the split-physics moist thermal model (Zerroukat and Allen, 2015; Hartney et al., 2024):
heating with the constant $\beta^2 = gL_D$, the saturation function with $h + b$, and autoconversion
$\gamma_r(q_c - q_p)_+/\Delta t$. Its Euler step with relaxation time $\Delta t$ is exactly one Newton step of $\Pi_E$ for
the DIMSWE entropy after two substitutions, $\beta^2 \to L/\varpi$ and $h + b \to h + 2b$: its factor $\gamma_v$ is the
moist-adiabatic $\gamma$, and its evaporation cap is the KKT corner. Without them the scheme changes the moist energy at the
rate $\beta^2\int h(\varpi - \varpi_0)(E - C)$, with $L = \beta^2\varpi_0$, and the quantity it conserves pointwise is the
equivalent buoyancy $\theta - \beta^2q_v$, the prognostic variable of the integrated-physics formulation of
Hartney et al. (2026), rather than an entropy: a function of $\theta$, $q_v$ conserved by that heating cannot have
a vanishing affinity unless $\varpi$ is constant. The current scheme makes both substitutions.

| | DIMSWE now (`threewayphysics`) | earlier scheme |
| --- | --- | --- |
| latent heating | $\dot\theta = (L/\varpi)(E - C)$ | $\dot\theta = \beta^2(E - C)$ |
| saturation | $q_0H_0 e^{\alpha(1 - \theta/g)}/(h + 2b)$ | $q_0H_0 e^{20(1 - \theta/g)}/(h + b)$ |
| adjustment | Newton steps of $\Pi_E$ (`newton_iterations`) | one Newton step |
| autoconversion | $k_r(q_c^+ - q_p)_+$, physical rate | $\gamma_r(q_c - q_p)_+/\Delta t$ |
| energy | $H - L\int Q_v$ conserved per step | changes by $\beta^2\int h(\varpi - \varpi_0)(E - C)$ |
| conserved by the physics | $\eta$ in the limit, water | $\theta - \beta^2 q_v$, water |

The old parameters convert as $L = gL_D H_0/2$ (0.01 in model units, {doc}`shallow_water_scaling`, for $L_D = 10$ and
$q_0 = 0.002$, i.e. $\varpi_0 = H_0/2$) and $k_r = \gamma_r/\Delta t$ (0.146 for 0.001 per step of 6.86e-3); the old keys raise errors that give these conversions.

(moist-discrete)=
## Discrete structure, stiffness and learned components

- **Discrete derivatives.** The bracket and the fast-limit heating use the derivatives the dynamics uses: the projected
  $B_S$ (or $B_\mathrm{Eta}$, $B_{Q_v}$) on CF/LP, and on H1 the pointwise $B_S = \tfrac12 h + b$, which lies in the CG
  $S$ space. The affinities use projected entropy derivatives $P(\eta_\theta)$, $P(\eta_{q_v})$
  ({py:class}`~dimswe.entropies.MoistEntropy`). All sources are one integrand on one quadrature rule. So
  $(H, \cdot) = 0$, water conservation and $\dot S = \sum_\rho\int\Lambda_\rho\mathcal A_\rho^2 \ge 0$ hold to round-off
  before time discretization. The switch $m$ takes $q_\mathrm{sat} - q_v$ from the discrete affinity as well, so evaporation
  stops with the cloud also where the projections shift the saturation curve ({ref}`metri-threewaymetric`).
- **Stiffness.** The phase change is stiff, and the relative condensate scale bounds its Jacobian: the stage step must
  satisfy $k_{cv}\,\Delta t_\mathrm{sub}\max(16/(9\gamma), 1/\kappa) \le z$, with $z$ = 1.6 (`SSPRK33`), 2.8 (`RK4`),
  7.2 (`SSPRK63`). The model warns when a cfg exceeds it ({ref}`cfg-threewaymetric`).
- **Learned mobilities** (`threewaymetric.networks.mobility`) multiply $\Lambda_\rho$ by a positive network factor:
  the force is unchanged, so energy, water and the second law hold for any weights ({ref}`metri-learned-mobility`).
- **Learned energies** in entropy form learn $\varpi h\vartheta$ and so $T = B_\mathrm{Eta}$ and $\mu_v = B_{Q_v}$: the
  saturation curve that `threewaymetric` relaxes to is learned with the energy ({ref}`metri-learned-entropy`). The fast
  limit `threewayphysics` uses the analytic equation of state and is not used with them.
- **Learned rates** (`neuralthreewayphysics`) keep the structure of `threewayphysics` (energy and water for any network),
  but rates that are not of the form $\Lambda\mathcal A$ do not guarantee the second law ({ref}`metri-learned-physics`).
- **Black-box sources** (`blackboxphysics`) guarantee nothing; conservation can be asked for with penalties in training
  ({ref}`metri-black-box`).

(moist-references)=
## References

- F. Bouchut, J. Lambaerts, G. Lapeyre and V. Zeitlin (2009). Fronts and nonlinear waves in a simplified
  shallow-water model of the atmosphere with moisture and convection. *Physics of Fluids* 21, 116604.
- C. J. Cotter, D. D. Holm and O. D. Street (2026). Variational derivation of a moist thermal rotating shallow water
  model. arXiv:2606.26353.
- P. J. Dellar (2003). Common Hamiltonian structure of the shallow water equations with horizontal temperature
  gradients and magnetic fields. *Physics of Fluids* 15, 292–297.
- C. Eldred, T. Dubos and E. Kritsikis (2019). A quasi-Hamiltonian discretization of the thermal shallow water
  equations. *Journal of Computational Physics* 379, 1–31.
- M. Grmela and H. C. Öttinger (1997). Dynamics and thermodynamics of complex fluids. I. Development of a general
  formalism. *Physical Review E* 56, 6620–6632.
- N. Hartney, T. M. Bendall and J. Shipton (2024). Exploring forms of the moist shallow water equations using a new
  compatible finite element discretisation. arXiv:2409.07182.
- N. Hartney, T. M. Bendall and J. Shipton (2026). Exploring physics-dynamics coupling using moist shallow water
  equations. arXiv:2605.00920.
- P. J. Morrison (1986). A paradigm for joined Hamiltonian and dissipative systems. *Physica D* 18, 410–419.
- P. Ripa (1993). Conservation laws for primitive equations models with inhomogeneous layers. *Geophysical &
  Astrophysical Fluid Dynamics* 70, 85–111.
- M. Zerroukat and T. Allen (2015). A moist Boussinesq shallow water equations set for testing atmospheric models.
  *Journal of Computational Physics* 290, 55–72.
