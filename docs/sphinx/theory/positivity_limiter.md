# The positivity limiter

% Labels are prefixed with "pl-" because Sphinx section and equation labels are global. The macros
% \dd, \div, \grad, \curl and \ip are defined in conf.py (mathjax3_config).

*A differentiable, conservative positivity-preserving limiter for DG densities.*

DG transport of a density $q$ (a top-degree form) does not keep $q \ge 0$: the polynomial on a cell
undershoots next to steep gradients, and the cell means can follow. The limiter of
{py:mod}`dimswe.positivity_limiter` is a smoothed version of the scaling limiter of Zhang and Shu (2010). It
is written in pure UFL, plus one level of aux variables, so the adjoint, tangent-linear and second-order adjoint
steps differentiate it exactly. It is configured by `spatial-discretization.positivity_limiter`
({ref}`cfg-positivity-limiter`). It applies to the densities of the advection model, the DG tracers of the H1
model and the densities of the CF and LP models (`Eta` and, in entropy form, `Qv` by other bounds, see
{ref}`pl-ratio`).

(pl-scaling)=
## Scaling towards the cell mean

On a cell $K$ with mean $\bar q$ (the model's own discrete mean),

```{math}
:label: pl-limited

\Lambda(q) = \bar q + \theta_K\,(q - \bar q), \qquad \theta_K = \frac{\bar q}{\bar q + N_K},
```

where $N_K$ is a smooth upper bound of the largest negative part of $M$ bound values $v_j$ of $q$ on the cell
({ref}`pl-bounds`):

- the smooth negative part $n_\delta(x) = \tfrac12\left(\sqrt{x^2 + \delta^2} - x\right) > \max(0, -x)$, with
  the width $\delta$ (`width`, a pure number, default $10^{-6}$);
- the smooth maximum $N_K = s\left(\sum_j (n_\delta(v_j)/s)^p + (\eta/s)^p\right)^{1/p}$, with $\eta = 10^{-12}\delta$
  and a scale $s$ that keeps every ratio at most one. The exponent $p(M) = \lceil \ln M / \ln(1 + \varepsilon)\rceil$
  grows with $M$, so that $N_K$ overestimates the largest negative part by at most $\varepsilon$ (`bound_slack`,
  default 0.1).

Properties:

1. **Conservative:** $\theta_K$ is constant on the cell, so $\int_K \Lambda(q) = \int_K q$.
2. **Positive where the bound applies:** if $\bar q \ge 0$, then $\bar q + \theta_K (v_j - \bar q) \ge 0$ for every
   bound value, because $\bar q - v_j < \bar q + N_K$.
3. **Smooth and always defined:** $\bar q$ is a convex combination of the $v_j$, so $\bar q + N_K > 0$ also for
   $\bar q < 0$. There are no conditionals.
4. **Near the identity:** if all $v_j \ge c > 0$, then $1 - \theta_K \lesssim (1 + \varepsilon)\,\delta^2/(4 c \bar q)$.
5. **Homogeneous:** $\Lambda_{s\delta}(s q) = s\,\Lambda_\delta(q)$.

`kind: exact` replaces $\theta_K$ by the classical $\min\left(1, \bar q/\max(\bar q - \min_j v_j, \tau)\right)$, for
reference runs; it is not differentiable.

(pl-bounds)=
## Bounds

**Bernstein** (`bound: bernstein`, the default). The density spaces of every family are identity-mapped, so on a
cell $q$ is a polynomial in the reference coordinates $\xi$ (`CellCoordinate`) of degree $k$, and
$q = \sum_j b_j B_j(\xi)$ in the Bernstein basis of the reference cell: products of simplex Bernstein bases on
intervals, triangles, tetrahedra, quadrilaterals, hexahedra, prisms and extruded cells
({py:mod}`dimswe.bernstein_basis`).

- The coefficients $b_j = \int_{\hat K} q\,\psi_j \dd\xi$, with $\psi_j$ the exact L² dual basis, are one diagonal
  DG0 aux equation per coefficient. The integrand is multiplied by $|\det J|^{-1}$, which makes it a polynomial
  of degree $2k$ in $\xi$ for every geometry (affine, bilinear, curved, immersed); {py:mod}`dimswe.bernstein`.
- Since $B_j \ge 0$ and $\sum_j B_j = 1$, $\min_j b_j \le q(x) \le \max_j b_j$ **on the whole cell**. So the bound
  values are $v_j = b_j$, and $\Lambda(q) \ge 0$ everywhere on the cell.
- The mean is $\bar q = \sum_j \beta_j b_j$ with $\beta_j = Q_K(B_j)/Q_K(1)$ in the model's quadrature $Q_K$, so the
  limiter conserves exactly the mass the scheme conserves.

**Zhang–Shu points** (`bound: zhang-shu`). The bound values are the point values on a set $S_K$ that contains every
facet quadrature point of the model, with weights $\omega \ge 0$ that decompose the cell mean exactly
({py:mod}`dimswe.zhang_shu_points`).

- The point sets are built at setup for every cell type, by a linear program that maximizes the positivity CFL
  fraction. It reproduces the Gauss–Lobatto constructions in 1D (1/2, 1/6, 1/6, 1/12 for $k = 1, \dots, 4$).
- $\Lambda(q) \ge 0$ holds at the points only, but smooth solutions are not limited for $k \ge 2$. The Bernstein
  coefficients lie below the true minimum by $O(h^2)$ near a smooth zero.
- `extra_points: [volume]` adds the model's cell quadrature points to the set.
- The sum over the points is one auxiliary variable, with the fixed scale $s = \sqrt{\delta/2}$ instead of the scale
  above. The adjoints need it and its square in floating-point range, so `exponent: auto` is at most
  $145 / \log_{10}(50 s/\delta)$ (31 at the default width) and the sum has the floor $10^{-145}$. With several hundred
  points $N_K$ then overestimates by about 20% instead of 10%, and $N_K$ is at least about $\delta/50$.

(pl-cfl)=
## Positivity of the cell means

With a monotone facet flux, forward Euler on $\Lambda(q)$ keeps every cell mean non-negative if the positivity
Courant number

$$
\nu_K = \Delta t \max_j \frac{\int_{\partial K} \lambda\, B_j \dd s}{Q_K(B_j)} \le 1
$$

(Bernstein; $\lambda \ge |u\cdot n|$). For the point sets, $\nu_K$ is $\Delta t\,\lambda w_{F,i}/\omega_{F,i}$
instead. Examples: $\Delta t\,\lambda/\Delta x \le 1/(k+1)$ in 1D with the Bernstein bound, against $1/6$ for
DG2 with the point set.

CF/LP tracers and water with `flux: consistent` ({ref}`metri-consistent-tracers`) have a condition of their own, because their flux
is the depth's facet value $\tilde h$ times that of the ratio to the depth. With $u_n$ outward from $K$ and the limited depth $h_K$ in $K$,

$$
\nu_K = \Delta t \max_j \frac{\int_{\partial K} \frac{\tilde h}{h_K}\,\frac{u_n + \lambda}{2}\, B_j \dd s}{Q_K(B_j)} \le 1 .
$$

With full upwinding $\tilde h = h_K$ where the flow leaves $K$, and this is no stricter than the condition above except where $|u_n|$ is of the order of
$\delta_u$ next to a much deeper neighbour. With `alpha_density` below 1 the neighbour's depth enters: for a centred depth the factor is $(1 + h_{\mathrm{nb}}/h_K)/2$, for example 5.5 if the
neighbour downstream is 10 times as deep.

An SSP integrator with coefficient $C$ keeps every stage mean non-negative for $\nu_K \le C$, because every stage
evaluates the transport on $\Lambda(\text{stage})$. Non-SSP methods (`RK4`, the Kinnmark–Gray methods) are
therefore rejected for the term that advances limited densities. The error message names an SSP replacement,
`SSPKG64` for `RK4`, whose imaginary-axis stability these models need. The linear stability limit of the
integrator still applies and can be the stricter of the two.

(pl-fluxes)=
## Fluxes

**Densities without a diamond term.** Advection densities and H1 tracers, and CF/LP inactive densities with `flux: llf`, use the smooth
local Lax–Friedrichs flux on the facet normal velocity $u_n = u_f\cdot n^+$
(`flux: llf`, {py:func}`~dimswe.dg_forms.llf_facet_flux`):

$$
\hat F = u_n\,\{\Lambda q\} + \tfrac12\,\lambda(u_n)\,\left(\Lambda q^+ - \Lambda q^-\right), \qquad
\lambda = \sqrt{u_n^2 + \delta_u^2} \ge |u_n|,
$$

with $\delta_u$ = `upwind_width`. It is monotone and smooth, so the cell means stay non-negative exactly and the
scheme stays differentiable. `flux: sign` uses exact upwinding instead. The CF/LP inactive densities (tracers and water) use by default the
flux of the depth times the upwinded ratio to the depth, which is also monotone and smooth and keeps constant mixing ratios
(`flux: consistent`, {ref}`metri-consistent-tracers`).

**CF/LP active densities** ($h$, $S$; $h$ and $Q_v$ in entropy form) cannot have a flux that is both smooth and
monotone. The diamond term is linear in the momentum test function, and the energy cancels only if it uses the
same facet value as the transport term. So the transport flux must be of trace form $u_n \tilde a$, and
monotonicity then needs the trace weight to jump where $u_n = 0$.

- **`active_flux: smooth`** (the default) keeps the bracket's smooth switch. It is differentiable, and the cell
  means can lose at most $\Delta t \int_{\partial K} \kappa(u_n)\,\tilde q_{\mathrm{out}}$ per forward Euler step, with
  $\kappa \le c_s \delta_u$ ($c_s \approx 0.14$ for `tanh`), only next to a fuller neighbour where $|u_n| \lesssim \delta_u$.
  This is for `alpha_density: 1`. With a smaller weight $\alpha_h$, $\kappa$ is about $(1 - \alpha_h)|u_n|/2$ everywhere (with `active_flux: sign` as well), so **no time step guarantees that
  the depth and the other active densities stay non-negative**, and `positivity_courant` does not show it. The condition of the consistent tracers holds as long as the depth stays positive.
- **`active_flux: sign`** gives exact positivity and is not differentiable where $u_n$ vanishes.

Either way, $\Lambda(a)$ replaces $a$ in both the transport and the diamond term with the same trace, so the energy
cancels exactly, for any $\Lambda$. Limited densities decide the upwind side on the transport velocity's own facet
normal component ($\{u\}\cdot n$ in LP, $\{F\}/\{\rho\}\cdot n$ in CF), so that the flux is monotone where it can be.

(pl-state)=
## Part 1 and Part 2

- **Part 1, inside the right-hand side:** every stage transports $\Lambda(q)$. After a step the cell means are
  non-negative, but the state's point values need not be.
- **Part 2, on the state:** the forcing term `positivitylimiter` ({py:class}`~dimswe.positivity_limiter.PositivityLimiter`)
  has the right-hand side $-(\hat q, (\Lambda(q) - q)/\Delta t)$. As its own `LieSplit` entry with `Euler` and one
  substep it gives $x_{n+1} = \Lambda(x_n)$, so after it the state itself is non-negative where the bound applies.
  - It is allowed for the advection densities, the H1 tracers and the CF/LP inactive densities.
  - It is not allowed for active densities, because $H(\Lambda(x)) \ne H(x)$.
- **The initial state:** with `initial_condition: true` (the default) the projected initial state is limited once
  ({py:class}`~dimswe.positivity_limiter.InitialStateLimiter`).
  - The `ic-params` map applies the same limiter, with its exact first and second derivatives
    $\Lambda'[d] = D\Lambda[(d, A'd)]$ and
    $\Lambda''[d_1, d_2] = D^2\Lambda[(d_1, A'd_1), (d_2, A'd_2)] + D_A\Lambda[A''[d_1, d_2]]$, where $A$ are the bound aux.

(pl-ratio)=
## Entropy form: bounds on $\eta$ and $q_v$

The transport carries $\eta = \mathtt{Eta}/h$ and $q_v = Q_v/h$ with the flow, so it should not create new extrema of them. In
entropy form ({py:mod}`dimswe.ratio_limiter`) a density $A = h\varphi$ with mean ratio $\bar\varphi = \bar A/\bar h$ is transported as

$$A_L = \bar\varphi\,\Lambda(h) + \theta\,(A - \bar\varphi h), \qquad \theta = \frac{1}{1 + N}, \qquad
N \approx \max_j \frac{(\text{violation of a bound by coefficient } j)}{(\text{room of the mean to that bound})}.$$

- $A_L$ keeps the cell mean and satisfies $\varphi_{\min}\Lambda(h) \le A_L \le \varphi_{\max}\Lambda(h)$ on the whole cell. In cells that satisfy
  their bounds $\theta = 1$ up to $O(\delta^2)$.
- For $A = \varphi_0 h$, $A_L = \varphi_0\Lambda(h)$ exactly, so the lake at rest stays balanced for any width. A shift of the entropy's datum
  changes nothing.
- $A_L$ enters the transport and the diamond term with the same trace, so the energy still cancels exactly.

**Local bounds** come from the cell means at the start of the step: the extrema of $\bar\varphi$ over the cells within two
facets. They are step fields: computed once per step, frozen over its stages, and differentiated exactly by the
adjoint, tangent and second-order steps ({py:class}`dimswe.timestepping.StepFields`).

- `ratio_bounds: relaxed` (default) widens them by the local curvature of $\bar\varphi$ where its sign is the same within two
  facets. Smooth data are then transported as without a limiter. At jumps the means can overshoot by a few percent, so this
  is not a strict maximum principle.
- `ratio_bounds: strict` does not widen them. No new extrema appear (up to the width), but smooth extrema are clipped.
- `ratio_limits` adds fixed limits. Use them only without entropy or moisture sources.
- $q_v \ge 0$ holds in every case.

**The state.** The transport sees only $A_L$, so at jumps the state's values within a cell would drift far from the bounds. The
forcing term `ratiolimiter` limits the state itself after the transport. This mixes $\varphi$ within a cell, which
releases energy, since the energy per mass is convex in $(\eta, q_v)$. The energy is returned to the cell as heat, a uniform
increase of $\eta$. So every cell keeps its $h$, $Q_v$ and energy, and entropy grows by mixing. (Where $h$ varies within a cell, single
cells can lose a very small amount of entropy.) With a learned Hamiltonian
the energy that is kept is the learned one, as long as the learned temperature is at least half of the analytic one.

(pl-diagnostics)=
## Diagnostics

Runs with limited densities write these statistics ({py:mod}`dimswe.limiter_diagnostics`):

| Statistic | Meaning |
| --- | --- |
| `positivity_courant` | $\max_K \nu_K$ for the step of the integrator that transports the limited densities (`dt` divided by its subcycles), the largest over the densities, each with the condition of its flux ({ref}`pl-cfl`) |
| `<dens>_limited_fraction` | fraction of the cells where the limiter raises the whole-cell minimum by more than the width |
| `<dens>_theta_min` | smallest $\theta_K$ over those cells (1 without any) |
| `<dens>_limited_min` | domain minimum of the whole-cell lower bound of $\Lambda(q)$ |

and the DG0 field `<dens>_theta`.

In entropy form, `Eta` and `Qv` are limited by their ratios to $h$ ({ref}`pl-ratio`) and have these instead, with the
local bounds of a step that starts at the state:

| Statistic | Meaning |
| --- | --- |
| `<dens>_limited_fraction` | fraction of the cells where the limiter of the transport acts: a Bernstein coefficient leaves the local bounds by more than the width |
| `<dens>_theta_min` | smallest $\theta_K$ over those cells (1 without any) |
| `<dens>_ratio_min`, `<dens>_ratio_max` | domain extrema of the cell-mean ratios $\bar\eta$ and $\bar q_v$ |

and the DG0 fields `Eta_theta` and `Qv_theta`. Without entropy or moisture sources the extrema of the cell means do not grow with
`ratio_bounds: strict`; with `relaxed` they may grow a little at jumps.

Like all statistics, the fractions and factors describe the state at the end of a step. With a `ratiolimiter` (or
`positivitylimiter`) stage that state has just been limited, so they show what later stages of the split, such as phase
change, have undone, not how much the limiter did during the step. `Eta_limited_fraction` is then often 0.

- **The Courant number:** the cell means are guaranteed to stay non-negative while it is at most the SSP coefficient
  of the method. A larger value gives one warning. The condition is sufficient, not necessary, so the means may stay
  non-negative anyway.
- It uses the velocity of the state at the output steps ($v$, $m/h$ or the prescribed velocity). The brackets
  transport with the projected flux of every stage, which differs from it by the projection error.
- `<dens>_limited_min` is non-negative with the Bernstein bound while the cell means are. With the point set,
  positivity holds at its points only, so it may be slightly negative.
- With natural faces, `boundary_flux_<dens>` is the flux of $\Lambda(q)$, as in the right-hand side, so it equals the rate
  of change of `total_<dens>`. In entropy form the fluxes of `Eta` and `Qv` use their ratio-limited values
  ({ref}`pl-ratio`) in the same way, with the local bounds of a step that starts at the state.

Checks at setup: the boundary data of limited densities must be non-negative at the initial time (time-dependent data
are not checked later), and the quadrature weights positive. A density whose largest value is below $10^3$ widths
gives a warning, since it would be limited nearly everywhere.

(pl-units)=
## Units and scope

- **Pure numbers:** the width and the smoothing are pure numbers, relative to densities of order 1. The densities of the
  thermal shallow-water models are of that order in their units ({doc}`shallow_water_scaling`).
- **Lake at rest:** the same width for $h$ and $S$ keeps the lake at rest exactly balanced, since $\Lambda$ is
  homogeneous and the rest-state buoyancy is 1 in model units.
- **`Eta`:** never positivity-limited, because an entropy's datum is arbitrary. The entropy form limits it, and `Qv`,
  by bounds on their ratios to $h$ ({ref}`pl-ratio`).
- **Out of scope:** CG transport, wetting and drying, and limiting the momentum or lower-degree forms.

References: X. Zhang and C.-W. Shu, *J. Comput. Phys.* 229 (2010) 3091–3120 and 8918–8934; X. Zhang, Y. Xia and
C.-W. Shu, *J. Sci. Comput.* 50 (2012); M. Ainsworth, G. Andriamaro and O. Davydov, *SIAM J. Sci. Comput.* 33
(2011).
