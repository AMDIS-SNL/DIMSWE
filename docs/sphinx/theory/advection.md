# The advection model

% Labels are prefixed with "adv-" because Sphinx section and equation labels are global. The macros
% \dd, \div, \grad, \curl and \ip are defined in conf.py (mathjax3_config).

*Linear transport of differential forms by a prescribed velocity.*

The advection model (`model.type: advection`, {py:mod}`dimswe.advection`) solves

```{math}
:label: adv-equation

\partial_t a + \mathcal{L}_u a = 0
```

for a list of advected quantities $a$ with a velocity $u$ given by the initial condition. It uses the same
weak Lie derivatives as the CF and LP models ({ref}`metri-transport`), so it is a test bed for them: the
initial conditions have exact solutions for every implemented quantity type, including the vector proxies
of $k$-forms, and the statistics report the conservation and accuracy properties of the scheme. The model
is configured in {ref}`cfg-model`; the implementation plan is `todo/TODO-advection-model.md`.

(adv-quantities)=
## Quantities

Every entry of `model.quantities` is a differential form ({py:class}`~dimswe.advection_config.QuantitySpec`),
given by its degree $k$, its bundle and, for 2D 1-forms, its complex:

| Quantity | Space | $\mathcal{L}_u a$ (strong form) |
| --- | --- | --- |
| 0-form | CG | $u\cdot\grad a$ |
| density ($k = n$) | DG | $\div(a u)$ |
| 1-form, 2D `grad-curl` / 3D | $H(\mathrm{curl})$ | $\grad(u\cdot a) + (\curl a)\times u$ (3D) |
| $(n-1)$-form, 2D `curl-div` / 3D 2-form | $H(\mathrm{div})$ | $\curl(a\times u) + u\,\div a$ (3D) |
| covector-valued $n$-form (`bundle: CV`) | DGV | $\div(a\otimes u) + (\grad u)^T a$ |

The weak form is $\ip{\hat a}{\partial_t a} + \mathcal{T}_u(a, \hat a) = 0$ with the cellwise weak Lie
derivative of {py:func}`~dimswe.transport_operators.lie_derivative` (Cartan's formula, upwinded facet traces
with the switch of {ref}`metri-upwind-switch`). The quantities are uncoupled. Vector-valued forms and
covector-valued forms below top degree are not implemented by the transport operators and are rejected.

(adv-velocity)=
## The velocity

The initial condition provides $u$ as a UFL expression in the time `Constant` $t$; it is projected into
$H(\mathrm{div})$ (`velocity_space: hdiv`, continuous normal component) or vector DG (`dgv`). Two modes
(`model.velocity_mode`):

- **fixed**: one Function, projected once at $t_0$; only for steady velocities.
- **aux**: an auxiliary variable with the data-only equation $\ip{\hat u}{u} = \ip{\hat u}{u_{\mathrm{ic}}(t)}$.
  The explicit Runge–Kutta stage substitution ({doc}`time_stepping`) maps $t$ to the stage times
  $t_n + c_i\Delta t$, so every stage is transported by the velocity at its own time, and the adjoint,
  tangent-linear and second-order solves treat it like any other auxiliary variable. Its right-hand side
  does not depend on the state, so the advection stays linear in the state.

`auto` (the default) chooses `fixed` when `ufl.diff` of the velocity with respect to $t$ vanishes, and `aux`
otherwise. Both modes use the same $L^2$ projection, so they agree to round-off for steady velocities.
The velocity need not be divergence-free.

(adv-properties)=
## Conservation and the energy norm

- **Densities**: $\int a$ is conserved exactly, for any velocity and any upwinding, on periodic meshes and
  with walls; with open boundaries it changes by the boundary flux.
- **0-forms**: $\frac{\mathrm{d}}{\mathrm{d}t}\int a = \int a\,\div u$, so the total is conserved only for a
  divergence-free velocity; the discrete scheme has the same property.
- **Energy norm** $\tfrac12\|a\|^2$: conserved semi-discretely for densities and 0-forms with centred
  fluxes ($\alpha_s = 0$) and a divergence-free velocity on a periodic mesh. With upwinding it decays by the
  non-negative dissipation $\propto \alpha\,(u\cdot n)\,[a]^2$. For divergent velocities, and for the
  intermediate-degree forms, it is not conserved even in the continuum.
- **Bounds**: densities are kept non-negative by the positivity limiter ({doc}`positivity_limiter`), on by default:
  their cell means with an SSP integrator, and the state itself with the `positivitylimiter` step. Other bounds
  (maxima, and the lower-degree forms) are not preserved; the statistics report the over- and undershoots.

The densities can use the split form of {ref}`metri-split-form` (`spatial-discretization.use_split_form`). It keeps the totals, and on
affine cells with the default quadrature it equals the plain form to round-off.

(adv-boundaries)=
## Boundary conditions

On non-periodic meshes every face is natural (`model.boundary_conditions`; essential faces are rejected).
The exterior-facet transport terms use the initial condition's velocity and value at the current stage time:
inflow facets take the data, outflow facets the interior value ({py:func}`~dimswe.dg_forms.exterior_upwind_trace`).
For the initial conditions with an exact solution, `get_value(mesh, t)` *is* that solution at time $t$, so the
inflow data are exact and a bounded domain is as good as a periodic one for convergence studies. With
`boundary_data: homogeneous` the interior values are used instead. The outward flux of every density is the
statistic `boundary_flux_<a>`, built by the same code as the right-hand side, so it equals the rate of loss of
`total_<a>` to round-off.

(adv-exact)=
## Exact solutions of affine flows

For a velocity that is affine in space,

$$
u(t, x) = \alpha(t)\, A_0\,(x - c(t)) + c'(t), \qquad c(t) = c_0 + v\,t,
$$

with a constant matrix $A_0$, an amplitude $\alpha(t)$ with $\beta(t) = \int_0^t\alpha$ and a moving centre
$c(t)$, the relative position $x - c(t)$ follows the flow of $\alpha(t) A_0$. The flow map is affine, with
Jacobian $F(t) = \exp(\beta(t) A_0)$, and the solution of {eq}`adv-equation` is the pull-back of the initial
form along the back-traced point

$$
y = c_0 + G(t)\,(x - c(t)), \qquad G(t) = F(t)^{-1} = \exp(-\beta(t) A_0).
$$

With $a_0 = $ profile $\times$ the constant form that shapes the quantity, the proxies transform as

| Proxy | Exact solution $a(t, x)$ |
| --- | --- |
| 0-form | $a_0(y)$ |
| density | $\det G\; a_0(y)$ |
| covector ($H(\mathrm{curl})$ 1-form) | $G^T a_0(y)$ |
| flux ($H(\mathrm{div})$ $(n-1)$-form) | $\det G\; G^{-1} a_0(y) = \det G\; F\, a_0(y)$ |
| covector-valued $n$-form | $\det G\; G^T a_0(y)$ |

(In 2D the `grad-curl` 1-forms are covector proxies and the `curl-div` 1-forms flux proxies.) For a rotation
$A_0$ is skew, $F = R(t)$ is orthogonal and $\det G = 1$, so every vector proxy simply rotates:
$a(t, x) = R(t)\,a_0(y)$. A constant 1-form $\dd x$ or 2-form $\dd y\wedge\dd z$ turns with the flow. Strain
and shear are not orthogonal, so they distinguish the covector and flux rules. The closed forms of
$\exp(\beta A_0)$ are the Rodrigues formula (rotations; 3D about the `axis`), $\mathrm{diag}(e^{\beta\lambda_i})$
(strain) and $I + \beta A_0$ (shear, nilpotent). The exact solutions are UFL expressions in $t$, so they also
serve as inflow data at the stage times. The tests do not trust the table: they check every exact solution
against the strong equation with `ufl.diff` and {py:func}`~dimswe.differential_forms.lie_derivative_expr`.

(adv-ics)=
## Initial conditions

| `initial-conditions.name` | Velocity | Exact solution |
| --- | --- | --- |
| `advection-translation` | constant $u_0\,\hat d$ (1D/2D/3D) | $a_0(x - u t)$; profiles are periodic along periodic directions |
| `advection-rotation` | solid-body rotation (2D; 3D about `axis`), `amplitude`, `translation_velocity` | every time (affine flows); bounded or radial meshes |
| `advection-affine` | strain (`lambdas`) or shear (`gamma`), `amplitude`, `translation_velocity` | every time; bounded meshes |
| `advection-deformation` | LeVeque's swirling flow $\propto\cos(\pi t/T)$ (2D) | only at $t_0$ and $t_0 + T$ (the initial state) |
| `advection-compression` | $u_0\sin(2\pi x/L_x)\,e_x$, divergent (1D/2D) | none |

The amplitudes are `constant` ($\alpha = 1$), `cosine` ($\alpha = \cos(2\pi t/T)$, a reversing flow that returns
to the initial state at $t = T$) and `ramp` ($\alpha = t/T$). With a moving centre parallel to the 3D rotation
axis the velocity is steady and the flow is a helix. The profiles (`profiles`) are `gaussian`, `cosine-bell`,
`slotted-cylinder` (discontinuous) and `constant`, with `centers`, `width`, `amplitude_value` and
`background`; the centre offsets `cx`, `cy`, `cz` (and `width`, `amplitude_value`) are the parameters of
IC-parameter optimization.

(adv-output)=
## Statistics and diagnostics

| Statistic | For | Value |
| --- | --- | --- |
| `energy_<a>` | every quantity | $\tfrac12\int a\cdot a$ |
| `total_<a>`, `min_<a>`, `max_<a>` | 0-forms, densities | $\int a$; extrema over the degrees of freedom (nodal values for Lagrange elements) on all ranks |
| `l2error_<a>` | with an exact solution | $\|a - a_{\mathrm{exact}}(t)\|$; NaN where the exact solution is unknown |
| `boundary_flux_<a>` | densities, natural faces | the outward flux |
| `<a>_cellmean_min/max`, `<a>_cellmin_min/max` | densities | positivity measures |
| `<a>_limited_fraction`, `<a>_theta_min`, `<a>_limited_min` | limited densities | activity of the limiter ({ref}`pl-diagnostics`) |
| `positivity_courant` | any limited density | positivity Courant number ({ref}`pl-diagnostics`) |

The diagnostics are the velocity at the output time and its divergence, the exact solution and the error of
every quantity (where known), and the positivity fields. `plot_model.py` plots the statistics per quantity
and, in 1D and 2D, animations and a numerical-vs-exact pair ({py:mod}`dimswe.plotting.plot_advection`);
`workflows/advection_convergence.py` runs refinement studies against the exact solutions ({doc}`../user_guide/workflows`).

## Limitations

- Natural faces only; strong (essential) inflow data are future work.
- Only positivity of the densities is preserved (by the limiter); other bounds are reported, not preserved.
- The velocity parameters are not optimizable (they are frozen at the model's own initial condition).
- Vector-valued forms and covector-valued forms below top degree are not implemented.
- 3D fields are not plotted (statistics only).
