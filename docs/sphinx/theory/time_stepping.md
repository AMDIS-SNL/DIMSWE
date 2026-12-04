# Time stepping

% Written from dimswe/timestepping.py (GeneralRK, LieSplittingIntegrator), dimswe/assembly.py and the
% design notes in docs/hessian_vector_products.md. Keep in sync with them. Labels are prefixed "ts-".

All time-dependent models are advanced by the integrators of {py:mod}`dimswe.timestepping`: explicit
Runge–Kutta methods ({py:class}`~dimswe.timestepping.GeneralRK`) and compositions of them
({py:class}`~dimswe.timestepping.LieSplittingIntegrator`). Besides the forward step, every integrator
provides the three linearized steps the {doc}`optimization <optimization>` needs: the discrete adjoint
step, the tangent-linear step and the second-order adjoint step. All of them are derived from the same
weak forms, so the derivatives are exact for the discrete scheme.

(ts-system)=
## The semi-discrete system

A model ({doc}`metriplectic`, {doc}`advdens_h1`) provides two kinds of variables:

- the **state** $x$ (velocity or momentum and the densities), with its mass matrix $M$;
- **auxiliary variables** $W$ that are defined by the state at every instant and are solved for, not
  advanced: the projected functional derivatives of the CF and LP models ($F$, $u$, $B_h$, $B_S$) and the
  hyperviscosity Laplacians $Q_q$.

With model coefficients $\theta$ (for example the hyperviscosity or physics parameters with
`treat_as_coeffs: true`), the semi-discrete equations are

```{math}
:label: ts-semidiscrete

M\,\dot x = f(x, W; \theta), \qquad L_W(x; \theta)\, W = g(x; \theta),
```

where $f(x, W;\theta)[\hat x] = -\mathrm{rhs}(x;\hat x)$ is the model's weak right-hand side (with the
sign convention of {eq}`metri-weak`), and $L_W W = g$ collects the auxiliary equations, each given by the
model as a pair of forms (`compute_aux_expressions`: left-hand side and right-hand side). For the
projections, $L_W$ is a mass matrix. The left-hand side must be linear in $W$, but it may depend on the
state and the coefficients: the potential vorticity of the CF `upwind_v: false` variant has
$L_W(x)\,q = (\hat q, h\, q)$. We write $R_W(x, W;\theta) = L_W(x;\theta)\,W - g(x;\theta)$ for the
auxiliary residual.

(ts-rk)=
## Explicit Runge–Kutta methods

For a Butcher tableau $(A, b, c)$ with $s$ stages, {py:class}`~dimswe.timestepping.GeneralRK` takes one step
$x_{n+1} = N(x_n;\theta)$ as

```{math}
:label: ts-rk

\begin{aligned}
\xi_i &= x_n + \Delta t \sum_{j<i} A_{ij} F_j, \qquad t_i = t_n + c_i \Delta t,\\
L_W(\xi_i; \theta)\, W_i &= g(\xi_i; \theta),\\
M F_i &= f(\xi_i, W_i; \theta),\\
x_{n+1} &= x_n + \Delta t \sum_i b_i F_i .
\end{aligned}
```

Each stage is two linear solves: one for the auxiliary variables and one mass solve for the stage derivative
$F_i$. The mass matrix is constant; the auxiliary operator is constant except for state-dependent left-hand
sides, which are reassembled for every solve (see {ref}`ts-implementation`). The methods selectable with `timestepping.method` are:

| `method` | Stages | Order | $c$ | $b$ |
| --- | --- | --- | --- | --- |
| `Euler` | 1 | 1 | $(0)$ | $(1)$ |
| `RK4` | 4 | 4 | $(0, \tfrac12, \tfrac12, 1)$ | $(\tfrac16, \tfrac13, \tfrac13, \tfrac16)$ |
| `SSPRK3` | 3 | 3 | $(0, 1, \tfrac12)$ | $(\tfrac16, \tfrac16, \tfrac23)$ |
| `SSPRK43` | 4 | 3 | $(0, \tfrac12, 1, \tfrac12)$ | $(\tfrac16, \tfrac16, \tfrac16, \tfrac12)$ |

`SSPRK3` is the three-stage strong-stability-preserving method of Shu and Osher, and `SSPRK43` the
four-stage, third-order SSP method. `GeneralRK` classifies a tableau as explicit, diagonally implicit or fully
implicit, but only explicit tableaux are implemented: the others raise `NotImplementedError` when the
integrator is built.

(ts-liesplit)=
## Lie splitting

{py:class}`~dimswe.timestepping.LieSplittingIntegrator` (`method: LieSplit`) splits the right-hand side into
groups of terms and composes one integrator per group:

$$
N = N_S \circ \cdots \circ N_1, \qquad
N_k = \big(N^{\mathrm{RK}_k}_{\Delta t/m_k}\big)^{m_k}.
$$

Sub-integrator $k$ uses the method `timestepper_list[k]` with only the terms `termlist[k]` (`model` for the
Hamiltonian dynamics, or forcing-term names such as `hyperviscosity`), and advances them over the whole step
in $m_k$ = `subcycle_list[k]` substeps. This is first-order (Lie) splitting: the composition is first-order
accurate in $\Delta t$ unless the groups commute. Each sub-integrator solves for the whole auxiliary space,
but only its own terms' auxiliary variables have equations; the others are set to zero by a mass term
(`unowned_aux_identity`), which keeps direct auxiliary solves non-singular.

(ts-linearized)=
## Linearized steps

The optimization needs derivatives of one step $x_{n+1} = N(x_n;\theta)$. Each integrator provides them
as additional steps. The notation follows {doc}`optimization`; adjoints are stored as primal functions
(Riesz representers), so the dual vector of $\lambda$ is $M\lambda$.

**Adjoint step** (`take_adjoint_step`): given $\lambda_{n+1}$, compute
$(\partial N/\partial x)^T\lambda_{n+1}$ and $(\partial N/\partial\theta)^T\lambda_{n+1}$. For the RK step
{eq}`ts-rk` this runs over the stages in reverse, with stage adjoints $\mu_i$ (for $F_i$) and $\nu_i$
(for $W_i$):

$$
\begin{aligned}
M\mu_i &= \Delta t\, b_i\, M\lambda_{n+1} + \sum_{j>i}\Big(\frac{\partial f_j}{\partial F_i}\Big)^T\mu_j
          - \sum_{j>i}\Big(\frac{\partial R_{W,j}}{\partial F_i}\Big)^T\nu_j,\\
L_W(\xi_i;\theta)^T\nu_i &= \Big(\frac{\partial f_i}{\partial W_i}\Big)^T\mu_i,\\
r^\lambda_n &= \sum_i \Big(\frac{\partial f_i}{\partial x}\Big)^T\mu_i - \Big(\frac{\partial R_{W,i}}{\partial x}\Big)^T\nu_i,
\qquad
r^\theta_n = \sum_i \Big(\frac{\partial f_i}{\partial \theta}\Big)^T\mu_i - \Big(\frac{\partial R_{W,i}}{\partial \theta}\Big)^T\nu_i,
\end{aligned}
$$

and $\lambda_n = \lambda_{n+1} + M^{-1} r^\lambda_n$. The derivatives of the auxiliary equations are those of
the full residual $R_W = L_W W - g$, so a state-dependent left-hand side is differentiated as well (for a
constant $L_W$, $-\partial R_W/\partial x = \partial g/\partial x$), and the auxiliary adjoint solve uses the
transpose of the actual auxiliary operator. The partial derivatives are not written by hand: they
are `ufl.derivative`s of the stage forms. The forward stages are first recomputed from the stored state $x_n$
(or restored, see {ref}`ts-reuse`).

**Tangent-linear step** (`take_tangent_step`): given a state direction $w_n$ and a coefficient direction
$\dot\theta$, compute $w_{n+1} = (\partial N/\partial x)\,w_n + (\partial N/\partial\theta)\,\dot\theta$. It runs
the stages forward with tangent stage values:

$$
\dot\xi_i = w_n + \Delta t\sum_{j<i} A_{ij}\dot F_j,\quad
L_W\dot W_i = -\frac{\partial R_W}{\partial\xi}\dot\xi_i - \frac{\partial R_W}{\partial\theta}\dot\theta,\quad
M\dot F_i = \frac{\partial f}{\partial\xi}\dot\xi_i + \frac{\partial f}{\partial W}\dot W_i + \frac{\partial f}{\partial\theta}\dot\theta,
$$

and $w_{n+1} = w_n + \Delta t\sum_i b_i\dot F_i$.

**Second-order adjoint step** (`take_second_order_adjoint_step`): the derivative of the adjoint step itself in
the tangent direction. With the stage functional
$\Phi_n = \sum_i f_i[\mu_i] + g_i[\nu_i]$ (the stage forms acting on the stage adjoints), every adjoint equation
above is a partial derivative of $\Phi_n$; the second-order equations are the same equations for
$(\dot\mu_i, \dot\nu_i, \dot\lambda)$ plus the directional derivatives of those partial derivatives along the
tangent $\tau = (w_n, \dot F, \dot W, \dot\theta)$, for example

$$
M\dot\mu_i = \Delta t\, b_i\, M\dot\lambda_{n+1} + \frac{\partial\Phi_n}{\partial F_i}[\dot\mu,\dot\nu]
             + D\Big(\frac{\partial\Phi_n}{\partial F_i}\Big)[\tau].
$$

The step returns both the first-order increments ($r^\lambda_n$, $r^\theta_n$) and the second-order ones
($\dot r^\lambda_n$, $\dot r^\theta_n$), which the optimization accumulates into the gradient and the
Hessian-vector product.

For `LieSplit`, $N$ is a composition, so all three steps compose: the tangent step runs the
sub-integrators forward, and the adjoint steps run them backward over the substeps, carrying the substep
adjoints.

(ts-implementation)=
## Implementation

**Forms.** {py:class}`~dimswe.timestepping.GeneralRK` builds every residual once, in its constructor, from
`model.rhs` and `model.compute_aux_expressions`, written in terms of the state $x_n$ and then mapped to the
stage values {eq}`ts-rk` with `ufl.replace` (`build_stage_substitutions`). The adjoint forms are
derivatives of these residuals, and the tangent-linear and second-order forms are their directional
derivatives (`directional_derivative`). The second-order forms are built lazily, on the first tangent or
second-order call, so a plain simulation pays nothing for them.

**Solves.** Every equation of an explicit step is affine in its unknown, with an operator that is the mass
matrix of the unknown's space, or the auxiliary operator $L_W$ (or its transpose for $\nu_i$, $\dot\nu_i$).
An auxiliary operator that depends on the state, the stage values, the coefficients or the time
(`_operator_is_constant`, for example the $(\hat q, h\,q)$ of the CF q variant) cannot be factored once: its
solves use a `LinearVariationalSolver` that reassembles the operator on every solve. All other solves are an
{py:class}`~dimswe.assembly.AffineSolver`: one assembly of the residual at zero, then one solve with a shared,
factored operator. The factorizations are cached on the model ({py:func}`~dimswe.assembly.shared_mass_solver`),
so all stages, adjoints and sub-integrators of a step share one factorization per operator. With
`lump_mass: true` the operator is diagonal (or cellwise for DG) and is inverted pointwise. Right-hand sides
of repeated assemblies use {py:class}`~dimswe.assembly.PersistentAssembler`. Each fast path is checked against
the plain Firedrake solve on its first uses and falls back to it if they disagree. The PETSc options of each
solve are looked up by name in {py:data}`~dimswe.parameters.overall_solver_parameters` (`erkstage-f` for
the stage derivatives, `erkstage-aux` for the auxiliary stages, and so on).

**Essential walls.** With essential CF faces (walls, $v\cdot n = F\cdot n = 0$; see {ref}`metri-boundaries`)
the model provides homogeneous `DirichletBC`s for $v$ (`Model.get_essential_bcs`, on the state space) and for
$F$ (`get_essential_aux_bcs`, on the auxiliary space). The stage solves are then constrained: $M F_i = f_i$
becomes $M_{bc} F_i = P f_i$, with the constrained rows of the operator replaced by the identity and those of
the right-hand side zeroed ({py:class}`~dimswe.assembly.MassSolver`), and the same for the auxiliary solves.
The discrete adjoint of a constrained solve is the same constrained solve with homogeneous conditions, so
$\mu_i$, $\nu_i$ and the tangent and second-order stage solves use the same conditions. The $\lambda$
increments and the step update are unconstrained: the constrained entries of $x_n$ are carried unchanged, and
`Model.initialize` (and the initial-condition parameter map of the optimization) zero them initially.

**Stage storage.** The integrators keep their stage values in internal Functions; `reset_internal_vars`
zeroes them, and the optimization calls it before every step so that every evaluation is repeatable.

(ts-reuse)=
### Stage reuse and checkpoints

An adjoint step needs the forward stages of the step it differentiates.
By default they are recomputed from the stored state. Two mechanisms avoid recomputing them:

- Within a LieSplit step, the substep stages computed while the substep states are recomputed are stored and
  restored in the substep adjoint steps (`timestepping.reuse_stages`, default `true`).
- With the optimization's `checkpoint: stages` (the default for explicit integrators), the forward pass of a
  gradient stores the stages of every step, and the adjoint sweep stores the stage adjoints. A
  Hessian-vector product at the same point then restores them instead of solving them again.

Both store exactly the values the solves would produce, so the results are unchanged.

## Limitations

- Only explicit tableaux are implemented; the incomplete classes `KGRK2`, `KGRK3`, `SOMEDIRK` and
  `SOMEIMPLICITRK` cannot be constructed (see {doc}`../known_bugs`).
- The auxiliary left-hand side must be linear in $W$ (a nonlinear one raises `NotImplementedError`), and $g$
  must not depend on $W$. State-dependent left-hand sides are reassembled on every solve, which is slower than
  the shared factorizations.
- Essential boundary conditions are walls only (homogeneous); time-dependent data would need a lifting and an
  end-of-step reset (see `TODO-diff-forms.md`).
- With iterative stage solvers, recomputed stages match the forward pass only to the solver tolerance, so the
  derivatives are exact only to that tolerance. The Taylor tests use direct solvers.
