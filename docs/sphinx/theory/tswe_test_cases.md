# Thermal shallow-water test cases

% Labels are prefixed with "tswe-" because Sphinx section and equation labels are global.

*Balanced initial conditions for the thermal (TSWE) and moist thermal (MTSWE) shallow-water models,
and the initial saturation.*

DIMSWE's thermal shallow-water initial conditions ({py:mod}`dimswe.initial_conditions`,
{py:mod}`dimswe.tswe_initial_conditions`) are analytic UFL expressions. This page derives the balance
they are built on, describes each case, and explains the saturation setting of the moist models. The
configuration keys of every case are listed in {ref}`cfg-tswe-ics`; the implementation plan is
`todo/TODO-thermal-sw-initial-conditions.md`.

(tswe-force)=
## The pressure force and thermo-geostrophic balance

The state is the depth $h$, the velocity $u$ and the buoyancy density $S = h s$, where $s$ is the
buoyancy (reduced gravity). The formulas keep $g$, $H_0$ and $q_0$; in the units of the models
({doc}`shallow_water_scaling`) all three are 1. With bottom topography $B$ the Hamiltonian is

```{math}
:label: tswe-hamiltonian

H = \int \frac{h |u|^2}{2} + \frac{h S}{2} + S B \, \dd x ,
```

so the momentum equation has the pressure force $-G$ with

```{math}
:label: tswe-force

G = s \nabla (h + B) + \frac{h}{2} \nabla s .
```

A steady flow without curvature is in **thermo-geostrophic balance**, $f\,k \times u + G = 0$, which
has the solution

```{math}
:label: tswe-thermogeostrophic

u = \frac{1}{f}\, k \times G = \frac{1}{f}\, k \times \left( s \nabla (h + B) + \frac{h}{2} \nabla s \right)
```

for *any* $h$, $s$ and $B$, with constant or variable $f$. Since UFL can differentiate the analytic
expressions of an initial condition, one helper
({py:func}`~dimswe.tswe_ic_helpers.thermogeostrophic_velocity`) gives an exactly balanced velocity for
every geostrophic case. It reproduces `TC2`'s velocity exactly, and it gives $u = 0$ for a lake at rest
($h + B$ and $s$ constant).

(tswe-tc2-trick)=
### The `TC2` buoyancy construction, and why it fails over topography

`TC2`, `galewsky` and the `balanced` mode of `geostrophicturbulence` set the buoyancy from the depth,

```{math}
:label: tswe-tc2-trick

s = g \left( 1 + c \frac{H_0^2}{h^2} \right) ,
```

after Eldred et al. (2019). Then $s \nabla h + \frac{h}{2} \nabla s = g \nabla h$ for any $h$: the force
is that of the isothermal model, and the velocity of the isothermal balance is unchanged, while the
buoyancy varies by a few percent. With topography this no longer holds. For a lake at rest,
$h = H_\infty - B$, the force is $G = c\, g H_0^2 \nabla B / (H_\infty - B)^2 \neq 0$. So
`vortexovertopography` uses a uniform $s$ instead, and `TC5` (`TC2`'s state over a mountain) is not
exactly balanced.

(tswe-vortex)=
## The gradient-wind vortex

A radial vortex with azimuthal speed

```{math}
:label: tswe-vortex-speed

V(r) = V_0 \frac{r}{R}\, e^{(1 - r^2/R^2)/2} , \qquad \mathrm{Ro} = \frac{V_0}{f R} ,
```

(peak $V_0$ at $r = R$) is steady when $V^2/r + f V = \frac{1}{h} \frac{\dd P}{\dd r}$, with the
pressure $P = s h^2 / 2$. With $\rho = r/R$ this integrates in closed form to

```{math}
:label: tswe-vortex-phi

\Phi(r) = \int_r^\infty \left( f V + \frac{V^2}{r'} \right) \dd r'
        = f V_0 R\, e^{(1 - \rho^2)/2} + \frac{V_0^2}{2}\, e^{1 - \rho^2} .
```

A parameter $\lambda$ splits the anomaly between depth and buoyancy (as in Gouzien et al., 2017, and
Kurganov, Liu and Zeitlin, 2021):

```{math}
:label: tswe-vortex-split

h = H_\infty - \lambda \frac{\Phi}{s_\infty} , \qquad
P = \frac{s_\infty H_\infty^2}{2} - H_\infty \Phi + \lambda \frac{\Phi^2}{2 s_\infty} , \qquad
s = \frac{2 P}{h^2} .
```

$\lambda = 1$ is the ordinary (depth) vortex with uniform $s$, $\lambda = 0$ a purely thermal vortex with
flat $h$, and anything in between is mixed; every $\lambda$ is exactly balanced in the plane. The thermal
instability of Gouzien et al. needs a buoyancy anomaly of the opposite sign to the vorticity, which
$\lambda < 1$ provides. $H_\infty$ is set so that the domain-mean depth is $H_0$, with the exact mean on the
periodic domain, $\int_0^L e^{-\beta \sin^2(\pi x/L)} \dd x = L\, e^{-\beta/2} I_0(\beta/2)$, rather than
the infinite-plane value.

With $\lambda = 1$ the vortex is balanced over topography too, at any offset: $s$ is uniform and
$h + B = H_\infty - \Phi / s_\infty$, so $G = -\nabla \Phi$ whatever $B$ is. That is what
`vortexovertopography` uses.

(tswe-periodic)=
### Periodic coordinates

The doubly periodic box has a discontinuous `SpatialCoordinate` at its seam, so localized features use
smooth periodic coordinates ({py:mod}`dimswe.tswe_ic_helpers`):

- the signed offset $d = \frac{L}{2\pi} \sin\frac{2\pi (x - c)}{L}$, equal to $x - c$ near $c$, for
  velocity directions and azimuthal modes;
- the squared distance $\tilde r^2 = \sum \left( \frac{L}{\pi} \sin\frac{\pi (x - c)}{L} \right)^2$
  ($\frac{L}{\pi} \sin\frac{\pi d}{L}$ changes sign over a period, so it is only used squared).

The vortex velocity is $(V/r)\, k \times d$, with the smooth factor $V/r = (V_0/R)\, e^{(1 - \rho^2)/2}$.
$\nabla \tilde r^2 = 2 d$ holds exactly, but the mapping distorts the curvature term $(u \cdot \nabla) u$,
which leaves an imbalance of order $\mathrm{Ro}\, (2\pi R / L)^2$: about 2% of the force for the default
`isolatedvortices` pair ($R = 0.1\,L$), 0.4% for the default vortex of
`vortexovertopography` ($R = 0.05\,L$). That is still much closer to balance than `doublevortex`, which has
no curvature term at all.

(tswe-cases)=
## The cases

All cases use the doubly periodic unit square, unless stated otherwise; those on the sphere are in {ref}`tswe-sphere`. Two of the Burger, Rossby and Froude numbers set the
Coriolis parameter and the strength of the flow ({ref}`scaling-numbers`, {ref}`cfg-flow-numbers`). The default Burger numbers are
those of `doublevortex`: a 5000 km box with $H_0 = 750$ m at about 25°N ($f = 6.147 \times 10^{-5}$ s⁻¹), where $f = 3.58$ in model
units. The other keys and defaults are in {ref}`cfg-tswe-ics`.

`isolatedvortices`
: One or two gradient-wind vortices ({ref}`tswe-vortex`), a cyclone and an anticyclone half a domain length apart by
  default, with $\mathrm{Ro} = 0.3$, $R = 0.1\,L$ and $\lambda = 0.9$. The two anomalies are added through
  their $\Phi$, which is exact up to the overlap of the Gaussian tails (about 1% of the force within $2R$).
  An optional azimuthal mode $\Phi\, (r/R)^n \cos n\theta$ on the depth seeds the instability; it is
  written as $\Phi\, \mathrm{Re}((d_x + i d_y)^n) / R^n$, which is smooth at the centre.

`galewsky`
: A planar analogue of Galewsky et al. (2004): balanced Bickley jets
  $u = u_0 / \cosh^2((y - y_j)/L_j)$ with the closed-form depth
  $h = H_0 - \frac{f u_0 L_j}{g} \left( \sum_j \sigma_j \tanh\frac{y - y_j}{L_j} - M \right)$, where $M$
  makes the mean exactly $H_0$, and the buoyancy of {eq}`tswe-tc2-trick`. A doubly periodic box has two
  opposite jets (at $L_y/4$ and $3L_y/4$); a channel (`mesh.periodic_directions: [x]`) has one. Galewsky's
  Gaussian bump perturbs the depth, and optionally the buoyancy (the thermal variant of Ricardo, Duru and
  Lee, 2024). The defaults follow Galewsky's values at 45°: $L_x$ is the 45° latitude circle (28 306 km), $H_0$ = 10 km and
  $u_0$ = 80 m/s, so $\mathrm{Fr} = 0.255$ and, with the jet width as flow length, $\mathrm{Ro} = 1.18$.

`gravitywave`
: `mode: pulse`: a depth and/or buoyancy pulse released from rest, $h = H_0 (1 + A_h G)$,
  $s = g (1 + A_b G)$, which radiates inertia-gravity waves (geostrophic adjustment; pure gravity waves
  with `Bu: .inf`). `mode: plane-wave`: with uniform $s = g$, $\theta = k \cdot x - \omega t$,
  $\omega^2 = f^2 + g H_0 |k|^2$,

  ```{math}
  :label: tswe-plane-wave

  h = H_0 + A \cos\theta , \qquad
  u = \frac{\omega A}{|k| H_0} \cos\theta\, \hat k + \frac{f A}{|k| H_0} \sin\theta\, \hat k_\perp ,
  ```

  an exact solution of the equations linearized about rest. `get_value(mesh, t)` depends on $t$, so it
  serves as a convergence test (with a small `amplitude`, since the comparison has an $O(A^2)$
  nonlinear floor) and as exact boundary data.

`geostrophicturbulence`
: A seeded random field $h = H_0 + \sum_n a_n \cos(2\pi (n_x x / L_x + n_y y / L_y) + \phi_n)$ over a shell of
  integer wave vectors (at most `max_modes`), with a spectrum peaked at `k0` and scaled to an RMS
  geostrophic speed $\mathrm{Fr}$; the velocity is {eq}`tswe-thermogeostrophic`, exactly balanced for uniform,
  `balanced` ({eq}`tswe-tc2-trick`) or independent `random` buoyancy. The phases are drawn in Python
  from the seed, so the field is the same on every MPI rank.

`vortexovertopography`
: A lake at rest, $h = H_\infty - B$ with uniform $s$, over a Gaussian seamount (or a diagonal ridge, on a
  square domain), with a $\lambda = 1$ gradient-wind vortex next to it ($0.1\,L$ away by default). It is
  exactly balanced at any offset in the plane ({ref}`tswe-vortex`); `balance: geostrophic` gives exact
  thermo-geostrophic balance for any $\lambda$ instead. On the $f$-plane the vortex then drifts under the
  topographic $\beta$ of the flank, which exceeds the planetary $\beta$ at 45° for the default seamount
  (after the topography experiments of Kurganov, Liu and Zeitlin, 2020, 2021).

The existing cases `doublevortex`, `TC2`, `TC5`, `densitywave` and the 1D `gaussian` share the saturation
setting below.

(tswe-sphere)=
### On the sphere

{py:mod}`dimswe.sphere_initial_conditions` has the three spherical test cases of Wimmer, Cotter and Bauer (2020), for the CF
({ref}`metri-surfaces`), LP ({ref}`metri-lp-sphere`) and H1 models ({ref}`h1-sphere`). The unit of length is the radius, $f = 2\Omega \sin\varphi$ with the latitude $\varphi$, and
$\mathrm{Bu} = (c/(2\Omega a))^2$, $\mathrm{Ro} = V/(2\Omega a)$ with the radius $a$. A zonal flow $u(\varphi)$ is steady if

```{math}
:label: tswe-sphere-balance

s\, \partial_\varphi h + \frac{h}{2}\, \partial_\varphi s = - \left( f + u \tan\varphi \right) u .
```

The buoyancy $s = 1 + c/h^2$ turns the left-hand side into $\partial_\varphi h$ for every $c$, as in {eq}`tswe-tc2-trick`. So the depth is that of the
classical case ($c = 0$, the default), and each balanced case has a thermal version.

`sphere-tc2`
: Test 2 of Williamson et al. (1992): $u = u_0 \cos\varphi$ and $h = 1 - (\Omega u_0 + u_0^2/2) \sin^2\varphi$, a steady state. The defaults are the
  paper's 5960 m and one turn in 12 days. Williamson et al. have $g h_0 = 2.94 \times 10^4$ m² s⁻², which is `Bu: 0.0341`, `Ro: 0.0416`.

`sphere-tc5`
: Test 5: the same flow with 20 m/s over a conical mountain of 2000 m at 30°N, 90°W, in a layer of 5960 m.

`sphere-galewsky`
: The jet of Galewsky et al. (2004), 80 m/s at 45°N between $\pi/7$ and $5\pi/14$, with a mean depth of 10 km and a bump of 120 m. The depth is the
  integral of {eq}`tswe-sphere-balance`, which has no closed form. It is computed to round-off and interpolated with degree 5 in each cell.

`tilt` turns the axis of the flow and of the rotation, so the flow is not aligned with the mesh. The example cfgs have the paper's meshes, spaces and
end times, but an explicit time integrator. `spikes/embedded_surfaces/run_sphere.py` runs them for several discretizations and reports the energy, mass
and depth errors; `run_models_sphere.py` there runs CF, H1 and LP on the same cubed spheres. In `sphere-tc5` the three converge to the same solution; the jet of `sphere-galewsky` is
resolved for three days, but not at day 6, on meshes of up to 6144 cells (`README.md` there). `plot_model.py` and `workflows/compare_runs.py` draw runs on spheres as longitude–latitude maps ({py:mod}`dimswe.plotting.sphere`); the longitude and the latitude are
those of the mesh, so a `tilt` is visible in them.

(tswe-beta-plane)=
### The β-plane

With `initial-conditions.beta` the Coriolis parameter is the β-plane $f = f_0 + \beta\,(y - y_m)$, with
$y_m$ the middle of the domain in $y$. It is interpolated once into the model's `coriolis` field, like the
topography. A β-plane is not periodic in $y$, so it needs walls there (`mesh.periodic_directions: [x]`,
CF essential walls or natural faces); every case refuses `beta` on a mesh periodic in $y$. How each case
balances with a variable $f$:

- `galewsky` (channel): the jet stays in exact geostrophic balance. With $z = y - y_m$ and the jet at
  $y_m$, $g\,\partial_y h = -f u$ integrates in closed form,

  $$
  \int (f_0 + \beta z)\,\mathrm{sech}^2\frac{z}{L_j}\,dz = f_0 L_j \tanh\xi
  + \beta L_j^2\,(\xi\tanh\xi - \ln\cosh\xi), \qquad \xi = \frac{z}{L_j},
  $$

  and the mean of the $\beta$ term over the channel, $\ln\cosh a - 2 I(a)/a$ with $a = L_y/(2L_j)$ and
  $I(a) = \int_0^a \ln\cosh z\,dz = a^2/2 - a\ln 2 + (\pi^2/12 + \mathrm{Li}_2(-e^{-2a}))/2$, is removed so
  the mean depth stays $H_0$ ({py:func}`~dimswe.tswe_ic_helpers.log_cosh_integral`).
- `isolatedvortices`, `vortexovertopography`: the gradient-wind vortex is balanced with the local $f$ at its
  centre ($V_0 = \pm Ro\,f_0 R$ is unchanged). This is the usual start of β-drift experiments, not an
  exact balance: the residual is of order $\beta R / f_0$. A cyclone then drifts north-west, at roughly
  $\beta R^2$. `balance: geostrophic` (`vortexovertopography`) is exact geostrophic balance with the
  variable $f$.
- `gravitywave`: the pulse adjusts on the β-plane; $f_0 = 0$ with `beta` is the equatorial adjustment
  problem of Kurganov, Liu and Zeitlin. The plane wave solves the linear equations only on an $f$-plane, so
  `mode: plane-wave` refuses `beta`.
- `geostrophicturbulence`: its Fourier basis needs a doubly periodic mesh, so it refuses `beta`.

CF essential faces are walls only, so the initial normal velocity must vanish on them. A vortex's Gaussian
wind is exponentially small at a wall but not zero, so with essential walls in `model.boundary_conditions`
its normal component is multiplied by $1 - e^{-d/\ell}$ ($d$ the distance to the wall,
$\ell = 0.02\,L$), which is zero on the wall and within $2\times10^{-10}$ of 1 at mid-channel.

The existing cases (`doublevortex`, `TC2`, `TC5`, `densitywave`) do not read `beta`. The example
`cfg/tswe-isolatedvortices-betachannel.cfg` runs one cyclone in a CF channel with $\beta = 5.83$ in units of
$c/L^2$, that is $2\times10^{-11}$ m⁻¹ s⁻¹ on the 5000 km box (the latitude of the double vortex's $f_0$, about 25°N).

(tswe-saturation)=
## Initial saturation

The moist model (`hamiltonian: mtswe`) carries vapour, cloud and rain densities. Every thermal
shallow-water initial condition sets

```{math}
:label: tswe-vapour

Q_v = (1 - \zeta)\, h\, q_{sat}(h, s, B) , \qquad Q_c = Q_r = 0 ,
\qquad q_{sat} = q_0 \frac{H_0}{h + 2B}\, e^{20 (1 - s/g)} ,
```

the saturation curve of the model's entropy ({ref}`moist-dimswe-entropy`). Without topography it is the
Zerroukat–Allen function $q_0 H_0 e^{20(1 - s/g)}/(h + B)$; over topography the thermodynamically consistent depth is
$h + 2B$, so a lake at rest with uniform $s$ starts with non-uniform vapour (as `vortexovertopography` does).

with $\zeta$ = `initial-conditions.subsaturation` in $[-0.1, 1)$, so the initial relative humidity is
$1 - \zeta$ everywhere (the `rh` diagnostic shows $100 (1 - \zeta)$). $\zeta = 0$, the default, is exactly
saturated, as before.

**Why slight subsaturation matters.** At $\zeta = 0$, $q_v = q_{sat}$ holds for the analytic fields only.
After projection onto the model's spaces, $q_v - q_{sat}$ takes both signs, and
{py:class}`~dimswe.physics.ThreeWayPhysics` condenses wherever it is positive, so a cloud appears in the
first step from discretization error alone. On 50 × 50 cells (DQ1) the projected vapour exceeds
saturation on two thirds of the domain for the vortex pair and the turbulence field, by at most
$10^{-5}$ relative. One physics step of the double vortex then makes a cloud, with slightly negative
cell values. $\zeta = 10^{-3}$ already removes the excess everywhere, and $\zeta = 0.01$ keeps the first
step cloud-free. **For runs that should start cloud-free, use $\zeta \geq 10^{-3}$.** Above 0.1 a warning
says the state is no longer slightly subsaturated.

**Supersaturated starts.** $\zeta < 0$ starts all air above saturation. The first physics steps condense about
$\gamma|\zeta|q_{sat}$ everywhere ($\gamma$ is the moist-adiabatic factor), much more than the flow makes later. This is no
model of a real situation. It is useful to test or to fit condensation, since the whole domain takes part.

$q_{sat}$ depends exponentially on $s$: a 5% buoyancy anomaly changes it by a factor of about 2.7, and 10% by
about 7. The cases keep $|s/g - 1|$ to a few percent at their defaults, and warn when a buoyancy
amplitude exceeds 5%.

**Optimizing the saturation.** $\zeta$ is an ordinary numeric key, so it can be swept
(`generate_cfgs`) and optimized with the `ic-params` target, whose gradient differentiates
{eq}`tswe-vapour`. Every thermal shallow-water case declares default bounds for it (`PARAMETER_BOUNDS`:
$\zeta \in [0, 1]$), which the `ic-params` target applies; see
`workflows/examples/truth_subsaturation_sweep.cfg` and `optimize_ic_params_subsaturation.cfg`.

(tswe-entropy-input)=
### Supplying the entropy

With `initial-conditions.thermo_input: entropy` the cases of {py:mod}`dimswe.tswe_initial_conditions` supply the
entropy density instead of the buoyancy density: the case's buoyancy profile $s$ is read as a profile of the dry
specific entropy, $\eta = \eta_d(s)$ (to first order the entropy anomaly is the buoyancy anomaly,
{ref}`moist-dimswe-entropy`), and `Eta` $= h\eta$. At fixed entropy the buoyancy depends on the vapour,
$\theta = \vartheta(\eta, q_v)$, so the vapour at relative humidity $1 - \zeta$ solves

$$
q_v = (1 - \zeta)\, q_{sat}\big(\vartheta(\eta, q_v), \tfrac12 h + B\big),
$$

which for the DIMSWE entropy is a quadratic in $q_v$ (closed form, `vapour_at_humidity`) and for the ideal-gas
entropy is solved by Newton steps. The model then completes `S` $= h\vartheta(\mathrm{Eta}/h, q_v)$ with its entropy
(`complete_thermo_expressions`), in either `model.thermo_variable` and on H1. Since $\eta_m < 0$, a moist state is
slightly warmer than $s$ at the same entropy; a dry model gets exactly the buoyancy-input state. The CFL wave
speed and the `ic-params` target use the completed state, and $\zeta$ and the case keys stay differentiable.

(tswe-discrete)=
## Discrete balance

The balance above is exact for the analytic fields. The models project them onto their spaces, which
leaves a residual of the size of the discretization error: on 50 × 50 cells (DQ1), the projected momentum
residual is 7% of the force for the default vortex pair and 16% for the turbulence field. So "balanced"
means that the adjustment is small, not that there is none.

Over topography the residual is larger (58% for `vortexovertopography`), because the models interpolate
$B$ into a CG space while they project $h$, so even a lake at rest starts with a discrete $h + B$ that is
not constant. The CF and LP models therefore initialize the lake at rest in a well-balanced way
({ref}`tswe-well-balanced`).

(tswe-well-balanced)=
### Well-balanced initialization of the lake at rest

In the CF and LP models the depth $h$ and the buoyancy density $S = s h$ are DG top forms, the topography
$b$ is the CG interpolant of $B$, and the functional derivatives $B_h = P(|v|^2/2 + S/2)$ and
$B_S = P(h/2 + b)$ are projected into the densities' DG space ($P$ is the $L^2$ projection). The densities
enter the momentum equation only through their diamond terms $-(B_h, L_{\hat w} h) - (B_S, L_{\hat w} S)$,
whose weak Lie derivative $L_{\hat w}$ is linear in the density. At rest the velocity terms vanish, and if
$S = s_0 h$ holds discretely the two terms combine into

$$
-(B_h + s_0 B_S,\ L_{\hat w} h) = -(s_0\, (h + P(b)),\ L_{\hat w} h),
$$

since $P(h) = h$. Tested with a constant the weak Lie derivative vanishes (the single-valued facet fluxes
telescope, and $\hat w \cdot n = 0$ on essential walls). So a discrete lake at rest is exactly steady when

1. $h + P(b)$ is constant, and
2. $S = s_0 h$.

Projecting the analytic $h = H - B$ gives $h + P(b) = H + P(b - B)$, which misses 1 by the interpolation
error of $B$. With `spatial-discretization.well_balanced_init` (the default on CF and LP;
{ref}`cfg-spatial-discretization`) the models project instead

$$
h \leftarrow P(h + B - b), \qquad S \leftarrow P\Big(\frac{S}{h}\,(h + B - b)\Big),
$$

with $h$, $S$ and $B$ the analytic fields ({py:func}`~dimswe.variables.well_balanced_expressions`). For a
lake at rest $h + P(b) = H$ and $S = s_0 h$ to round-off. Otherwise $h$ changes by $P(B - b)$, so the
initialization is as accurate as before; without topography nothing changes. The moisture densities
`Qv`, `Qc` and `Qr` of `mtswe` are rescaled like $S$, which keeps uniform mixing ratios uniform. The
projections of these densities use direct solves; $b$ is fixed model data, also in the `ic-params` map
({py:class}`~dimswe.optimize_common.ParametricInitialCondition`), which projects the same expressions.

$B_h$ and $B_S$ are mass solves at every stage. With the default iterative auxiliary solvers the lake
stays at rest to their tolerance, and with direct solves to round-off
(`tests/unit/test_well_balanced.py`). Other rest states, such as an isobaric state with $s h^2$ constant
on a flat bottom, have $S \neq s_0 h$, so the two diamond terms do not combine and these states are
steady only up to the discretization error (`spikes/well_balancing/spike_isobaric.py` measures it). The
H1 model (`advdens-cf-h1`), with continuous densities, is not covered.

On curved cells (spheres with `mesh.degree: 2`) the lake is steady up to the quadrature error of the area factor, which is not a polynomial: the
tendency is about $10^{-7}$ for `sphere-tc5` without flow on 96 cells, and falls to round-off with a higher `quadrature_degree`.

(tswe-references)=
## References

- J. Galewsky, R. K. Scott and L. M. Polvani (2004). An initial-value problem for testing numerical models
  of the global shallow-water equations. *Tellus A* 56, 429–440.
- É. Gouzien, N. Lahaye, V. Zeitlin and T. Dubos (2017). Thermal instability in rotating shallow water with
  horizontal temperature/density gradients. *Physics of Fluids* 29, 101702.
- C. Eldred, T. Dubos and E. Kritsikis (2019). A quasi-Hamiltonian discretization of the thermal shallow
  water equations. *Journal of Computational Physics* 379, 1–31.
- A. Kurganov, Y. Liu and V. Zeitlin (2020). A well-balanced central-upwind scheme for the thermal rotating
  shallow water equations. *Journal of Computational Physics* 411, 109414.
- A. Kurganov, Y. Liu and V. Zeitlin (2021). Thermal versus isothermal rotating shallow water equations:
  comparison of dynamical processes by simulations with a novel well-balanced central-upwind scheme.
  *Geophysical & Astrophysical Fluid Dynamics* 115, 125–154.
- D. L. Williamson, J. B. Drake, J. J. Hack, R. Jakob and P. N. Swarztrauber (1992). A standard test set for numerical approximations to the
  shallow water equations in spherical geometry. *Journal of Computational Physics* 102, 211–224.
- G. A. Wimmer, C. J. Cotter and W. Bauer (2020). Energy conserving upwinded compatible finite element schemes for the rotating shallow water
  equations. *Journal of Computational Physics* 401, 109016.
- K. Ricardo, K. Duru and D. Lee (2024). An entropy stable discontinuous Galerkin method for the spherical
  thermal shallow water equations. arXiv:2310.16237.
