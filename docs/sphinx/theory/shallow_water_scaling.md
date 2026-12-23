# Units and flow numbers of the shallow-water models

% Labels are prefixed with "scaling-" because Sphinx section and equation labels are global.

*The thermal shallow-water models (`tswe`, `mtswe`; CF, LP and H1) are nondimensional: every value of a cfg and
of an output file is in gravity-wave units, and a run is specified by its Rossby, Froude and Burger numbers.*

(scaling-units)=
## Units

With the domain length $L$, the mean depth $H_0$, gravity $g$ and the reference saturation humidity $q_0$, the
gravity-wave speed is $c = \sqrt{g H_0}$ and the units are

| Quantity | Unit | Quantity | Unit |
| --- | --- | --- | --- |
| lengths $x$, $y$ | $L$ (the domain length in $x$) | depth $h$, topography $b$ | $H_0$ |
| times $t$, `dt` | $L/c$ | buoyancy $s$ | $g = c^2/H_0$ |
| velocities $v$, $u$ | $c$ | humidities $q_v$, $q_c$, $q_r$ | $q_0$ |

The domain is then $1 \times L_y/L$, and the depth, the buoyancy and the gravity-wave speed are about 1. The time unit is the
time a gravity wave takes to cross the domain: for the double vortex ($L$ = 5000 km, $H_0$ = 750 m), $c$ = 85.8 m/s and
$L/c$ = 16.2 h.

Because the unit of buoyancy is $c^2/H_0$, the equations keep exactly the form they have in SI units, with
$g = H_0 = q_0 = 1$:

```{math}
:label: scaling-equations

\partial_t h + \nabla\cdot(h v) = 0, \qquad \partial_t S + \nabla\cdot(S v) = 0, \qquad S = h s, \\
\partial_t v + (\zeta + f)\, k \times v + \nabla\frac{|v|^2}{2} = -\Big[ s\nabla(h + b) + \frac{h}{2}\nabla s \Big].
```

So the formulas of the other theory pages, which keep $g$, $H_0$ and $q_0$, hold in both kinds of units. The only number left in
the dry equations is the Coriolis parameter $f$, in units of $c/L$. The strength of the flow enters through the initial velocity.

(scaling-numbers)=
## Rossby, Froude and Burger numbers

With $V$ the velocity scale and $\ell$ the flow length of an initial condition (for a vortex, its peak speed and its radius),

```{math}
:label: scaling-flow-numbers

\mathrm{Ro} = \frac{V}{f \ell}, \qquad \mathrm{Fr} = \frac{V}{c}, \qquad \mathrm{Bu} = \Big(\frac{c}{f \ell}\Big)^2, \qquad
\mathrm{Ro} = \mathrm{Fr}\sqrt{\mathrm{Bu}} .
```

Two of them are independent, and a cfg gives two ({ref}`cfg-flow-numbers`). In model units, with $\ell_* = \ell/L$,

$$
|v| \sim \mathrm{Fr}, \qquad f = \frac{1}{\sqrt{\mathrm{Bu}}\,\ell_*}, \qquad
\frac{h - 1}{1} \sim \frac{\mathrm{Ro}}{\mathrm{Bu}} = \frac{\mathrm{Fr}^2}{\mathrm{Ro}},
$$

where the last one is the depth anomaly in geostrophic balance with the flow. A combination that would make the depth negative
somewhere is refused.

$\ell$ is the length of the flow and not of the domain, so that the numbers have their usual meaning: the default vortex pair has
$\mathrm{Ro} = 0.3$, which would be 0.03 on the domain length. As a consequence, changing a vortex radius at fixed $\mathrm{Bu}$
also changes $f$: the box changes its size relative to the vortex.

**Time scales.** The inertial period is $2\pi/f$ and the turnover time $\ell_*/\mathrm{Fr}$. `run_model.py` logs both, and the
gravity-wave crossing time 1, in model units and in time steps.

**β-plane.** $f = f_0 + \beta\,(y - y_m)$ with $\beta$ in units of $c/L^2$: 2·10⁻¹¹ m⁻¹ s⁻¹ is 5.83 on the 5000 km box.

(scaling-constants)=
## The other constants

| Constant | Key | Unit | Double vortex, SI | Model units |
| --- | --- | --- | --- | --- |
| latent energy | `thermodynamics.L` | $g H_0/q_0$ | 36773 m²/s² | 0.01 |
| condensation rate $k_{cv}$ | `threewaymetric.k_cv` | $c/L$ | 1/(600 s) | 97 |
| autoconversion rate $k_r$ | `k_r` | $c/L$ | 2.5·10⁻⁶ 1/s | 0.146 |
| autoconversion threshold $q_p$ | `q_p` | $q_0$ | 10⁻⁴ | 0.05 |
| hyperviscosity $c_0$ of $\nu = c_0\Delta^s$ | `hyperviscosity.c0` | $c L^{3-s}$ | 0.07 at $s = 3.2$ | 0.0178 |
| viscosity, diffusivities | `thermoviscousmetric` | $c L$ | 10⁴ m²/s | 2.3·10⁻⁵ |
| width of the upwind switch | `upwind_width` | $c$ | 10⁻² m/s | 1.2·10⁻⁴ |

- **$q_0$ is not a parameter of its own.** Only the product $L_v q_0/(g H_0)$ affects the model, so a different reference humidity
  is a different `thermodynamics.L`.
- $\alpha$, the subsaturation $\zeta$, and the relative switch scale $\kappa$ are pure numbers in any units.
- The ideal-gas entropy $c\ln\theta$ has $\theta/g$ under the logarithm. It differs from the one in SI units by a constant, which
  does not affect the dynamics.

(scaling-physical)=
## Physical values

A top-level block `physical_scales` with $L$, $H_0$, $g$ and $q_0$ in SI units makes the plots show metres, m/s and days
({ref}`cfg-physical-scales`). The run and its files do not depend on it: one nondimensional run stands for every physical
setup with the same flow numbers.

`workflows/nondimensionalize_cfg.py` converts a shallow-water cfg from before the models were nondimensional. Such a cfg is
refused by the models, because most of its values would be accepted and mean something else.
