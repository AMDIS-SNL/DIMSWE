# TODO: open items across the code base

Smaller items that do not belong to one of the feature plans (`TODO-*.md`). Each entry says what was
seen, where, and what would fix it.

## LP model: wave-speed (characteristic) penalties on the facet fluxes

**What was seen.** The LP model (DG depth, buoyancy and momentum) is about one order less accurate than CF
for gravity waves:

- **Plane wave** (TODO-thermal-sw-initial-conditions.md §10, Phase 3): the small-amplitude inertia-gravity
  plane wave converges at second order on CF but at first order on LP (rate 0.97 from 10 × 10 to 20 × 20,
  order 2). `tests/integration/test_tswe_initial_condition_runs.py` expects that (`PLANE_WAVE_RATE`).
- **Isobaric rest state** (same plan, §11, `spikes/well_balancing/results_isobaric.json`): the leftover
  tendency of a flat-bottom state with `s h²` constant is 5–15 times larger on LP than on CF, and
  converges at about first order (1.1, then 0.8) against CF's 1.1, then 1.6.

**Why.** In LP the depth and the momentum are both DG, so gravity waves couple only through facet
fluxes. Those are upwinded by the flow velocity (`UpwindSwitch` in `dimswe/dg_forms.py`, used by the
brackets in `dimswe/poisson_brackets.py`, weight `alpha_s s(v·n)` with `s = tanh(v·n / 1e-2)` by default).
In a small-amplitude wave, or a state at rest, `v·n` is about 1e-4 m/s or less, so the traces are
effectively centred. Centred-flux DG of odd degree loses an order. This is a property of the
discretization, not a bug: the semi-discrete energy is conserved exactly, as designed.

**Possible fix.** Add a characteristic (wave-speed) penalty to the LP facet terms: a jump penalty scaled
by the local gravity-wave speed `c = sqrt(S)` (or `|v·n| + c`, a local Lax–Friedrichs / Rusanov term) on
the depth and normal-momentum traces. That is the usual way to recover the optimal order for DG
shallow-water schemes.

- **Cost:** it dissipates energy (it is a metric term, not part of the Poisson bracket), so it belongs
  with the metric brackets, behind an option that is off by default, so the energy-conserving scheme
  stays available. It must vanish for a lake at rest, or it breaks the well-balancing of
  TODO-thermal-sw-initial-conditions.md §11: there `h + P(b)` is constant but `h` itself jumps
  wherever the projected topography `P(b)` does, so the penalty must act on the jump of the free surface
  `h + P(b)` (and of `S` relative to `s0 h`), not on the jump of `h`.
- **Checks:** the LP plane-wave rate rises to about 2 (then `PLANE_WAVE_RATE['lp']` goes back to 1.5);
  the isobaric spike's LP ratio drops towards CF's; energy decays at the expected rate with the option on
  and is conserved with it off; the lake-at-rest tests still pass.
- **Owner:** the model owners; this is not part of any phase of the initial-conditions plan.
