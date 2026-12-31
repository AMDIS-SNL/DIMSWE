# TODO: open items across the code base

Smaller items that do not belong to one of the feature plans (`TODO-*.md`). Each entry says what was
seen, where, and what would fix it.

## Revisit: serendipity (`S`) tests marked as expected failures on Firedrake main (FInAT bug)

**What was seen.** On 2026-12-18 the Firedrake main image picked up FInAT commit `82e8599a`
(firedrakeproject/fiat#336). Since then any TSFC kernel with a BDMCE or BDMCF argument or coefficient
fails to compile with `AttributeError: 'NoneType' object has no attribute 'deriv_dict'`: assembly too,
not just interpolation. `FiatElement.basis_evaluation` now asks `has_pointwise_dual_basis`, which builds
the dual basis, and FIAT's BDMCE/BDMCF dual sets are `None` nodes; `has_pointwise_dual_basis` only
catches `NotImplementedError`. DIMSWE's 2D serendipity family uses these spaces for H(curl) and H(div)
(`dimswe.meshes.family_elements`), so `tests/unit/test_derham_families.py` (`S-2D-r2`, `S-2D-r3`) and the
k = 1, 2 cases of `S-2D-r2` in `tests/integration/test_elliptic_families.py` failed. They passed on CI
only when a restored kernel cache already held their kernels.

**What was done.** `tests/upstream_issues.py` checks for the bug directly (FInAT `basis_evaluation` on
a BDMCE element), and those cases are non-strict expected failures while it finds it (a kernel cache
can still let them pass). `tests/unit/test_upstream_issues.py` holds the minimal failing example as a
strict expected failure.

**Fixed upstream**, but not yet in the CI image. FIAT main has the fix since 2026-12-21
(firedrakeproject/fiat#341; #343 then gave BDMCE/BDMCF moment degrees of freedom). FIAT 2026.10.1, the
latest release, never had the bug. On 2026-12-31 the Firedrake main image
(`firedrake-vanilla-default:dev-main`) was still the build of Firedrake `83476b5` (2026-12-21 11:17 UTC),
from two hours before the fix.

**Revisit** when the main jobs report a newer Firedrake: the marks lift themselves once the check stops
finding the bug. Then remove the check, the marks, `tests/unit/test_upstream_issues.py`'s test and this
entry.

## LP model: wave-speed (characteristic) penalties on the facet fluxes (done)

LP was one order less accurate than CF for gravity waves at order 2 (plane wave: rate 0.97 from 10 x 10 to 20 x 20 cells), because its facet values are averages where the flow is much
slower than the waves. The metric bracket `wavespeedmetric` (docs: theory/metriplectic, `metri-wavespeedmetric`) adds the wave-speed penalties and returns the
energy they dissipate as heat, so the total energy is conserved, and a lake at rest stays at rest. It is off by default, because it halves the largest time step.

**Left to do:** repeat the isobaric spike (`spikes/well_balancing`) with it: the leftover tendency of LP was 5-15 times that of CF.

