"""Phase 6 spike: how far from steady the CF and LP models keep rest states other than the lake at rest.

TSWE has rest states beyond the lake at rest (TODO-thermal-sw-initial-conditions.md §11). Without
topography any state with ``s h²`` constant is at rest (isobaric: the pressure force
``∇(s h²/2)/h`` vanishes). With ``S ≠ s0 h`` the two diamond terms of the momentum equation no longer
combine into one Lie derivative tested with a constant, so the discrete operator is not exact for these
states. This spike measures it:

- the state is ``h = H0 (1 + A G)`` with a periodic-safe Gaussian ``G`` (width 0.1 Lx, centred) and
  ``s = s0 (H0/h)²`` (so ``S = s0 H0² / h``), at rest, on a flat bottom; ``s0`` is the uniform
  buoyancy of the ``vortexovertopography`` background, ``A = 0.1``;
- one RK4 step with direct solves (``tests.gradient_helpers.build_model``) from it; the tendency is the
  RMS velocity after the step divided by dt;
- its size is compared with the size of either half of the pressure force, ``RMS(s ∇h)``, which is what
  cancels: the ratio is the relative discrete imbalance;
- for comparison, the same ratio for the lake at rest over the default seamount without the
  well-balanced initialization (the imbalance Phase 6 removes), against ``RMS(s0 ∇B)``;
- on the CF and LP test models (``tests/mtswe-{cf,lp}.cfg`` with ``tswe``), at nx = ny = 6, 12, 24, with
  the observed order between resolutions.

The results go to ``results_isobaric.json`` next to this script. Run from the repository root (Firedrake
needed):  python spikes/well_balancing/spike_isobaric.py
"""
import json
import math
import os
import sys

from firedrake import Constant, SpatialCoordinate, assemble, dx, exp, grad, inner

sys.path.insert(0, os.getcwd())
from dimswe.parameters import get_parameters  # noqa: E402
from tests.gradient_helpers import SOLVER_PARAMETERS, build_model  # noqa: E402

KINDS = {'cf': 'tests/mtswe-cf.cfg', 'lp': 'tests/mtswe-lp.cfg'}
RESOLUTIONS = [6, 12, 24]
AMPLITUDE = 0.1
WIDTH = 0.1
DIRECT = SOLVER_PARAMETERS['erkstage-aux']


def parameters_for(kind, n, **ic):
    """The kind's test cfg on an n x n mesh with tswe and a vortexovertopography section (Ro = 0)."""
    parameters = get_parameters(KINDS[kind])
    parameters['model']['hamiltonian'] = 'tswe'
    parameters['mesh']['nx'] = parameters['mesh']['ny'] = n
    section = {'name': 'vortexovertopography', 'Ro': 0.0, 'tracer_init_conds': [], 'dg_tracer_init_conds': []}
    section.update(ic)
    parameters['initial-conditions'] = section
    return parameters


def rms(mesh, expr):
    """Root mean square of a scalar or vector expression over the mesh."""
    area = assemble(Constant(1.0) * dx(domain=mesh))
    return math.sqrt(assemble(inner(expr, expr) * dx(domain=mesh)) / area)


def mean_buoyancy(x_sub):
    """Ratio of the domain integrals of S and h, as a Python float.

    assemble returns a numpy scalar, and numpy scalar * UFL vector iterates over the vector's
    components (a list of products UFL cannot convert), so the ratio is cast to float.
    """
    return float(assemble(x_sub['S'] * dx)) / float(assemble(x_sub['h'] * dx))


def velocity(x_sub):
    """The CF velocity v, or m/h for LP."""
    return x_sub['v'] if 'v' in x_sub else x_sub['m'] / x_sub['h']


def tendency(setup):
    """RMS velocity after one step from setup.x0, divided by dt."""
    model = setup.model
    x1, x1_sub, _ = model.get_full_var('spike_x1', split_x_and_aux=True)
    setup.timestepper.take_forward_step(x1, x1_sub, setup.x0, float(setup.t0), setup.dt)
    return rms(model.mesh, velocity(x1_sub)) / setup.dt


def isobaric_ratio(kind, n):
    """Relative imbalance of the isobaric rest state: tendency / RMS(s ∇h)."""
    setup = build_model(parameters=parameters_for(kind, n, topography_height=0.0))
    mesh, ic, x0_sub = setup.model.mesh, setup.model.initcond, setup.x0_sub
    s0 = mean_buoyancy(x0_sub)
    xs = SpatialCoordinate(mesh)
    radius2 = (xs[0] - ic.xc) ** 2 + (xs[1] - ic.yc) ** 2
    h = ic.H0 * (1.0 + AMPLITUDE * exp(-radius2 / (2.0 * (WIDTH * ic.Lx) ** 2)))
    s = s0 * (ic.H0 / h) ** 2
    x0_sub['h'].project(h, solver_parameters=DIRECT)
    x0_sub['S'].project(s * h, solver_parameters=DIRECT)
    if 'm' in x0_sub:
        x0_sub['m'].assign(0.0)
    else:
        x0_sub['v'].assign(0.0)
    scale = rms(mesh, s * grad(h))
    return tendency(setup) / scale


def lake_ratio(kind, n):
    """Relative imbalance of the unbalanced lake at rest over the seamount: tendency / RMS(s0 ∇B)."""
    parameters = parameters_for(kind, n)
    parameters['spatial-discretization']['well_balanced_init'] = False
    setup = build_model(parameters=parameters)
    mesh, x0_sub = setup.model.mesh, setup.x0_sub
    s0 = mean_buoyancy(x0_sub)
    b = setup.model.dynamics.hamiltonian.bottom_topography
    return tendency(setup) / rms(mesh, s0 * grad(b))


def orders(values):
    """Observed orders between consecutive resolutions (each one doubles n)."""
    return [math.log(values[i] / values[i + 1], 2) if values[i + 1] > 0 else float('inf')
            for i in range(len(values) - 1)]


def main():
    """Run both measurements on CF and LP and write results_isobaric.json."""
    results = {}
    for kind in KINDS:
        iso = [isobaric_ratio(kind, n) for n in RESOLUTIONS]
        lake = [lake_ratio(kind, n) for n in RESOLUTIONS]
        results[kind] = {'resolutions': RESOLUTIONS, 'isobaric_ratio': iso, 'isobaric_order': orders(iso),
                         'unbalanced_lake_ratio': lake, 'unbalanced_lake_order': orders(lake)}
        print(kind, json.dumps(results[kind], indent=1))
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results_isobaric.json')
    with open(path, 'w') as out:
        json.dump(results, out, indent=1)
    print('wrote', path)


if __name__ == '__main__':
    main()
