"""Phase 2 measurement (Firedrake): undershoots of diffusion at a sharp cloud edge.

Plan: `plans/thermoviscous-metric-plan.md` (project doc), section 8. Interior-penalty diffusion does not keep cell means
non-negative, and the positivity limiter's CFL condition does not cover it. This script measures how far below zero a
block of vapour or cloud (1 inside, 0 outside, at uniform depth) goes when only the `thermoviscousmetric` stage acts
(LP, order 2, SSPRK33), with and without the `positivitylimiter` step after it:

- the smallest cell mean and the smallest whole-cell value over the run, relative to the height of the block;
- for time steps of 0.05, 0.2 and 0.8 of the stability limit, up to the diffusion time `D t = (2 Δx)²`.

`Qc` diffuses by the neutral form (`D_c`), `Qv` by the bracket (`D_v`), in buoyancy and in entropy form.

Run from the repository root:  python spikes/thermoviscous_metric/undershoot.py [--cells 16]
Results: printed, and written to `undershoot.json` in the working directory (`results_undershoot.json` next to this script
holds those of the CI runner, 16 x 16 cells).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.getcwd())

import numpy as np  # noqa: E402

from dimswe.parameters import get_parameters  # noqa: E402
from tests.gradient_helpers import build_model  # noqa: E402

HEIGHT = {'Qv': 0.5, 'Qc': 0.1}


def parameters_for(species, form, cells, dt, coefficient, limiter):
    """The LP test cfg with only this diffusion, and `positivitylimiter` after it when asked for."""
    parameters = get_parameters('tests/mtswe-lp-thermoviscous.cfg')
    parameters['mesh'].update(nx=cells, ny=cells)
    parameters['model'].update(metric_bracket='thermoviscousmetric', thermo_variable=form,
                               forcing_terms=['positivitylimiter'] if limiter else [])
    parameters['thermoviscousmetric'] = {'D_v' if species == 'Qv' else 'D_c': coefficient}
    termlist, methods = [['thermoviscousmetric']], ['SSPRK33']
    if limiter:
        termlist, methods = termlist + [['positivitylimiter']], methods + ['Euler']
    else:
        parameters['spatial-discretization']['positivity_limiter'] = {'densities': []}
    parameters['timestepping'].update(dt=dt, termlist=termlist, timestepper_list=methods, subcycle_list=[1] * len(methods))
    return parameters


def measure(species, form, cells, fraction, limiter, coefficient=1e-3):
    """Minima of the block's density over the run, relative to its height."""
    from firedrake import Function, FunctionSpace, SpatialCoordinate, conditional, max_value
    from dimswe.thermoviscous import STIFFNESS_CONSTANTS
    size = 1.0 / cells
    dt = fraction * 2.5127 * size ** 2 / (STIFFNESS_CONSTANTS['lp', 2][2] * coefficient)
    steps = int(np.ceil((2 * size) ** 2 / coefficient / dt))
    setup = build_model(parameters=parameters_for(species, form, cells, dt, coefficient, limiter))
    model, state = setup.model, setup.x0_sub
    x, y = SpatialCoordinate(model.mesh)
    # the edges are 0.37 of a cell off the mesh lines, so the projected block is a hard case
    shift = 0.37 * size
    block = HEIGHT[species] * conditional(max_value(abs(x - 0.5 - shift), abs(y - 0.5 - shift)) < 0.2, 1.0, 0.0)
    space = FunctionSpace(model.mesh, 'DG', 0)
    start = Function(space).interpolate(block)  # cellwise constant: no undershoot in the initial state
    entropy = model.dynamics.thermodynamics.entropy
    for field in state.values():
        field.assign(0.0)
    state['h'].assign(1.0)
    state[species].interpolate(start)
    if form == 'entropy':
        state['Eta'].interpolate(entropy.eta(1.0, state['Qv']))
    else:
        state['S'].assign(1.0)
    mean, sampled = Function(space), FunctionSpace(model.mesh, 'DG', 1, variant='equispaced')
    full = setup.x0
    lowest = {'cell mean': 0.0, 'corner value': 0.0}
    for _ in range(steps):
        setup.timestepper.take_forward_step(full, state, full, setup.t0, setup.dt)  # in place, as run_model does
        mean.project(state[species])
        corners = Function(sampled).interpolate(state[species])  # bilinear: its extrema are at the corners
        lowest['cell mean'] = min(lowest['cell mean'], float(mean.dat.data_ro.min()) / HEIGHT[species])
        lowest['corner value'] = min(lowest['corner value'], float(corners.dat.data_ro.min()) / HEIGHT[species])
    return dict(lowest, steps=steps)


def main():
    """Measure every case, print and store the results."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--cells', type=int, default=16)
    cells = parser.parse_args().cells
    results = {}
    for species, form in (('Qc', 'buoyancy'), ('Qv', 'buoyancy'), ('Qv', 'entropy')):
        for limiter in (False, True):
            for fraction in (0.05, 0.2, 0.8):
                name = f'{species}, {form} form, dt = {fraction} of the limit' + (', positivitylimiter' if limiter else '')
                results[name] = measure(species, form, cells, fraction, limiter)
                print(name, json.dumps(results[name]), flush=True)
    with open('undershoot.json', 'w') as stream:
        json.dump(results, stream, indent=1)


if __name__ == '__main__':
    main()
