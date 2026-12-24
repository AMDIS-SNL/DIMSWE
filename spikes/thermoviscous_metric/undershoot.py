"""Phase 2 and 3 measurement (Firedrake): undershoots of diffusion at a sharp cloud edge.

Plan: `plans/thermoviscous-metric-plan.md` (project doc), section 8. Interior-penalty diffusion does not keep cell means
non-negative, and the positivity limiter's CFL condition does not cover it. This script measures how far below zero a
block of vapour or cloud (1 inside, 0 outside, at uniform depth) goes when only the `thermoviscousmetric` stage acts
(LP at order 2, or the DG1 water of H1 at order 3; SSPRK33), with and without the `positivitylimiter` step after it:

- the smallest cell mean and the smallest whole-cell value over the run, relative to the height of the block;
- for time steps of 0.05, 0.2 and 0.8 of the stability limit, up to the diffusion time `D t = (2 Δx)²`.

`Qc` diffuses by the neutral form (`D_c`), `Qv` by the bracket (`D_v`), in buoyancy and in entropy form
(CF and LP only). In entropy form vapour is an active density, so there the limiter step is `ratiolimiter`.

With `--methods` other integrators of the diffusive stage are measured as well. After an `Euler` step the limiter acts on every
stage, while `SSPRK33` takes three stages between two limiter steps.

Run from the repository root:  python spikes/thermoviscous_metric/undershoot.py [--cells 16] [--model lp|h1]
Results: printed, and written to `undershoot.json` in the working directory (`results_undershoot.json` and
`results_undershoot_h1.json` next to this script hold those of the CI runner, 16 x 16 cells).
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
#: --model → the formulation in STIFFNESS_CONSTANTS, and the default order
STIFFNESS_KEY = {'lp': ('lp', 2), 'cf': ('cf', 2), 'h1': ('h1-lumped', 3)}


def limiter_for(species, form):
    """The term that limits the state: `ratiolimiter` for the active vapour of entropy form, else `positivitylimiter`."""
    return 'ratiolimiter' if species == 'Qv' and form == 'entropy' else 'positivitylimiter'


def parameters_for(species, form, cells, dt, coefficient, limiter, kind, method='SSPRK33', order=None):
    """The LP test cfg (or its CF or H1 counterpart, kinds 'cf' and 'h1') with only this diffusion, and its limiter after it when asked for."""
    parameters = get_parameters('tests/mtswe-lp-thermoviscous.cfg')
    parameters['mesh'].update(nx=cells, ny=cells)
    parameters['model'].update(metric_bracket='thermoviscousmetric', thermo_variable=form,
                               forcing_terms=[limiter_for(species, form)] if limiter else [])
    parameters['spatial-discretization']['order'] = order or STIFFNESS_KEY[kind][1]
    if kind == 'h1':
        parameters['model'].update(type='advdens-cf-h1', poisson_bracket='none')
        parameters['spatial-discretization'].update(lump_mass=True, use_split_form={'h': True, 'S': True})
    else:
        parameters['model']['poisson_bracket'] = kind
    parameters['thermoviscousmetric'] = {'D_v' if species == 'Qv' else 'D_c': coefficient}
    termlist, methods = [['thermoviscousmetric']], [method]
    if limiter:
        termlist, methods = termlist + [[limiter_for(species, form)]], methods + ['Euler']
    else:
        parameters['spatial-discretization']['positivity_limiter'] = {'densities': []}
    parameters['timestepping'].update(dt=dt, termlist=termlist, timestepper_list=methods, subcycle_list=[1] * len(methods))
    return parameters


def measure(species, form, cells, fraction, limiter, kind, coefficient=1e-3, method='SSPRK33', order=None):
    """Minima and maxima of the block's density over the run, relative to its height, and the relative changes of water and energy."""
    from firedrake import Function, FunctionSpace, SpatialCoordinate, assemble, conditional, dx, max_value
    from dimswe.rk_tableaux import EXPLICIT_TABLEAUX
    from dimswe.thermoviscous import STIFFNESS_CONSTANTS
    size, order = 1.0 / cells, order or STIFFNESS_KEY[kind][1]
    dt = fraction * EXPLICIT_TABLEAUX[method].real_limit * size ** 2 / (STIFFNESS_CONSTANTS[STIFFNESS_KEY[kind][0], order][3] * coefficient)
    steps = int(np.ceil((2 * size) ** 2 / coefficient / dt))
    setup = build_model(parameters=parameters_for(species, form, cells, dt, coefficient, limiter, kind, method, order))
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
    # the extrema of the bilinear water (order 2, and H1) are at the corners; biquadratic water is sampled on 5 x 5 points of each cell
    points = 1 if kind == 'h1' or order == 2 else 4
    mean, sampled = Function(space), FunctionSpace(model.mesh, 'DG', points, variant='equispaced')
    full = setup.x0
    lowest = {'cell mean': 0.0, 'corner value': 0.0}
    highest = {'highest cell mean': 0.0, 'highest corner value': 0.0}
    water = state[species] * dx
    energy = model.dynamics.hamiltonian.compute_total_energy(state) * dx
    before = float(assemble(water)), float(assemble(energy))
    for _ in range(steps):
        setup.timestepper.take_forward_step(full, state, full, setup.t0, setup.dt)  # in place, as run_model does
        mean.project(state[species])
        corners = Function(sampled).interpolate(state[species])
        lowest['cell mean'] = min(lowest['cell mean'], float(mean.dat.data_ro.min()) / HEIGHT[species])
        lowest['corner value'] = min(lowest['corner value'], float(corners.dat.data_ro.min()) / HEIGHT[species])
        highest['highest cell mean'] = max(highest['highest cell mean'], float(mean.dat.data_ro.max()) / HEIGHT[species])
        highest['highest corner value'] = max(highest['highest corner value'], float(corners.dat.data_ro.max()) / HEIGHT[species])
    changes = [float(assemble(form_)) / value - 1.0 for form_, value in zip((water, energy), before)]
    return dict(lowest, **highest, water=changes[0], energy=changes[1], steps=steps)


def main():
    """Measure every case, print and store the results."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--cells', type=int, default=16)
    parser.add_argument('--model', choices=list(STIFFNESS_KEY), default='lp')
    parser.add_argument('--order', type=int, help='default: 2 on LP and CF, 3 on H1')
    parser.add_argument('--limiter', choices=['both', 'yes', 'no'], default='both')
    parser.add_argument('--methods', nargs='+', default=['SSPRK33'])
    parser.add_argument('--species', nargs='+', default=['Qc', 'Qv'])
    parser.add_argument('--fractions', nargs='+', type=float, default=[0.05, 0.2, 0.8])
    args = parser.parse_args()
    results = {}
    cases = [('Qc', 'buoyancy'), ('Qv', 'buoyancy')] + ([('Qv', 'entropy')] if args.model != 'h1' else [])
    for species, form in [case for case in cases if case[0] in args.species]:
        for method in args.methods:
            for limiter in {'both': (False, True), 'yes': (True,), 'no': (False,)}[args.limiter]:
                for fraction in args.fractions:
                    name = (f'{species}, {form} form, dt = {fraction} of the limit' + ('' if method == 'SSPRK33' else ' of ' + method)
                            + (', ' + limiter_for(species, form) if limiter else ''))
                    results[name] = measure(species, form, args.cells, fraction, limiter, args.model, method=method, order=args.order)
                    print(name, json.dumps(results[name]), flush=True)
    with open('undershoot.json', 'w') as stream:
        json.dump(results, stream, indent=1)


if __name__ == '__main__':
    main()
