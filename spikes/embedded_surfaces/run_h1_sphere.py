"""Runs of the spherical test cases with the H1 model, to compare the variables that ``hyperviscosity`` acts on.

    mpiexec -n 4 python3 spikes/embedded_surfaces/run_h1_sphere.py --case galewsky --refinement 4 --smoothing v --output runs

The cases are those of the example cfgs tswe-sphere-<case>.cfg, on the cubed sphere with CG3 and lumped mass. Each run writes a JSON file with the
time series of the energy, the mass, the enstrophy, the noise measure below, the normal part of the velocity and, for tc2, the errors against the exact
steady state and the angular momentum about the axis of the flow. A run that blows up stops there and reports the day.

Noise: ``|grad zeta|^2 Delta^2 / |zeta|^2`` (integrals, Delta the node spacing). It is small for a resolved flow and of order one for grid-scale noise.
"""
import argparse
import json
import math
import os
import sys

#: name -> hyperviscosity keys, or None for a run without it
SMOOTHING = {
    'all': {'fields': ['v', 'h', 'S']},
    'v': {'fields': ['v']},
    'v-div': {'fields': ['v'], 'divergence': 1.0},
    'none': None,
}
#: days of the paper's runs, and the length of a day in units of radius/c, from the example cfgs
PAPER_DAYS = {'tc2': 50, 'tc5': 25, 'galewsky': 6}


def run_parameters(args):
    """The cfg of a run, and the length of a day in model units."""
    from dimswe.parameters import get_parameters
    parameters = get_parameters(f'tswe-sphere-{args.case}.cfg')
    stepping = parameters['timestepping']
    day = stepping['dt'] * stepping['num_steps'] / PAPER_DAYS[args.case]
    parameters['initial-conditions'].update(c=args.c, tilt=args.tilt)
    parameters['mesh'] = {'type': 'cubed-sphere', 'refinement': args.refinement, 'simplicial_cells': False}
    parameters['model'].update(type='advdens-cf-h1', poisson_bracket='none', forcing_terms=[])
    parameters['spatial-discretization'] = {'order': 3, 'family': 'Q', 'alpha_s': 1.0, 'lump_mass': True, 'use_split_form': args.split}
    steps = math.ceil((args.days or PAPER_DAYS[args.case]) * day / args.dt)
    parameters['timestepping'] = {'method': 'RK4', 'dt_type': 'direct', 'dt': args.dt, 'num_steps': steps}
    smoothing = SMOOTHING[args.smoothing]
    if smoothing is not None:
        parameters['model']['forcing_terms'] = ['hyperviscosity']
        parameters['hyperviscosity'] = dict(smoothing, c0=args.c0, s=3.2, treat_as_coeffs=False)
        parameters['timestepping'].update(method='LieSplit', termlist=[['model'], ['hyperviscosity']], timestepper_list=['RK4', 'Euler'],
                                          subcycle_list=[1, args.subcycles])
    return parameters, day


def main():
    """Parse the command line, run one case and store its series."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--case', required=True, choices=tuple(PAPER_DAYS))
    parser.add_argument('--smoothing', default='all', choices=SMOOTHING)
    parser.add_argument('--refinement', type=int, default=4, help='6 * 4^refinement cells')
    parser.add_argument('--days', type=float, help="length of the run (default: the paper's)")
    parser.add_argument('--dt', type=float, default=0.01, help='time step in units of radius/c')
    parser.add_argument('--subcycles', type=int, default=3, help='Euler steps of hyperviscosity per step')
    parser.add_argument('--c0', type=float, default=0.0178)
    parser.add_argument('--split', action='store_true', help='split form of h and S')
    parser.add_argument('--c', type=float, default=0.0, help='amplitude of the buoyancy')
    parser.add_argument('--tilt', type=float, default=0.0)
    parser.add_argument('--output', default='runs')
    args = parser.parse_args()
    sys.path.insert(0, os.getcwd())
    from firedrake import (COMM_WORLD, Function, SpatialCoordinate, TestFunction, as_vector, assemble, cos, cross, dot, grad, inner, sin)
    from dimswe.meshes import largest_cell_size
    from dimswe.tangency import surface_curl, tangential
    from run_model import run_model

    parameters, day = run_parameters(args)
    name = f'h1_{args.case}_{args.refinement}_{args.smoothing}' + ('_split' if args.split else '')
    if COMM_WORLD.rank == 0:
        os.makedirs(args.output, exist_ok=True)
    COMM_WORLD.barrier()
    every = max(parameters['timestepping']['num_steps'] // 40, 1)
    parameters['output'].update(outfile_name=os.path.join(args.output, name), output_freq=every, stat_freq=every)
    series = {key: [] for key in ('days', 'energy', 'mass', 'enstrophy', 'noise', 'normal part', 'depth error', 'velocity error', 'angular momentum')}
    initial = {}

    class BlewUp(Exception):
        """The run has become useless."""

    def record(model, xn, xn_sub, t, step, output_step):
        """Append the diagnostics of a state."""
        v, h, S = xn_sub['v'], xn_sub['h'], xn_sub['S']
        dx = model.spaces.dx
        if not initial:
            axis = as_vector([-sin(args.tilt), 0.0, cos(args.tilt)])
            initial.update(v=Function(v), h=Function(h), zeta=Function(h.function_space()), axis=cross(axis, SpatialCoordinate(model.mesh)),
                           spacing=largest_cell_size(model.mesh) / model.spaces.order, mass=None)
            initial['lumped'] = assemble(TestFunction(h.function_space()) * dx)
            initial['curl'] = surface_curl(tangential(v)) * TestFunction(h.function_space()) * dx
        rhs = assemble(initial['curl'])
        zeta = initial['zeta']
        zeta.dat.data[...] = rhs.dat.data_ro / initial['lumped'].dat.data_ro
        enstrophy = assemble(zeta ** 2 * dx)
        values = {'days': step * args.dt / day, 'energy': assemble((0.5 * h * dot(v, v) + 0.5 * h * S + S * model.dynamics.bottom_topography) * dx),
                  'mass': assemble(h * dx), 'enstrophy': enstrophy, 'noise': assemble(inner(grad(zeta), grad(zeta)) * dx) * initial['spacing'] ** 2 / enstrophy,
                  'normal part': model.get_x_tangency().normal_part(xn[0]),
                  'depth error': (assemble((h - initial['h']) ** 2 * dx) / assemble(initial['h'] ** 2 * dx)) ** 0.5,
                  'velocity error': (assemble(inner(v - initial['v'], v - initial['v']) * dx) / assemble(inner(initial['v'], initial['v']) * dx)) ** 0.5,
                  'angular momentum': assemble(h * inner(v, initial['axis']) * dx)}
        for key, value in values.items():
            series[key].append(float(value))
        if not math.isfinite(series['energy'][-1]) or series['energy'][-1] > 2 * series['energy'][0] or series['enstrophy'][-1] > 50 * series['enstrophy'][0]:
            raise BlewUp

    blew_up = None
    try:
        run_model(parameters, output_callback=record)
    except BlewUp:
        blew_up = series['days'][-1]
    if COMM_WORLD.rank == 0:
        result = dict(vars(args), day=day, steps=parameters['timestepping']['num_steps'], **{'blew up on day': blew_up}, **series)
        with open(os.path.join(args.output, name + '.json'), 'w') as stream:
            json.dump(result, stream, indent=1)
        relative = {key: series[key][-1] / series[key][0] - 1 for key in ('energy', 'mass', 'enstrophy', 'angular momentum')}
        print('RESULT', name, json.dumps(dict(blew_up=blew_up, last_day=series['days'][-1], **relative, noise=[series['noise'][i] for i in (0, len(series['noise']) // 2, -1)],
                                              normal=max(series['normal part']), depth_error=series['depth error'][-1],
                                              velocity_error=series['velocity error'][-1])), flush=True)


if __name__ == '__main__':
    main()
