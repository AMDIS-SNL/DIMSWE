"""Runs of the spherical test cases of Wimmer, Cotter and Bauer (2020) with their upwinding choices, from the example cfgs.

    mpiexec -n 8 python3 spikes/embedded_surfaces/run_sphere.py --case tc2 --refinement 3 --variant full --output runs

Each run writes a JSON file with the energy, the mass, the time per step and, for tc2, the relative L2 error of the depth against the exact steady state,
and with --maps an .npz file with longitude-latitude maps of the free surface and the vorticities at the end (dimswe.plotting.sphere).
--viscosity adds thermoviscousmetric with a viscosity in m^2/s (1e5 in the viscous runs of Galewsky et al.). The full runs of the paper are large (tc5: 20,480 cells and 14,400 steps; galewsky: 81,920 cells and 8,640 steps). --refinement and --days
shorten them. The time step is that of the cfg, or longer by --dt-factor.
"""
import argparse
import json
import os
import sys
import time

#: name -> spatial-discretization keys. All of them conserve energy; 'velocity' and 'full' are the upwinded schemes of the paper
VARIANTS = {
    'full': {},                                                            # depth and velocity upwinded, transport by the recovered velocity
    'velocity': {'alpha_density': 0.0},                                    # velocity only
    'full-F': {'density_velocity': 'F', 'vorticity_velocity': 'F'},        # transport by F/h
}


def store_maps(path, h, diagnostics, day):
    """Store maps of the free surface, the relative and the potential vorticity (half precision; written by rank 0)."""
    import numpy as np
    from firedrake import COMM_WORLD, Function
    from dimswe.plotting.sphere import lonlat_sampler
    # the mountain in the space of h: the depth cannot follow it closer, and the difference would look like noise in the surface
    b = Function(h.function_space().collapse()).project(diagnostics['bottom_topography'])
    sampler = lonlat_sampler(h.function_space().mesh())
    maps = {name: sampler.sample(field) for name, field in (('h', h), ('b', b), ('zeta', diagnostics['zeta']), ('q', diagnostics['q']))}
    if COMM_WORLD.rank == 0:
        np.savez_compressed(path, day=day, surface=(maps['h'] + maps['b']).astype(np.float32), zeta=maps['zeta'].astype(np.float32), q=maps['q'].astype(np.float32))


def main():
    """Parse the command line, run one case and store its series."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--case', required=True, choices=('tc2', 'tc5', 'galewsky'))
    parser.add_argument('--variant', default='full', choices=VARIANTS)
    parser.add_argument('--refinement', type=int, help="refinement level of the icosahedral sphere (default: the paper's)")
    parser.add_argument('--days', type=float, help="length of the run (default: the paper's)")
    parser.add_argument('--dt-factor', type=float, default=1.0)
    parser.add_argument('--c', type=float, default=0.0, help='amplitude of the buoyancy (0: the shallow-water equations of the paper)')
    parser.add_argument('--tilt', type=float, default=0.0)
    parser.add_argument('--viscosity', type=float, default=0.0, help='in m^2/s')
    parser.add_argument('--maps', action='store_true', help='store maps of the final state')
    parser.add_argument('--output', default='runs')
    args = parser.parse_args()
    sys.path.insert(0, os.getcwd())
    from firedrake import COMM_WORLD, Function, norm
    from dimswe.parameters import get_parameters
    from dimswe.sphere_initial_conditions import EARTH
    from run_model import run_model

    parameters = get_parameters(f'cfg/tswe-sphere-{args.case}.cfg')
    parameters['initial-conditions'].update(c=args.c, tilt=args.tilt)
    if args.refinement is not None:
        parameters['mesh']['refinement'] = args.refinement
    parameters['spatial-discretization'].update(VARIANTS[args.variant])
    stepping, paper_days = parameters['timestepping'], {'tc2': 50, 'tc5': 25, 'galewsky': 6}[args.case]
    step_days = args.dt_factor * paper_days / stepping['num_steps']
    stepping.update(dt=stepping['dt'] * args.dt_factor, num_steps=round((args.days or paper_days) / step_days))
    name = f'{args.case}_{parameters["mesh"]["refinement"]}_{args.variant}'
    if args.viscosity > 0:
        depth = 1.0e4 if args.case == 'galewsky' else 5960.
        parameters['model']['metric_bracket'] = 'thermoviscousmetric'
        parameters['thermoviscousmetric'] = {'nu': args.viscosity / (EARTH['a'] * (EARTH['g'] * depth) ** 0.5)}
        stepping.update(method='LieSplit', termlist=[['model'], ['thermoviscousmetric']], timestepper_list=[stepping['method'], 'SSPRK33'],
                        subcycle_list=[1, 1])
        name += f'_nu{args.viscosity:.0e}'
    if COMM_WORLD.rank == 0:
        os.makedirs(args.output, exist_ok=True)
    COMM_WORLD.barrier()
    every = max(stepping['num_steps'] // 20, 1)
    parameters['output'].update(outfile_name=os.path.join(args.output, name), output_freq=every, stat_freq=every)
    days, errors, clock, initial = [], [], [], {}

    def record(model, xn, xn_sub, t, step, output_step):
        """The depth error against the initial state, which is the exact solution of tc2."""
        h = xn_sub['h']
        if not initial:
            initial['h'] = Function(h)
        days.append(step * step_days)
        clock.append(time.perf_counter())
        errors.append(norm(h - initial['h']) / norm(initial['h']))
        if args.maps and step == every * (stepping['num_steps'] // every):
            store_maps(os.path.join(args.output, name + '.npz'), h, model.get_diagnostics(), step * step_days)

    model = run_model(parameters, output_callback=record)
    if COMM_WORLD.rank == 0:
        statistics = {key: [float(value) for value in values] for key, values in model.get_statistics().items() if key in ('total_energy', 'total_h', 'total_S')}
        # without the first interval, which compiles
        seconds = (clock[-1] - clock[1]) / (every * (len(clock) - 2)) if len(clock) > 2 else None
        result = dict(vars(args), days=days, dt=stepping['dt'], steps=stepping['num_steps'], **statistics)
        result.update({'seconds per step': seconds, 'processes': COMM_WORLD.size})
        if args.case == 'tc2':
            result['depth error'] = errors
        with open(os.path.join(args.output, name + '.json'), 'w') as stream:
            json.dump(result, stream, indent=1)
        energy = statistics['total_energy']
        print('RESULT', name, 'relative energy change', energy[-1] / energy[0] - 1, 'depth change', errors[-1], 'seconds per step', seconds, flush=True)


if __name__ == '__main__':
    main()
