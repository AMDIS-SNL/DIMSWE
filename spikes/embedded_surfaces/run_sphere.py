"""Runs of the spherical test cases of Wimmer, Cotter and Bauer (2020) with their upwinding choices, from the example cfgs.

    mpiexec -n 8 python3 spikes/embedded_surfaces/run_sphere.py --case tc2 --refinement 3 --variant full --output runs

Each run writes a JSON file with the energy, the mass and, for tc2, the relative L2 error of the depth against the exact steady state.
The full runs of the paper are large (tc5: 20,480 cells and 14,400 steps; galewsky: 81,920 cells and 8,640 steps). --refinement and --days
shorten them. The time step is that of the cfg, or longer by --dt-factor.
"""
import argparse
import json
import os
import sys

#: name -> spatial-discretization keys. All of them conserve energy; 'velocity' and 'full' are the upwinded schemes of the paper
VARIANTS = {
    'full': {},                                                            # depth and velocity upwinded, transport by the recovered velocity
    'velocity': {'alpha_density': 0.0},                                    # velocity only
    'full-F': {'density_velocity': 'F', 'vorticity_velocity': 'F'},        # transport by F/h
}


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
    parser.add_argument('--output', default='runs')
    args = parser.parse_args()
    sys.path.insert(0, os.getcwd())
    from firedrake import COMM_WORLD, Function, norm
    from dimswe.parameters import get_parameters
    from run_model import run_model

    parameters = get_parameters(f'tswe-sphere-{args.case}.cfg')
    parameters['initial-conditions'].update(c=args.c, tilt=args.tilt)
    if args.refinement is not None:
        parameters['mesh']['refinement'] = args.refinement
    parameters['spatial-discretization'].update(VARIANTS[args.variant])
    stepping, paper_days = parameters['timestepping'], {'tc2': 50, 'tc5': 25, 'galewsky': 6}[args.case]
    step_days = args.dt_factor * paper_days / stepping['num_steps']
    stepping.update(dt=stepping['dt'] * args.dt_factor, num_steps=round((args.days or paper_days) / step_days))
    name = f'{args.case}_{parameters["mesh"]["refinement"]}_{args.variant}'
    if COMM_WORLD.rank == 0:
        os.makedirs(args.output, exist_ok=True)
    COMM_WORLD.barrier()
    every = max(stepping['num_steps'] // 20, 1)
    parameters['output'].update(outfile_name=os.path.join(args.output, name), output_freq=every, stat_freq=every)
    days, errors, initial = [], [], {}

    def record(model, xn, xn_sub, t, step, output_step):
        """The depth error against the initial state, which is the exact solution of tc2."""
        h = xn_sub['h']
        if not initial:
            initial['h'] = Function(h)
        days.append(step * step_days)
        errors.append(norm(h - initial['h']) / norm(initial['h']))

    model = run_model(parameters, output_callback=record)
    if COMM_WORLD.rank == 0:
        statistics = {key: [float(value) for value in values] for key, values in model.get_statistics().items() if key in ('total_energy', 'total_h', 'total_S')}
        result = dict(vars(args), days=days, dt=stepping['dt'], steps=stepping['num_steps'], **statistics)
        if args.case == 'tc2':
            result['depth error'] = errors
        with open(os.path.join(args.output, name + '.json'), 'w') as stream:
            json.dump(result, stream, indent=1)
        energy = statistics['total_energy']
        print('RESULT', name, 'relative energy change', energy[-1] / energy[0] - 1, 'depth change', errors[-1], flush=True)


if __name__ == '__main__':
    main()
