"""The unstable jet of Galewsky et al. on the cubed sphere with H1 and different fourth-order dissipation (Firedrake, serial or MPI).

    python3 spikes/hyperthermoviscous/sphere_jet.py [--steps N] [--refinement 4] [cases ...]

Every case runs on the same mesh: ``hyperviscosity`` (the shipped cfg/tswe-h1-sphere-galewsky.cfg), ``bracket``
(cfg/tswe-h1-sphere-galewsky-hyperthermoviscous.cfg), and the bracket with conduction (``heat``), depth smoothing (``depth``) or both (``full``), with the
strength of the viscosity; ``none`` has no dissipation. Printed are the relative change of the energy, the largest speed and vorticity, the
share of the vorticity that a fourth-order filter of the mesh scale takes out, and the differences of the final states from the first case.
"""
import argparse
import tempfile
import time

import numpy as np

CFGS = {'hyperviscosity': 'cfg/tswe-h1-sphere-galewsky.cfg', 'bracket': 'cfg/tswe-h1-sphere-galewsky-hyperthermoviscous.cfg'}
STRENGTH = 0.0178
OPTIONS = {'heat': {'c_kappa4': STRENGTH}, 'depth': {'c_Dh4': STRENGTH}, 'full': {'c_kappa4': STRENGTH, 'c_Dh4': STRENGTH}}


def parameters_for(case, steps, refinement):
    """The cfg of a case."""
    from firedrake import COMM_WORLD
    from dimswe.parameters import get_parameters
    # one directory for all ranks, which write the output together
    directory = COMM_WORLD.bcast(tempfile.mkdtemp() if COMM_WORLD.rank == 0 else None)
    parameters = get_parameters(CFGS['hyperviscosity' if case in ('hyperviscosity', 'none') else 'bracket'])
    if case in OPTIONS:
        parameters['hyperthermoviscousmetric'].update(OPTIONS[case])
    if case == 'none':
        parameters['model']['forcing_terms'] = []
        parameters['timestepping'].update(termlist=[['model']], timestepper_list=['RK4'], subcycle_list=[1])
    parameters['mesh']['refinement'] = refinement
    parameters['timestepping']['num_steps'] = steps
    parameters['timestepping']['dt'] *= 2.0 ** (4 - refinement)
    parameters['output'].update(loglevel=0, output_freq=max(steps // 6, 1), stat_freq=max(steps // 60, 1), output_aux_vars=False,
                                outfile_name=directory + '/sim')
    return parameters


def describe(model, state):
    """(largest speed, largest vorticity, share of the vorticity at the scale of the mesh) of a state."""
    from firedrake import Function, FunctionSpace, TestFunction, TrialFunction, assemble, dx, grad, inner, solve, sqrt
    from dimswe.meshes import largest_cell_size
    from dimswe.tangency import surface_curl, tangential
    space, v = FunctionSpace(model.mesh, 'CG', 3), state['v']
    test, trial, zeta, smooth = TestFunction(space), TrialFunction(space), Function(space), Function(space)
    exact = {'ksp_type': 'cg', 'pc_type': 'jacobi', 'ksp_rtol': 1e-10}
    solve(inner(test, trial) * dx == inner(test, surface_curl(tangential(v))) * dx, zeta, solver_parameters=exact)
    spacing = largest_cell_size(model.mesh) / 3
    solve((inner(test, trial) + spacing ** 2 * inner(grad(test), grad(trial))) * dx == inner(test, zeta) * dx, smooth, solver_parameters=exact)
    speed = Function(space).interpolate(sqrt(inner(v, v)))
    with speed.dat.vec_ro as values, zeta.dat.vec_ro as curls:
        largest = values.max()[1], max(abs(curls.max()[1]), abs(curls.min()[1]))
    return *largest, float(assemble((zeta - smooth) ** 2 * dx) / assemble(zeta ** 2 * dx)) ** 0.5


def main():
    """Run the cases and print the comparison."""
    from firedrake import COMM_WORLD, assemble, dx, inner
    from run_model import run_model
    parser = argparse.ArgumentParser()
    parser.add_argument('cases', nargs='*')
    parser.add_argument('--steps', type=int, help='default: 6 days')
    parser.add_argument('--refinement', type=int, default=4)
    args = parser.parse_args()
    args.steps = args.steps or round(2548 * 2.0 ** (args.refinement - 4))
    mesh, reference = None, None
    for case in args.cases or ['hyperviscosity', 'bracket', 'heat', 'depth', 'full', 'none']:
        holder, started = {}, time.time()

        def keep(model, xn, xn_sub, t, step, output_step):
            """Keep the state, and say how far the run is."""
            holder.update(model=model, state=xn_sub, step=step)  # noqa: B023
            if COMM_WORLD.rank == 0:
                print(case, 'step', step, format(time.time() - started, '.0f'), 's', flush=True)  # noqa: B023

        try:
            run_model(parameters_for(case, args.steps, args.refinement), mesh=mesh, output_callback=keep)
        except Exception as problem:  # noqa: B902
            print(case, 'stopped after step', holder.get('step'), type(problem).__name__, flush=True)
            continue
        model, state = holder['model'], holder['state']
        mesh = model.mesh
        energy = np.asarray(model.get_statistics()['total_energy'])
        row = describe(model, state)
        copies = {name: state[name].copy(deepcopy=True) for name in ('v', 'h', 'S')}
        reference = reference or copies
        norm = lambda a: float(assemble(inner(a, a) * dx)) ** 0.5  # noqa: E731
        differences = {name: norm(copies[name] - reference[name]) / norm(reference[name]) for name in copies}
        if COMM_WORLD.rank == 0:
            print(f'RESULT {case}: energy {energy[-1] / energy[0] - 1:.2e}, speed {row[0]:.4f}, vorticity {row[1]:.3f}, mesh-scale share {row[2]:.4f}, '
                  'differences ' + ', '.join(f'{name} {value:.2e}' for name, value in differences.items()), flush=True)


if __name__ == '__main__':
    main()
