"""Full-length runs of the H1 double vortex with different dissipation: can thermoviscousmetric replace hyperviscosity?

Two steps: `run` integrates one case and stores its fields on a uniform grid with the time series of the statistics
(Firedrake, serial or MPI), `compare` reads the stored cases and writes a table, a JSON file and figures (numpy, matplotlib).

    python3 spikes/thermoviscous_metric/compare_dissipation.py run --case smagorinsky-0.2 --cells 50
    python3 spikes/thermoviscous_metric/compare_dissipation.py compare runs/*.npz

The cfg is cfg/mtswe-h1-thermoviscous.cfg (moist, with the phase change threewaymetric); a case only changes the dissipation:

- none: no dissipation (the control that shows what the others have to do);
- hyperviscosity: the shipped c0 and s, as in cfg/mtswe-h1-threewaymetric.cfg;
- nu-<value>: constant viscosity, with the same value for the diffusivities of buoyancy, vapour, cloud and rain;
- smagorinsky-<C_s>: eddy viscosity only, Pr_t = Sc_t = 1; smagorinsky-<C_s>,lam=<value> adds a constant bulk viscosity, which then has
  no eddy part;
- hyperthermoviscous-<c>: the fourth-order bracket hyperthermoviscousmetric with c_nu4 = c_kappa4 = c and the exponent of hyperviscosity;
  hyperthermoviscous-<c>,heat=<value> gives the conduction another strength.
"""
import argparse
import itertools
import json
import math
import os
import resource
import sys

import numpy as np

#: the time of the cfg's run (1000 steps of 6.86e-3 on 50 x 50 cells), in Lx/c; about 20 turnover times l/V of a vortex
BASE_CELLS, BASE_STEPS, BASE_DT = 50, 1000, 6.86e-3
CFG = 'cfg/mtswe-h1-thermoviscous.cfg'
SNAPSHOTS = 20
ORDER = 3
#: fields on the nodes of a uniform grid of 3 x 3 points per cell, and fields given by their cell means
NODAL, CELLWISE = ('u', 'v', 'h', 'theta'), ('Qv', 'Qc', 'Qr')


def parameters_for(case, cells, steps=None):
    """The cfg of a case: only the dissipative terms, the mesh and the time step differ from the shipped file."""
    from dimswe.parameters import get_parameters
    parameters = get_parameters(CFG)
    refinement = cells / BASE_CELLS
    parameters['mesh'].update(nx=cells, ny=cells)
    kind, _, value = case.partition('-')
    block = {'treat_as_coeffs': False}
    if kind == 'nu':
        block.update({name: float(value) for name in ('nu', 'kappa', 'D_v', 'D_c', 'D_r')})
    elif kind == 'smagorinsky':
        constant, _, bulk = value.partition(',lam=')
        block.update(C_s=float(constant), Pr_t=1.0, Sc_t=1.0)
        if bulk:
            block['lam'] = float(bulk)
    elif kind == 'hyperthermoviscous':
        strength, _, heat = value.partition(',heat=')
        parameters['hyperthermoviscousmetric'] = {'c_nu4': float(strength), 'c_kappa4': float(heat or strength)}
    elif case not in ('none', 'hyperviscosity'):
        raise ValueError('unknown case ' + case)
    stages = [('model', 'RK4', 2), ('dg1limiter', 'SSPRK43', 2), ('positivitylimiter', 'Euler', 1), ('threewaymetric', 'SSPRK33', 2)]
    forcing, brackets = ['dg1limiter', 'positivitylimiter'], ['threewaymetric']
    if kind == 'hyperviscosity':
        stages.insert(1, ('hyperviscosity', 'Euler', 1))
        forcing.insert(0, 'hyperviscosity')
    if len(block) > 1:
        # before positivitylimiter; the limit of the explicit step scales with Δx²/dt, so a constant viscosity needs more substeps on
        # finer meshes, and an eddy viscosity, which scales with Δx², does not
        stages.insert(2, ('thermoviscousmetric', 'SSPRK33', max(1, math.ceil(refinement)) if kind == 'nu' else 1))
        brackets.append('thermoviscousmetric')
    if kind == 'hyperthermoviscous':
        # dt lambda_max = 1.84 (limit 2.51) for one step with c = 0.0178 on 50 x 50 cells
        strongest = max(parameters['hyperthermoviscousmetric'].values())
        stages.insert(2, ('hyperthermoviscousmetric', 'SSPRK33', max(1, math.ceil(0.75 * strongest / 0.0178))))
        brackets.append('hyperthermoviscousmetric')
    parameters['thermoviscousmetric'] = block
    parameters['model'].update(forcing_terms=forcing, metric_bracket=brackets)
    names, methods, subcycles = zip(*stages)
    total = steps or round(BASE_STEPS * refinement)
    parameters['timestepping'].update(dt=BASE_DT / refinement, num_steps=total, termlist=[[name] for name in names],
                                      timestepper_list=list(methods), subcycle_list=list(subcycles))
    frequency = max(1, total // SNAPSHOTS)
    parameters['output'].update(output_freq=frequency, stat_freq=max(1, frequency // 10), output_aux_vars=False, loglevel=0)
    return parameters


class UniformSampler:
    """Values of the state on uniform grids, gathered on every rank.

    The nodal fields are interpolated to the equispaced element of the same order, which is exact for polynomials of the cell.
    """

    def __init__(self, mesh, cells):
        """The spaces and, for each node, its index in the grid."""
        from firedrake import Function, FunctionSpace, SpatialCoordinate
        self.comm = mesh.comm
        self.nodes, self.means = Function(FunctionSpace(mesh, 'Q', ORDER, variant='equispaced')), Function(FunctionSpace(mesh, 'DG', 0))
        x = SpatialCoordinate(mesh)
        self.index = {}
        for function, points, shift in ((self.nodes, ORDER * cells, 0.0), (self.means, cells, 0.5)):
            columns = []
            for component in range(2):
                values = self._gather(function.interpolate(x[component])) * points - shift
                rounded = np.rint(values).astype(int)
                assert np.abs(values - rounded).max() < 1e-6
                columns.append(rounded % points)
            flat = columns[0] * points + columns[1]
            assert np.array_equal(np.sort(flat), np.arange(points ** 2))
            self.index[function] = (points, flat)

    def _gather(self, function):
        """All owned values of a scalar Function, in the order of the ranks."""
        return np.concatenate(self.comm.allgather(function.dat.data_ro.copy()))

    def _grid(self, function):
        """The values of one of the two sampling Functions as an array [i_x, i_y]."""
        points, flat = self.index[function]
        values = np.empty(points ** 2)
        values[flat] = self._gather(function)
        return values.reshape(points, points)

    def __call__(self, state):
        """{field: array} for NODAL and CELLWISE; theta = S/h."""
        expressions = {'u': state['v'][0], 'v': state['v'][1], 'h': state['h'], 'theta': state['S'] / state['h']}
        fields = {name: self._grid(self.nodes.interpolate(expression)) for name, expression in expressions.items()}
        fields.update({name: self._grid(self.means.project(state[name])) for name in CELLWISE})
        return fields


class Stop(Exception):
    """The run has left the range of finite or physical values."""


def run(args):
    """Integrate a case; on a blow-up keep what there is until then."""
    import time
    import tempfile
    from firedrake import COMM_WORLD, ConvergenceError
    from run_model import run_model
    parameters = parameters_for(args.case, args.cells, args.steps)
    directory = COMM_WORLD.bcast(tempfile.mkdtemp() if COMM_WORLD.rank == 0 else None)
    parameters['output']['outfile_name'] = os.path.join(directory, 'sim')
    if args.cells > 100 or (args.cells == 100 and args.case.startswith('hyperthermoviscous')):
        # every stage has its own assembled mass matrix, too much for 16 GB on the finest mesh; they are diagonal (lump_mass)
        # or cellwise, and CG with Jacobi does not need them assembled
        from dimswe.parameters import overall_solver_parameters
        for name in ('erkstage-f', 'erkstage-aux'):
            overall_solver_parameters[name] = {'mat_type': 'matfree', 'ksp_type': 'cg', 'pc_type': 'jacobi'}
    snapshots, times, holder = [], [], {}
    started = time.time()

    def store(model, xn, xn_sub, t, step, output_step):
        """Sample the state; stop when it is no longer finite or the layer has emptied."""
        sampler = holder.setdefault('sampler', None) or UniformSampler(model.mesh, args.cells)
        holder.update(sampler=sampler, model=model, step=step)
        fields = sampler(xn_sub)
        good = all(np.isfinite(values).all() for values in fields.values()) and fields['h'].min() > 0
        if good:
            # only rank 0 needs the history, which is large on the finest mesh
            snapshots.append(fields if COMM_WORLD.rank == 0 else None)
            times.append(float(t))
        if COMM_WORLD.rank == 0:
            memory = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
            print(f"{args.case} {args.cells}: step {step}, t = {float(t):.3f}, {time.time() - started:.0f} s, ok = {good}, "
                  f"{memory:.1f} GB on rank 0", flush=True)
        if not good:
            raise Stop

    failed = None
    try:
        run_model(parameters, output_callback=store)
    except (Stop, ConvergenceError) as problem:
        # the time of the last output step; the snapshot before it is the last good one
        failed = float(parameters['timestepping']['dt'] * holder['step'])
        if COMM_WORLD.rank == 0:
            print(f"{args.case} {args.cells}: stopped, {type(problem).__name__} {problem}", flush=True)
    statistics = holder['model'].get_statistics()
    if COMM_WORLD.rank == 0:
        os.makedirs(args.output, exist_ok=True)
        data = {'field_' + name: np.array([fields[name] for fields in snapshots]) for name in NODAL + CELLWISE}
        data.update({'stat_' + name: np.asarray(values) for name, values in statistics.items()})
        interval = parameters['output']['stat_freq'] * parameters['timestepping']['dt']
        np.savez_compressed(os.path.join(args.output, f'{args.case}_{args.cells}.npz'), case=args.case, cells=args.cells, times=times,
                            failed=np.nan if failed is None else failed, interval=interval, seconds=time.time() - started,
                            steps=parameters['timestepping']['num_steps'], dt=parameters['timestepping']['dt'], ranks=COMM_WORLD.size, **data)


# ------------------------------------------------------------------------------------------ comparison (no Firedrake)
def spectrum(values):
    """Variance of a periodic field by max(|k_x|, |k_y|), an array over 1 ... N/2."""
    count = values.shape[0]
    power = np.abs(np.fft.fft2(values - values.mean()) / count ** 2) ** 2
    k = np.abs(np.fft.fftfreq(count, 1.0 / count)).astype(int)
    shell = np.maximum(k[:, None], k[None, :])
    return np.bincount(shell.ravel(), power.ravel(), minlength=count // 2 + 1)[1:]


def vorticity(fields):
    """dv/dx - du/dy by the discrete Fourier transform."""
    count = fields['u'].shape[0]
    k = 2j * np.pi * np.fft.fftfreq(count, 1.0 / count)
    if count % 2 == 0:
        k[count // 2] = 0
    return np.real(np.fft.ifft2(k[:, None] * np.fft.fft2(fields['v']) - k[None, :] * np.fft.fft2(fields['u'])))


def divergence(fields):
    """du/dx + dv/dy by the discrete Fourier transform."""
    return vorticity({'u': -fields['v'], 'v': fields['u']})


def small_scale_share(values, cells):
    """Share of the variance at wavelengths shorter than two cells, max(|k_x|, |k_y|) > cells/2."""
    parts = spectrum(values)
    return parts[cells // 2:].sum() / parts.sum()


def coarsen(values, cells):
    """Values of a finer run at the points of the coarser grid (nodal fields: nested points; cell means: averages)."""
    return values[::values.shape[0] // cells, ::values.shape[0] // cells]


def average(values, cells):
    """Cell means of a finer mesh averaged over the cells of a coarser one."""
    ratio = values.shape[0] // cells
    return values.reshape(cells, ratio, cells, ratio).mean(axis=(1, 3))


def error(fields, reference, name):
    """RMS difference to the reference at the points or cells common to both grids, relative to the reference's RMS deviation from its mean."""
    count = math.gcd(fields[name].shape[0], reference[name].shape[0])
    mine, exact = ((average if name in CELLWISE else coarsen)(values[name], count) for values in (fields, reference))
    scale = exact.std()
    return float(np.sqrt(((mine - exact) ** 2).mean()) / scale) if scale > 0 else float('nan')


def at(data, index):
    """The fields of one snapshot."""
    fields = {name: data['field_' + name][index] for name in NODAL + CELLWISE}
    fields['vorticity'], fields['divergence'] = vorticity(fields), divergence(fields)
    return fields


def summary(data, references):
    """The numbers of one run, at its last good snapshot (and the errors at half time and at the end)."""
    cells, fields, first = int(data['cells']), at(data, -1), at(data, 0)
    count = len(data['times'])
    statistic = {name[5:]: data[name] for name in data.files if name.startswith('stat_')}
    last = min(len(statistic['total_energy']) - 1, round(float(data['times'][-1]) / float(data['interval'])))
    energy, entropy = statistic['total_energy'], statistic['total_entropy']
    kinetic = [float((0.5 * state['h'] * (state['u'] ** 2 + state['v'] ** 2)).mean()) for state in (first, fields)]
    result = {'case': str(data['case']), 'cells': cells, 'end': float(data['times'][-1]), 'failed': float(data['failed']),
              'seconds per step': float(data['seconds']) / int(data['steps']), 'ranks': int(data['ranks']),
              'energy change': float(energy[last] / energy[0] - 1),
              'energy change / initial kinetic': float((energy[last] - energy[0]) / kinetic[0]),
              'kinetic energy left': kinetic[1] / kinetic[0],
              'enstrophy left': float((fields['vorticity'] ** 2).mean() / (first['vorticity'] ** 2).mean()),
              'peak vorticity left': float(fields['vorticity'].max() / first['vorticity'].max()),
              'entropy change': float(entropy[last] - entropy[0]),
              'water change': float(statistic['total_water'][last] / statistic['total_water'][0] - 1),
              'cloud': float(fields['Qc'].mean()), 'rain': float(fields['Qr'].mean())}
    if 'entropy_production' in statistic:
        production = {name: np.trapezoid(values[:last + 1], dx=float(data['interval'])) for name, values in statistic.items()
                      if name.startswith('entropy_production')}
        result.update({name + ' (integral)': float(value) for name, value in production.items()})
        result['smallest entropy production'] = float(statistic['entropy_production'][:last + 1].min())
    if 'eddy_viscosity_max' in statistic:
        result['largest eddy viscosity'] = float(statistic['eddy_viscosity_max'][:last + 1].max())
    for name in ('u', 'h', 'theta', 'divergence'):
        result['small scales ' + name] = float(small_scale_share(fields[name], cells))
    for label, reference in references.items():
        if int(reference['cells']) <= cells or np.isfinite(data['failed']):
            continue
        for index, moment in ((count // 2, 'half'), (count - 1, 'end')):
            exact, mine = at(reference, index), at(data, index)
            assert abs(float(reference['times'][index]) - float(data['times'][index])) < 1e-9
            for name in ('u', 'h', 'theta', 'vorticity', 'Qv', 'Qc'):
                result[f'error {name} {moment} vs {label}'] = error(mine, exact, name)
    return result


def figures(runs, output):
    """The vorticity and buoyancy at the end, the spectra and the time series."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for field in ('vorticity', 'theta', 'divergence'):
        columns = 4
        figure, axes = plt.subplots(math.ceil(len(runs) / columns), columns, figsize=(12, 3.1 * math.ceil(len(runs) / columns)), squeeze=False)
        fine = max(runs, key=lambda data: int(data['cells']))
        reference = at(fine, -1)[field]
        low, high = np.percentile(reference, [0.2, 99.8])
        for axis in axes.ravel():
            axis.axis('off')
        for axis, data in zip(axes.ravel(), runs):
            image = axis.imshow(at(data, -1)[field].T, origin='lower', vmin=low, vmax=high, cmap='viridis' if field == 'theta' else 'RdBu_r')
            axis.set_title(f"{data['case']}, {data['cells']}²" + (f"\nstopped at t = {float(data['failed']):.2f}" if np.isfinite(data['failed']) else ''),
                           fontsize=8)
        figure.colorbar(image, ax=axes, shrink=0.6)
        figure.savefig(os.path.join(output, field + '.png'), dpi=75)
        plt.close(figure)
    figure, axes = plt.subplots(2, 3, figsize=(14, 8))
    for data in runs:
        label, style = f"{data['case']} {data['cells']}", {50: '-', 100: '--', 150: '-.', 200: ':'}.get(int(data['cells']), ':')
        fields = at(data, -1)
        for axis, name in zip(axes[0], ('u', 'h', 'theta')):
            parts = spectrum(fields[name])
            axis.loglog(np.arange(1, len(parts) + 1), parts, style, label=label, lw=1)
            axis.set(title='variance of ' + name + ' at the end', xlabel='max(|kx|, |ky|)', ylim=(1e-18, None))
        good = int(round(float(data['times'][-1]) / float(data['interval']))) + 1
        time = np.arange(good) * float(data['interval'])
        for axis, name in zip(axes[1], ('total_energy', 'total_entropy', 'entropy_production')):
            if 'stat_' + name in data.files:
                values = data['stat_' + name][:good]
                axis.plot(time, values if name == 'entropy_production' else values - values[0], style, label=label, lw=1)
                axis.set(title=name + ('' if name == 'entropy_production' else ', change'), xlabel='t')
    axes[0, 0].legend(fontsize=6)
    axes[1, 2].set_yscale('log')
    figure.tight_layout()
    figure.savefig(os.path.join(output, 'spectra.png'), dpi=75)


def compare(args):
    """Tabulate the runs; the references are the complete runs on meshes of at least args.reference_cells."""
    runs = sorted((np.load(name) for name in args.files), key=lambda data: (int(data['cells']), str(data['case'])))
    references = {f"{data['case']} {data['cells']}": data for data in runs
                  if int(data['cells']) >= args.reference_cells and not np.isfinite(data['failed'])}
    results = [summary(data, references) for data in runs]
    # how far the references are from each other: differences below this say nothing
    for one, two in itertools.combinations(references, 2):
        for index, moment in ((SNAPSHOTS // 2, 'half'), (-1, 'end')):
            first, second = at(references[one], index), at(references[two], index)
            print('REFERENCES', one, 'against', two, moment,
                  json.dumps({name: float(f'{error(first, second, name):.3g}') for name in ('u', 'h', 'theta', 'vorticity', 'Qv', 'Qc')}))
    for result in results:
        print('RESULT', json.dumps({key: value if isinstance(value, (str, int)) else float(f'{value:.4g}') for key, value in result.items()}))
    os.makedirs(args.output, exist_ok=True)
    with open(os.path.join(args.output, 'comparison.json'), 'w') as stream:
        json.dump(results, stream, indent=1)
    figures(runs, args.output)


def main():
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest='command', required=True)
    one = commands.add_parser('run')
    one.add_argument('--case', required=True)
    one.add_argument('--cells', type=int, default=BASE_CELLS)
    one.add_argument('--steps', type=int, help='default: the full time')
    one.add_argument('--output', default='runs')
    one.set_defaults(function=run)
    both = commands.add_parser('compare')
    both.add_argument('files', nargs='+')
    both.add_argument('--output', default='comparison')
    both.add_argument('--reference-cells', type=int, default=150)
    both.set_defaults(function=compare)
    args = parser.parse_args()
    sys.path.insert(0, os.getcwd())
    args.function(args)


if __name__ == '__main__':
    main()
