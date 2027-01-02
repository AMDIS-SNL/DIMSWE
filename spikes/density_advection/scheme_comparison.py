"""Which CF scheme for which flow: tables of the runs of compare_transport.py for the default and the schemes with a common mass flux (numpy only).

    python3 spikes/density_advection/scheme_comparison.py runs/*.npz --json comparison.json

For every run and a few output times it prints one line with

- the errors of the velocity, h, theta and the vorticity against every finer run of the case whose label starts with 'ref', relative to the reference's deviation from
  its mean. References of more than one scheme show whether a scheme only looks better because the reference uses it too. Runs as fine as a reference are compared too:
  how far the references are from each other is the uncertainty of all errors;
- what is left of the variance of q and of theta, of the kinetic energy and of the total energy;
- the noise of q, zeta, h, theta and the divergence: the share of the field's variance at wavelengths below two cells.

For Williamson 2, whose initial state is an exact steady state, the errors are the drift from it. For the density wave LIMIT lines give the distance from the
limit of vanishing viscosity (viscous_limit).

--fields prints the vorticity of the named runs as base64 text (one byte per point), which a log can carry; --spectra the spectra of q at the end.
"""
import argparse
import base64
import json
import os
import zlib

import numpy as np

from compare_transport import buoyancy_variance_left, error, pv_variance, rms, small_scale_rms

#: indices of the stored fields (every fifth output) at which the runs are tabulated
STORED = (2, 4, 5, 6, 10, 12)
NOISE = ('q', 'zeta', 'h', 'theta', 'div')
FIELDS = ('u', 'v', 'h', 'theta', 'zeta')


def run_name(data):
    """'variant label' of a run."""
    return (str(data['variant']) + ' ' + str(data['label'])).strip()


def noise(data, name, stored):
    """Share of a stored field's variance at wavelengths below two cells; NaN for a constant field."""
    values = data['field_' + name][stored].astype(float)
    deviation = rms(values - values.mean())
    return (small_scale_rms(values, int(data['cells'])) / deviation) ** 2 if deviation > 1e-9 * max(rms(values), 1e-300) else float('nan')


def record(data, references, stored):
    """The numbers of one run at one stored output, as a dict."""
    output = 5 * stored
    energy, kinetic = data['stat_total_energy'], data['integrals'][:, 0]
    result = {'case': str(data['case']), 'cells': int(data['cells']), 'run': run_name(data), 't': round(float(data['times'][output]), 4),
              'PV variance left': pv_variance(data, output) / pv_variance(data, 0), 'theta variance left': buoyancy_variance_left(data, output),
              'kinetic energy left': float(kinetic[output] / kinetic[0]), 'energy change / kinetic': float((energy[output] - energy[0]) / kinetic[0]),
              'theta range': [float(data['field_theta'][stored].min()), float(data['field_theta'][stored].max())],
              'divergence rms': float(np.sqrt(data['integrals'][output, 4])), 'noise': {name: noise(data, name, stored) for name in NOISE}, 'errors': {}}
    for reference in references:
        if abs(float(reference['times'][output]) - float(data['times'][output])) > 1e-9:
            raise ValueError('output times differ')
        label = f"{run_name(reference)} {int(reference['cells'])}"
        result['errors'][label] = {name: error(data, reference, stored, name) for name in ('velocity', 'h', 'theta', 'zeta')
                                   if name != 'theta' or rms(reference['field_theta'][stored] - reference['field_theta'][stored].mean()) > 1e-6}
    if str(data['case']) == 'tc2':
        result['errors']['drift'] = {name: distance(data, {part: data['field_' + part][0] for part in FIELDS}, stored, name) for name in ('velocity', 'h', 'theta', 'zeta')}
    return result


def distance(data, fields, stored, name):
    """RMS difference of a run from given fields, relative to the RMS deviation of those from their means (error() for fields that are no run)."""
    parts = ('u', 'v') if name == 'velocity' else (name,)
    exact = [np.asarray(fields[part], dtype=float) for part in parts]
    scale = np.sqrt(sum(rms(part - part.mean()) ** 2 for part in exact))
    return float(np.sqrt(sum(rms(data['field_' + part][stored].astype(float) - one) ** 2 for part, one in zip(parts, exact))) / scale)


def viscous_limit(coarse, fine, stored):
    """The fields at vanishing viscosity, extrapolated from two runs whose viscosity is proportional to the cell size: the error is taken as linear in it."""
    n, m = int(coarse['cells']), int(fine['cells'])
    return {name: (m * fine['field_' + name][stored].astype(float) - n * coarse['field_' + name][stored].astype(float)) / (m - n) for name in FIELDS}


def print_limits(runs):
    """LIMIT lines: the distance of every run of the density wave from the limit of vanishing viscosity, and how far the two best extrapolations differ."""
    viscous = {int(one['cells']): one for one in runs if str(one['case']) == 'densitywave' and str(one['variant']) == 'Uhv' and 'nu' in str(one['label']).lower()}
    cells = sorted(viscous)[-3:]
    if len(cells) < 3:
        return
    for stored in (2, 4):
        limit = viscous_limit(viscous[cells[1]], viscous[cells[2]], stored)
        rough = viscous_limit(viscous[cells[0]], viscous[cells[1]], stored)
        uncertainty = {name: float(np.sqrt(sum(rms(limit[part] - rough[part]) ** 2 for part in parts) / sum(rms(limit[part] - limit[part].mean()) ** 2 for part in parts)))
                       for name, parts in (('velocity', ('u', 'v')), ('h', ('h',)), ('theta', ('theta',)))}
        print('LIMIT', json.dumps(short({'t': float(viscous[cells[2]]['field_times'][stored]), 'run': 'extrapolated from coarser runs', 'distance': uncertainty})))
        for data in (one for one in runs if str(one['case']).startswith('densitywave') and len(one['field_times']) > stored):
            distances = {name: distance(data, limit, stored, name) for name in ('velocity', 'h', 'theta')}
            print('LIMIT', json.dumps(short({'t': float(data['field_times'][stored]), 'case': str(data['case']), 'cells': int(data['cells']), 'run': run_name(data),
                                             'distance': distances})), flush=True)


def spectrum(values):
    """The variance of a sampled field by integer wavenumber shell (units 1/Lx), up to the Nyquist wavenumber in x."""
    nx, ny = values.shape
    power = np.abs(np.fft.fft2(values - values.mean()) / values.size) ** 2
    wavenumber = np.hypot(np.fft.fftfreq(nx, 1.0 / nx)[:, None], np.fft.fftfreq(ny, 1.0 / nx)[None, :])
    return np.bincount(np.rint(wavenumber).astype(int).ravel(), power.ravel())[:nx // 2 + 1]


def short(value):
    """Three significant digits, for the log."""
    if isinstance(value, dict):
        return {key: short(item) for key, item in value.items()}
    if isinstance(value, list):
        return [short(item) for item in value]
    return float(f'{value:.3g}') if isinstance(value, float) else value


def main():
    """Print the tables, and write them as JSON."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('files', nargs='+')
    parser.add_argument('--json', help='file for all records')
    parser.add_argument('--fields', nargs='*', default=[], help="runs 'case cells variant label' whose last vorticity is printed")
    parser.add_argument('--spectra', action='store_true')
    args = parser.parse_args()
    runs = [np.load(name) for name in sorted(args.files)]
    records = []
    for data in runs:
        # the density wave on triangles has the references of the one on squares
        case = str(data['case']).replace('-tri', '')
        references = [one for one in runs if str(one['case']) == case and str(one['label']).startswith('ref') and np.isnan(one['failed'])
                      and (int(one['cells']) > int(data['cells']) or (int(one['cells']) == int(data['cells']) and run_name(one) != run_name(data)))]
        seconds = data['step_seconds']
        name = f"{data['case']} {int(data['cells'])} {run_name(data)}"
        print('RUN', name, f"t = {float(data['times'][-1]):.2f} failed = {float(data['failed'])} dt = {float(data['dt']):.3e} "
              f"seconds per step = {np.median(seconds[len(seconds) // 5:]):.3f}", flush=True)
        for stored in (index for index in STORED if index < len(data['field_times'])):
            records.append(record(data, [one for one in references if len(one['field_times']) > stored], stored))
            print('RECORD', json.dumps(short(records[-1])), flush=True)
        if args.spectra:
            print('SPECTRUM', name, json.dumps([float(f'{value:.2e}') for value in spectrum(data['field_q'][-1].astype(float))]), flush=True)
        if name in args.fields:
            values = data['field_zeta'][-1].astype(float)[::1]
            low, high = float(values.min()), float(values.max())
            packed = base64.b64encode(zlib.compress(np.rint(255 * (values - low) / (high - low)).astype(np.uint8).tobytes(), 9)).decode()
            print('FIELD', name, values.shape[0], values.shape[1], low, high, packed, flush=True)
    print_limits(runs)
    if args.json:
        os.makedirs(os.path.dirname(args.json) or '.', exist_ok=True)
        with open(args.json, 'w') as stream:
            json.dump(records, stream, indent=1)


if __name__ == '__main__':
    main()
