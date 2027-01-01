"""The potential enstrophy and the grid-scale noise of the q variant with a common mass flux of h and q, and with the stabilized q.

Tabulates runs of compare_transport.py (numpy only), of the variants Fq, Fq-projected and Fq-apvm with --alpha-density 0 --no-limiter
(common flux) or 1, of Fqb and Fqb-projected (common flux, upwinded buoyancy) with --no-limiter, and of the default Uhv:

    python3 spikes/density_advection/shared_flux.py runs/*.npz
"""
import sys

import numpy as np

from compare_transport import buoyancy_variance_left, pv_variance, rms, small_scale_rms

#: the outputs reported, as indices of the scalars (density wave: t = 1.12, 2.24, 3.35, 4.47); the fields are kept every fifth output
OUTPUTS = (5, 10, 15, 20, 30, 40, 50)


def noise(data, name, output):
    """Share of a sampled field's variance at wavelengths below two cells."""
    values = data['field_' + name][output // 5].astype(float)
    return (small_scale_rms(values, int(data['cells'])) / max(rms(values - values.mean()), 1e-300)) ** 2


def main(files):
    """Print one line per run and output."""
    for name in sorted(files):
        data = np.load(name)
        run = f"{data['case']} {int(data['cells'])} {data['variant']} {data['label']}"
        print('RUN', run, f"dt {float(data['dt']):.3e} failed {float(data['failed'])} seconds per step {np.median(data['step_seconds']):.3f}")
        start, energy = pv_variance(data, 0), data['stat_total_energy']
        for output in (index for index in OUTPUTS if index < len(data['times'])):
            print('SHARED', run, f"t {float(data['times'][output]):.2f}",
                  f"PV variance left {pv_variance(data, output) / start:.6f}",
                  f"potential enstrophy left {data['integrals'][output, 2] / data['integrals'][0, 2]:.6f}",
                  f"noise q {noise(data, 'q', output):.2e} h {noise(data, 'h', output):.2e} theta {noise(data, 'theta', output):.2e}",
                  f"buoyancy variance left {buoyancy_variance_left(data, output):.6f}",
                  f"div rms {np.sqrt(data['integrals'][output, 4]):.2f}",
                  f"energy change / kinetic {(energy[output] - energy[0]) / data['integrals'][0, 0]:+.2e}",
                  f"mass {abs(data['stat_total_h'][output] / data['stat_total_h'][0] - 1):.1e}",
                  f"theta {data['field_theta'][output // 5].min():.6f} {data['field_theta'][output // 5].max():.6f}")


if __name__ == '__main__':
    main(sys.argv[1:])
