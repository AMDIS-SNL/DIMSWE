"""Phase 2, check E: short runs of the new TSWE cases (run by the project; needs Firedrake).

Runs each example cfg of TODO-thermal-sw-initial-conditions.md §5 for a few steps through
``run_model`` (in a temporary output directory) and reports, per case:

- the CFL time step ``run_model`` chose and the wall time;
- whether every statistic stays finite;
- the relative drift of the conserved statistics (names containing ``energy``, ``mass`` or
  ``entropy``) between the first and last statistics output;
- for the moist runs, the cloud (``Qc``) statistics after the run.

It then runs one step of the moist double vortex (``cfg/mtswe-cf-physics.cfg``) at ``subsaturation`` 0
and 0.01, to show the spurious first-step condensation that slight subsaturation avoids (plan §2.4).

Usage, from the repository root:

    python spikes/tswe_initial_conditions/spike_short_runs.py [num_steps]        # default 20
    python spikes/tswe_initial_conditions/spike_short_runs.py full               # the cfgs' own num_steps

Writes ``results_short_runs.json`` next to this file. Serial only (run_model's output is per-rank
otherwise).
"""
import copy
import json
import math
import os
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from dimswe.parameters import get_parameters  # noqa: E402
from run_model import run_model  # noqa: E402

CASES = ['tswe-isolatedvortices.cfg', 'tswe-gravitywave.cfg', 'tswe-gravitywave-planewave.cfg',
         'tswe-geostrophicturbulence.cfg', 'tswe-galewsky.cfg', 'tswe-galewsky-channel.cfg',
         'tswe-isolatedvortices-betachannel.cfg',
         'mtswe-vortexovertopography-physics.cfg']
CONSERVED = ('energy', 'mass', 'entropy')


def run(parameters, steps):
    """Run a copy of ``parameters`` for ``steps`` steps in a temporary directory.

    Returns:
        (model, dt, wall seconds, statistics dict of numpy arrays).
    """
    p = copy.deepcopy(parameters)
    with tempfile.TemporaryDirectory() as tmp:
        p['output']['outfile_name'] = os.path.join(tmp, 'sim')
        p['output']['output_freq'] = max(steps, 1)
        p['output']['stat_freq'] = 1
        if steps is not None:
            p['timestepping']['num_steps'] = steps
        t0 = time.perf_counter()
        model = run_model(p)
        wall = time.perf_counter() - t0
        stats = {k: np.asarray(v, dtype=float) for k, v in model.get_statistics().items()}
    return model, p['timestepping']['dt'], wall, stats


def summarize(stats):
    """Finite flag, relative drift of the conserved statistics, and the Qc statistics."""
    finite = all(np.all(np.isfinite(v)) for v in stats.values())
    drift = {}
    for k, v in stats.items():
        if v.ndim == 1 and v.size > 1 and any(c in k.lower() for c in CONSERVED):
            drift[k] = float(abs(v[-1] - v[0]) / max(abs(v[0]), 1e-300))
    clouds = {k: float(v[-1]) for k, v in stats.items() if v.ndim == 1 and v.size and 'qc' in k.lower()}
    return finite, drift, clouds


def main():
    """Run the cases and the condensation comparison; print and write the results."""
    arg = sys.argv[1] if len(sys.argv) > 1 else '20'
    steps = None if arg == 'full' else int(arg)
    results = {'steps': arg, 'cases': {}, 'condensation': {}}
    for cfg in CASES:
        print('== %s' % cfg, flush=True)
        try:
            _, dt, wall, stats = run(get_parameters('cfg/' + cfg), steps)
            finite, drift, clouds = summarize(stats)
            results['cases'][cfg] = dict(dt=dt, wall_s=wall, finite=finite, drift=drift, clouds=clouds)
            print('   dt %.1f s, %.1f s wall, finite: %s' % (dt, wall, finite))
            for k, v in sorted(drift.items()):
                print('   drift %-28s %.2e' % (k, v))
            for k, v in sorted(clouds.items()):
                print('   %-34s %.3e' % (k, v))
        except Exception as exc:  # noqa: BLE001 (report every failure, keep going)
            results['cases'][cfg] = dict(error=repr(exc))
            print('   FAILED: %r' % exc)
    print('== spurious condensation: cfg/mtswe-cf-physics.cfg, one step', flush=True)
    for zeta in (0.0, 0.01):
        parameters = get_parameters('cfg/mtswe-cf-physics.cfg')
        parameters['initial-conditions']['subsaturation'] = zeta
        try:
            _, dt, wall, stats = run(parameters, 1)
            finite, _, clouds = summarize(stats)
            results['condensation'][str(zeta)] = dict(dt=dt, finite=finite, clouds=clouds)
            print('   subsaturation %.2f: %s' % (zeta, ', '.join('%s %.3e' % kv for kv in sorted(clouds.items()))
                                                  or '(no Qc statistics found)'))
        except Exception as exc:  # noqa: BLE001
            results['condensation'][str(zeta)] = dict(error=repr(exc))
            print('   FAILED: %r' % exc)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results_short_runs.json')
    with open(path, 'w') as fh:
        json.dump(results, fh, indent=2, default=lambda o: o if not isinstance(o, float) or math.isfinite(o) else str(o))
    print('wrote ' + path)


if __name__ == '__main__':
    main()
