"""TEMPORARY: rain and cloud of the runs, and their differences on the 50 x 50 cells."""
import glob
import os
import sys

import numpy as np

runs = {}
for f in glob.glob(sys.argv[1] + '/**/*.npz', recursive=True):
    kind, n, limiter, q_p = os.path.basename(f)[:-4].split('_')
    runs[kind, float(q_p), int(n), limiter] = np.load(f)


def coarse(a):
    k = a.shape[0] // 50
    return a.reshape(50, k, 50, k).sum((1, 3))


print('TABLE kind q_p n limiter | end: time total cloud, total rain, max mean qc | over the run: max point qc, max mean qc, min point qc, min mean qc, '
      'share of rain formed in cells with mean < q_p, rain formed (integral), rain by the cell means (integral)')
for key in sorted(runs):
    S, r = runs[key]['series'], runs[key]
    total = float(r['dt']) * int(r['steps'])
    formed, below, means = (np.trapezoid(S[:, i], S[:, 0] * total) for i in (9, 10, 11))
    print('TABLE', *key, '| %.2f %.4e %.4e %.4g' % (S[-1, 0], S[-1, 1], S[-1, 2], S[-1, 6]),
          '| %.4g %.4g %.3g %.3g' % (S[:, 4].max(), S[:, 6].max(), S[:, 3].min(), S[:, 5].min()),
          '| %.3f %.4e %.4e' % (below / formed if formed > 0 else 0, formed, means), 'water %.1e' % (S[-1, 14] / S[0, 14] - 1))
print()
for key in sorted(runs):
    S = runs[key]['series']
    for t in (0, .25, .5, .75, 1):
        i = np.argmin(abs(S[:, 0] - t))
        print('TIME', *key, '%.2f' % t, 'cloud %.4e rain %.4e | point qc %.3g %.3g | mean qc %.3g %.3g | rate %.3e below %.3e' % tuple(S[i, j] for j in (1, 2, 3, 4, 5, 6, 9, 10)))
print()
for q in ('Qc', 'Qr'):
    for t in (2, 4):
        for key in sorted(runs):
            finest = max(k[2] for k in runs if k[:2] == key[:2])
            for lim in ('off', 'on'):
                ref = (*key[:2], finest, lim)
                if ref in runs and ref != key and f'{q}_{t}' in runs[ref] and f'{q}_{t}' in runs[key]:
                    A, B = coarse(runs[key][f'{q}_{t}']), coarse(runs[ref][f'{q}_{t}'])
                    print('DIFF', q, 'quarter', t, *key, 'vs', finest, lim, 'relative L1 %.3f' % (abs(A - B).sum() / max(abs(B).sum(), 1e-300)))
