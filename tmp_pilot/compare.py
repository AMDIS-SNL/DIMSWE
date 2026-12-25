"""TEMPORARY: differences between forward runs on the 25 x 25 cells."""
import glob
import json
import sys

import numpy as np

runs = {}
for f in glob.glob(sys.argv[1] + '/**/*.npz', recursive=True):
    r = np.load(f)
    if 'options' not in r:
        continue
    o = {'n': 25, 'physics': 'full', 'flow': 'doublevortex', 'k_r': 5.0, 'limiter': 'on', 'shared': False, **json.loads(str(r['options']))}
    runs[o['kind'], o['n'], o['physics'], o['flow'], o['k_r'], o['limiter'], o['shared']] = r


def difference(A, B, t):
    """Relative L2 differences; velocity and s = S/h - its mean for the smooth fields, so that the background does not hide them."""
    out = []
    for q in ('h', 'S', 'm', 'Qv', 'Qc', 'Qr'):
        a, b = [np.stack([r[f'mx_{t}'], r[f'my_{t}']]) if q == 'm' else r[f'{q}_{t}'] for r in (A, B)]
        out.append('%s %.3f' % (q, np.linalg.norm(a - b) / max(np.linalg.norm(b - (0 if q in ('m', 'Qc', 'Qr') else b.mean())), 1e-300)))
    return ' '.join(out)


for key in sorted(runs, key=str):
    a = runs[key]['series']
    for t in (20, 60):
        print('TABLE', *key, 'step', t, 'cloud %.4e rain %.4e maxqc %.4f' % tuple(a[t, 1:4]))


def show(label, first, second):
    if first in runs and second in runs:
        for t in (20, 60):
            print('DIFF', label, first, 'vs', second, 'step', t, '|', difference(runs[first], runs[second], t))


for n in (25, 50, 100):
    for shared in (False, True):
        base = lambda kind, limiter='on', physics='fast', n=n: (kind, n, physics, 'doublevortex', 5.0, limiter, shared)
        for kind in ('lp', 'lpe'):
            show('floor', base(kind), base('h1'))
        show('floor-noratio', base('lpe', 'noratio'), base('h1'))
        show('ratio-limiter', base('lpe'), base('lpe', 'noratio'))
        show('forms', base('lpe'), base('lp'))
        show('no-physics', base('h1', physics='none'), base('h1'))
        show('full-vs-fast', base('h1', physics='full'), base('h1'))
        for kind in ('h1', 'lp', 'lpe'):
            for finer in (50, 100):
                if finer > n:
                    show('resolution', base(kind), base(kind, n=finer))
        show('resolution-noratio', base('lpe', 'noratio'), base('lpe', 'noratio', n=100))
for k_r in (4.5, 5.5):
    show('sensitivity', ('h1', 25, 'full', 'doublevortex', k_r, 'on', False), ('h1', 25, 'full', 'doublevortex', 5.0, 'on', False))
