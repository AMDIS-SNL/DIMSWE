"""Differences between the runs of run_models_sphere.py --maps, on their longitude-latitude grid.

    python3 spikes/embedded_surfaces/compare_models_sphere.py runs --case galewsky --output comparison_galewsky

For every pair of runs of a case, and for the middle and the end of the runs: the area-weighted root-mean-square difference of the free surface and of the relative
vorticity, relative to the variation of the second run about its mean. Written as a JSON file and printed; with --figure, maps of the last output as a PNG file.
"""
import argparse
import glob
import json
import os

import numpy as np


def weights(shape):
    """The areas of the points of a regular grid of latitudes and longitudes, with sum 1."""
    latitudes = np.radians(-90.0 + (np.arange(shape[0]) + 0.5) * 180.0 / shape[0])
    area = np.repeat(np.cos(latitudes)[:, None], shape[1], axis=1)
    return area / area.sum()


def difference(a, b):
    """The root-mean-square difference of two maps relative to the variation of b."""
    area = weights(b.shape)
    return float(np.sqrt((area * (a - b) ** 2).sum() / (area * (b - (area * b).sum()) ** 2).sum()))


def draw(runs, field, output, path):
    """Maps of one field of all runs, on one color scale."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    columns = min(3, len(runs))
    rows = -(-len(runs) // columns)
    figure, axes = plt.subplots(rows, columns, figsize=(5.2 * columns, 2.7 * rows), squeeze=False, layout='constrained')
    key = f'{field} {output}'
    values = [run[key] for run in runs.values()]
    low, high = min(v.min() for v in values), max(v.max() for v in values)
    if field == 'zeta':
        high = max(-low, high)
        low = -high
    for axis, (name, run) in zip(axes.flat, runs.items()):
        image = axis.imshow(run[key], origin='lower', extent=(-180, 180, -90, 90), vmin=low, vmax=high, cmap='RdBu_r' if field == 'zeta' else 'viridis')
        axis.set_title(name, fontsize=9)
    for axis in axes.flat[len(runs):]:
        axis.set_visible(False)
    figure.colorbar(image, ax=axes, shrink=0.8)
    figure.savefig(path, dpi=110)


def main():
    """Compare all runs of a case in a directory."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('directory')
    parser.add_argument('--case', required=True)
    parser.add_argument('--output', default='comparison', help='name of the files to write, without extension')
    parser.add_argument('--figure', action='store_true')
    args = parser.parse_args()
    runs = {os.path.basename(path)[:-4]: dict(np.load(path)) for path in sorted(glob.glob(os.path.join(args.directory, '**', f'*_{args.case}_*.npz'), recursive=True))}
    outputs = sorted({int(key.split()[1]) for run in runs.values() for key in run if key.startswith('zeta')})
    result = {}
    for output in outputs:
        present = {name: run for name, run in runs.items() if f'zeta {output}' in run}
        for field in ('surface', 'zeta'):
            table = {a: {b: round(difference(present[a][f'{field} {output}'], present[b][f'{field} {output}']), 5) for b in present if b != a} for a in present}
            result[f'{field}, day {float(next(iter(present.values()))[f"day {output}"]):.2f}'] = table
    with open(args.output + '.json', 'w') as stream:
        json.dump(result, stream, indent=1)
    print('COMPARISON', args.case, json.dumps(result))
    if args.figure:
        for field in ('surface', 'zeta'):
            draw(runs, field, outputs[-1], f'{args.output}_{field}.png')


if __name__ == '__main__':
    main()
