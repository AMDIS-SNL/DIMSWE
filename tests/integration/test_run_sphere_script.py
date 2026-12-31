"""spikes/embedded_surfaces/run_sphere.py runs from start to end: a few steps on a coarse sphere, with viscosity and maps.

Its full-size runs take hours and write their results at the end, so the last part must work.
"""
import json
import sys

import numpy as np
import pytest

pytest.importorskip('firedrake')

from spikes.embedded_surfaces import run_sphere  # noqa: E402

pytestmark = pytest.mark.integration


@pytest.mark.parametrize('case, viscosity', [('tc2', 0.0), ('tc5', 1.0e5)])
def test_run_sphere(case, viscosity, tmp_path, monkeypatch):
    """The series, the time per step and the maps are stored; the free surface over the mountain is smooth."""
    arguments = ['--case', case, '--refinement', '1', '--dt-factor', '8', '--days', '0.06', '--viscosity', str(viscosity), '--maps', '--output', str(tmp_path)]
    monkeypatch.setattr(sys, 'argv', ['run_sphere.py', *arguments])
    run_sphere.main()
    name = f'{case}_1_full' + ('_nu1e+05' if viscosity else '')
    result = json.loads((tmp_path / (name + '.json')).read_text())
    assert result['steps'] == 4 and result['days'][-1] == pytest.approx(4 * 8 * 150 / 86400) and result['seconds per step'] > 0
    assert abs(result['total_energy'][-1] / result['total_energy'][0] - 1) < 1e-6
    assert ('depth error' in result) == (case == 'tc2')
    maps = np.load(tmp_path / (name + '.npz'))
    assert maps['surface'].shape == maps['zeta'].shape == maps['q'].shape == (180, 360)
    # the surface is 1 at the equator, and 0.68 (tc2) and 0.84 (tc5) at the poles; the mountain of 0.34 must not be seen in it
    lowest = {'tc2': 0.68, 'tc5': 0.84}[case]
    assert lowest - 0.05 < maps['surface'].min() < lowest + 0.05 and maps['surface'].max() < 1.1
