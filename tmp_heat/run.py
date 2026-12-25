"""TEMPORARY: mtswe-cf-entropy-nn.cfg to its end time, with its initial network (zero) or a random one. python run.py zero|random"""
import sys
import time

import numpy as np

from dimswe.parameters import get_parameters
from run_model import run_model

which = sys.argv[1]
p = get_parameters('mtswe-cf-entropy-nn.cfg')
p['output']['outfile_name'] = '/tmp/out_' + which
if which == 'random':
    from dimswe.ml.networks import MLP
    original = MLP.init_params

    def init_params(self, seed):
        """The initial parameters plus noise, so that the zero last layer does not switch the network off."""
        values = np.asarray(original(self, seed), dtype=float)
        return values + 0.2 * np.random.default_rng(7).standard_normal(values.shape)
    MLP.init_params = init_params
    p['neural_hamiltonian']['residual_scale'] = 1.0e-2
start = time.time()


def show(model, xn, xn_sub, t, step, output_step):
    """Energy and entropy at an output step."""
    stats = model.get_statistics()
    print('STEP', which, step, 'wall %.0f' % (time.time() - start), *('%s=%.12g' % (k, stats[k][step]) for k in ('total_energy', 'total_entropy', 'total_water')), flush=True)
    for name, function in xn_sub.items():
        assert np.all(np.isfinite(function.dat.data_ro)), name


model = run_model(p, output_callback=show)
print('DONE', which, 'wall %.0f' % (time.time() - start))
for name, series in model.get_statistics().items():
    s = np.asarray(series, dtype=float)
    print('STAT', which, name, 'first %.10g last %.10g min %.6g max %.6g rel change %.3e largest drop %.3g' % (
        s[0], s[-1], s.min(), s.max(), (s[-1] - s[0]) / (abs(s[0]) or 1), -np.diff(s).min()), flush=True)
