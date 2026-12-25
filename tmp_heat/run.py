"""TEMPORARY: mtswe-cf-entropy-nn.cfg to its end time, with its initial network (zero) or a random one. python run.py zero|random"""
import sys
import time

import numpy as np

from dimswe.parameters import get_parameters
from run_model import run_model

which = sys.argv[1]                       # <scale of the network>[-noheat][-mobility][-short]
p = get_parameters('mtswe-cf-entropy-nn.cfg')
p['output']['outfile_name'] = '/tmp/out_' + which
p['neural_hamiltonian']['residual_scale'] = float(which.split('_')[0])
if 'short' in which:
    p['timestepping']['num_steps'] = 120
    p['output']['output_freq'] = 20
from dimswe.ml.networks import MLP
original = MLP.init_params


def init_params(self, seed):
    """The initial parameters plus noise (the zero last layer would switch the network off); the energy network only, unless mobility."""
    values = np.asarray(original(self, seed), dtype=float)
    if self.n_inputs > 2 and 'mobility' not in which:
        return values
    return values + 0.2 * np.random.default_rng(7).standard_normal(values.shape)


MLP.init_params = init_params
if 'noheat' in which:
    from dimswe.ratio_limiter import RatioLimiter
    build = RatioLimiter.__init__

    def without(self, *args, **kwargs):
        """The term without the heat."""
        kwargs['hamiltonian'] = None
        build(self, *args, **kwargs)
    RatioLimiter.__init__ = without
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
