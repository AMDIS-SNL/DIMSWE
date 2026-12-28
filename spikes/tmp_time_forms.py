"""Temporary: cold compile time of the forms in the gradient test for one limiter setting."""
import sys, json, time, resource
import numpy as np
import firedrake.tsfc_interface as ti
name = 'tsfc_compile_form' if hasattr(ti, 'tsfc_compile_form') else 'compile_form'
assert hasattr(ti, name), [n for n in dir(ti) if 'compile' in n]
old, records = getattr(ti, name), []
def timed(form, *a, **k):
    t = time.time(); r = old(form, *a, **k); dt = time.time() - t
    types = ','.join(i.integral_type() for i in form.integrals())
    records.append((dt, len(form.arguments()), types, str(k.get('prefix', a[0] if a else ''))[:40], resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6))
    return r
setattr(ti, name, timed)
from tests.unit import test_shallow_water_positivity_limiter as T
from tests.gradient_helpers import flat, setup_problem
from dimswe.optimize_common import taylor_test
cfg, options = sys.argv[1], json.loads(sys.argv[2])
import cProfile, pstats
prof = cProfile.Profile(); prof.enable()
t0 = time.time()
setup = setup_problem(2, parameters=T.metriplectic_parameters(cfg, limiter={**options, 'width': 0.05}))
x0 = flat(setup.x0[0])
problem = setup.optimizer.reduced_problem(x0, opt_type='ics', coeffs0=None, scaling_factors=np.abs(x0) + 1.0)
_, _, rates = taylor_test(problem, np.random.default_rng(17).standard_normal(x0.size))
print('TOTAL', cfg, options, f'{time.time()-t0:.0f} s, TSFC {sum(r[0] for r in records):.0f} s in {len(records)} forms, rates', np.round(rates, 2))
for r in sorted(records, reverse=True)[:10]: print('FORM %.0f s, %d arguments, %s, %s, rss %.1f GB' % r)
prof.disable()
st = pstats.Stats(prof)
print('RSS %.1f GB' % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6))
for key in ('cumulative', 'tottime'):
    st.sort_stats(key)
    for f in st.fcn_list[:70 if key == 'cumulative' else 25]:
        cc, nc, tt, ct, _ = st.stats[f]; print('PROF', key[:3], f'{ct:.0f} {tt:.0f} n={nc}', f[0].split('/')[-1], f[1], f[2])
