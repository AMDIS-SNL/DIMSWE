"""Phase 5 measurement (Firedrake): which coefficients of `thermoviscousmetric` a trajectory determines.

Plan: `plans/thermoviscous-metric-plan.md` (project doc), section 5.3. Cross effects can change a trajectory so little, or so
much like another coefficient, that they cannot be learned from it. This script takes the setup of
`workflows/examples/optimize_thermoviscous_cross.cfg` (LP, the double vortex on 25 × 25 cells, 20 steps, states compared every
other step, each variable normalized by its largest norm) with every cross effect on, and reports

- the loss when one coefficient is set to 0 (the diagonal ones: halved) and the others keep their values;
- the sensitivity of the trajectory to each coefficient, in units of its value (central differences), and the correlations
  between the sensitivities: near ±1, two coefficients cannot be told apart;
- the relative error of each coefficient, alone and when all are fitted together, that noise of 1e-6 of the size of each
  variable (independent at every point of the comparison) would cause (null: the trajectory does not depend on it at all, for
  example on the diffusion of rain where there is none).

Run from the repository root:  python spikes/thermoviscous_metric/identifiability.py [--cells 25]
Results: printed, and written to `identifiability.json` in the working directory (`results_identifiability.json` next to
this script holds those of the CI runner).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.getcwd())

import numpy as np  # noqa: E402

from dimswe.optimize_common import compute_states, create_states  # noqa: E402
from dimswe.parameters import get_parameters  # noqa: E402
from tests.gradient_helpers import build_model  # noqa: E402

#: the truth: the example's coefficients, and further cross effects of a size that changes the fluxes at order one
TRUTH = {'nu': 3.4e-4, 'kappa': 3.4e-4, 'D_v': 1.7e-4, 'D_c': 1.7e-4, 'D_r': 1.7e-4, 's_v_theta': -10.0, 's_c_theta': 5.0, 's_c_v': 0.5,
         'o_v_theta': 10.0, 'a_cv': -300.0, 'a_cr': 100.0}
DIAGONAL = ('nu', 'kappa', 'D_v', 'D_c', 'D_r')
STEPS, EVERY, NOISE = 20, 2, 1e-6


def main():
    """Run the scan and write the results."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--cells', type=int, default=25)
    cells = parser.parse_args().cells
    parameters = get_parameters('cfg/mtswe-lp-thermoviscous.cfg')
    parameters['mesh'].update(nx=cells, ny=cells)
    parameters['timestepping'].update(dt=1.14e-2 * 25 / cells)
    parameters['thermoviscousmetric'] = dict(TRUTH, treat_as_coeffs=True)
    setup = build_model(parameters=parameters)
    model, names = setup.model, list(TRUTH)
    print('\n'.join(model.term_reports()), flush=True)
    xns, xn_subs, tns = create_states(model, STEPS)
    variables = model.get_x_var_list()

    def trajectory(**changes):
        """The compared states with some coefficients changed: one list of arrays per variable."""
        for name in names:
            setup.coeff_sub[name].assign(changes.get(name, TRUTH[name]))
        setup.timestepper.set_coeff(setup.coeff)  # it keeps a copy
        compute_states(xns, xn_subs, tns, model, setup.timestepper, STEPS, setup.dt, setup.x0, setup.t0)
        return [np.array([xn_subs[n][name].dat.data_ro.ravel().copy() for n in range(EVERY, STEPS + 1, EVERY)]) for name in variables]

    truth = trajectory()
    scales = [np.sqrt((states ** 2).mean(axis=1).max()) or 1.0 for states in truth]

    def flat(states):
        """All variables in one vector, each relative to its size; its square sum over the count is a mean square."""
        return np.concatenate([(values / scale).ravel() / np.sqrt(values.size) for values, scale in zip(states, scales)])

    reference = flat(truth)
    loss = {}
    for name in names:
        value = 0.5 * TRUTH[name] if name in DIAGONAL else 0.0
        loss[name] = float(np.sum((flat(trajectory(**{name: value})) - reference) ** 2))
    sensitivity = np.array([(flat(trajectory(**{name: 1.05 * TRUTH[name]})) - flat(trajectory(**{name: 0.95 * TRUTH[name]}))) / 0.1
                            for name in names])
    # independent noise of relative size NOISE at every point: in the scaled vector each variable's entries have NOISE/sqrt(count)
    noise = np.concatenate([np.full(values.size, NOISE / np.sqrt(values.size)) for values in truth])
    sizes = dict(zip(names, map(float, np.linalg.norm(sensitivity, axis=1))))
    seen = [name for name in names if sizes[name] > 1e-14]
    if 'nu' not in seen:
        raise RuntimeError('the viscosity has no effect, so the coefficients do not reach the model')
    whitened = sensitivity[[names.index(name) for name in seen]] / noise
    gram = whitened @ whitened.T
    norms = np.sqrt(np.diag(gram))
    correlation = gram / np.outer(norms, norms)
    # scaled first: the sensitivities differ by orders of magnitude
    together = np.sqrt(np.diag(np.linalg.pinv(correlation, hermitian=True))) / norms
    result = {'cells': cells, 'coefficients': TRUTH, 'loss without': loss,
              'sensitivity': sizes,
              'relative error alone': {name: None for name in names} | dict(zip(seen, map(float, 1.0 / norms))),
              'relative error together': {name: None for name in names} | dict(zip(seen, map(float, together))),
              'correlation between': seen, 'correlation': [[round(float(value), 3) for value in row] for row in correlation]}
    print(json.dumps({**result, 'correlation': None}, indent=1))
    print('\n'.join(' '.join(format(value, '6.2f') for value in row) for row in correlation))
    with open('identifiability.json', 'w', encoding='utf-8') as handle:
        json.dump(result, handle, indent=1)


if __name__ == '__main__':
    main()
