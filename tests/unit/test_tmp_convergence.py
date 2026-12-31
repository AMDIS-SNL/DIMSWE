"""Temporary: errors on open and periodic boxes."""
import numpy as np, pytest
from firedrake import Constant
from tests.gradient_helpers import build_model
from tests.open_face_helpers import KINDS, open_parameters, use_flow
from tests.unit.test_open_faces import errors, run

@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('box', ['open', 'periodic'])
def test_errors(use_flow, kind, box):
    use_flow()
    found = []
    for n in (6, 12, 24):
        steps = 24 * n // 6
        p = open_parameters(kind, n=n, num_steps=steps, dt=0.4 / steps)
        if box == 'periodic':
            p['mesh'].update(type='rectangle-periodic'); p['mesh'].pop('periodic_directions'); p['model']['boundary_conditions'] = {}
        setup = build_model(parameters=p)
        found.append(errors(setup, run(setup, steps), 0.4))
    found = np.array(found)
    print('ERR', kind, box, found.tolist(), np.log2(found[:-1] / found[1:]).tolist())
