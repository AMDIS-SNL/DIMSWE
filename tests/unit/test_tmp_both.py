"""Both features together (temporary): LP with wave-speed penalties in a channel with characteristic ends."""
from firedrake import exp
import pytest
from tests.gradient_helpers import build_model
from tests.open_face_helpers import use_flow  # noqa: F401
from tests.unit.test_characteristic_faces import channel_parameters, remaining, rest_with


@pytest.mark.parametrize('ends', ['characteristic', 'essential'])
def test_pulse(use_flow, ends):  # noqa: F811
    use_flow(rest_with(lambda x: exp(-((x[0] - 0.5) / 0.09) ** 2), 0.05))
    p = channel_parameters('lp', 20, ends, ends, num_steps=160, dt=1.3 / 160)
    p['model']['metric_bracket'] = 'wavespeedmetric'
    left = remaining(build_model(parameters=p), 160)
    print(ends, left)
    assert (left < 2e-3) if ends == 'characteristic' else (0.5 < left < 1.0)
