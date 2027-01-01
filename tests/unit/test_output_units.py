"""Units of the outputs of shallow-water runs (dimswe.output_units), without Firedrake.

The factor of every output of the CF, LP and H1 models was checked against runs in SI units while the models had a
dimensional form (plans/nondimensional-tswe-plan.md, phase 5).
"""
import math

import numpy as np
import pytest

from dimswe.nondimensional import Units, read_flow_numbers
from dimswe.output_units import (OutputUnits, PlotUnits, read_physical_scales, read_run_metadata, read_time_step,
                                 write_run_metadata, write_time_step)

SCALES = {'length': 5.0e6, 'depth': 750.0, 'gravity': 9.80616, 'humidity': 0.002}


def parameters(**changes):
    """A moist cfg with physical_scales (1000 steps of 400 s), with top-level changes."""
    dt = 400.0 / Units(**SCALES).time
    return {'physical_scales': dict(SCALES), 'model': {'type': 'metriplectic', 'hamiltonian': 'mtswe'},
            'mesh': {'type': 'rectangle-periodic'}, 'timestepping': {'dt': dt, 'num_steps': 1000}, **changes}


# ------------------------------------------------------------------------------------- the block
def test_block_is_optional_and_checked():
    """No block: None. Other models, unknown, missing, nonnumeric and nonpositive values raise."""
    assert read_physical_scales(parameters(physical_scales=None)) is None
    assert read_physical_scales(parameters()) == Units(**SCALES)
    without_humidity = {key: SCALES[key] for key in ('length', 'depth', 'gravity')}
    assert read_physical_scales(parameters(physical_scales=without_humidity, model={'type': 'metriplectic', 'hamiltonian': 'tswe'})).depth == 750.0
    for changes, message in (({'model': {'type': 'advection'}}, 'shallow-water models'),
                             ({'physical_scales': {**SCALES, 'time': 1.0}}, 'unknown'),
                             ({'physical_scales': without_humidity}, 'humidity'),
                             ({'physical_scales': {**SCALES, 'depth': 'deep'}}, 'numbers'),
                             ({'physical_scales': {**SCALES, 'depth': -1.0}}, 'positive'),
                             ({'physical_scales': 750.0}, 'mapping')):
        with pytest.raises(ValueError, match=message):
            read_physical_scales(parameters(**changes))


# ------------------------------------------------------------------------------------- the table
@pytest.mark.parametrize('name, statistic, factor, label', [
    ('h', False, 750.0, 'm'),
    ('v', False, math.sqrt(9.80616 * 750.0), 'm/s'),
    ('S', False, 9.80616 * 750.0, 'm²/s²'),
    ('Qv_l', False, 0.002, ''),
    ('Qc_cellmin', False, 1.5, 'm'),
    ('zeta', False, math.sqrt(9.80616 * 750.0) / 5.0e6, '1/s'),
    ('q', False, math.sqrt(9.80616 / 750.0) / 5.0e6, '1/(m s)'),
    ('rh', False, 1.0, '%'),
    ('total_h', True, 750.0 * 25.0e12, 'm³'),
    ('total_energy', True, 750.0 ** 2 * 9.80616 * 25.0e12, 'm⁵/s²'),
    ('Qc_cellmin_min', True, 1.5, 'm'),
    ('S_b', False, 9.80616, 'm/s²'),
    ('S_Y', False, 9.80616 * 750.0, 'm²/s²'),
    ('h_dot', False, 750.0 * math.sqrt(9.80616 * 750.0) / 5.0e6, 'm/s'),
    ('buoyancy_min', True, 9.80616, 'm/s²'),
    ('buoyancy_variance', True, 9.80616 ** 2 * 750.0 * 25.0e12, 'm⁵/s⁴'),
])
def test_factors_and_labels(name, statistic, factor, label):
    """The SI value of one model unit, and its unit."""
    units = OutputUnits(Units(**SCALES))
    assert units.factor(name, statistic) == pytest.approx(factor, rel=1e-13)
    assert units.label(name, statistic) == label


def test_limiter_outputs_have_units():
    """The statistics of the limiters are pure numbers, except the minimum of a density and the extrema of a ratio to h."""
    units = OutputUnits(Units(**SCALES))
    assert units.factor('h_limited_min', statistic=True) == units.factor('h')
    for name in ('h_theta_min', 'h_limited_fraction', 'positivity_courant'):
        assert units.factor(name, statistic=True) == 1.0 and units.label(name, statistic=True) == ''
    assert units.factor('h_theta') == 1.0
    for name in ('Eta', 'Qv'):
        for end in ('_ratio_min', '_ratio_max'):
            assert units.factor(name + end, statistic=True) == pytest.approx(units.factor(name) / units.factor('h'), rel=1e-13)


def test_ideal_gas_entropy_has_its_own_unit():
    """``c ln θ`` has no unit, so Eta is a depth and the temperature depth times buoyancy; tracers have no known unit."""
    units = OutputUnits(Units(**SCALES), entropy='idealgas')
    assert (units.factor('Eta'), units.label('Eta')) == (750.0, 'm')
    assert units.factor('temperature') == pytest.approx(9.80616 * 750.0)
    with pytest.raises(KeyError):
        units.factor('T1')


# ------------------------------------------------------------------------------------------- plots
def test_plot_units_of_the_three_kinds_of_run():
    """Physical, model units, and dimensional (nothing changes)."""
    physical = PlotUnits.from_parameters(parameters())
    assert physical.times(216) == pytest.approx(1.0) and physical.time_label == 'days'
    assert (physical.length_factor, physical.length_label) == (5000.0, 'km')
    assert physical.quantity_label('h') == 'h (m)' and physical.quantity_label('Qv_l') == 'Qv_l'
    assert physical.quantity_label('T1') == 'T1 (model units)' and physical.factor('T1') == 1.0
    assert physical.frame_text(216, 3) == 't = 1 days'

    model = PlotUnits.from_parameters(parameters(physical_scales=None))
    assert model.factor('h') == 1.0 and model.quantity_label('h') == 'h' and model.time_label == 'L/c'
    assert model.times(10) == pytest.approx(10 * parameters()['timestepping']['dt'])

    other = PlotUnits.from_parameters({'model': {'type': 'advection'}, 'timestepping': {'dt': 0.5}})
    assert not other.labelled and other.factor('h') == 1.0 and other.times(2) == 1.0
    assert other.frame_text(216, 3) == 't=3'


@pytest.mark.parametrize('steps, label', [(10, 's'), (100, 'h'), (1000, 'days')])
def test_time_unit_follows_the_length_of_the_run(steps, label):
    """Seconds below two hours, hours below two days."""
    dt = parameters()['timestepping']['dt']
    assert PlotUnits.from_parameters(parameters(timestepping={'dt': dt, 'num_steps': steps})).time_label == label


def test_axes_are_relabelled_in_physical_lengths():
    """Ticks at round physical lengths, at the right places of an axis in model units."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots()
    axes.set_xlim(0.0, 1.0)
    axes.set_ylim(0.0, 0.5)
    PlotUnits.from_parameters(parameters()).label_axes(axes)
    assert axes.get_xlabel() == 'x (km)' and axes.get_ylabel() == 'y (km)'
    texts = [text.get_text() for text in axes.get_xticklabels()]
    assert texts == ['0', '1000', '2000', '3000', '4000', '5000']
    np.testing.assert_allclose(axes.get_xticks(), [0.0, 0.2, 0.4, 0.6, 0.8, 1.0], atol=1e-15)
    assert axes.get_ylim() == (0.0, 0.5)
    plt.close(figure)


# ------------------------------------------------------------------------------------- checkpoints
@pytest.mark.parametrize('section', [{'Bu': 13.8, 'Ro': 0.84}, {'Bu': float('inf'), 'Fr': 0.2}])
def test_metadata_round_trip(tmp_path, section):
    """The flow numbers (an infinite Bu too) and the time step taken, read back from the file."""
    h5py = pytest.importorskip('h5py')
    flow = read_flow_numbers(section, 0.075, {'Bu': 13.8, 'Ro': 0.84}, 'doublevortex')
    path = tmp_path / 'sim.h5'
    with h5py.File(path, 'w') as h5file:
        assert read_run_metadata(h5file) == {} and read_time_step(h5file) is None
        write_run_metadata(h5file, flow)
        write_time_step(h5file, 2.5e-3)
    with h5py.File(path, 'r') as h5file:
        metadata = read_run_metadata(h5file)
        assert read_time_step(h5file) == 2.5e-3
    assert metadata == {'Ro': flow.Ro, 'Fr': flow.Fr, 'Bu': flow.Bu, 'flow_length': 0.075, 'coriolis': flow.coriolis}
    # the plots take the time step from the checkpoint: a cfl run does not have it in its cfg
    assert PlotUnits.from_checkpoint(parameters(), path).dt == 2.5e-3
    assert PlotUnits.from_checkpoint(parameters(), tmp_path / 'none.h5').dt == parameters()['timestepping']['dt']


def test_metadata_omits_numbers_the_case_does_not_have(tmp_path):
    """A pulse from rest has no Ro and no Fr."""
    h5py = pytest.importorskip('h5py')
    with h5py.File(tmp_path / 'sim.h5', 'w') as h5file:
        write_run_metadata(h5file, read_flow_numbers({'Bu': 31.1}, 0.05, {'Bu': 31.1}, 'gravitywave'))
        assert set(read_run_metadata(h5file)) == {'Bu', 'flow_length', 'coriolis'}


# ---------------------------------------------------------------------------------- compare_runs
def contexts(*cfgs):
    """Run contexts of compare_runs for the given parameters (no checkpoints)."""
    return [{'label': str(i), 'parameters': cfg, 'checkpoint': 'missing.h5'} for i, cfg in enumerate(cfgs)]


def test_compared_runs_share_their_units():
    """One time unit for all runs; different scales or models raise; the comparison cfg can override the blocks."""
    from workflows.compare_runs import resolve_units
    dt = parameters()['timestepping']['dt']
    short = parameters(timestepping={'dt': dt, 'num_steps': 10})
    runs = contexts(short, parameters())
    resolve_units({}, runs)
    assert [run['units'].time_label for run in runs] == ['days', 'days']
    other = parameters(physical_scales={**SCALES, 'depth': 1000.0})
    with pytest.raises(ValueError, match='different physical_scales'):
        resolve_units({}, contexts(parameters(), other))
    runs = contexts(parameters(), other)
    resolve_units({'physical_scales': False}, runs)
    assert all(run['units'].factor('h') == 1.0 for run in runs)
    resolve_units({'physical_scales': SCALES}, runs)
    assert all(run['units'].factor('h') == 750.0 for run in runs)
    with pytest.raises(ValueError, match='cannot be compared'):
        resolve_units({}, contexts(parameters(), {'model': {'type': 'advection'}, 'timestepping': {'dt': 0.5, 'num_steps': 1}}))
