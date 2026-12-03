"""Tests of the advection model's statistics and diagnostics (TODO-advection-model step 4).

- The statistic and diagnostic names per quantity type (energy for every quantity; total, min and
  max for 0-forms and densities; L2 errors and exact/error fields with an exact solution; the
  positivity measures of the densities).
- Values on known fields: energy, total and dof extrema of hand-set states, and a zero L2 error
  for the exact initial state.
- Conservation with direct solves over RK4 steps:
  - density totals are kept to round-off for every velocity;
  - the 0-form total is kept by a divergence-free velocity, and changes for the divergent
    compression flow;
  - the energy is kept to the RK4 error with centred fluxes and a divergence-free velocity, and
    decays with upwinding.
- l2error_* is NaN at times where the exact solution is not known (advection-deformation).
"""
from types import SimpleNamespace

import numpy as np
import pytest
from firedrake import Constant, Function, assemble, dx, inner

from dimswe.logger import EmptyLogger
from dimswe.models import get_model
from dimswe.timestepping import get_timestepper
from tests.conftest import make_advection_parameters
from tests.gradient_helpers import SOLVER_PARAMETERS

QUANTITIES = [{'name': 'rho'}, {'name': 'phi', 'degree': 0},
              {'name': 'w', 'degree': 1, 'complex': 'grad-curl', 'index_set': ['y']},
              {'name': 'm', 'bundle': 'CV'}]


def model_for(ic='advection-translation', quantities=None, n=6, order=2, alpha_s=1.0, switch='tanh', ics=None, **model):
    """An initialized advection model with statistics and diagnostics created, and its time stepper (LU)."""
    ics = dict(ics or {})
    ics.setdefault('width', 0.25)
    parameters = make_advection_parameters(2, QUANTITIES if quantities is None else quantities, ic=ic, n=n, order=order,
                                           ics=ics, **model)
    parameters['spatial-discretization'].update({'alpha_s': alpha_s, 'upwind_switch': switch})
    parameters['timestepping']['num_steps'] = 6
    model = get_model(parameters, EmptyLogger())
    timestepper = get_timestepper(parameters, model, EmptyLogger(), SOLVER_PARAMETERS)
    x, x_sub, _ = model.get_full_var('x', split_x_and_aux=True)
    t = model.get_t_var()
    model.initialize(x_sub, t)
    model.create_diagnostics(x_sub, t, None)
    model.create_statistics(x_sub, t, None)
    return SimpleNamespace(parameters=parameters, model=model, timestepper=timestepper, x=x, x_sub=x_sub, t=t)


def step(setup, nsteps, dt, start=0):
    """Advance the state in place by nsteps RK4 steps, computing the statistics after each (samples start+1...)."""
    model = setup.model
    x_new, x_new_sub, _ = model.get_full_var('x_new', split_x_and_aux=True)
    for i in range(nsteps):
        setup.timestepper.take_forward_step(x_new, x_new_sub, setup.x, setup.t, dt)
        setup.x[0].assign(x_new[0])
        setup.t.assign(float(setup.t) + dt)
        model.compute_statistics(start + i + 1, start + i + 1)


def test_statistic_and_diagnostic_names():
    """Energy for every quantity, totals and extrema for scalars and densities, errors and positivity."""
    setup = model_for()
    statistics = setup.model.get_statistics_list()
    for name in ('rho', 'phi', 'w', 'm'):
        assert 'energy_' + name in statistics and 'l2error_' + name in statistics
    for name in ('rho', 'phi'):
        assert {'total_' + name, 'min_' + name, 'max_' + name} <= set(statistics)
    for name in ('w', 'm'):
        assert 'total_' + name not in statistics and 'min_' + name not in statistics
    assert 'rho_cellmean_min' in statistics and 'phi_cellmean_min' not in statistics
    diagnostics = setup.model.get_diagnostics_list()
    assert diagnostics[:2] == ['velocity', 'div_velocity']
    for name in ('rho', 'phi', 'w', 'm'):
        assert name + '_exact' in diagnostics and name + '_error' in diagnostics
    assert 'rho_cellmean' in diagnostics
    # without an exact solution (compression) there are no error statistics or fields
    compression = model_for('advection-compression', quantities=QUANTITIES[:2])
    assert not any(name.startswith('l2error_') for name in compression.model.get_statistics_list())
    assert not any(name.endswith('_exact') for name in compression.model.get_diagnostics_list())


def test_values_on_known_fields():
    """Energy, totals and dof extrema of a hand-set state; a zero L2 error for the exact initial state."""
    setup = model_for()
    model = setup.model
    model.compute_statistics(0, 0)
    statistics = model.get_statistics()
    # the initial state is the projection of the exact solution at t = 0, so the error is the
    # projection error of a width-0.25 gaussian on 6 x 6 cells: under 1% of the norm for the density
    # and the 0-form, 2.4% (measured) for the Hcurl 1-form w, hence the 5% bound. The check is that
    # l2error_ measures the distance to the exact solution, not the discretization accuracy.
    for name in ('rho', 'phi', 'w', 'm'):
        energy = statistics['energy_' + name][0]
        assert energy > 0 and statistics['l2error_' + name][0] < 5e-2 * np.sqrt(2 * energy), name
    # hand-set values
    setup.x_sub['rho'].assign(2.0)
    setup.x_sub['phi'].interpolate(Constant(-0.5))
    model.compute_statistics(1, 1)
    area = assemble(Constant(1.0) * dx(domain=model.mesh))
    assert abs(statistics['total_rho'][1] - 2.0 * area) < 1e-12
    assert abs(statistics['energy_rho'][1] - 0.5 * 4.0 * area) < 1e-12
    assert abs(statistics['total_phi'][1] + 0.5 * area) < 1e-12
    assert statistics['min_rho'][1] == statistics['max_rho'][1] == 2.0
    assert abs(statistics['min_phi'][1] + 0.5) < 1e-14 and abs(statistics['max_phi'][1] + 0.5) < 1e-14
    assert abs(statistics['rho_cellmean_min'][1] - 2.0) < 1e-12 and abs(statistics['rho_cellmean_max'][1] - 2.0) < 1e-12
    # a known dof: min and max pick up a single changed value
    setup.x_sub['rho'].dat.data[0] = -3.0
    setup.x_sub['rho'].dat.data[1] = 7.0
    model.compute_statistics(2, 2)
    assert statistics['min_rho'][2] == -3.0 and statistics['max_rho'][2] == 7.0


def test_diagnostics_exact_and_error_fields():
    """The exact field is the projected exact solution at the output time; the error field state - exact."""
    setup = model_for()
    model = setup.model
    step(setup, 2, 0.02)
    model.compute_diagnostics()
    fields = model.get_diagnostics()
    exact = model.initcond.exact(model.mesh, setup.t)
    for name in ('rho', 'phi', 'w', 'm'):
        projected = Function(fields[name + '_exact'].function_space())
        from dimswe.harmonic_forms import l2_project
        l2_project(exact[name], projected)
        difference = fields[name + '_exact'] - projected
        assert assemble(inner(difference, difference) * dx) < 1e-20, name
        mismatch = fields[name + '_error'] - (setup.x_sub[name] - fields[name + '_exact'])
        assert assemble(inner(mismatch, mismatch) * dx) < 1e-24, name


@pytest.mark.parametrize("ic, ics", [('advection-translation', {'direction': [1.0, 0.4]}),
                                     ('advection-deformation', {'period': 0.5}),
                                     ('advection-compression', {})])
def test_density_totals_are_conserved(ic, ics):
    """Densities keep their total to round-off (LU solves), for steady, time-dependent and divergent velocities."""
    setup = model_for(ic, quantities=QUANTITIES[:2], n=4, ics=ics)
    setup.model.compute_statistics(0, 0)
    step(setup, 4, 0.02)
    totals = setup.model.get_statistics()['total_rho'][:5]
    assert np.max(np.abs(totals - totals[0])) < 1e-12 * abs(totals[0])


def test_zero_form_total_depends_on_the_divergence():
    """The 0-form total is kept by a divergence-free velocity and changes for the divergent compression flow.

    d/dt int phi = int phi div u for the continuous equation; the centred CG transport keeps that
    property, so the total is conserved (to the RK4 error) only when div u = 0.
    """
    changes = {}
    # the profile sits where div u = (2 pi / L) u0 cos(2 pi x / L) is largest (x = 0.0 / 1.0, a periodic
    # profile), so int phi div u is not small; a uniform background alone would give int div u = 0
    centers = {'rho': [0.0, 0.5], 'phi': [0.0, 0.5]}
    for ic, ics in (('advection-translation', {'direction': [1.0, 0.4]}), ('advection-compression', {})):
        setup = model_for(ic, quantities=QUANTITIES[:2], n=6, ics=dict(ics, background=1.0, centers=centers))
        setup.model.compute_statistics(0, 0)
        step(setup, 4, 0.02)
        totals = setup.model.get_statistics()['total_phi'][:5]
        changes[ic] = abs(totals[-1] - totals[0]) / abs(totals[0])
    assert changes['advection-translation'] < 1e-9, changes
    assert changes['advection-compression'] > 1e-4, changes


def test_energy_is_kept_by_centred_fluxes_and_decays_with_upwinding():
    """Centred fluxes and a constant velocity keep every energy to the RK4 error; upwinding makes the DG energy decay."""
    centred = model_for(quantities=QUANTITIES[:2], alpha_s=0.0, ics={'direction': [1.0, 0.4]})
    centred.model.compute_statistics(0, 0)
    step(centred, 4, 0.01)
    for name in ('rho', 'phi'):
        energy = centred.model.get_statistics()['energy_' + name][:5]
        assert np.max(np.abs(energy - energy[0])) < 1e-6 * energy[0], name
    upwind = model_for(quantities=QUANTITIES[:2], alpha_s=1.0, switch='sign', ics={'direction': [1.0, 0.4]})
    upwind.model.compute_statistics(0, 0)
    step(upwind, 4, 0.01)
    energy = upwind.model.get_statistics()['energy_rho'][:5]
    assert np.all(np.diff(energy) < 0) and energy[-1] < energy[0] * (1 - 1e-8), energy


def test_error_is_nan_where_the_exact_solution_is_unknown():
    """advection-deformation: the error is defined at t0 (and t0 + T) only; NaN in between."""
    setup = model_for('advection-deformation', quantities=QUANTITIES[:2], n=4, ics={'period': 0.08})
    setup.model.compute_statistics(0, 0)
    step(setup, 4, 0.02)        # t = 0.02, 0.04, 0.06, 0.08 = T
    error = setup.model.get_statistics()['l2error_rho'][:5]
    assert np.isfinite(error[0]) and np.isfinite(error[4])
    assert np.all(np.isnan(error[1:4]))
    # the reversing flow brings the solution back: the error at T is small compared with the state
    energy = setup.model.get_statistics()['energy_rho'][4]
    assert error[4] < 0.2 * np.sqrt(2 * energy)
    # the error diagnostics are zero where the exact solution is unknown
    setup.t.assign(0.03)
    setup.model.compute_diagnostics()
    assert np.max(np.abs(setup.model.get_diagnostics()['rho_error'].dat.data_ro)) == 0.0


def test_run_model_writes_the_full_statistics(tmp_path):
    """run_model on the translation case writes every statistic (finite) and the diagnostics to the checkpoint."""
    import h5py
    from run_model import run_model
    parameters = make_advection_parameters(2, QUANTITIES, ic='advection-translation', n=4, ics={'width': 0.3})
    parameters['output'].update({'outfile_name': str(tmp_path / 'stats')})
    model = run_model(parameters)
    with h5py.File(tmp_path / 'stats.h5', 'r') as handle:
        for name in model.get_statistics_list():
            values = np.array(handle[name])
            assert np.all(np.isfinite(values)), name
