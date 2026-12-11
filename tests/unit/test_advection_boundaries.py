"""Tests of the advection model's natural boundary faces (TODO-advection-model step 5).

On a bounded mesh every face is natural: the inflow value of every quantity is the initial
condition's value at the current time (the exact solution for the translation and affine flows),
the outflow value the interior one. The tests check:

- the boundary configuration: every face needs a type, essential faces are rejected, and
  boundary conditions on a periodic mesh are an error;
- the mass budget: tested with 1, the density equation is minus the boundary flux, which the
  statistics report as boundary_flux_<dens>, to round-off (same code, fixed quadrature degree);
- the translation of a profile out of a bounded line/square (inflow and outflow) approaches the
  exact solution under refinement, for densities, 0-forms and (2D) a 1-form;
- the 2D rotation on a bounded square (the affine-flow exact solutions with exact inflow data)
  converges under refinement;
- the homogeneous data mode (extrapolated exterior values) runs and conserves nothing in
  particular, but keeps the budget identity.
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

QUANTITIES_1D = [{'name': 'rho'}, {'name': 'phi', 'degree': 0}]
QUANTITIES_2D = [{'name': 'rho'}, {'name': 'phi', 'degree': 0},
                 {'name': 'w', 'degree': 1, 'complex': 'grad-curl', 'index_set': ['y']}]


def bounded(dim, ic='advection-translation', n=8, order=2, quantities=None, ics=None, nsteps=4, **model):
    """An initialized advection model on a bounded mesh with every face natural, and its LU time stepper."""
    quantities = (QUANTITIES_1D if dim == 1 else QUANTITIES_2D) if quantities is None else quantities
    parameters = make_advection_parameters(dim, quantities, ic=ic, periodic=False, n=n, order=order, ics=ics, **model)
    parameters['timestepping']['num_steps'] = nsteps
    model = get_model(parameters, EmptyLogger())
    timestepper = get_timestepper(parameters, model, EmptyLogger(), SOLVER_PARAMETERS)
    x, x_sub, _ = model.get_full_var('x', split_x_and_aux=True)
    t = model.get_t_var()
    model.initialize(x_sub, t)
    model.create_statistics(x_sub, t, None)
    model.compute_statistics(0, 0)
    return SimpleNamespace(parameters=parameters, model=model, timestepper=timestepper, x=x, x_sub=x_sub, t=t)


# Upwind DG1 with classical RK4 is stable up to a CFL number |u| dt / h of about 0.46 (von Neumann
# analysis of the 1D scheme); the refinement tests keep it at or below 0.25, with the time step
# scaled with the cell size h = 1 / n, so both meshes are run to the same final time.
CFL = 0.25


def cfl_steps(n, speed, final_time):
    """(nsteps, dt) reaching final_time with |u| dt / h <= CFL on n cells per unit length."""
    nsteps = int(np.ceil(final_time * speed * n / CFL))
    return nsteps, final_time / nsteps


def advance(setup, nsteps, dt):
    """nsteps RK4 steps in place, with the statistics after each."""
    model = setup.model
    x_new, x_new_sub, _ = model.get_full_var('x_new', split_x_and_aux=True)
    for i in range(nsteps):
        setup.timestepper.take_forward_step(x_new, x_new_sub, setup.x, setup.t, dt)
        setup.x[0].assign(x_new[0])
        setup.t.assign(float(setup.t) + dt)
        model.compute_statistics(i + 1, i + 1)


def test_boundary_configuration():
    """Every face needs a natural type; essential faces, missing faces and BCs on periodic meshes are errors."""
    model = bounded(2).model
    assert model.boundary is not None and model.dynamics.boundary_measure is not None
    assert 'boundary_flux_rho' in model.get_statistics_list()
    essential = make_advection_parameters(2, QUANTITIES_2D, periodic=False)
    essential['model']['boundary_conditions']['left'] = 'essential'
    missing = make_advection_parameters(2, QUANTITIES_2D, periodic=False)
    del missing['model']['boundary_conditions']['top']
    periodic = make_advection_parameters(2, QUANTITIES_2D)
    periodic['model']['boundary_conditions'] = {'left': 'natural'}
    for parameters in (essential, missing, periodic):
        with pytest.raises(ValueError):
            get_model(parameters, EmptyLogger())
    # fully periodic: no boundary and no flux statistics
    model = get_model(make_advection_parameters(2, QUANTITIES_2D), EmptyLogger())
    assert model.boundary is None and not any(name.startswith('boundary_flux') for name in model.get_statistics_list())


@pytest.mark.parametrize("dim, mode", [(1, 'initial-condition'), (2, 'initial-condition'), (2, 'homogeneous')])
def test_mass_budget_is_the_boundary_flux(dim, mode):
    """Tested with 1 the density equation is the outward boundary flux (= boundary_flux_rho), to round-off."""
    setup = bounded(dim, ics={'direction': [1.0, 0.6][:dim], 'centers': {'rho': [0.85, 0.5][:dim]}},
                    boundary_data=mode)
    model = setup.model
    tests = {name: Function(V) for name, V in zip(model.get_x_var_list(), model.quantities.spacelist)}
    tests['rho'].assign(1.0)
    rate = assemble(model.rhs(setup.x_sub, setup.t, None, tests))      # = -d/dt int rho
    flux = model.get_statistics()['boundary_flux_rho'][0]
    assert abs(flux) > 1e-6
    assert abs(rate - flux) < 1e-12 * max(1.0, abs(flux)), (rate, flux)


@pytest.mark.parametrize("dim", [1, 2])
def test_translation_through_the_boundary_converges(dim):
    """A profile translated through the outflow face (with inflow data) approaches the exact solution under refinement.

    The profile starts near the outflow face, so its mass leaves the domain during the run, and the
    inflow face brings in the (background) data. The density total changes by the time-integrated
    boundary flux, and the L2 error decreases by more than a factor 2.5 per refinement for every
    quantity (DG1 densities and the Hcurl 1-form, CG2 0-forms: second order).
    """
    ics = {'direction': [1.0, 0.6][:dim], 'centers': {name: [0.8, 0.5][:dim] for name in ('rho', 'phi', 'w')
                                                       if dim == 2 or name != 'w'},
           'width': 0.2}
    errors = {}
    speed = 1.0     # the translation speed u0 (the direction is normalized)
    for n in (8, 16):
        nsteps, dt = cfl_steps(n, speed, 0.1)
        setup = bounded(dim, n=n, ics=ics, nsteps=nsteps)
        advance(setup, nsteps, dt)
        statistics = setup.model.get_statistics()
        names = setup.model.get_x_var_list()
        errors[n] = {name: statistics['l2error_' + name][nsteps] for name in names}
        if n == 16:
            # the total of the density changes by the flux (trapezoidal estimate of its time integral)
            total = statistics['total_rho'][:nsteps + 1]
            flux = statistics['boundary_flux_rho'][:nsteps + 1]
            change = total[-1] - total[0]
            estimate = -dt * (0.5 * flux[0] + flux[1:nsteps].sum() + 0.5 * flux[nsteps])
            assert abs(change) > 1e-4 and abs(change - estimate) < 2e-2 * abs(change), (change, estimate)
    for name in errors[8]:
        assert errors[16][name] < errors[8][name] / 2.5, (name, errors)


def test_rotation_on_a_bounded_square_converges():
    """The 2D rotation (exact inflow data on every face) converges to its exact solution under refinement.

    The speed of the rotation with period 1 is 2 pi r, up to 2 pi / sqrt(2) ~ 4.4 at the corners of
    the unit square; the time step is chosen from it (CFL), so both meshes are stable. (With a fixed
    dt = 0.01 the 16 x 16 run had a corner CFL number of 0.71, above the DG1 + RK4 limit, and the
    density error grew under refinement.)
    """
    ics = {'period': 1.0, 'width': 0.2}
    errors = {}
    speed = 2 * np.pi / np.sqrt(2)
    for n in (8, 16):
        nsteps, dt = cfl_steps(n, speed, 0.04)
        setup = bounded(2, ic='advection-rotation', n=n, ics=ics, nsteps=nsteps)
        advance(setup, nsteps, dt)
        statistics = setup.model.get_statistics()
        errors[n] = {name: statistics['l2error_' + name][nsteps] for name in setup.model.get_x_var_list()}
        assert setup.model.velocity_mode == 'fixed'
    for name in errors[8]:
        assert errors[16][name] < errors[8][name] / 2.5, (name, errors)


def test_time_dependent_velocity_on_a_bounded_mesh():
    """A rotation with a cosine amplitude (aux velocity) on a bounded square runs and keeps the budget identity.

    The interior transport uses the aux (projected) velocity, the boundary terms the initial
    condition's velocity at the same time; the flux statistic uses the same boundary velocity, so
    the density equation tested with 1 still equals it (the interior facet terms cancel for any
    velocity).
    """
    setup = bounded(2, ic='advection-rotation', n=6, ics={'amplitude': 'cosine', 'period': 0.5, 'width': 0.2})
    model = setup.model
    assert model.velocity_mode == 'aux'
    advance(setup, 3, 0.01)
    statistics = model.get_statistics()
    for name in model.get_statistics_list():
        assert np.all(np.isfinite(statistics[name][:4])), name
    tests = {name: Function(V) for name, V in zip(model.get_x_var_list(), model.quantities.spacelist)}
    tests['rho'].assign(1.0)
    state = {name: setup.x[0].subfunctions[i] for i, name in enumerate(model.get_x_var_list())}
    state['u'] = model.dynamics.project_velocity(setup.t, Function(model.dynamics.velocity_space))
    rate = assemble(model.rhs(state, setup.t, None, tests))
    flux = statistics['boundary_flux_rho'][3]
    assert abs(rate - flux) < 1e-10 * max(1.0, abs(flux)), (rate, flux)
