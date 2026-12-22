"""Plotting driver for advection-model runs (``model.type: advection``, TODO-advection-model §4.7).

``plot_advection(parameters, outdir)`` reads the checkpoint of a run and writes, into outdir:

- one figure per quantity with its statistics over time (``<a>-statistics.png``): the energy, and
  for 0-forms and densities the total and the dof minimum/maximum; the L2 error (where the
  initial condition has an exact solution) in a second panel, skipping NaN samples (the times
  at which the exact solution is not known);
- the boundary flux of every density (bounded meshes, ``boundary-fluxes.png``) and the positivity
  figure of every density (plotting.plot_positivity_statistics);
- in 1D and 2D, an animation of every state, aux and diagnostic field
  (plotting.animate_scalar2D), and, at the last output step where the exact solution is known, a
  "numerical vs exact" snapshot pair (``<a>-final.png``, ``<a>-exact.png``), plus static plots of
  every output step with plot.static_plots.

Scalar or vector (quiver) plots are chosen from the model's get_vector_variable_names. 3D runs
get only the statistics figures (no 3D field plots, as for the other models).
"""
import os

import matplotlib.pyplot as plt
import numpy as np

from ..logger import Logger
from ..meshes import set_dimension
from ..models import get_model
from ..output_units import read_time_step
from .plotting import animate_scalar2D, plot_positivity_statistics, plot_variable, vector_variable_names

__all__ = ['plot_advection', 'plot_quantity_statistics', 'plot_boundary_fluxes', 'quantity_statistics',
           'last_exact_output_step']


def _statistic_series(stats, prefix, name):
    """The time series prefix + name, or None if the run did not record it."""
    return stats.get(prefix + name)


def quantity_statistics(stats, name):
    """{label: series} of the statistics of one quantity in a plot-friendly order (missing ones skipped)."""
    labels = (('energy', 'energy_'), ('total', 'total_'), ('min', 'min_'), ('max', 'max_'), ('L2 error', 'l2error_'))
    return {label: stats[prefix + name] for label, prefix in labels if prefix + name in stats}


def plot_quantity_statistics(stats, name, path):
    """Save the statistics figure of a quantity to path: values (left) and the L2 error (right, NaNs skipped).

    Returns path, or None if the run recorded no statistics for the quantity.
    """
    series = quantity_statistics(stats, name)
    if not series:
        return None
    error = series.pop('L2 error', None)
    fig, axes = plt.subplots(1, 2 if error is not None else 1, figsize=(10 if error is not None else 5, 4), squeeze=False)
    values = axes[0][0]
    for label, data in series.items():
        values.plot(np.asarray(data), label=label)
    values.set_xlabel('statistics step')
    values.set_title(name)
    values.legend()
    if error is not None:
        data = np.asarray(error, dtype=float)
        steps = np.arange(data.size)
        known = np.isfinite(data)
        errors = axes[0][1]
        errors.plot(steps[known], data[known], 'o-')
        errors.set_xlabel('statistics step')
        errors.set_title(name + ': L2 error')
        if np.all(data[known] > 0):
            errors.set_yscale('log')
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_boundary_fluxes(stats, path):
    """Save the boundary fluxes of the densities to path; returns path, or None if there are none."""
    names = sorted(name for name in stats if name.startswith('boundary_flux_'))
    if not names:
        return None
    fig, axes = plt.subplots()
    for name in names:
        axes.plot(np.asarray(stats[name]), label=name[len('boundary_flux_'):])
    axes.axhline(0.0, color='k', linewidth=0.8)
    axes.set_xlabel('statistics step')
    axes.set_title('outward boundary flux')
    axes.legend()
    fig.savefig(path)
    plt.close(fig)
    return path


def last_exact_output_step(model, parameters, dt=None):
    """The last output step at whose time the exact solution is known, or None.

    Every output step for initial conditions with an exact solution at every time; for
    advection-deformation the steps at t0 + T (if output) or t0. dt is the time step that the run took (from its
    checkpoint; None: timestepping.dt, which a run with dt_type: cfl does not use).
    """
    from ..advection import exact_at
    initcond = model.initcond
    if initcond.exact(model.mesh, model.get_t_var()) is None:
        return None
    timestepping, output = parameters['timestepping'], parameters['output']
    dt, t0 = float(timestepping['dt'] if dt is None else dt), float(initcond.get_t0())
    for n in range(timestepping['num_steps'], -1, -1):
        if n % output['output_freq'] == 0 and exact_at(initcond, t0 + n * dt, rtol=1e-6):
            return n // output['output_freq']
    return None


def plot_advection(parameters, outdir='.'):
    """Plot an advection run from its checkpoint (parameters['output']['outfile_name'] + '.h5').

    Returns the list of written file paths (statistics figures; animations and snapshots in 1D/2D).
    """
    from firedrake import CheckpointFile
    os.makedirs(outdir, exist_ok=True)
    logger = Logger(parameters)
    set_dimension(parameters)
    model = get_model(parameters, logger)
    dim = parameters['mesh']['dim']
    vectors = set(vector_variable_names(model))

    def is_vector(name, func=None):
        """A field is drawn as a vector if the model says so, or if its values are vectors (any shape)."""
        return name in vectors or (func is not None and len(func.ufl_shape) > 0)
    written = []
    with CheckpointFile(parameters['output']['outfile_name'] + '.h5', 'r') as chkpoint_file:
        mesh = chkpoint_file.load_mesh()
        h5file = chkpoint_file.h5pyfile
        stats = {name: np.array(h5file[name]) for name in model.get_statistics_list() if name in h5file}
        for name in model.get_x_var_list():
            path = plot_quantity_statistics(stats, name, os.path.join(outdir, name + '-statistics.png'))
            if path is not None:
                written.append(path)
        path = plot_boundary_fluxes(stats, os.path.join(outdir, 'boundary-fluxes.png'))
        if path is not None:
            written.append(path)
        cwd = os.getcwd()
        try:
            # the low-level helpers write into the current directory
            os.chdir(outdir)
            for name in model.quantities.density_names:
                if name + '_cellmean_min' in stats:
                    plot_positivity_statistics(stats, name)
                    written.append(os.path.join(outdir, name + '-positivity.png'))
            if dim > 2:
                logger.output('3D advection run: only the statistics are plotted', 0)
                return written
            noutput = parameters['timestepping']['num_steps'] // parameters['output']['output_freq'] + 1
            fields = list(model.get_x_var_list())
            if parameters['output'].get('output_aux_vars'):
                fields += model.get_aux_var_list()
            fields += model.get_diagnostics_list()
            for name in fields:
                first = chkpoint_file.load_function(mesh, name, idx=0)
                animate_scalar2D(chkpoint_file, mesh, name, noutput, name + '-mov', is_vector(name, first))
                written.append(os.path.join(outdir, name + '-mov.webp'))
            step = last_exact_output_step(model, parameters, read_time_step(h5file))
            if step is not None:
                for name in model.get_x_var_list():
                    if name + '_exact' not in model.get_diagnostics_list():
                        continue
                    for field, label in ((name, 'final'), (name + '_exact', 'exact')):
                        func = chkpoint_file.load_function(mesh, field, idx=step)
                        plot_variable(func, name + '-' + label, dim, is_vector(field, func))
                        written.append(os.path.join(outdir, name + '-' + label + '.png'))
            if parameters.get('plot', {}).get('static_plots'):
                for output_step in range(noutput):
                    for name in fields:
                        func = chkpoint_file.load_function(mesh, name, idx=output_step)
                        plot_variable(func, name + '.' + str(output_step), dim, is_vector(name, func))
        finally:
            os.chdir(cwd)
    return written
