"""Plotting driver for advection-density model runs.

Reads a saved checkpoint file, plots diagnostic statistics, produces animations of all
state/diagnostic variables, and optionally saves static snapshots. The entry point is
``plot_adv_dens``.
"""
from ..models import get_model
from ..logger import Logger

from ..meshes import set_dimension
from ..output_units import PlotUnits, read_run_metadata
from .plotting import plot_mesh, plot_scalar2D, plot_scalar1D, plot_vector2D_mag, plot_vector2D_quiver, plot_variable, plot_statistic, plot_positivity_statistics, animate_scalar2D, vector_variable_names
from firedrake import CheckpointFile
import numpy as np


def is_positivity_field(name):
    """Return whether a diagnostic is a positivity field (cell mean or whole-cell minimum)."""
    return name.endswith('_cellmean') or name.endswith('_cellmin')


def plot_adv_dens(parameters):
    """Load an advection-density model checkpoint and produce all configured plots and animations.

    Reads the HDF5 checkpoint named by parameters['output']['outfile_name'], plots each
    statistic with ``plot_statistic`` (and positivity statistics with
    ``plot_positivity_statistics``), animates every state and diagnostic variable with
    ``animate_scalar2D``, and, when parameters['plot']['static_plots'] is True, also saves
    per-step PNG images with ``plot_variable``. A nondimensional run is plotted in model units, or in
    physical units with a ``physical_scales`` block (dimswe.output_units).
    """
    #load mesh
    logger = Logger(parameters)
    set_dimension(parameters)

    model = get_model(parameters, logger)

    # vector-valued fields (quiver plots): from the model if it knows them, else the
    # shallow-water names (m, v, u, F)
    vector_list = vector_variable_names(model)

    with CheckpointFile(parameters['output']['outfile_name'] + '.h5', 'r') as chkpoint_file:

        mesh = chkpoint_file.load_mesh()
        #if parameters['dim'] >= 2:
        #    plot_mesh(mesh)

        h5file = chkpoint_file.h5pyfile
        units = PlotUnits.from_parameters(parameters, dt=read_run_metadata(h5file).get('dt'))
        stat_freq, output_freq = parameters['output']['stat_freq'], parameters['output']['output_freq']
        stats = {}
        for stat in model.get_statistics_list():
            statdata = np.array(h5file[stat])
            stats[stat] = statdata
            plot_statistic(statdata, stat, units, stat_freq)
        # one figure per density with the domain extrema of its cell means and whole-cell minima
        for stat in stats:
            if stat.endswith('_cellmean_min'):
                plot_positivity_statistics(stats, stat[:-len('_cellmean_min')], units, stat_freq)

        noutput = (parameters['timestepping']['num_steps'] // parameters['output']['output_freq']) + 1
        for var in model.get_x_var_list():
            animate_scalar2D(chkpoint_file, mesh, var, noutput, var + '-mov', var in vector_list, units=units, output_freq=output_freq)
#NEED A WAY TO HANDLE REAL-SPACE COEFFICIENTS HERE IE SKIP THEM!
        #for var in model.get_coeff_list():
        #    animate_scalar2D(chkpoint_file, mesh, var, noutput, var + '-mov', var in vector_list)
        if parameters['output']['output_aux_vars']:
            for var in model.get_aux_var_list():
                animate_scalar2D(chkpoint_file, mesh, var, noutput, var + '-mov', var in vector_list, units=units,
                                 output_freq=output_freq)

        for var in model.get_diagnostics_list():
            animate_scalar2D(chkpoint_file, mesh, var, noutput, var + '-mov', var in vector_list,
                             center_negative=is_positivity_field(var), units=units, output_freq=output_freq)

        if parameters['plot']['static_plots']:
            for n in range(0, parameters['timestepping']['num_steps']+1):
                if ((n % parameters['output']['output_freq']) == 0):
                    output_step = n // parameters['output']['output_freq']
                    print('plotting output at step ' + str(n) + ' output step ' + str(output_step))

                    for var in model.get_x_var_list():
                        vardat = chkpoint_file.load_function(mesh, var, idx=output_step)
                        plot_variable(vardat, var + '.' + str(n), parameters['mesh']['dim'], var in vector_list, units=units,
                                      quantity=var)
#NEED A WAY TO HANDLE REAL-SPACE COEFFICIENTS HERE IE SKIP THEM!
                    #for var in model.get_coeff_list():
                    #    vardat = chkpoint_file.load_function(mesh, var, idx=output_step)
                    #    plot_variable(vardat, var + '.' + str(n),  parameters['mesh']['dim'], var in vector_list)

                    if parameters['output']['output_aux_vars']:

                        for var in model.get_aux_var_list():
                            vardat = chkpoint_file.load_function(mesh, var, idx=output_step)
                            plot_variable(vardat, var + '.' + str(n), parameters['mesh']['dim'], var in vector_list,
                                          units=units, quantity=var)

                    for var in model.get_diagnostics_list():
                        vardat = chkpoint_file.load_function(mesh, var, idx=output_step)
                        plot_variable(vardat, var + '.' + str(n), parameters['mesh']['dim'], var in vector_list,
                                      center_negative=is_positivity_field(var), units=units, quantity=var)
