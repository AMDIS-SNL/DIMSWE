"""Plotting driver for Maxwell model runs.

Reads a saved checkpoint file and plots diagnostic statistics. The entry point is
``plot_maxwell``, which requires ``pyvista`` at runtime.
"""
from ..models import get_model
from ..logger import Logger
from ..parameters import get_parameters
from ..meshes import set_dimension
from .plotting import plot_statistic
from firedrake import CheckpointFile
import numpy as np



def plot_maxwell(parameters):
    """Load a Maxwell-model checkpoint and plot all statistics to PNG files.

    Imports ``pyvista`` lazily so that importing ``dimswe.plotting`` does not require it.
    Reads statistics from the HDF5 checkpoint file named by parameters['output']['outfile_name']
    and calls ``plot_statistic`` for each. Note: ``get_initial_condition`` and ``get_dynamics``
    referenced in the function body are not imported; this function raises ``NameError`` if called.
    """
    # imported here so that importing dimswe.plotting does not require pyvista
    import pyvista as pv

    logger = Logger(parameters)
    set_dimension(parameters)
    initcond = get_initial_condition(parameters)
    dynamics = get_dynamics(parameters, None, None, logger, initcond)

    mesh_pv = pv.read("sim.pvd")
    print(dir(mesh_pv))

    with CheckpointFile(parameters['output']['outfile_name'] + '.h5', 'r') as chkpoint_file:

        h5file = chkpoint_file.h5pyfile
        for stat in dynamics.statistics.statistic_names:
            statdata = np.array(h5file[stat])
            plot_statistic(statdata, stat)
