"""Checkpoint and VTK output for DIMSWE simulations.

This module provides the ``Output`` class, which writes simulation state to an HDF5
checkpoint file (``.h5``, via Firedrake's ``CheckpointFile``) and to a VTK ``.pvd``
file at each output step.  Statistics time-series are appended to the same HDF5 file.  All values are
in the units of the model.  The file also has the time step that the run took
(:func:`dimswe.output_units.write_time_step`) and, for a shallow-water run, its flow numbers
(:func:`dimswe.output_units.write_run_metadata`).
"""
from firedrake import CheckpointFile, split, VTKFile

from .nondimensional import is_shallow_water
from .output_units import write_run_metadata, write_time_step

class Output():
    """Manages checkpoint and VTK output for a simulation run.

    On construction, the HDF5 checkpoint file is created (overwriting any existing file)
    and the VTK ``.pvd`` file is opened.  Call ``output_mesh`` once before the first
    ``output`` call to store the mesh.

    Args:
        xn: list of Firedrake mixed ``Function`` objects holding the full state vector
            (the state and auxiliary blocks, as returned by
            ``get_full_var(..., split_x_and_aux=True)``).
        xn_sub: dict mapping variable names to their component ``Function`` views.
        coeff_sub: dict mapping coefficient names to their ``Function`` views.
        parameters: the full cfg dict; reads ``parameters['output']['outfile_name']``
            and ``parameters['output']['output_aux_vars']``.
        model: the model built by ``models.get_model``; queried for variable/
            auxiliary/coefficient/diagnostic/statistic lists and the mesh.
        logger: a ``Logger`` or ``EmptyLogger`` instance used to report output events.
    """
    def __init__(self, xn, xn_sub, coeff_sub, parameters, model, logger):
        """Set up output files and collect variable lists from the model.

        Args:
            xn: list of Firedrake mixed ``Function`` objects holding the full state vector.
            xn_sub: dict mapping variable names to their component ``Function`` views.
            coeff_sub: dict mapping coefficient names to their ``Function`` views.
            parameters: the full cfg dict; reads ``parameters['output']['outfile_name']``
                and ``parameters['output']['output_aux_vars']``.
            model: the model built by ``models.get_model``.
            logger: a ``Logger`` or ``EmptyLogger`` instance.
        """
        self.parameters = parameters
        self.model = model
        self.logger = logger
        self.xn = xn
        self.xn_sub = xn_sub
        self.coeff_sub = coeff_sub

        self.chkpoint_name = self.parameters['output']['outfile_name'] + '.h5'
        # Create the file, overwriting an existing one. Closing it is collective, so it is closed here
        # explicitly: petsc4py leaves an object that is only dropped to PETSc's deferred garbage
        # collection in parallel, and the file stayed open until then.
        CheckpointFile(self.chkpoint_name, 'w').close()

        self.output_aux_vars = self.parameters['output']['output_aux_vars']
        self.plotoutfile = VTKFile(self.parameters['output']['outfile_name'] + '.pvd')

        self.x_var_list = self.model.get_x_var_list()
        self.aux_var_list = self.model.get_aux_var_list()
        self.coeff_list = self.model.get_coeff_list()
        self.diagnostics_list = self.model.get_diagnostics_list()
        self.statistics_list = self.model.get_statistics_list()

        self.statistics = self.model.get_statistics()
        self.diagnostics = self.model.get_diagnostics()
        # standalone copies of sub-functions of single-block mixed spaces, see _savable
        self._copies = {}

    @staticmethod
    def _save_aux_block(func):
        """Whether to checkpoint the whole aux block func (xn1): only if it has more than one variable.

        Firedrake's CheckpointFile recursed without end when loading Functions back from a file
        that held a single-block mixed Function (the advection model's aux block, which only holds
        the velocity u) next to Functions of the same sub-space (u itself, the 'velocity'
        diagnostic). No code reads xn1 back (the workflows only read xn0), and the aux variables
        are saved by name with output_aux_vars, so nothing is lost by skipping it.
        """
        return len(func.function_space()) > 1

    def _savable(self, name, func):
        """The Function to checkpoint (and write to VTK) for the sub-function func named name.

        A sub-function of a mixed space with a single block (for example the advection model's aux
        space, which holds only the velocity u) is copied into a Function of its collapsed space
        first: loading such a sub-function back from a checkpoint recursed inside Firedrake
        (CheckpointFile._load_function_space). Sub-functions of multi-block mixed spaces are saved
        as before.
        """
        V = func.function_space()
        parent = getattr(V, 'parent', None)
        if parent is None or len(parent) != 1:
            return func
        copy = self._copies.get(name)
        if copy is None:
            from firedrake import Function
            copy = Function(V.collapse(), name=func.name())
            self._copies[name] = copy
        copy.assign(func)
        return copy

    def output_mesh(self):
        """Save the model mesh to the HDF5 checkpoint file."""
        with CheckpointFile(self.chkpoint_name, 'a') as chkpoint_file:
            chkpoint_file.save_mesh(self.model.mesh)


    def output(self, t, step, output_step, stat_step):
        """Write state, diagnostics, and accumulated statistics at the current output step.

        Saves all state functions ``xn`` and their named sub-functions, coefficients,
        optionally auxiliary variables, and all diagnostic fields to the HDF5 checkpoint
        file (indexed by ``output_step``).  Also appends the VTK frame at time ``t`` and
        updates the statistics datasets in the HDF5 file up to and including ``stat_step``.

        Args:
            t: current simulation time.
            step: current time-step index (used only for log messages).
            output_step: index used to label functions in the checkpoint file.
            stat_step: index of the most recent statistics sample; statistics arrays
                are written up to and including this index.
        """
        self.logger.output('output at step ' + str(step) + ' and output_step ' + str(output_step) + ' and stat_step ' + str(stat_step), 0)
        with CheckpointFile(self.chkpoint_name, 'a') as chkpoint_file:

            # the whole x block xn0 (read back by the workflows, opt_helpers.TRUTH_STATE_NAME); the
            # aux block xn1 is saved only when it has several variables (see _save_aux_block), and
            # models without aux variables have xn = [x, None]
            for i in range(len(self.xn)):
                if self.xn[i] is not None and (i == 0 or self._save_aux_block(self.xn[i])):
                    chkpoint_file.save_function(self.xn[i], idx=output_step, name='xn'+str(i))

            self.vtk_vars = []
            for i,var in enumerate(self.x_var_list):
                func = self._savable(var, self.xn_sub[var])
                chkpoint_file.save_function(func, idx=output_step, name=var)
                self.vtk_vars.append(func)

            for i,var in enumerate(self.coeff_list):
                chkpoint_file.save_function(self.coeff_sub[var], idx=output_step, name=var)
#NEED A GENERAL WAY TO SKIP REAL-SPACE COEFFICIENTS SINCE THEY CAN'T BE OUTPUT VIA VTK
                #self.vtk_vars.append(self.coeff_sub[var])

            if self.output_aux_vars:
                for var in self.aux_var_list:
                    func = self._savable(var, self.xn_sub[var])
                    chkpoint_file.save_function(func, idx=output_step, name=var)
                    self.vtk_vars.append(func)

            for var in self.diagnostics_list:
                chkpoint_file.save_function(self.diagnostics[var], idx=output_step, name=var)
                self.vtk_vars.append(self.diagnostics[var])

            self.plotoutfile.write(*self.vtk_vars, time=t)

            h5file = chkpoint_file.h5pyfile
            if output_step == 0 and not getattr(self.model, 'is_time_invariant', False):
                # run_model has replaced the cfg's dt by the computed one for dt_type: cfl
                write_time_step(h5file, self.parameters['timestepping']['dt'])
                if is_shallow_water(self.parameters):
                    write_run_metadata(h5file, self.model.initcond.flow)
            for statistic_name in self.statistics_list:
                if statistic_name in h5file:
                    del h5file[statistic_name]
                h5file.create_dataset(statistic_name, data=self.statistics[statistic_name][:stat_step+1])
        # h5file is a second reference to the open file, and dropping the last one closes the file, which
        # is collective. Do it explicitly: an exception caught inside Firedrake (while it compiles a
        # form, for example) can keep this frame and its variables alive until Python's garbage
        # collection, which runs at different times on different ranks, and the ranks then deadlock.
        h5file.close()


#EVENTUALLY ADD RESTART CAPABILITIES TO THE CODE...
