"""Rank-0 logging utilities for DIMSWE simulations.

This module provides two logger classes used throughout DIMSWE to emit informational
messages during a run. ``Logger`` prints to stdout from MPI rank 0 only, gated by a
configurable log level. ``EmptyLogger`` is a no-op drop-in used when logging is not
wanted (for example in unit tests).
"""
from firedrake.petsc import PETSc
from mpi4py import MPI

comm = MPI.COMM_WORLD
rank = comm.Get_rank()

#EVENTUALLY DO SOMETHING MORE CLEVER- CMD LINE VS FILE OUTPUT, ERROR OUTPUT, SINGLE PROCESS, ETC.
class Logger():
    """Rank-0 logger that prints messages gated by a log level.

    Only MPI rank 0 produces output. A message is printed only when
    ``loglevel`` (set from the cfg) is greater than or equal to the
    message's own level.

    Args:
        parameters: the full cfg dict; reads ``parameters['output']['loglevel']``.
    """
    def __init__(self, parameters):
        """Initialise the logger from the cfg.

        Args:
            parameters: the full cfg dict; reads ``parameters['output']['loglevel']``.
        """
        self.loglevel = parameters['output']['loglevel']

    def output(self, message, loglevel):
        """Print message to stdout if rank 0 and the logger level is high enough.

        Args:
            message: string to print.
            loglevel: minimum level required; the message is printed only when
                ``self.loglevel >= loglevel``.
        """
        if (rank == 0) and self.loglevel >= loglevel:
            print(message)

class EmptyLogger():
    """No-op logger that silently discards all messages.

    Drop-in replacement for ``Logger`` used in contexts where output is not
    wanted, such as unit tests or sub-processes that should not produce output.
    """
    def __init__(self):
        """Initialise the empty logger (no configuration needed)."""
        pass

    def output(self, message, loglevel):
        """Accept and discard a log message without producing any output.

        Args:
            message: string to discard.
            loglevel: ignored.
        """
        pass


#PETSc.Sys.Print('setting up mesh across %d processes' % COMM_WORLD.size)
#PETSc.Sys.Print('  rank %d owns %d elements and can access %d vertices' \
#                % (mesh.comm.rank, mesh.num_cells(), mesh.num_vertices()),
#                comm=COMM_SELF)
