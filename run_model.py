from dimswe.models import get_model
from dimswe.nondimensional import is_shallow_water, setup_report
from dimswe.output import Output
from dimswe.timestepping import get_timestepper
from dimswe.parameters import get_parameters, overall_solver_parameters
from dimswe.logger import Logger
import sys
from firedrake.petsc import PETSc
from firedrake import Constant

def calculate_timestep(cfl_const, mindx, wavespeed):
    """The time step cfl_const * mindx / wavespeed of dt_type: cfl."""
    return cfl_const * mindx / wavespeed


def minimum_cell_spacing(mesh):
    """The smallest uniform cell spacing (mesh.dx, mesh.dy, mesh.dz) set by DIMSWE, or the smallest cell diameter.

    The spacings are only set on uniform rectangles and periodic boxes (dimswe.meshes.set_mesh_spacing), and
    not every direction exists in 1D/2D; otherwise the smallest cell diameter is used. On immersed surfaces it is the
    size from the cell area (dimswe.metric_brackets.smallest_cell_size): Firedrake has no diameter of curved cells.
    """
    spacings = [getattr(mesh, name) for name in ('dx', 'dy', 'dz') if isinstance(getattr(mesh, name, None), (int, float))]
    if spacings:
        return min(spacings)
    from dimswe.meshes import is_surface_mesh
    if is_surface_mesh(mesh):
        from dimswe.metric_brackets import smallest_cell_size
        return smallest_cell_size(mesh)
    from firedrake import CellDiameter, Function, FunctionSpace
    diameter = Function(FunctionSpace(mesh, 'DG', 0)).interpolate(CellDiameter(mesh))
    with diameter.dat.vec_ro as values:
        return values.min()[1]


def run_elliptic(model, parameters, logger, output_callback=None):
    """Solve a time-invariant (elliptic) model once and write a single output step.

    The output uses the same Output object, checkpoint layout (outfile_name + '.h5' / '.pvd') and
    statistics datasets as the time-dependent runs, at t = 0 and step 0, so batch runs, sweeps
    and readers work unchanged. No time stepping or CFL logic is involved.

    output_callback: optional callable output_callback(model, xn, xn_sub, t, step, output_step),
        called after each output step is written (once for a single solve, once per mode for
        eigenproblems).
    """
    logger.output('Solving time-invariant model', 0)
    model.solve()
    model.create_statistics()
    model.compute_statistics(0, 0)
    model.create_diagnostics()
    model.compute_diagnostics()

    # Plain named Functions sharing the solution data (the mixed solution, which may contain R
    # blocks, is not checkpointed itself).
    xn, xn_sub = model.get_output_state()
    # Model coefficients (if any) are checkpointed like those of the time-dependent models.
    coeff_sub = model.get_coeff_sub() if hasattr(model, 'get_coeff_sub') else {}
    output = Output(xn, xn_sub, coeff_sub, parameters, model, logger)
    # Models with several results (eigenmodes) write one output step per result: step i is
    # checkpoint index idx = i and VTK time i. The statistics (one array per name, possibly one
    # entry per mode) are written in full on every step.
    num_steps = model.num_output_steps() if hasattr(model, 'num_output_steps') else 1
    for i in range(num_steps):
        if hasattr(model, 'select_output_step'):
            model.select_output_step(i)
        t = Constant(float(i))
        output.output(t, i, i, max(num_steps - 1, 0))
        if output_callback is not None:
            output_callback(model, xn, xn_sub, t, i, i)
    logger.output('Ended time-invariant solve', 0)
    return model


def run_model(parameters, mesh=None, initial_state=None, output_callback=None):
    """Run a forward simulation and write its checkpoint and VTK output.

    mesh: optional mesh to build the model on (for example one loaded from a truth checkpoint).
    initial_state: optional callable initial_state(model, xn, t) that overwrites the prognostic
        state xn[0] (and optionally the time t) after the analytic initialization, for example with
        an optimized initial state or a truth state part way through a run. Forcing-term data such
        as topography still comes from the analytic initial condition.
    output_callback: optional callable output_callback(model, xn, xn_sub, t, step, output_step),
        called on every output step after diagnostics are computed (including step 0).

    Time-invariant models (model.type: elliptic) are solved once by run_elliptic; initial_state
    does not apply to them.
    """

    logger = Logger(parameters)

    logger.output('Setting up simulation', 0)
    model = get_model(parameters, logger, mesh=mesh)

    if getattr(model, 'is_time_invariant', False):
        if initial_state is not None:
            raise ValueError("initial_state does not apply to time-invariant models")
        return run_elliptic(model, parameters, logger, output_callback=output_callback)

    # dt_type: cfl. The model supplies the maximum wave speed and the CFL length scale: the
    # cell spacing for the advection model, and the node spacing (cell spacing / order) with the
    # speed |v| + sqrt(S) of the initial condition for the shallow-water models (dimswe.wavespeeds).
    if parameters['timestepping']['dt_type'] == 'cfl':
        min_dx = minimum_cell_spacing(model.mesh)
        spacing = model.get_cfl_spacing(min_dx) if hasattr(model, 'get_cfl_spacing') else min_dx
        wavespeed = model.get_max_wavespeed()
        parameters['timestepping']['dt'] = calculate_timestep(parameters['timestepping']['cfl_const'], spacing, wavespeed)
        logger.output('calculated cfl-based dt as ' + str(parameters['timestepping']['dt'])
                      + ' (spacing ' + str(spacing) + ', max wave speed ' + str(wavespeed) + ')', 0)
        # forcing terms built with the cfg's dt (ThreeWayPhysics) must use the computed one
        if hasattr(model, 'set_timestep'):
            model.set_timestep(parameters['timestepping']['dt'])

    # shallow-water runs: the flow numbers, and the time scales in steps
    if is_shallow_water(parameters):
        for line in setup_report(model.initcond.flow, parameters['timestepping']['dt']) + model.term_reports():
            logger.output(line, 0)

    coeff, coeff_sub, coeff_split = model.get_coeff_var('coeff')
    t = model.get_t_var()

    timestepper = get_timestepper(parameters, model, logger, solver_parameters=overall_solver_parameters)

#HOW DO WE HANDLE THIS IN THE GENERAL CASE FOR LIE SPLIT INTEGRATOR?
#THE ISSUE IS A MIX OF EXPLICIT AND IMPLICIT
#SIMILAR CONCERNS FOR IMEX SCHEMES...maybe not actually here- we are actually just doing a bunch of nonlinear solves, at least for dirk
#REALLY THE PROBLEM IS- GIVEN X FULL, CAN I EXTRACT SUBFUNCTIONS AND ASSIGN INTO XPARTIAL?
#THIS CAN BE EASILY DONE WITH SUBFUCTIONS, BUT IT WOULD BE NICE TO DO IT "ALL AT ONCE"

    #xn, xn_sub, x_split = model.get_full_var('xn', split_x_and_aux=timestepper.split_x_and_aux())
    xn, xn_sub, x_split = model.get_full_var('xn', split_x_and_aux=True)

    logger.output('Starting simulation', 0)

    output = Output(xn, xn_sub, coeff_sub, parameters, model, logger)

    model.initialize(xn_sub, t)
    if initial_state is not None:
        logger.output('Overriding initial condition with a provided initial state', 0)
        initial_state(model, xn, t)
    model.set_coeffs(parameters, coeff_sub)
    timestepper.set_coeff(coeff)

    model.create_diagnostics(xn_sub, t, coeff_sub)
    model.create_statistics(xn_sub, t, coeff_sub)
    model.compute_diagnostics()
    model.compute_statistics(0, 0)

    dt = parameters['timestepping']['dt']
    output.output(t, 0, 0, 0)
    if output_callback is not None:
        output_callback(model, xn, xn_sub, t, 0, 0)
    for n in range(1, parameters['timestepping']['num_steps']+1):
        logger.output('taking time step n=' + str(n), 1)
        with PETSc.Log.Event("time step"):
            timestepper.take_forward_step(xn, xn_sub, xn, t, dt)
        t.assign(t + dt)
        if ((n % parameters['output']['stat_freq']) == 0):
            model.compute_statistics(n, n // parameters['output']['stat_freq'])
        if ((n % parameters['output']['output_freq']) == 0):
            model.compute_diagnostics()
            output.output(t, n, n // parameters['output']['output_freq'], n // parameters['output']['stat_freq'])
            if output_callback is not None:
                output_callback(model, xn, xn_sub, t, n, n // parameters['output']['output_freq'])

    logger.output('Ended simulation', 0)
    return model

if __name__ == "__main__":
    cfgfile = sys.argv[1]
    parameters = get_parameters(cfgfile)
    run_model(parameters)
