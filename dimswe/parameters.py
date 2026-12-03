"""Reading simulation cfg files, and the PETSc solver options used throughout DIMSWE.

get_parameters loads a YAML cfg (see the configuration reference in the documentation) into the
nested dict that every model, mesh and time stepper reads. The module-level dicts are PETSc
solver-option sets: overall_solver_parameters maps solver names (the options prefix of each
linear solve, e.g. ``'erkstage-f'`` for the explicit RK stage solves or ``'etadiag'`` for a
diagnostic projection) to their options, and elliptic_solver_parameters holds the direct and
MINRES solvers selectable with ``elliptic.solver``.
"""
import yaml

def get_parameters(cfgfile):
    """Read a YAML cfg file into a dict.

    Args:
        cfgfile: path of the cfg file.

    Returns:
        The parsed cfg as nested dicts and lists (``yaml.safe_load``).
    """
    with open(cfgfile, 'r') as file:
        parameters = yaml.safe_load(file) # Use safe_load for security
    #print(parameters)
    return parameters

#-nonlinsys_snes_max_it 100
#-nonlinsys_snes_linesearch_type basic
#-nonlinsys_snes_linesearch_orderNO 3
#-nonlinsys_snes_linesearch_damping 1.0

#: LU direct solve (``preonly`` + ``lu``); not referenced by the solvers listed below.
#:
#: :meta hide-value:
preonly_linear_system = { 'ksp_type': 'preonly', 'pc_type' : 'lu', 'ksp_converged_reason': None,} #'ksp_monitor_true_residual': None}
#: Jacobi-preconditioned CG, used for the (mass-matrix) solves in overall_solver_parameters.
#:
#: :meta hide-value:
basic_linear_system = { 'ksp_type': 'cg', 'pc_type' : 'jacobi', 'ksp_converged_reason': None} #'ksp_monitor_true_residual': None}
#: Quasi-Newton SNES with lagged Jacobian and ILU-preconditioned GMRES (solver name ``'qn'``).
#:
#: :meta hide-value:
quasi_newton_system = {'snes_monitor': None, 'snes_converged_reason': None,
    'snes_stol': 1e-12, 'snes_rtol': 1e-12, 'snes_atol': 1e-12,
    'snes_lag_jacobian': 100, 'snes_lag_preconditioner': 100, 'ksp_converged_reason': None,
    'ksp_type': 'gmres', 'pc_type' : 'ilu', 'snes_max_it': 50,
    'ksp_stol': 1e-25, 'ksp_rtol': 1e-25, 'ksp_atol': 1e-25}

#: PETSc options per solver name, passed to the time steppers, statistics and diagnostics.
#:
#: :meta hide-value:
overall_solver_parameters = {}
overall_solver_parameters['qn'] = quasi_newton_system
overall_solver_parameters['fixedpoint'] = basic_linear_system
overall_solver_parameters['qdiag'] = basic_linear_system
overall_solver_parameters['etadiag'] = basic_linear_system
overall_solver_parameters['zetadiag'] = basic_linear_system
overall_solver_parameters['erkstage-f'] = basic_linear_system
overall_solver_parameters['erkstage-aux'] = basic_linear_system
overall_solver_parameters['erkstage-mu'] = basic_linear_system
overall_solver_parameters['erkstage-muaux'] = basic_linear_system
overall_solver_parameters['erk-dlambda'] = basic_linear_system
overall_solver_parameters['erk-grad'] = basic_linear_system
overall_solver_parameters['rhdiag'] = basic_linear_system
overall_solver_parameters['qsatdiag'] = basic_linear_system
# DG0 (vector) mass matrices are diagonal, so Jacobi-preconditioned CG converges in one iteration
overall_solver_parameters['positivitydiag'] = basic_linear_system
# Advection-model diagnostics (velocity, its divergence, exact solutions and errors), see
# dimswe.advection: direct, so the exact/error fields are free of iterative-solver noise.
overall_solver_parameters['advdiag'] = {'ksp_type': 'preonly', 'pc_type': 'lu'}
#

# Elliptic (Hodge Laplacian) solvers, see dimswe/elliptic.py and TODO-elliptic §4.6.
# The 'lagrange' solve with harmonic forms is matrix-free (Firedrake cannot assemble monolithic
# matrices with R blocks) and uses dimswe.harmonic_forms.lagrange_solver_parameters instead.
#: Elliptic direct solver ``elliptic-direct``: MUMPS LU.
#:
#: :meta hide-value:
elliptic_direct = {'ksp_type': 'preonly', 'pc_type': 'lu', 'pc_factor_mat_solver_type': 'mumps',
                   'mat_mumps_icntl_14': 200}
# Singular systems ('nullspace' approach): GMRES with the nullspace attached, preconditioned by the
# LU of the regularized non-singular matrix a + eps (u, v) that dimswe.elliptic assembles as pmat
# (not by MUMPS null-pivot detection, which can miss the null pivot in 1D and amplify the nullspace
# direction). Right preconditioning: the stopping test uses the true residual.
#: Elliptic solver ``elliptic-direct-singular``: right-preconditioned GMRES with the nullspace attached.
#:
#: :meta hide-value:
elliptic_direct_singular = {'ksp_type': 'gmres', 'ksp_pc_side': 'right', 'ksp_rtol': 1e-12, 'ksp_atol': 1e-14,
                            'pc_type': 'lu', 'pc_factor_mat_solver_type': 'mumps',
                            'mat_mumps_icntl_14': 200}
# MINRES with a block-diagonal SPD (Riesz map) preconditioner; the fieldsplit options per block are
# added by dimswe.elliptic.elliptic_solver_parameters.
#: Elliptic solver ``elliptic-minres``: MINRES with a block-diagonal Riesz-map preconditioner.
#:
#: :meta hide-value:
elliptic_minres = {'ksp_type': 'minres', 'ksp_rtol': 1e-12, 'ksp_atol': 1e-14, 'ksp_max_it': 2000}

#: The direct and MINRES elliptic solvers by ``elliptic.solver`` name (the iterative ones are in
#: dimswe.elliptic_solvers).
#:
#: :meta hide-value:
elliptic_solver_parameters = {
    'elliptic-direct': elliptic_direct,
    'elliptic-direct-singular': elliptic_direct_singular,
    'elliptic-minres': elliptic_minres,
}
