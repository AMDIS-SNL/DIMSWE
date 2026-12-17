"""Shared pytest fixtures."""
import os

import pytest

# A PETSc object on COMM_WORLD, held on every rank of an MPI run for the whole session (see
# pytest_configure). Never destroyed: it must outlive the interpreter's atexit handlers.
_PETSC_COMM_WORLD_HOLDER = None


def _mpi_launch_size():
    """Number of ranks of the MPI launch this process belongs to, read from the launcher's
    environment (Open MPI: OMPI_COMM_WORLD_SIZE, MPICH/Hydra: PMI_SIZE); 1 without a launcher.

    Read from the environment so that serial runs (including pytest-xdist workers and runs
    without Firedrake) never import mpi4py or PETSc here.
    """
    for name in ('OMPI_COMM_WORLD_SIZE', 'PMI_SIZE'):
        if name in os.environ:
            return int(os.environ[name])
    return 1


def pytest_configure(config):
    """Under mpiexec with PETSc < 3.26.2, keep PETSc's inner COMM_WORLD communicator alive on
    every rank, so the ranks cannot deadlock at interpreter exit.

    PETSc 3.26.0 and 3.26.1 (the Firedrake 2026.10.0 release image) leak objects that are queued
    for garbage collection while PetscGarbageCleanup() is destroying other objects (fixed in
    PETSc 3.26.2, src/sys/objects/garbage.c). Python's garbage collection runs at different times
    on different ranks, so a leaked object can keep PETSc's inner communicator of COMM_WORLD alive
    on one rank while the other ranks free theirs. At exit, petsc4py calls PetscGarbageCleanup on
    COMM_WORLD: ranks without an inner communicator first create one (a collective
    MPI_Comm_dup), while the others go straight to the MPI_Allreduce of the cleanup, and the
    run hangs after pytest has finished. CI's release MPI job hung this way in about a third of
    its runs (py-spy stacks: PetscCommDuplicate/MPI_Comm_dup on one rank,
    GarbageKeyAllReduceIntersect_Private/MPI_Allreduce on the other).

    Holding one PETSc object on COMM_WORLD from before any test runs keeps the inner
    communicator alive on all ranks, so every rank takes the same path through the cleanup.
    Remove once the Firedrake release ships PETSc >= 3.26.2.
    """
    global _PETSC_COMM_WORLD_HOLDER
    if _mpi_launch_size() < 2:
        return
    # Import Firedrake first: it initialises PETSc with its own options (petsctools.init).
    import firedrake  # noqa: F401
    from firedrake.petsc import PETSc
    if tuple(PETSc.Sys.getVersion()) >= (3, 26, 2):
        return
    # Created collectively on all ranks, before any PETSc object on COMM_WORLD can be destroyed.
    _PETSC_COMM_WORLD_HOLDER = PETSc.Random().create(comm=PETSc.COMM_WORLD)

# Mesh type and logical faces per dimension, for the elliptic parameter builder.
_ELLIPTIC_MESH_TYPES = {1: 'line', 2: 'rectangle', 3: 'box'}
_ELLIPTIC_FACES = {1: [('left', 'x'), ('right', 'x')],
                   2: [('left', 'x'), ('right', 'x'), ('bottom', 'y'), ('top', 'y')],
                   3: [('left', 'x'), ('right', 'x'), ('bottom', 'y'), ('top', 'y'),
                       ('back', 'z'), ('front', 'z')]}
# Named BC sets: (periodic directions, BC on low faces, BC on high faces); None = all directions.
ELLIPTIC_BC_SETS = {
    'periodic': (None, None, None),
    'essential': ((), 'essential', 'essential'),
    'natural': ((), 'natural', 'natural'),
    'mixed': ((), 'essential', 'natural'),
    'partial-essential': (('x',), 'essential', 'essential'),
    'partial-natural': (('x',), 'natural', 'natural'),
}


def make_elliptic_parameters(dim, complex, k, bcs, n=8, order=2, problem='sine',
                             harmonic_constraint='lagrange', solver='elliptic-direct', family='Q',
                             simplicial=None, **problem_cfg):
    """Parameter dictionary for an EllipticProblem (no Firedrake objects are created).

    Args:
        dim, complex, k: dimension, 2D complex ('grad-curl' | 'curl-div', ignored otherwise) and
            form degree.
        bcs: a name from ELLIPTIC_BC_SETS ('mixed' = essential on the low faces, natural on the
            high faces; 'partial-*' = periodic in x, the given type elsewhere), or a tuple
            (periodic directions, {face: type}).
        n, order: cells per direction and polynomial order.
        family: FEEC family (Q, P-, P+, S-, S); simplicial defaults to True for P-/P+.
        problem: elliptic-problem name; extra keyword arguments go into that section.
    """
    if simplicial is None:
        simplicial = family in ('P-', 'P+')
    if isinstance(bcs, tuple):
        periodic, face_cfg = bcs
    else:
        periodic, low, high = ELLIPTIC_BC_SETS[bcs]
        periodic = ('x', 'y', 'z')[:dim] if periodic is None else periodic
        face_cfg = {}
        for i, (name, direction) in enumerate(_ELLIPTIC_FACES[dim]):
            if direction not in periodic:
                face_cfg[name] = low if i % 2 == 0 else high
    if periodic and n < 3:
        # Firedrake's periodic meshes need at least 3 cells per periodic direction.
        raise ValueError("periodic elliptic test meshes need n >= 3, got n = " + str(n))
    problem_section = {'name': problem, 'Lx': 1.0, 'Ly': 1.25, 'Lz': 0.75}
    problem_section.update(problem_cfg)
    return {
        'mesh': {'type': _ELLIPTIC_MESH_TYPES[dim], 'nx': n, 'ny': n, 'nz': n, 'simplicial_cells': simplicial,
                 'periodic_directions': list(periodic)},
        'spatial-discretization': {'family': family, 'order': order, 'lump_mass': False},
        'model': {'type': 'elliptic'},
        'elliptic': {'form_degree': k, 'complex': complex, 'boundary_conditions': face_cfg,
                     'boundary_data': 'exact', 'harmonic_forms': 'auto',
                     'harmonic_constraint': harmonic_constraint, 'solver': solver},
        'elliptic-problem': problem_section,
        'output': {'loglevel': 0},
    }


@pytest.fixture
def elliptic_parameters():
    """Builder for elliptic parameter dictionaries (see make_elliptic_parameters)."""
    return make_elliptic_parameters


# Mesh types of the advection-model test parameters, per dimension and periodicity.
_ADVECTION_MESH_TYPES = {(1, True): 'line-periodic', (2, True): 'rectangle-periodic', (3, True): 'box-periodic',
                         (1, False): 'line', (2, False): 'rectangle', (3, False): 'box'}


def make_advection_parameters(dim=2, quantities=None, ic='advection-translation', periodic=True, n=4, order=2,
                              simplicial=False, ics=None, **model):
    """Parameter dictionary of an advection model (TODO-advection-model; no Firedrake objects are created).

    Args:
        dim: spatial dimension.
        quantities: the model.quantities list (default: a density and a 0-form).
        ic: the initial-conditions name.
        periodic: a fully periodic mesh, or a bounded one with every face natural.
        n, order, simplicial: cells per direction, polynomial order and simplicial cells.
        ics: extra initial-conditions keys.
        model: extra model keys (velocity_space, velocity_mode, ...).
    """
    if quantities is None:
        quantities = [{'name': 'rho'}, {'name': 'phi', 'degree': 0}]
    faces = {1: ['left', 'right'], 2: ['left', 'right', 'bottom', 'top'],
             3: ['left', 'right', 'bottom', 'top', 'back', 'front']}[dim]
    model_cfg = {'type': 'advection', 'quantities': quantities, 'forcing_terms': [],
                 'boundary_conditions': {} if periodic else {face: 'natural' for face in faces}}
    model_cfg.update(model)
    ic_cfg = {'name': ic}
    ic_cfg.update(ics or {})
    return {
        'mesh': {'type': _ADVECTION_MESH_TYPES[(dim, periodic)], 'nx': n, 'ny': n, 'nz': n,
                 'simplicial_cells': simplicial, 'dim': dim},
        'spatial-discretization': {'family': 'P-' if simplicial else 'Q', 'order': order, 'lump_mass': False,
                                   'alpha_s': 1.0},
        'model': model_cfg,
        'initial-conditions': ic_cfg,
        'timestepping': {'method': 'RK4', 'dt_type': 'direct', 'dt': 0.01, 'num_steps': 2},
        'output': {'loglevel': 0, 'output_freq': 1, 'stat_freq': 1, 'outfile_name': 'advection',
                   'output_aux_vars': False},
    }


@pytest.fixture
def advection_parameters():
    """Builder for advection-model parameter dictionaries (see make_advection_parameters)."""
    return make_advection_parameters
