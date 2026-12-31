"""Version-portable access to Firedrake internals that changed with pyop3 (Firedrake main).

Firedrake main replaced PyOP2 with pyop3. DIMSWE runs on both: the analytic models on releases
and main, the learned components (dimswe.ml) on main. Every access to an internal whose API
changed goes through a helper here (or, for Dat values, dimswe.numpy_helpers), so the two code
paths live in one place:

- field index sets of a mixed space: ``space.dof_dset.field_ises`` (PyOP2) or
  ``space.field_ises`` (pyop3);
- zeroing: on pyop3 ``Dat.zero()`` and ``Dat.assign()`` are lazy by default (they return an
  unexecuted Assignment), so ``func.dat.zero()`` silently does nothing there. Function.zero()
  and Cofunction.zero() are eager on both;
- cell-to-node arrays: ``space.cell_node_map().values`` (PyOP2) or ``space.cell_node_list``
  (pyop3, where ``cell_node_map`` is a property holding an op3.Map);
- the trimmed serendipity elements (family S-): usable since FIAT defines them by moments
  (trimmed_serendipity_available).

Boundary facet markers are read from the DMPlex label directly (dimswe.boundary_conditions),
which both versions share.
"""
import functools


@functools.lru_cache(maxsize=None)
def trimmed_serendipity_available():
    """True if the installed FIAT can build the trimmed serendipity spaces SminusCurl/SminusDiv in 2D.

    firedrakeproject/fiat#341 and #343 (2026-12-22, on FIAT main) repaired these elements and gave
    them moment degrees of freedom. Before, they had no dual basis, and at order 1 they had 5 basis
    functions instead of 4 and could not be tabulated.

    The check asks FInAT for the dual basis at order 1, so it goes by feature and not by version
    number. It needs no mesh and compiles nothing. FIAT and FInAT are imported here because
    importing this module must not need them.
    """
    import finat
    from FIAT.reference_element import UFCQuadrilateral
    try:
        for element in (finat.TrimmedSerendipityCurl, finat.TrimmedSerendipityDiv):
            element(UFCQuadrilateral(), 1).dual_basis
    except Exception:
        # Which exception an old FIAT raises depends on its version (NotImplementedError,
        # AttributeError or ValueError); each of them means the elements cannot be used.
        return False
    return True


def field_index_sets(space):
    """Return the PETSc index sets of the fields of a (mixed) function space, in field order."""
    field_ises = getattr(space, 'field_ises', None)
    if field_ises is not None:
        return list(field_ises)
    return list(space.dof_dset.field_ises)


def zero_function(func):
    """Set all values of a Function or Cofunction to zero, eagerly, on both data layers.

    Uses func.zero() (eager in every Firedrake version); objects without it (test stand-ins)
    fall back to func.dat.zero().
    """
    zero = getattr(func, 'zero', None)
    if callable(zero):
        zero()
    else:
        func.dat.zero()


def cell_node_array(space):
    """Return the (ncells, nodes_per_cell) array of node numbers of each owned cell."""
    if hasattr(space, 'cell_node_map_dat'):
        # pyop3: cell_node_map is a property (an op3.Map); the numbers are in cell_node_map_dat
        return space.cell_node_list
    return space.cell_node_map().values
