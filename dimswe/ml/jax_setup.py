"""Import JAX for DIMSWE's learned components, in double precision.

Firedrake works in float64, and the learned components differentiate their networks up to third
order, so JAX's default float32 is not acceptable (Firedrake's JaxOperator also warns about it).
"""

from .compat import IncompatibleFiredrakeError, incompatibility_message


def import_jax():
    """Import JAX, enable float64, and return the jax module.

    Raises:
        IncompatibleFiredrakeError: if JAX is not installed, with the same explanation as the
            Firedrake/UFL check (analytic models are unaffected).
    """
    try:
        import jax
    except ImportError as error:
        raise IncompatibleFiredrakeError(incompatibility_message(["JAX is not installed"])) from error
    jax.config.update("jax_enable_x64", True)
    return jax
