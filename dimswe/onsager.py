"""Onsager matrices of the thermoviscous metric bracket in triangular factors (plans/thermoviscous-metric-plan.md, section 2).

The dissipative closure of the moist thermal shallow-water equations has two coupled channels:

- the *vector* channel: fluxes ``J_a = Σ_b (K_ab I + K'_ab J_⊥) X_b`` of heat and water, with ``K`` symmetric and
  ``K'`` antisymmetric in the species, and the Hermitian matrix ``K + iK'`` positive semidefinite;
- the *scalar* channel: the reaction rates and the viscous pressure, ``(j_ρ, p_v) = 𝕃 (A_ρ, −∇·u/T)`` with ``𝕃``
  symmetric positive semidefinite.

Both are written here as sums of squares, so nothing has to be constrained:

- ``K + iK' = U D U^H`` with ``D`` diagonal and non-negative and ``U`` unit lower triangular in the order ``CHANNELS``
  (heat, vapour, cloud, rain). The entry ``U_ab = s_ab + i s'_ab`` (row a below column b) is the *slope* of species a
  on channel b: the flux of a carries the flux of channel b in the ratio ``s_ab``. ``s'`` is the rotation-odd part.
  Any real slopes give an admissible matrix, and every admissible matrix with a positive diagonal ``D`` has such
  slopes (``factor_transport_matrix``).
- ``𝕃 = 𝕃_bb a aᵀ + diag(𝕃̂, 0)`` with ``a = (a_ρ, 1)`` and ``𝕃̂`` positive semidefinite on the reactions
  (``split_scalar_matrix``). The first term is the bulk channel of the thermoviscous bracket, the second belongs to
  ``threewaymetric``.

``i`` acts on vectors of the plane as the rotation ``J_⊥ (x, y) = (−y, x)``.

The combination of forces (``combine_forces``) uses only ``+`` and ``*``, so the same code runs on numpy arrays and
on UFL expressions. This module needs neither Firedrake nor UFL.
"""
import numpy as np

from .thermodynamics import condensate_factor

#: The channels of the vector part in elimination order (a species' slopes refer to the channels before it).
CHANNELS = ('theta', 'v', 'c', 'r')

#: Name, species a and channel b of every slope, the entries of U below the diagonal.
SLOPES = tuple((a + '_' + b, a, b) for i, a in enumerate(CHANNELS) for b in CHANNELS[:i])
SLOPE_NAMES = tuple(name for name, _, _ in SLOPES)

#: The reactions that can couple to the bulk channel, and the two species each converts.
BULK_REACTIONS = {'cv': ('c', 'v'), 'rv': ('r', 'v'), 'cr': ('c', 'r')}


def _is_zero(value):
    """True for a slope that is absent or the plain number 0 (a UFL or array value counts as present)."""
    return value is None or (isinstance(value, (int, float)) and value == 0)


def _check_names(values, allowed, what):
    """Raise ValueError for names that are not allowed."""
    unknown = sorted(set(values) - set(allowed))
    if unknown:
        raise ValueError('unknown ' + what + ' ' + str(unknown) + '; allowed: ' + str(list(allowed)))


# --------------------------------------------------------------------------------- vector channel
def combine_forces(forces, slopes, odd_slopes, rotate_transpose):
    """The channel forces ``Z_b = X_b + Σ_{a>b} (s_ab + s'_ab J_⊥ᵀ) X_a``, i.e. ``Z = U^H X``.

    With ``K + iK' = U D U^H`` the quadratic form is ``Σ_b D_b |Z_b|²``.

    Args:
        forces: ``{species: X_a}`` for the species of CHANNELS; a missing or None entry is zero.
        slopes: ``{name: s_ab}`` with names of SLOPE_NAMES (missing: 0).
        odd_slopes: ``{name: s'_ab}``, the rotation-odd parts (missing: 0).
        rotate_transpose: function applying ``J_⊥ᵀ (x, y) = (y, −x)`` to a force (only called for odd slopes).

    Returns:
        ``{channel: Z_b}``, with None for a channel whose force is zero.
    """
    _check_names(slopes, SLOPE_NAMES, 'slopes')
    _check_names(odd_slopes, SLOPE_NAMES, 'odd slopes')
    combined = {channel: forces.get(channel) for channel in CHANNELS}
    for name, a, b in SLOPES:
        force = forces.get(a)
        if force is None:
            continue
        for value, vector in ((slopes.get(name), lambda: force), (odd_slopes.get(name), lambda: rotate_transpose(force))):
            if _is_zero(value):
                continue
            term = value * vector()
            combined[b] = term if combined[b] is None else combined[b] + term
    return combined


def transport_matrix(diagonal, slopes=None, odd_slopes=None):
    """``(K, K')`` from the triangular factors (numbers), for reports and tests.

    Args:
        diagonal: ``{channel: D_b}`` (missing: 0).
        slopes, odd_slopes: as for combine_forces.

    Returns:
        two 4 × 4 numpy arrays in the order CHANNELS: K (symmetric) and K' (antisymmetric).
    """
    slopes, odd_slopes = slopes or {}, odd_slopes or {}
    _check_names(diagonal, CHANNELS, 'channels')
    _check_names(slopes, SLOPE_NAMES, 'slopes')
    _check_names(odd_slopes, SLOPE_NAMES, 'odd slopes')
    factor = np.eye(len(CHANNELS), dtype=complex)
    for name, a, b in SLOPES:
        factor[CHANNELS.index(a), CHANNELS.index(b)] = slopes.get(name, 0.0) + 1j * odd_slopes.get(name, 0.0)
    weights = np.array([float(diagonal.get(channel, 0.0)) for channel in CHANNELS])
    if np.any(weights < 0):
        raise ValueError('the diagonal coefficients must be >= 0, got ' + str(dict(diagonal)))
    matrix = factor @ np.diag(weights) @ factor.conj().T
    return matrix.real, matrix.imag


def factor_transport_matrix(K, K_odd=None):
    """The triangular factors of an admissible ``(K, K')``: the inverse of transport_matrix.

    Args:
        K: symmetric 4 × 4 array in the order CHANNELS.
        K_odd: antisymmetric 4 × 4 array (default 0).

    Returns:
        (diagonal, slopes, odd_slopes) as dicts over CHANNELS and SLOPE_NAMES.

    Raises:
        ValueError: ``K + iK'`` is not Hermitian or not positive definite (a singular matrix has no unique slopes).
    """
    K = np.asarray(K, dtype=float)
    K_odd = np.zeros_like(K) if K_odd is None else np.asarray(K_odd, dtype=float)
    matrix = K + 1j * K_odd
    if not np.allclose(matrix, matrix.conj().T, rtol=0, atol=1e-12 * np.abs(matrix).max()):
        raise ValueError("K must be symmetric and K' antisymmetric in the species")
    try:
        cholesky = np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError:
        raise ValueError("K + iK' is not positive definite") from None
    pivots = np.diag(cholesky).real
    factor = cholesky / pivots[None, :]
    entries = {name: factor[CHANNELS.index(a), CHANNELS.index(b)] for name, a, b in SLOPES}
    return (dict(zip(CHANNELS, pivots ** 2)), {name: value.real for name, value in entries.items()},
            {name: value.imag for name, value in entries.items()})


# --------------------------------------------------------------------------------- scalar channel
def split_scalar_matrix(matrix):
    """Split ``𝕃`` (reactions first, bulk last) into ``𝕃_bb a aᵀ + diag(𝕃̂, 0)``.

    Args:
        matrix: symmetric positive semidefinite array with a positive last diagonal entry ``𝕃_bb``.

    Returns:
        (𝕃_bb, a without its last entry 1, 𝕃̂): 𝕃̂ is the Schur complement, positive semidefinite with 𝕃.
    """
    matrix = np.asarray(matrix, dtype=float)
    bulk = matrix[-1, -1]
    if not bulk > 0:
        raise ValueError('the bulk entry must be positive to couple reactions to it, got ' + repr(bulk))
    coupling = matrix[:-1, -1] / bulk
    return bulk, coupling, matrix[:-1, :-1] - bulk * np.outer(coupling, coupling)


# --------------------------------------------------------------- factors that vanish with the species
def species_factors(mixing_ratios, scale):
    """``χ_α = q_α/(q_α + q_s)``, which lets a coupling act only on water that is there.

    Args:
        mixing_ratios: ``{'v': q_v, 'c': q_c, 'r': q_r}`` (missing species are skipped).
        scale: ``q_s > 0``.

    Returns:
        ``{species: χ_α}``, in [0, 1), 0 for ``q_α <= 0`` and linear in ``q_α`` near 0.
    """
    return {species: condensate_factor(q, scale) for species, q in mixing_ratios.items() if q is not None}


def limited_slopes(slopes, factors):
    """The slopes times the factor of the species whose flux they carry (row a of ``U``)."""
    species = {name: a for name, a, _ in SLOPES}
    return {name: value * factors[species[name]] for name, value in slopes.items() if not _is_zero(value)}


def limited_bulk_coupling(coupling, factors):
    """The bulk couplings ``a_ρ`` times the factors of both species of the reaction.

    So a coupled rate vanishes when either species is missing: the coupling can grow or shrink a cloud, but not
    start one (decided in review, plan section 12).
    """
    _check_names(coupling, BULK_REACTIONS, 'bulk couplings')
    return {name: value * factors[BULK_REACTIONS[name][0]] * factors[BULK_REACTIONS[name][1]]
            for name, value in coupling.items() if not _is_zero(value)}


# ------------------------------------------------------------------- physical coefficients to mobilities
def heat_mobility(entropy, h, theta, kappa):
    """``D_θ = h κ_θ/(−η_θθ)``, so that ``J_θ = −h κ_θ (∇θ − (η_θ/η_θθ) ∇ln ϖ)``.

    ``κ_θ`` is the diffusivity of buoyancy. The force is ``X_θ = ϖ ∇(1/T) = ∇η_θ − η_θ ∇ln ϖ``, so conduction acts on
    the temperature, which contains the depth. The conductivity κ of the paper's example ``K_θθ = h κ T²/ϖ²``
    corresponds to ``κ = κ_θ g/α`` at ``θ = g`` for the DIMSWE entropy.

    Args:
        entropy: a MoistEntropy.
        h: depth.
        theta: buoyancy.
        kappa: buoyancy diffusivity ``κ_θ >= 0``.
    """
    return h * kappa / (-entropy.eta_thetatheta(theta))


def vapour_mobility(entropy, h, qv, diffusivity):
    """``D_v = h D_v/(−η_vv)``, so that ``J_v = −h D_v ∇q_v`` (the force is ``X_v = ∇η_{q_v} = η_vv ∇q_v``)."""
    return h * diffusivity / (-entropy.eta_moist_qvqv(qv))
