"""The metric bracket ``hyperthermoviscousmetric``: fourth-order dissipation that conserves the total energy (CF, LP and H1).

It is the biharmonic counterpart of ``thermoviscousmetric`` and the thermodynamically consistent one of the forcing term ``hyperviscosity``: a filter of the
scales of the mesh whose strength falls with ``Δ^s``, but the kinetic energy that it takes becomes heat. The construction is that of the fourth-order
dissipative brackets of GEMINA-DEC for the compressible Euler equations (its ``plans/fourth-order-dissipative-bracket.md``). The bracket is a sum of squares of
forces with two derivatives, each projected against the energy (``R = F_th/H_th``)::

    viscosity     Z_v[F] = Δ F_M − R Δu                                            weight ν₄ h T
    conduction    Z_θ[F] = X_θ + s_vθ X_v + s_cθ X_c + s_rθ X_r,   X_θ = H_th Δ R    weight κ₄ h/(−η_θθ)
    vapour        Z_q[F] = X_v + s_cv X_c + s_rv X_r,              X_a = Δ F_a − R Δ H_a    weight D₄ h/(−η_vv)
    depth         Z_h[F] = Σ_i c_i (Δ F_i − R Δ H_i),              c = (1, u, θ, q)       weight D₄ T/θ

All forces vanish for the energy. Without the slopes ``s`` the tendencies are::

    ∂t m = −ν₄ Δ(h Δu),     B_S ∂t S = ν₄ h |Δu|² + κ₄ Δ(W Δ(1/T)),     W = h B_S²/(−η_θθ),     ∂t Q_v = −D₄ Δ(h Δq_v)

and ``W Δ(1/T) ≈ −h B_S Δθ`` at uniform depth, so κ₄ is the hyperdiffusivity of buoyancy.

- **Depth smoothing** is a mass flux that carries the momentum, buoyancy, water and tracers of the fluid with it, ``c`` in the last line. ``Z_h`` is then
  ``−(θ/T) Δ(h + b)`` at uniform buoyancy, up to products of gradients, so ``∂t h = −D₄ Δ²(h + b)``: it smooths the free surface. A lake at rest over
  topography stays at rest, and uniform velocities, buoyancies and tracers stay uniform (the buoyancy up to the heat).
- **Cross effects** are the slopes between heat and water of ``thermoviscousmetric`` (dimswe.onsager). Its other couplings have no counterpart here: the fourth-order
  forces of heat and water are scalars, which a rotation does not change, and that of the viscosity is a vector, which no isotropic law couples to scalars.
- **Cloud and rain** diffuse neutrally, ``∂t Q = −D₄ Δ(h Δq)``, outside the bracket, as in ``thermoviscousmetric``.

**Discretization.** As in ``hyperviscosity`` each Laplacian is an auxiliary variable, here with the weight in its test function::

    (Ŷ, lap) = −z(√w Ŷ; S),      (x̂, ∂t x) = −k z(√w lap; x̂),

where ``z(φ; F)`` is the weak form of ``−∫ φ Z[F]``, made of weak negative Laplacians ``a(φ c, F_i) − a(φ R c, H_i)``: Galerkin for continuous variables, symmetric interior
penalty for discontinuous ones (dimswe.dissipative_forms). For the viscosity ``Δu`` is the auxiliary variable, and its heat is ``ν₄ (Ŝ/B_S, |lap_v|²)``.
Three things follow, before time discretization and for any weights:

- total energy, mass, water, tracers and (LP) momentum are exact, because ``z(φ; H) = 0`` and ``a(φ, 1) = 0``, with the same rule in both equations;
- the bracket is a sum of squares, ``(S, S) = ν₄ ∫ R |lap_v|² + Σ k ∫ lap²``. No inverse inequality or penalty is needed for its sign (the penalty
  makes ``a`` coercive, so that nothing but uniform fields escapes the filter);
- the mass matrix of the auxiliary variables does not depend on the state. On squares it is diagonal (with
  the nodal bases that the spaces have), so each solve is a division; on triangles it is inverted once.

**Spaces.** Each auxiliary variable is in the space of the variable that it belongs to. Then the operator is the square of
a weak Laplacian and has the full order of the space. Other choices that look natural do not converge: the broken H(div) space for the RT velocities on triangles,
although it has no global solve, and the space whose nodes are the points of the quadrature rule (spikes/hyperthermoviscous/README.md).
"""
import dataclasses
import math
import warnings

import numpy as np

from .metric_brackets import MassFluxProjection, mesh_stiffness_factors, pointwise_state_features, smallest_cell_size
from .hamiltonians import pointwise_B_S, pointwise_B_S_aux_names
from .meshes import is_surface_mesh, largest_cell_size
from .network_config import parse_network_config
from .onsager import transport_matrix
from .operators import BracketBase, ForcingBase, FunctionalBase
from .rk_tableaux import EXPLICIT_TABLEAUX
from .thermoviscous import STIFFNESS_CONSTANTS, VELOCITIES, DiffusiveTimeStep, TransportNetworkConfig, _number, lie_split_stage, rule_degree

HYPERTHERMOVISCOUSMETRIC = 'hyperthermoviscousmetric'

#: the strengths ``c`` of the coefficients ``c Δ^s``: of the velocity, buoyancy, vapour, cloud, rain and depth
STRENGTHS = ('c_nu4', 'c_kappa4', 'c_Dv4', 'c_Dc4', 'c_Dr4', 'c_Dh4')
#: the slopes of the cross effects: ``s4_a_b`` lets species a be carried by the flux of channel b (dimswe.onsager)
SLOPES = ('s4_v_theta', 's4_c_theta', 's4_r_theta', 's4_c_v', 's4_r_v')
#: every optimizable coefficient, in parameter order
HYPER_COEFFS = STRENGTHS + SLOPES + ('divergence', 'exponent')
#: the strength of the channel that a slope acts through
_CARRIER = {name: 'c_kappa4' if name.endswith('theta') else 'c_Dv4' for name in SLOPES}
#: the water densities of the moist model
WATER = ('Qv', 'Qc', 'Qr')
#: coefficients that need water
_WET = ('c_Dv4', 'c_Dc4', 'c_Dr4') + SLOPES
#: the exponent ``s`` when it is not given: that of the ``hyperviscosity`` of the example cfgs
DEFAULT_EXPONENT = 3.2
#: bounds of an optimized exponent, as for ``hyperviscosity``
EXPONENT_BOUNDS = (2.0, 4.0)
#: optimizer scale of a strength that starts at 0: the value of the double-vortex cfgs for ``hyperviscosity``
_TYPICAL_STRENGTH = 0.018
_BLOCK_KEYS = HYPER_COEFFS + ('velocity', 'coupling_scale', 'penalty', 'treat_as_coeffs', 'coeffs', 'networks')

#: The aux variable of each strength: the weighted Laplacian (module docstring), and the state variable whose space it is in (None: the thermodynamic density).
LAPLACIANS = {'c_nu4': 'lap_v', 'c_kappa4': 'lap_T', 'c_Dv4': 'lap_Qv', 'c_Dc4': 'lap_Qc', 'c_Dr4': 'lap_Qr', 'c_Dh4': 'lap_h'}
VELOCITY_LAPLACIAN = LAPLACIANS['c_nu4']
_LAPLACIAN_OF = {'c_Dv4': 'Qv', 'c_Dc4': 'Qc', 'c_Dr4': 'Qr', 'c_Dh4': 'h'}
#: the strengths that are channels of the bracket with a scalar force, and the processes that the statistics name after them
SCALAR_CHANNELS = {'c_kappa4': 'hyperconduction', 'c_Dv4': 'hyperdiffusion', 'c_Dh4': 'depth_smoothing'}
#: cloud and rain, which no entropy depends on, by the strength of their neutral diffusion
NEUTRAL = {'c_Dc4': 'Qc', 'c_Dr4': 'Qr'}
#: Name of the dependent aux variable of the viscosity in terms of ``v``: the tendency of the velocity (``velocity: U``).
HYPERVISCOUS_MOMENTUM = 'momentum_hyperviscous'


def smooths_depth(parameters):
    """Whether ``model.metric_bracket`` lists this bracket with depth smoothing, which reads the entropy's derivative in the depth."""
    names = (parameters.get('model') or {}).get('metric_bracket') or []
    names = [names] if isinstance(names, str) else names
    return HYPERTHERMOVISCOUSMETRIC in names and parse_hyperthermoviscous_config(parameters).active('c_Dh4')


# ----------------------------------------------------------------------------------------- configuration
@dataclasses.dataclass(frozen=True)
class HyperThermoviscousConfig:
    """The parsed ``hyperthermoviscousmetric`` block.

    Attributes:
        values: ``{coefficient: value}`` for every name of HYPER_COEFFS. The strengths are pure numbers: lengths are in units of the domain
            and velocities in units of ``c``. ``divergence`` is the extra weight of the divergence in the Laplacian of the velocity.
        coupling_scale: ``q_s`` of the factors ``q/(q + q_s)`` that switch the slopes off with the water that they move.
        velocity: ``'F'``, ``'U'`` or None when not given (HyperThermoViscousMetricBracket).
        penalty: ``C >= 1`` of the interior-penalty form.
        coeffs: the optimizable coefficients, in parameter order (empty: none).
        network: TransportNetworkConfig with its outputs resolved, or None.
    """

    values: dict
    coupling_scale: float = 0.01
    velocity: str | None = None
    penalty: float = 1.0
    coeffs: tuple = ()
    network: TransportNetworkConfig | None = None

    def active(self, name):
        """True when a coefficient acts: it is not zero, or it is optimized."""
        return self.values[name] != 0 or name in self.coeffs

    @property
    def slopes(self):
        """The slopes that act, in parameter order."""
        return tuple(name for name in SLOPES if self.active(name) or (self.network is not None and name in self.network.outputs))


def _select_coeffs(block, values):
    """The optimizable coefficients: those listed in ``coeffs``, or the nonzero ones without the exponent.

    On one mesh ``c`` and ``s`` have the same effect, so the exponent is optimized only when it is listed.
    """
    where = HYPERTHERMOVISCOUSMETRIC
    requested, treat_as_coeffs = block.get('coeffs') or (), block.get('treat_as_coeffs', False)
    if not isinstance(requested, (list, tuple)):
        raise ValueError(where + '.coeffs must be a list of coefficient names, got ' + repr(requested))
    if not isinstance(treat_as_coeffs, bool):
        raise ValueError(where + '.treat_as_coeffs must be true or false, got ' + repr(treat_as_coeffs))
    unknown = [name for name in requested if name not in HYPER_COEFFS]
    if unknown:
        raise ValueError(where + '.coeffs may contain ' + str(list(HYPER_COEFFS)) + ', got ' + str(unknown))
    if not treat_as_coeffs:
        return ()
    requested = tuple(requested) or tuple(name for name in HYPER_COEFFS if values[name] != 0 and name != 'exponent')
    if not requested:
        raise ValueError(where + '.treat_as_coeffs: every coefficient is 0, so list the ones to optimize in coeffs')
    return tuple(name for name in HYPER_COEFFS if name in requested)


def _resolve_network(network, values):
    """Check the network's entry against the strengths and list its outputs (None without a network)."""
    if network is None:
        return None
    where = HYPERTHERMOVISCOUSMETRIC + '.networks.transport'
    outputs, allowed = network.outputs or (), STRENGTHS + SLOPES
    if not isinstance(outputs, (list, tuple)):
        raise ValueError(where + '.outputs must be a list of coefficient names, got ' + repr(outputs))
    unknown = [name for name in outputs if name not in allowed]
    if unknown:
        raise ValueError(where + '.outputs may contain ' + str(list(allowed)) + ', got ' + str(unknown))
    outputs = tuple(name for name in allowed if (name in outputs if outputs else values[name] != 0))
    zero = [name for name in outputs if name in STRENGTHS and values[name] == 0]
    if zero:
        raise ValueError(where + ' multiplies ' + ', '.join(zero) + ', so the value in the cfg must be positive')
    if not outputs:
        raise ValueError(where + ': every coefficient is 0, so there is nothing to learn')
    if network.strain_features is not False:
        # the forms contain the gradients of the factors, which would be second derivatives of the velocity
        raise ValueError(where + '.strain_features is not available: the factors would depend on derivatives of the velocity, and the bracket '
                         'differentiates them')
    max_factor = _number({'max_factor': network.max_factor}, 'max_factor', None, where)
    if not max_factor > 1:
        raise ValueError(where + '.max_factor must be > 1, got ' + repr(max_factor))
    return dataclasses.replace(network, outputs=outputs, max_factor=max_factor)


def parse_hyperthermoviscous_config(parameters):
    """Parse and check the ``hyperthermoviscousmetric`` block.

    Args:
        parameters: the full cfg dict.

    Returns:
        HyperThermoviscousConfig.

    Raises:
        ValueError: unknown entries, values of the wrong type or out of range, or nothing to optimize or to learn.
    """
    where = HYPERTHERMOVISCOUSMETRIC
    block = parameters.get(where) or {}
    if not isinstance(block, dict):
        raise ValueError(where + ' must be a mapping, got ' + repr(block))
    unknown = sorted(set(block) - set(_BLOCK_KEYS))
    if unknown:
        raise ValueError('unknown ' + where + ' keys ' + str(unknown) + '; allowed: ' + str(list(_BLOCK_KEYS)))
    values = {name: _number(block, name, DEFAULT_EXPONENT if name == 'exponent' else 0.0, where) for name in HYPER_COEFFS}
    negative = [name for name in HYPER_COEFFS if values[name] < 0 and name not in SLOPES]
    if negative:
        raise ValueError(where + ': ' + ', '.join(negative) + ' must be >= 0')
    penalty = _number(block, 'penalty', 1.0, where)
    if penalty < 1:
        raise ValueError(where + '.penalty must be >= 1, or some fields escape the filter; got ' + repr(penalty))
    coupling_scale = _number(block, 'coupling_scale', 0.01, where)
    if not coupling_scale > 0:
        raise ValueError(where + '.coupling_scale must be positive, got ' + repr(coupling_scale))
    velocity = block.get('velocity')
    if velocity not in VELOCITIES + (None,):
        raise ValueError(where + '.velocity must be one of ' + str(list(VELOCITIES)) + ', got ' + repr(velocity))
    coeffs = _select_coeffs(block, values)
    network = _resolve_network(parse_network_config(where, 'transport', block.get('networks'), TransportNetworkConfig), values)
    config = HyperThermoviscousConfig(values, coupling_scale, velocity, penalty, coeffs, network)
    for name, carrier in {'divergence': 'c_nu4', **_CARRIER}.items():
        learned = name in coeffs or (network is not None and name in network.outputs)
        if (learned or values[name] != 0) and not config.active(carrier):
            message = where + ': ' + name + ' has no effect while ' + carrier + ' = 0'
            if learned:
                raise ValueError(message + ', so it cannot be optimized')
            warnings.warn(message, stacklevel=2)
    return config


def resolve_velocity(config, formulation, surface):
    """What the Laplacian of the velocity is taken of: ``'F'`` (the derivative ``F/h`` or ``u`` of the energy) or ``'U'`` (the velocity ``v``).

    As for ``thermoviscousmetric`` (dimswe.thermoviscous.resolve_velocity): where the depth varies ``F/h`` is not ``v``, so on surfaces, where solid-body rotation shall have no
    friction, CF and H1 use ``v``. On flat meshes CF has the choice, H1 uses ``F_v/h``. LP reads its velocity ``u`` everywhere.

    Raises:
        ValueError: ``'U'`` on LP or on H1 on a flat mesh, or ``'F'`` with CF or H1 on a surface.
    """
    if config.velocity == 'U' and formulation != 'cf' and not (formulation == 'h1' and surface):
        raise ValueError(HYPERTHERMOVISCOUSMETRIC + '.velocity: U is for the CF model (LP reads its velocity u already), and for H1 on surfaces')
    if formulation == 'lp':
        return 'F'
    if config.velocity == 'F' and surface:
        raise ValueError(HYPERTHERMOVISCOUSMETRIC + '.velocity: F is not available on surfaces: solid-body rotation would have friction where the depth varies')
    return 'U' if surface else config.velocity or 'F'


# ------------------------------------------------------------------------------------------ explicit time stepping
#: The square roots of the largest eigenvalues of the fourth-order operators, times Δx², on uniform meshes with penalty 1: (formulation, degree of the rule) →
#: (velocity with ``divergence`` 0, with 1, added by each unit above 1, heat). Where the auxiliary mass matrix is exact (LP) they are those of the second-order
#: operators. On H1 and CF it is the rule's, which is not exact for the degree of the space. On triangles Δx is the leg of a right
#: isosceles triangle of the cell's area, and the values are the largest over squares cut along one and along both diagonals. Measured by
#: spikes/hyperthermoviscous/spaces.py --constants and checked in tests/unit/test_hyperthermoviscous_metric.py.
FOURTH_ORDER_CONSTANTS = {('lp', 2): (120.0, 180.0, 72.0, 120.0), ('lp', 3): (437.0, 655.0, 288.0, 437.0),
                          ('cf', 2): (175.6, 175.6, 120.0, 120.0), ('cf', 3): (594.0, 594.0, 341.0, 437.0),
                          ('h1-lumped', 2): (48.0, 72.0, 26.1, 48.0), ('h1-lumped', 3): (149.0, 223.0, 90.0, 149.0),
                          ('h1', 2): (120.0, 180.0, 62.6, 120.0), ('h1', 3): (343.3, 514.3, 189.1, 343.3),
                          ('lp-triangle', 2): (202.0, 365.0, 173.0, 202.0), ('lp-triangle', 3): (743.0, 1309.0, 655.0, 743.0),
                          ('cf-triangle', 2): (284.0, 336.0, 64.0, 202.0), ('cf-triangle', 3): (887.0, 997.0, 171.0, 743.0),
                          ('cf-bdm', 2): (291.0, 338.0, 67.0, 202.0), ('cf-bdm', 3): (900.0, 1003.0, 172.0, 743.0),
                          ('h1-triangle', 2): (105.0, 181.0, 91.0, 105.0), ('h1-triangle', 3): (297.0, 542.0, 272.0, 297.0)}


def hyperdiffusive_constants(key, order, divergence=0.0):
    """The largest eigenvalues of the fourth-order operators times ``Δx⁴``: (velocity, heat), or None where they are not known.

    Between ``divergence`` 0 and 1 the square root is interpolated, and above it grows by a fixed amount per unit; both are bounds, as the largest
    eigenvalue is a convex function of that weight.

    Args:
        key, order: the key in FOURTH_ORDER_CONSTANTS.
        divergence: the extra weight of the divergence.
    """
    if (key, order) not in FOURTH_ORDER_CONSTANTS:
        return None
    start, one, slope, heat = FOURTH_ORDER_CONSTANTS[key, order]
    return (start + (one - start) * min(divergence, 1.0) + slope * max(divergence - 1.0, 0.0)) ** 2, heat ** 2


def scalar_stiffness(config, entropy, heat, water):
    """The largest eigenvalue times ``Δx⁴/Δ^s`` of the scalar processes: conduction, diffusion, depth smoothing and their cross effects.

    Around rest (h = θ = 1, ϖ = 1/2) the operator is ``Δ² M`` on ``(h, θ, q_v)``. The pressure couples the depth to the buoyancy: conduction acts on the temperature and depth
    smoothing on ``h + θ/2``. Entry ij of M is multiplied by the constants ``c_i c_j`` of the spaces. The vapour content is scanned as in
    dimswe.thermoviscous.transport_stiffness. Cloud and rain are carried along but drive nothing, apart from their own diffusion.

    Args:
        config: HyperThermoviscousConfig.
        entropy: the model's MoistEntropy with numeric parameters.
        heat, water: the constants of the second-order operators, those of ``S`` and ``h`` and those of the water.
    """
    values, moist = config.values, entropy.moist
    eta_theta, eta_thetatheta = float(entropy.eta_theta(1.0)), float(entropy.eta_thetatheta(1.0))
    largest, scale = max(values['c_Dc4'], values['c_Dr4']) * water ** 2, np.array([heat, heat, water])
    for qv in np.linspace(0.05, 1.2, 24) if moist else (0.0,):
        eta_vv = float(entropy.eta_moist_qvqv(qv)) if moist else -1.0
        slope = values['s4_v_theta'] * qv / (qv + config.coupling_scale)
        K = transport_matrix({'theta': values['c_kappa4'] / -eta_thetatheta, 'v': values['c_Dv4'] / -eta_vv}, {'v_theta': slope})[0][:2, :2]
        # the forces of heat and vapour for (h, θ, q_v)
        forces = np.array([[-eta_theta, eta_thetatheta, 0.0], [0.0, 0.0, eta_vv]])
        rate = np.vstack([values['c_Dh4'] * np.array([1.0, 0.5, 0.0]), -K @ forces])
        largest = max(largest, np.abs(np.linalg.eigvals(scale[:, None] * rate * scale[None, :])).max())
    return float(largest)


def hyperdiffusive_time_step(parameters, config, key, order, cell_size, spacing, dt, entropy, factors=(1.0, 1.0, 1.0, 1.0)):
    """The explicit stability rule of the stage: ``dt_sub · λ_max ≤ β_R`` with ``λ_max = C² Δ^s max(c_nu4 ĉ_v, scalar_stiffness)/Δx⁴``.

    Args:
        parameters: the full cfg dict.
        config: HyperThermoviscousConfig.
        key, order: as in hyperdiffusive_constants.
        cell_size: Δx, the smallest cell.
        spacing: Δ, the spacing of the nodes in ``Δ^s``.
        dt: the full time step.
        entropy: the model's MoistEntropy with numeric parameters.
        factors: those of the second-order constants on surfaces (dimswe.thermoviscous.surface_stiffness_factors); they enter squared.

    Returns:
        DiffusiveTimeStep, or None when the rule is not known: orders without constants, a method without tableau, no numeric ``dt``, or no stage for the bracket.
    """
    method = (parameters.get('timestepping') or {}).get('method')
    stage = lie_split_stage(parameters, HYPERTHERMOVISCOUSMETRIC) if method == 'LieSplit' else (method, 1)
    constants = hyperdiffusive_constants(key, order, config.values['divergence'])
    if stage is None or stage[0] not in EXPLICIT_TABLEAUX or constants is None or isinstance(dt, bool) or not isinstance(dt, (int, float)):
        return None
    viscous = config.values['c_nu4'] * constants[0] * max(factors[0], factors[1]) ** 2
    # the water has the constant of second-order diffusion (on H1 it has other spaces than the heat), and its auxiliary mass matrix is exact
    water = STIFFNESS_CONSTANTS[key, order][3]
    strongest = max(viscous, scalar_stiffness(config, entropy, math.sqrt(constants[1]) * factors[2], water * factors[3]))
    rate = config.penalty ** 2 * spacing ** config.values['exponent'] * strongest / cell_size ** 4
    return DiffusiveTimeStep(stage[0], stage[1], dt / stage[1] * rate, EXPLICIT_TABLEAUX[stage[0]].real_limit)


def water_advice(parameters, config, entropy_form):
    """What the time stepping is missing to keep hyperdiffusing water non-negative at sharp edges, as lines for the setup log.

    Fourth-order diffusion has no maximum principle, whatever the discretization: next to a jump it takes water from where there is little. The limiters of the
    state repair single points after the stage (``ratiolimiter`` the vapour of entropy form, ``positivitylimiter`` the others), but the cell means can
    fall below 0 too, which they cannot repair without adding water. ``thermoviscousmetric`` or the cut-off of the transport have no such undershoots.

    Args:
        parameters: the full cfg dict.
        config: HyperThermoviscousConfig.
        entropy_form: True when the vapour is an active density.
    """
    stage = lie_split_stage(parameters, HYPERTHERMOVISCOUSMETRIC)
    vapour, others = config.active('c_Dv4'), config.active('c_Dc4') or config.active('c_Dr4')
    if stage is None or not (vapour or others):
        return []
    entries = [terms if isinstance(terms, (list, tuple)) else [terms] for terms in parameters['timestepping']['termlist']]
    position = next(k for k, terms in enumerate(entries) if HYPERTHERMOVISCOUSMETRIC in terms or 'all' in terms)
    after = [term for terms in entries[position + 1:] for term in terms]
    needed = (['ratiolimiter'] if vapour and entropy_form else []) + (['positivitylimiter'] if others or not entropy_form else [])
    missing = [term for term in needed if term not in after]
    if not missing:
        return []
    return [HYPERTHERMOVISCOUSMETRIC + ': hyperdiffusing water can fall below 0 at sharp edges; an Euler entry [' + '], ['.join(missing)
            + '] after this stage removes undershoots inside the cells']


def node_spacing(mesh, degree):
    """``Δ`` of ``Δ^s``: the largest cell spacing over the degree, as in ``hyperviscosity``, so that its strengths can be compared."""
    spacings = [] if is_surface_mesh(mesh) else [getattr(mesh, name) for name in ('dx', 'dy') if isinstance(getattr(mesh, name, None), (int, float))]
    return float(max(spacings) if spacings else largest_cell_size(mesh)) / degree


# ------------------------------------------------------------------------------------------------ the bracket
class WeightedLaplacians(FunctionalBase):
    """The auxiliary variables of the bracket as projections from a state, for the statistics (dimswe.statistics.projected_derivatives).

    Args:
        bracket: the HyperThermoViscousMetricBracket.
    """

    def __init__(self, bracket):
        """Store the bracket."""
        self.bracket = bracket

    def get_aux_vars_list(self):
        """The Laplacians of the processes that produce entropy."""
        return [name for name, _ in self.bracket.laplacians(neutral=False)]

    def get_spacelist(self):
        """Their spaces."""
        return [space for _, space in self.bracket.laplacians(neutral=False)]

    def compute_dfdx_expressions(self, xvars, t, coeff, xhats, expressions):
        """Their equations."""
        self.bracket.laplacian_expressions(self.get_aux_vars_list(), xvars, coeff, xhats, expressions)


@dataclasses.dataclass(frozen=True)
class _PointValues:
    """What the forces at a state are made of, as expressions (HyperThermoViscousMetricBracket._point_values).

    Attributes:
        h, theta: depth and buoyancy. velocity: the velocity that the depth smoothing carries (None without it).
        ratios: ``{'Qv': q_v, 'Qc': q_c, 'Qr': q_r}`` (empty when dry).
        heat: the discrete energy derivative of the thermodynamic density, ``B_S`` or ``B_Eta``.
        B_S: that of ``S``, in both forms.
        conversion: None in buoyancy form; in entropy form ``(η_θ, η − θ η_θ − q_v η_qv, η_qv)``, the derivatives of ``Eta`` in ``S, h, Q_v``.
        weights: ``{strength: √w}``.
        slopes: ``{name without the prefix: limited slope}``.
        energy: the energy's derivatives in buoyancy form (_to_buoyancy_form).
    """

    h: object
    theta: object
    velocity: object
    ratios: dict
    heat: object
    B_S: object
    conversion: tuple | None
    weights: dict
    slopes: dict
    energy: dict = dataclasses.field(default_factory=dict)


class HyperThermoViscousMetricBracket(BracketBase):
    """Fourth-order viscosity, heat conduction, water diffusion and depth smoothing as a metric bracket (module docstring; CF and LP).

    ``ν₄ = c_nu4 Δ^s``, ``κ₄ = c_kappa4 Δ^s`` and so on, with the spacing Δ of the nodes. With ``divergence`` β the Laplacian of the velocity is

        a_v(u, û) = ∫ 2 D'(u):D'(û) + β (∇·u)(∇·û),     D' = D − (tr D/2) I,

    which for β = 0 is that of ``∫ ∇u:∇û`` in the plane; divergent flow is damped ``(1 + β)²`` times as strongly.

    **Learnable coefficients.** Every strength, slope, ``divergence`` and ``exponent`` can be optimized (``treat_as_coeffs``, ``coeffs``). With
    ``networks.transport`` strengths and slopes are functions of the state: the strengths are multiplied by factors ``f(N) > 0`` of a network, whose
    square roots join the weights, and the network adds to the slopes. Everything in the module docstring holds for any values and any network weights.

    It works for ``tswe`` and ``mtswe``, in buoyancy and entropy form, and with a learned Hamiltonian, whose discrete derivatives it reads. It needs
    ``h > 0`` and ``B_S > 0`` (``B_Eta > 0``). In buoyancy form ``R = dSdS/B_S`` holds the projection ``dSdS = P(η_θ)``. The bracket always takes kinetic
    energy, but the entropy that this produces has the sign of ``dSdS``; the statistic ``dSdS_min`` records its smallest value.

    **Both forms.** The forces are written with the derivatives in ``(M, h, S, Q)``. In entropy form these are combinations of the discrete ones, ``F_S = η_θ F_Eta``,
    ``F_Q + η_qv F_Eta`` and ``F_h + (η − θ η_θ − q_v η_qv) F_Eta``, made at every point, before the Laplacian acts. So the bracket is the same operator in both forms.
    On CF and H1 likewise ``F_M = F_v/h`` and ``F_h|_M = F_h|_v − v·F_v/h``.  On surfaces the depth smoothing
    takes ``Δ F_M`` from ``a_v`` with β = 0, so that it conserves the angular momentum on LP.

    Only the depth smoothing moves mass, and only it leaves a lake at rest over topography alone in every case. Like ``thermoviscousmetric``,
    conduction acts on the temperature, which contains the depth, so it moves a lake with uniform buoyancy over topography; the viscosity does not.

    **Which velocity.** The viscosity acts on the derivative of the energy, ``F/h`` on CF with ``F = P(h v)``, or with ``velocity: U`` on ``v`` itself (on surfaces always). Then
    ``lap_v`` reads only the state, and ``(h z, P) = ν₄ a_v(√h lap_v, z)`` gives the tendency P of the velocity, with ``(h v, P) = −ν₄ |lap_v|²``.

    **Surfaces.** The Laplacian of the velocity is made of the strain rate in the surface (dimswe.surface_viscosity), which vanishes for solid-body rotation on spheres. So that has no
    friction, and the viscosity conserves the angular momentum. Conduction, water diffusion and depth smoothing do act on a rotating flow in balance, whose depth or buoyancy varies.

    **Walls** (``essential`` faces without inflow): the velocity slips freely, with no normal component of ``Δu`` (imposed weakly, as the wall terms
    of dissipative_forms), and nothing is conducted, diffused or carried through them. There are no fluxes through any other boundary face.

    Args:
        parameters: the configuration (``hyperthermoviscousmetric`` block, ``spatial-discretization``, ``timestepping``).
        spaces: the model's spaces (None during symbolic tracing).
        vars: the variable set.
        hamiltonian: the model's Hamiltonian.
        thermodynamics: the model's ModelThermodynamics.
        entropy_functional: the model's MoistEntropy, in buoyancy form with ``depth_derivative`` when the depth is smoothed.
        initcond: the initial condition (not used; as for the other metric brackets).
        boundary: the model's BoundaryData or H1Boundary (None: a periodic mesh).

    Raises:
        ValueError: an invalid block, a coefficient of water in the dry model, order 1 on CF or LP, a family other than Q, P- and P+, or a ``LieSplit``
            without an entry for the bracket.
    """

    name = HYPERTHERMOVISCOUSMETRIC
    #: whether the velocity, the depth and the thermodynamic density are continuous
    continuous = False
    #: True where the mass matrix is lumped (H1): ``(h z, P)`` is then a division by the depth at the nodes, which ``rhs`` does
    divides_at_nodes = False
    #: True when solid-body rotation has no friction (viscosity on a sphere). The initial velocity of CF is then projected with a direct solve.
    rotation_free = False

    def __init__(self, parameters, spaces, vars, hamiltonian, thermodynamics, entropy_functional, initcond, boundary=None):
        """Parse and check the block, set up spaces, measures, the geometry, the time-step check and the network."""
        self.config = config = parse_hyperthermoviscous_config(parameters)
        self.parameters = parameters
        self.spaces = spaces
        self.vars = vars
        self.hamiltonian = hamiltonian
        self.thermodynamics = thermodynamics
        self.entropy_functional = entropy_functional
        self.moist = thermodynamics.moist
        self.thermo_variable = vars.entropy_name
        self.formulation, self.velocity_name, self.velocity_derivative = self._layout(vars)
        disc = parameters['spatial-discretization']
        self.dim = parameters['mesh']['dim']
        self.family = disc.get('family', 'Q') if self.dim > 1 else 'Q'
        self.degree = rule_degree(self.formulation, disc['order'], self.family)
        if self.family not in ('Q', 'P-', 'P+'):
            raise ValueError(self.name + ' supports the families Q, P- and P+, not ' + str(self.family))
        if self.formulation != 'h1' and self.degree < 2:
            raise ValueError(self.name + ' needs order >= ' + ('3' if self.family == 'P+' else '2') + ' on CF and LP with family ' + self.family
                             + ': piecewise constant densities have no gradient')
        wet = [name for name in _WET if config.active(name) or name in config.slopes]
        if wet and not self.moist:
            raise ValueError(self.name + ': ' + ', '.join(wet) + ' act on water, which only the moist model has (hamiltonian mtswe)')
        if parameters['timestepping']['method'] == 'LieSplit' and lie_split_stage(parameters, self.name) is None:
            raise ValueError('model.metric_bracket lists ' + self.name + ', but no entry of timestepping.termlist advances it')
        self._select_processes(config, spaces is not None and is_surface_mesh(spaces.mesh))
        self.coeff_names = config.coeffs
        # H(div) and CG contain the condition of the velocity at walls, but the auxiliary variable's needs the wall terms everywhere
        self.wall_part = 'normal' if boundary is not None and boundary.has_walls else None
        self.surface = self.time_step = self.network = None
        if spaces is not None:
            from firedrake import FacetNormal, FunctionSpace
            from .dissipative_forms import FunctionalDerivatives, ThermoviscousForces, bracket_measures
            mesh = spaces.mesh
            self.measures = bracket_measures(mesh, self.degree, () if self.wall_part is None else boundary.wall_faces)
            self.normal = FacetNormal(mesh)
            if is_surface_mesh(mesh):
                from .surface_viscosity import velocity_strain
                self.surface, self.rotation_free = velocity_strain(self.formulation, self._space(self.velocity_name), self.normal, self.degree, self.viscous or self.moves_mass,
                                                                   parameters)
            # only the strain rates and their jumps are used, which need no energy derivatives
            self.kinematics = ThermoviscousForces(FunctionalDerivatives(), self.normal, surface=self.surface)
            self.coeff_spaces = {name: FunctionSpace(mesh, 'R', 0) for name in self.coeff_names}
            self.cell_size, self.spacing = smallest_cell_size(mesh), node_spacing(mesh, self.degree)
            if config.network is not None:
                self._build_network(mesh)
            if parameters['timestepping'].get('dt_type', 'direct') == 'direct':
                self.set_timestep(parameters['timestepping'].get('dt'))

    def _select_processes(self, config, on_surface):
        """Which processes act, and the derivatives that they read."""
        self.viscous = config.active('c_nu4')
        # the scalar channels of the bracket, and the neutral diffusion outside it
        self.channels = tuple(name for name in SCALAR_CHANNELS if config.active(name))
        self.neutral = tuple(name for name in NEUTRAL if config.active(name))
        self.dissipative = self.viscous or bool(self.channels)
        self.moves_mass = 'c_Dh4' in self.channels
        self.uses_v = resolve_velocity(config, self.formulation, on_surface) == 'U' and self.viscous
        self.reads_velocity = (self.viscous and not self.uses_v) or self.moves_mass
        self.reads_vapour = self.moist and ('c_Dv4' in self.channels or self.moves_mass or 's4_v_theta' in config.slopes)
        # the densities without energy and entropy that the mass flux of the depth smoothing carries: tracers
        names = [var.name for var in self.vars.variables if var.is_density] if hasattr(self.vars, 'variables') else self.vars.density_names
        self.tracers = tuple(name for name in names if name not in ('h', self.thermo_variable) + WATER)

    @staticmethod
    def _layout(vars):
        """(formulation, velocity variable, aux variable of its energy derivative): CF has ``v`` and ``F``, LP ``m`` and ``u``."""
        momentum = vars.momentum
        return 'cf' if momentum.name == 'v' else 'lp', momentum.name, momentum.dfdx_name

    def _space(self, name):
        """The space of a prognostic variable, which is also that of its Laplacian."""
        return dict(zip(self.vars.get_varlist(), self.vars.get_spacelist()))[name]

    def _build_network(self, mesh):
        """The network of the learned coefficients (Firedrake main), its weights and its operator.

        It is evaluated at the nodes of a discontinuous polynomial space (NodalPointSpace), so it has values on the facets and gradients.
        """
        from .ml.compat import check_learned_components_support
        check_learned_components_support()
        from .ml.networks import load_params
        from .ml.point_spaces import nodal_point_space
        from .ml.pointwise_operator import network_operator
        from .ml.transport_coefficients import transport_network
        from .ml.weights import set_weights, weights_function
        config = self.config.network
        self.network = transport_network(config, self.moist)
        self.weights = weights_function(mesh, self.network.n_params, name=self.name + '_transport_weights')
        set_weights(self.weights, self.network.init_params(config.seed) if config.weights_file is None else load_params(config.weights_file, self.network))
        self.network_outputs = network_operator(self.network, nodal_point_space(mesh, self.degree), name='hypertransport')

    # --- the time step --------------------------------------------------------------------

    @property
    def stiffness_key(self):
        """The formulation in FOURTH_ORDER_CONSTANTS. On triangles CF has its own constants for the velocity spaces RT (``P-``) and BDM (``P+``)."""
        if self.family == 'Q':
            return self.formulation
        return 'cf-bdm' if self.formulation == 'cf' and self.family == 'P+' else self.formulation + '-triangle'

    def set_timestep(self, dt):
        """Check the time step against the stability limit (a warning beyond it). The model calls it again when ``dt_type: cfl`` has computed the step."""
        self.time_step = step = hyperdiffusive_time_step(self.parameters, self.config, self.stiffness_key, self.degree, self.cell_size, self.spacing, dt,
                                                         self.thermodynamics.entropy, mesh_stiffness_factors(self.spaces.mesh, self.stiffness_key, self.cell_size))
        network = self.config.network
        factor = network.max_factor if network is not None and network.bounded else 1.0
        if step is not None and step.ratio > 1:
            warnings.warn(self.name + ': the time step is too large for the fourth-order terms: ' + str(step) + '; use at least '
                          + str(step.needed_substeps) + ' substeps', stacklevel=2)
        elif step is not None and step.ratio * factor > 1:
            warnings.warn(self.name + ': the time step is stable for the coefficients of the cfg, but not for all that the network can make of them: '
                          + str(step) + '; use networks.transport.max_factor <= ' + format(math.floor(10.0 / step.ratio) / 10.0, '.3g') + ' or at least '
                          + str(math.ceil(step.substeps * step.ratio * factor)) + ' substeps', stacklevel=2)

    def setup_report(self):
        """Lines for the setup log: the coefficients in model units and the time-step ratio."""
        values, scale = self.config.values, self.spacing ** self.config.values['exponent']
        shown = [name for name in STRENGTHS if name in ('c_nu4', 'c_kappa4') or values[name] != 0 or name in self.config.coeffs]
        lines = [self.name + ': ' + ', '.join(name[2:] + ' = ' + format(values[name] * scale, '.3g') for name in shown) + ' c L^3 ('
                 + ', '.join(name + ' = ' + format(values[name], '.4g') for name in shown) + ', exponent ' + format(values['exponent'], '.4g')
                 + ', node spacing ' + format(self.spacing, '.3g') + '), divergence = ' + format(values['divergence'], '.4g')]
        slopes = [name + ' = ' + format(values[name], '.4g') for name in self.config.slopes]
        if slopes:
            lines.append(self.name + ': cross effects ' + ', '.join(slopes))
        if self.surface is not None and self.viscous:
            lines.append(self.name + (': on a sphere solid-body rotation has no friction' if self.rotation_free
                                      else ': solid-body rotation has some friction, as the discretization does not contain it exactly'))
        if self.time_step is not None:
            lines.append(self.name + ': ' + str(self.time_step))
        if self.config.network is not None:
            lines.append(self.name + ': a network changes ' + ', '.join(self.config.network.outputs) + ' (the values above are the scalars)')
        return lines + water_advice(self.parameters, self.config, self.thermo_variable == 'Eta')

    # --- learnable parameters -------------------------------------------------------------

    def get_network_weights(self):
        """The weights of the learned coefficients (none without a network)."""
        return [('transport', self.weights)] if self.network is not None else []

    def get_networks(self):
        """``{'transport': network}`` (empty without a network)."""
        return {'transport': self.network} if self.network is not None else {}

    def save_weights(self, path):
        """Save the weights with the network configuration (dimswe.ml.networks.save_params)."""
        from .ml.networks import save_params
        from .ml.weights import get_weights
        save_params(path, self.network, get_weights(self.weights))

    def has_coeff(self):
        """True when some coefficients are optimizable."""
        return bool(self.coeff_names)

    def get_coeff(self):
        """[name, R space] for each optimizable coefficient."""
        return [[name, self.coeff_spaces[name]] for name in self.coeff_names]

    def set_coeffs(self, parameters, coeff):
        """Assign the optimizable coefficients: the block's entry (a dict), or the parsed value."""
        for name in self.coeff_names:
            value = parameters.get(name)
            coeff[name].assign(self.config.values[name] if value is None else float(value))

    def get_coeff_bounds(self):
        """``[0, ∞)`` for the strengths and ``divergence``, none for the slopes, EXPONENT_BOUNDS for the exponent."""
        bounds = [EXPONENT_BOUNDS if name == 'exponent' else (-np.inf if name in SLOPES else 0.0, np.inf) for name in self.coeff_names]
        return np.array([low for low, _ in bounds]), np.array([high for _, high in bounds])

    def _scale(self, name):
        """The size of a coefficient: its configured value, or a typical one where that is 0."""
        return abs(self.config.values[name]) or (_TYPICAL_STRENGTH if name in STRENGTHS else 1.0)

    def get_coeff_scaling_factors(self):
        """The sizes of the configured values as scales for the optimizer, and typical ones where these are 0."""
        return np.array([self._scale(name) for name in self.coeff_names])

    def _coefficient(self, name, coeff):
        """A coefficient: its Function when optimizable, else the block's value."""
        return coeff[name] if name in self.coeff_names and coeff else self.config.values[name]

    def hyperdiffusivity(self, name, coeff):
        """``c Δ^s`` for a strength, without the network's factor."""
        return self._coefficient(name, coeff) * self.spacing ** self._coefficient('exponent', coeff)

    def _network_changes(self, xvars, coeff):
        """``{coefficient: change}`` of the learned coefficients at a state (empty without a network): the factors ``f(N)`` of the strengths
        and what is added to the slopes.

        In mode 'residual' the factors are between ``1/max_factor`` and ``max_factor``, in mode 'rates' they are ``softplus(N)``.
        """
        if self.network is None:
            return {}
        from firedrake import exp, ln, tanh
        config, limit, changes = self.config.network, math.log(self.config.network.max_factor), {}
        features = pointwise_state_features(xvars, self.thermodynamics.entropy_for(coeff), self.hamiltonian.bottom_topography, self.thermo_variable, self.moist)
        outputs = self.network_outputs(*features, self.weights)
        for i, name in enumerate(config.outputs):
            if name in SLOPES:
                changes[name] = self._scale(name) * outputs[i]
            else:
                changes[name] = ln(1.0 + exp(outputs[i])) if config.mode == 'rates' else exp(limit * tanh(outputs[i] / limit))
        return changes

    # --- aux variables --------------------------------------------------------------------

    def hamiltonian_aux_names(self):
        """The energy derivatives read: ``F`` or ``u``, ``B_h`` with depth smoothing, ``B_S`` or ``B_Eta``, and in entropy form ``B_Qv``."""
        if not self.dissipative:
            return []
        return ([self.velocity_derivative] if self.reads_velocity else []) + (['B_h'] if self.moves_mass else []) + ['B_' + self.thermo_variable] \
            + (['B_Qv'] if self.reads_vapour and self.thermo_variable == 'Eta' else [])

    def entropy_aux_names(self):
        """The entropy derivatives read by the scalar channels: ``dSdS``, ``dSdQv`` and ``dSdh``, in buoyancy form (the viscosity's part of the
        tendency does not contain the entropy)."""
        if self.thermo_variable != 'S' or not self.channels:
            return []
        return ['dSdS'] + (['dSdQv'] if self.reads_vapour else []) + (['dSdh'] if self.moves_mass else [])

    def derivative_sources(self):
        """[(functional, aux names)]: the projections that the entropy production needs, the bracket's own variables last."""
        entropy = self.entropy_aux_names() or (['dSdS'] if self.thermo_variable == 'S' and self.viscous else [])
        fluxes = WeightedLaplacians(self)
        return [(self.hamiltonian, self.hamiltonian_aux_names()), (self.entropy_functional, entropy), (fluxes, fluxes.get_aux_vars_list())]

    def laplacians(self, neutral=True):
        """[(name, space)] of the weighted Laplacians, with those of cloud and rain or without."""
        active = (('c_nu4',) if self.viscous else ()) + self.channels + (self.neutral if neutral else ())
        return [(LAPLACIANS[name], self._space(self._laplacian_variable(name))) for name in active]

    def _laplacian_variable(self, name):
        """The state variable in whose space the Laplacian of a strength is."""
        return self.velocity_name if name == 'c_nu4' else _LAPLACIAN_OF.get(name, self.thermo_variable)

    def get_aux_vars_list(self):
        """``lap_v`` where it is made from the state (``velocity: U``), an ordinary aux variable then."""
        return [VELOCITY_LAPLACIAN] if self.uses_v else []

    def get_spacelist(self):
        """Its space."""
        return [self._space(self.velocity_name)] if self.uses_v and self.spaces is not None else []

    def compute_q_expressions(self, xvars, t, coeff, xhats, expressions):
        """The equation of ``lap_v`` where it is an ordinary aux variable."""
        self.laplacian_expressions(HyperThermoViscousMetricBracket.get_aux_vars_list(self), xvars, coeff, xhats, expressions)

    def get_dependent_aux(self):
        """The Laplacians that depend on the derivatives above, a level of their own, and with ``velocity: U`` the tendency of the velocity."""
        fields = [(name, space) for name, space in self.laplacians() if not (self.uses_v and name == VELOCITY_LAPLACIAN)]
        return fields + ([(HYPERVISCOUS_MOMENTUM, self._space(self.velocity_name))] if self.uses_v else [])

    def compute_dependent_aux_expressions(self, xvars, t, coeff, hats, expressions):
        """The equations of ``get_dependent_aux``: the weighted Laplacians, and ``(h z, P) = −ν₄ a_v(√h lap_v, z)`` with the sign of ``rhs``.

        With ``divides_at_nodes`` the latter is ``(z, h P)`` for the field ``h P``, whose operator does not change.
        """
        from firedrake import inner
        names = [name for name, _ in self.get_dependent_aux() if name != HYPERVISCOUS_MOMENTUM]
        values = self.laplacian_expressions(names, xvars, coeff, hats, expressions)
        if self.uses_v:
            test, weight = hats[HYPERVISCOUS_MOMENTUM], 1.0 if self.divides_at_nodes else xvars['h']
            values = values or self._point_values(xvars, coeff)
            flux = self.hyperdiffusivity('c_nu4', coeff) * values.weights['c_nu4'] * xvars[VELOCITY_LAPLACIAN]
            expressions[HYPERVISCOUS_MOMENTUM] = [inner(test, weight * xvars[HYPERVISCOUS_MOMENTUM]) * self.spaces.dx, -self._velocity_form(flux, test, coeff)]

    def laplacian_expressions(self, names, xvars, coeff, hats, expressions):
        """Add the equations ``(Ŷ, lap) = −z(√w Ŷ; S)`` of the named Laplacians, with the bracket's rule in the mass matrix.

        For the velocity it is ``−a_v(√h Ŷ, u)``, and for cloud and rain ``−a(√h Ŷ, q)``.

        Returns:
            the _PointValues used (None without names).
        """
        from firedrake import inner
        if not names:
            return None
        # the velocity's equation is also an ordinary one, without the energy derivatives
        values = self._point_values(xvars, coeff, scalars=list(names) != [VELOCITY_LAPLACIAN])
        for strength, name in LAPLACIANS.items():
            if name not in names:
                continue
            test = hats[name]
            if strength == 'c_nu4':
                velocity = xvars[self.velocity_name] if self.uses_v else self._velocity(xvars[self.velocity_derivative], values.h)
                form = self._velocity_form(values.weights[strength] * test, velocity, coeff)
            elif strength in NEUTRAL:
                form = self._laplacian(values.weights[strength] * test, values.ratios[NEUTRAL[strength]])
            else:
                form = self._force(strength, test, self._entropy_slot(xvars), values)
            expressions[name] = [inner(test, xvars[name]) * self.measures.dx, -form]
        return values

    # --- the bracket ----------------------------------------------------------------------

    def discrete_heat_derivative(self, xvars):
        """The discrete energy derivative of ``S`` or ``Eta``."""
        return xvars['B_' + self.thermo_variable]

    def _entropy_slot(self, xvars):
        """The entropy's derivatives by state variable: ``dSdS`` and those that the channels read, or 1 for ``Eta``."""
        if self.thermo_variable == 'Eta':
            return {'Eta': 1.0}
        return {name[len('dSd'):]: xvars[name] for name in self.entropy_aux_names() or ['dSdS']}

    def _energy_slot(self, xvars):
        """The energy's derivatives by state variable that the scalar channels read. Those of water in buoyancy form are constant and left out."""
        slot = {self.thermo_variable: self.discrete_heat_derivative(xvars)}
        if self.moves_mass:
            slot.update({self.velocity_name: xvars[self.velocity_derivative], 'h': xvars['B_h']})
        if self.reads_vapour and self.thermo_variable == 'Eta':
            slot['Qv'] = xvars['B_Qv']
        return slot

    def _velocity(self, member, h):
        """``δF/δM`` (M the momentum density) from the derivative in the prognostic variable: ``v = M/h`` on CF and H1."""
        return member if self.formulation == 'lp' else member / h

    def _point_values(self, xvars, coeff, scalars=True):
        """The _PointValues at a state. Without ``scalars`` only what the velocity's Laplacian needs, which reads the state alone."""
        from firedrake import sqrt
        from .onsager import heat_mobility, limited_slopes, species_factors, vapour_mobility
        h, changes, weights = xvars['h'], self._network_changes(xvars, coeff), {}
        for name in (('c_nu4',) if self.viscous else ()) + self.neutral:
            weights[name] = sqrt(h * changes.get(name, 1.0))
        ratios = {name: xvars[name] / h for name in WATER} if self.moist else {}
        if not scalars or not self.channels:
            return _PointValues(h, None, None, ratios, None, None, None, weights, {})
        entropy, heat, qv, conversion = self.thermodynamics.entropy_for(coeff), self.discrete_heat_derivative(xvars), ratios.get('Qv'), None
        if self.thermo_variable == 'S':
            theta, B_S = xvars['S'] / h, heat
            temperature = B_S / entropy.eta_theta(theta)
        else:
            theta, temperature = entropy.vartheta(xvars['Eta'] / h, qv), heat
            eta_theta, eta_qv = entropy.eta_theta(theta), entropy.eta_q('Qv', qv) if self.moist else None
            depth = xvars['Eta'] / h - theta * eta_theta
            conversion, B_S = (eta_theta, depth if eta_qv is None else depth - qv * eta_qv, eta_qv), eta_theta * heat
        mobility = {'c_kappa4': lambda f: heat_mobility(entropy, h, theta, f), 'c_Dv4': lambda f: vapour_mobility(entropy, h, qv, f),
                    'c_Dh4': lambda f: f * temperature / theta}
        weights.update({name: sqrt(mobility[name](changes.get(name, 1.0))) for name in self.channels})
        slopes = {name[len('s4_'):]: self._coefficient(name, coeff) + changes.get(name, 0.0) for name in self.config.slopes}
        if slopes:
            # a flux vanishes with the water that it carries
            slopes = limited_slopes(slopes, species_factors({name[1]: ratio for name, ratio in ratios.items()}, self.config.coupling_scale))
        velocity = None if not self.moves_mass else xvars['v'] if self.formulation != 'lp' else xvars['u']
        values = _PointValues(h, theta, velocity, ratios, heat, B_S, conversion, weights, slopes)
        return dataclasses.replace(values, energy=self._to_buoyancy_form(self._energy_slot(xvars), values))

    def _to_buoyancy_form(self, slot, values):
        """The derivatives in the variables ``(M, h, S, Q)`` from those in the state variables (class docstring).

        Args:
            slot: ``{state variable: derivative}`` of the entropy, the energy or the test functions. Missing ones are zero.
            values: the _PointValues.

        Returns:
            dict with the keys ``'M'`` (the derivative in the momentum), ``'h'``, ``'S'``, the water and the tracers.
        """
        from firedrake import inner
        result = {name: value for name, value in slot.items() if name not in (self.velocity_name, 'Eta')}

        def add(name, value):
            """Add to a derivative that may be missing."""
            result[name] = result[name] + value if name in result else value

        if 'Eta' in slot:
            eta_theta, eta_h, eta_qv = values.conversion
            result['S'] = slot['Eta'] * eta_theta
            # only what the channels read, so that nothing else is differentiated
            if self.reads_vapour:
                add('Qv', slot['Eta'] * eta_qv)
            if self.moves_mass:
                add('h', slot['Eta'] * eta_h)
        if self.velocity_name in slot and self.moves_mass:
            result['M'] = self._velocity(slot[self.velocity_name], values.h)
            if self.formulation != 'lp':
                add('h', -inner(values.velocity, result['M']))
        return result

    def _velocity_form(self, first, second, coeff=None, divergence=None):
        """``a_v(first, second)``: the weak negative Laplacian of a velocity (class docstring), with its facet and wall terms.

        ``divergence`` is β, by default the coefficient.
        """
        from .dissipative_forms import FunctionalDerivatives, dissipative_form
        divergence = self._coefficient('divergence', coeff) if divergence is None else divergence
        # 2 D':D' + β (tr D)² = 2 D:D + (β − 1)(tr D)²; in one dimension it is (1 + β) u_x²
        bulk = None if isinstance(divergence, float) and divergence == 1.0 else divergence - 1.0
        channels = self.kinematics.viscous_channels(shear=2.0, bulk=bulk, walls=self.wall_part)
        continuous = frozenset(('velocity',)) if self.continuous and not self._weights_jump else frozenset()
        slots = [FunctionalDerivatives(velocity=velocity, continuous=continuous) for velocity in (first, second)]
        return dissipative_form(channels, *slots, self.measures, self.config.penalty)

    @property
    def _weights_jump(self):
        """Whether the weights jump between cells although the depth and the buoyancy do not: a network that reads the discontinuous water of H1."""
        return self.network is not None and self.moist

    def _momentum_laplacian(self, first, second):
        """The weak form of ``−∫ first·Δ second`` for the momentum that the depth smoothing carries.

        On flat meshes it is made component by component, so a uniform velocity stays uniform exactly. On surfaces it is ``a_v`` with β = 0, which is the same
        in the plane and vanishes for solid-body rotation. At walls, as in ``a_v``, the normal component is that of a mirrored velocity.
        """
        import ufl
        from .dissipative_forms import Channel, dissipative_form
        if self.surface is not None:
            return self._velocity_form(first, second, divergence=0.0)
        normal = self.normal

        def jump(value, side):
            """``[v] ⊗ n``, or None where nothing jumps."""
            if self.continuous and not self._weights_jump:
                return None
            return ufl.outer(ufl.jump(value), normal('+')) if value.ufl_shape else ufl.jump(value) * normal('+')

        def wall(value):
            """The normal component of the cell's value, as the jump to a wall."""
            return ufl.outer(ufl.dot(value, normal) * normal, normal) if value.ufl_shape else value * normal

        channel = Channel('momentum', 1.0, ufl.grad, jump, None if self.wall_part is None else wall)
        return dissipative_form([channel], first, second, self.measures, self.config.penalty)

    def _laplacian(self, first, second, jumps=True):
        """``a(first, second)``: the weak negative Laplacian of a scalar, with its facet terms unless both are continuous (``jumps`` False)."""
        import ufl
        from .dissipative_forms import Channel, dissipative_form, jump_direction
        jump = (lambda value, side: ufl.jump(value) * jump_direction(self.normal, side)) if jumps else (lambda value, side: None)
        return dissipative_form([Channel('scalar', 1.0, ufl.grad, jump)], first, second, self.measures, self.config.penalty)

    def _force(self, strength, test, slot, values):
        """``z(√w φ; F)``, the weak form of ``−∫ √w φ Z[F]`` of a scalar channel (module docstring).

        Args:
            strength: the channel's strength.
            test: ``φ``, a test function or the channel's Laplacian times a number.
            slot: ``{state variable: derivative of F}``, linear in F.
            values: the _PointValues.
        """
        phi, derivatives, energy = values.weights[strength] * test, self._to_buoyancy_form(slot, values), values.energy
        ratio = slot[self.thermo_variable] / values.heat if self.thermo_variable in slot else None
        smooth = self.continuous and not self._weights_jump and strength != 'c_Dv4'
        form = 0

        def projected(factor, name):
            """Add ``a(φ c, F_i) − a(φ R c, H_i)`` for the derivative in one density."""
            nonlocal form
            jumps = not (smooth and name in ('h', 'S'))
            for part, scale in ((derivatives.get(name), 1.0), (energy.get(name), None if ratio is None else -ratio)):
                if part is None or scale is None:
                    continue
                form = form + self._laplacian(phi * factor * scale, part, jumps)

        if strength == 'c_Dh4':
            projected(1.0, 'h')
            if 'M' in derivatives:
                form = form + self._momentum_laplacian(phi * values.velocity, derivatives['M'])
            if ratio is not None:
                form = form - self._momentum_laplacian(phi * ratio * values.velocity, energy['M'])
            projected(values.theta, 'S')
            for name in WATER if self.moist else ():
                projected(values.ratios[name], name)
            for name in self.tracers:
                if name in derivatives:
                    form = form + self._laplacian(phi * derivatives['ratio_' + name], derivatives[name], True)
            return form
        if strength == 'c_kappa4':
            if ratio is not None:
                # H_th Δ R for the buoyancy form's derivatives: R is the same in both
                form = form + self._laplacian(phi * values.B_S, ratio, not smooth)
        else:
            projected(1.0, 'Qv')
        channel = {'c_kappa4': 'theta', 'c_Dv4': 'v'}[strength]
        for name, slope in values.slopes.items():
            species, carrier = name.split('_')
            if carrier == channel:
                projected(slope, 'Q' + species)
        return form

    def _tests(self, xvars, xhats):
        """The test functions by state variable that the scalar channels use, with the ratios ``a/h`` of the tracers."""
        if self.moves_mass:
            names = [self.thermo_variable, 'h', self.velocity_name, *(WATER if self.moist else ()), *self.tracers]
        else:
            carried = {'Q' + slope[len('s4_')] for slope in self.config.slopes} | ({'Qv'} if 'c_Dv4' in self.channels else set())
            names = [self.thermo_variable, *sorted(carried)]
        slot = {name: xhats[name] for name in names}
        return slot | {'ratio_' + name: xvars[name] / xvars['h'] for name in self.tracers if self.moves_mass}

    def rhs(self, xvars, t, coeff, xhats):
        """``−(x̂, S)`` and the neutral diffusion of cloud and rain (``M ẋ + rhs = 0``): the tendencies of the module docstring with the opposite sign."""
        from firedrake import inner
        from .metric_brackets import _zero_form
        if not (self.dissipative or self.neutral):
            # the stage needs a form, one that changes nothing
            return _zero_form(xvars['h'], xhats['h'], self.measures.dx)
        values, form = self._point_values(xvars, coeff), 0
        if self.viscous:
            viscosity, laplacian, test = self.hyperdiffusivity('c_nu4', coeff), xvars[VELOCITY_LAPLACIAN], xhats[self.velocity_name]
            if self.uses_v:
                tendency = xvars[HYPERVISCOUS_MOMENTUM] / values.h if self.divides_at_nodes else xvars[HYPERVISCOUS_MOMENTUM]
                form = form + inner(test, tendency) * self.spaces.dx
            else:
                form = form - self._velocity_form(viscosity * values.weights['c_nu4'] * laplacian, self._velocity(test, values.h), coeff)
            heating = xhats[self.thermo_variable] / self.discrete_heat_derivative(xvars)
            form = form - viscosity * heating * inner(laplacian, laplacian) * self.measures.dx
        for name in self.channels:
            form = form + self._force(name, self.hyperdiffusivity(name, coeff) * xvars[LAPLACIANS[name]], self._tests(xvars, xhats), values)
        for name in self.neutral:
            flux = self.hyperdiffusivity(name, coeff) * values.weights[name] * xvars[LAPLACIANS[name]]
            form = form - self._laplacian(flux, xhats[NEUTRAL[name]])
        return form

    # --- statistics -----------------------------------------------------------------------

    def production_processes(self):
        """The processes that produce entropy: among ``hyperviscosity``, ``hyperconduction``, ``hyperdiffusion`` and ``depth_smoothing``."""
        return (('hyperviscosity',) if self.viscous else ()) + tuple(SCALAR_CHANNELS[name] for name in self.channels)

    def monitored_derivatives(self):
        """``('dSdS',)`` with viscosity in buoyancy form (class docstring): the statistics record its smallest value."""
        return ('dSdS',) if self.viscous and self.thermo_variable == 'S' else ()

    def entropy_production_forms(self, xvars, coeff):
        """``{process: form}``: ``ν₄ ∫ R |lap_v|²`` and ``k ∫ lap²`` of each scalar channel."""
        from firedrake import inner
        forms = {}
        if self.viscous:
            laplacian, ratio = xvars[VELOCITY_LAPLACIAN], self._entropy_slot(xvars)[self.thermo_variable] / self.discrete_heat_derivative(xvars)
            forms['hyperviscosity'] = self.hyperdiffusivity('c_nu4', coeff) * ratio * inner(laplacian, laplacian) * self.measures.dx
        for name in self.channels:
            forms[SCALAR_CHANNELS[name]] = self.hyperdiffusivity(name, coeff) * xvars[LAPLACIANS[name]] ** 2 * self.measures.dx
        return forms


class BernoulliProjection(FunctionalBase):
    """``B_h`` of the H1 model, the projection of ``|v|²/2 + S/2``, as an aux variable of a metric term.

    The model's own terms have it with the same equation (AdvDensCF_H1_Dynamics), but a stage of the metric term alone does not compute it.

    Args:
        spaces: the model's spaces (None during symbolic tracing).
        hamiltonian: the model's Hamiltonian.
    """

    name = 'B_h'

    def __init__(self, spaces, hamiltonian):
        """Store the spaces and the Hamiltonian."""
        self.spaces, self.hamiltonian = spaces, hamiltonian

    def get_aux_vars_list(self):
        """``['B_h']``."""
        return [self.name]

    def get_spacelist(self):
        """The CG space of the depth."""
        return [self.spaces.CG] if self.spaces is not None else []

    def compute_dfdx_expressions(self, xvars, t, coeff, xhats, expressions):
        """The projection of the analytic part. A learned energy adds ``dB_h``, a projection of its own."""
        raw = {}
        self.hamiltonian.compute_raw_dfdx_expressions({**xvars, 'dB_h': 0., 'dB_S': 0.}, t, coeff, raw)
        expressions[self.name] = [xhats[self.name] * xvars[self.name] * self.spaces.dx, xhats[self.name] * raw[self.name] * self.spaces.dx]


class HyperThermoViscousMetricPhysics(HyperThermoViscousMetricBracket, ForcingBase):
    """``hyperthermoviscousmetric`` on the H1 model (``advdens-cf-h1``, buoyancy form), as a forcing term.

    The velocity is ``F_v/h`` with ``F_v = P(h v)`` (MassFluxProjection), on spheres ``v`` itself, and ``B_S = h/2 + b`` is pointwise, as for ``thermoviscousmetric``.
    ``v``, ``h`` and ``S`` are continuous, so their Laplacians, in the CG spaces, have no facet terms between cells. The water is in
    DG1, with interior-penalty terms. Arguments as HyperThermoViscousMetricBracket.
    """

    continuous = True

    def __init__(self, parameters, spaces, vars, hamiltonian, thermodynamics, entropy_functional, initcond, boundary=None):
        """As HyperThermoViscousMetricBracket, with the projections of ``h v`` and ``|v|²/2 + S/2``."""
        self.lumped = bool(parameters['spatial-discretization'].get('lump_mass', False))
        self.mass_flux, self.bernoulli = MassFluxProjection(spaces), BernoulliProjection(spaces, hamiltonian)
        super().__init__(parameters, spaces, vars, hamiltonian, thermodynamics, entropy_functional, initcond, boundary)

    @staticmethod
    def _layout(vars):
        """H1 has the velocity ``v`` and the projected mass flux ``F_v``."""
        return 'h1', 'v', MassFluxProjection.name

    @property
    def divides_at_nodes(self):
        """With ``lump_mass`` the nodes are the points of the model's measure."""
        return self.lumped

    @property
    def stiffness_key(self):
        """``'h1-lumped'`` with ``lump_mass`` on squares."""
        return 'h1-lumped' if self.lumped and self.family == 'Q' else super().stiffness_key

    def discrete_heat_derivative(self, xvars):
        """``h/2 + b`` with the Hamiltonian's (CG) topography, plus ``dB_S`` with a learned energy (pointwise_B_S)."""
        return pointwise_B_S(self.hamiltonian, xvars)

    def _energy_slot(self, xvars):
        """As the base class, with the learned part of ``B_h``."""
        slot = super()._energy_slot(xvars)
        if self.moves_mass and pointwise_B_S_aux_names(self.hamiltonian):
            slot['h'] = slot['h'] + xvars['dB_h']
        return slot

    def hamiltonian_aux_names(self):
        """``dB_S`` with a learned energy, and ``dB_h`` if the depth is smoothed, else none: the other H1 energy derivatives are pointwise or owned here."""
        learned = pointwise_B_S_aux_names(self.hamiltonian) if self.dissipative else []
        return learned + (['dB_h'] if learned and self.moves_mass else [])

    def _projections(self):
        """[(functional, aux names)] of the projections from the state that this term owns or shares."""
        return [(self.mass_flux, [self.mass_flux.name] if self.reads_velocity else []), (self.bernoulli, [self.bernoulli.name] if self.moves_mass else [])]

    def derivative_sources(self):
        """``F_v``, ``B_h``, the entropy's derivatives, the learned parts of the energy's, and the bracket's own variables, for the statistics."""
        _, entropy, fluxes = super().derivative_sources()
        learned = [(self.hamiltonian.h1_derivatives, self.hamiltonian_aux_names())] if self.hamiltonian_aux_names() else []
        return self._projections() + [entropy] + learned + [fluxes]

    def shared_aux_names(self):
        """All but ``lap_v``: they may belong to other metric terms of the H1 model as well, and ``B_h`` to the model itself, with the same equations."""
        return [name for _, names in self._projections() for name in names] + self.entropy_aux_names()

    def get_aux_vars_list(self):
        """The shared projections and, on spheres, ``lap_v``."""
        return self.shared_aux_names() + super().get_aux_vars_list()

    def get_spacelist(self):
        """The spaces of ``get_aux_vars_list``."""
        entropy_spaces = dict(zip(self.entropy_functional.get_aux_vars_list(), self.entropy_functional.get_spacelist()))
        projections = [space for functional, names in self._projections() if names for space in functional.get_spacelist()]
        return projections + [entropy_spaces[name] for name in self.entropy_aux_names()] + super().get_spacelist()

    def compute_aux_expressions(self, x, t, coeff, xhats, expressions):
        """The L2 projections, and on spheres the equation of ``lap_v``."""
        for functional, names in self._projections():
            if names:
                functional.compute_dfdx_expressions(x, t, coeff, xhats, expressions)
        self.entropy_functional.compute_dfdx_expressions(x, t, coeff, xhats, expressions, names=self.entropy_aux_names())
        self.compute_q_expressions(x, t, coeff, xhats, expressions)
