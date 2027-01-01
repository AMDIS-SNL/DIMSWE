"""The metric bracket ``hyperthermoviscousmetric``: fourth-order viscosity and heat conduction that conserve the total energy (CF, LP and H1).

It is the biharmonic counterpart of ``thermoviscousmetric`` and the thermodynamically consistent one of the forcing term ``hyperviscosity``: a filter of the
scales of the mesh whose strength falls with ``Δ^s``, but the kinetic energy that it takes becomes heat. The construction is that of the fourth-order
dissipative brackets of GEMINA-DEC for the compressible Euler equations (its ``plans/fourth-order-dissipative-bracket.md``), of which this has the
viscous and the heat channel. Forces with two derivatives are projected against the energy::

    Z_v[F] = Δ F_M − R ΔU,     Z_θ[F] = Δ R,     R = F_th/H_th,     (F, G) = ∫ ν₄ h T Z_v[F]·Z_v[G] + ∫ κ₄ W Z_θ[F] Z_θ[G],

so they vanish for the energy. With the entropy in the second slot::

    ∂t m = −ν₄ Δ(h Δu),     B_S ∂t S = ν₄ h |Δu|² + κ₄ Δ(W Δ(1/T)),     W = h B_S²/(−η_θθ),

and ``W Δ(1/T) ≈ −h B_S Δθ`` at uniform depth, so κ₄ is the hyperdiffusivity of buoyancy.

**Discretization.** As in ``hyperviscosity`` each second derivative is an auxiliary variable, here with the weight in its test function::

    (Ŷ, lap_v) = −a_v(√h Ŷ, u),        (Ŷ, lap_T) = −a_θ(√W Ŷ, R),
    (m̂, ∂t m) = ν₄ a_v(√h lap_v, m̂),   (Ŝ, ∂t S) = ν₄ (Ŝ/B_S, |lap_v|²) − κ₄ a_θ(√W lap_T, Ŝ/B_S),

where ``a`` is the weak negative Laplacian: Galerkin for continuous variables, symmetric interior penalty for discontinuous ones (dimswe.dissipative_forms).
Three things follow, before time discretization and for any weights:

- total energy, mass and (LP) momentum are exact, because the same ``a`` with the same weighted function is in both equations;
- the bracket is a sum of squares, ``(S, S) = ν₄ ∫ R |lap_v|² + κ₄ ∫ lap_T²``. No inverse inequality or penalty is needed for its sign (the penalty
  makes ``a`` coercive, so that nothing but uniform fields escapes the filter);
- the mass matrix of the auxiliary variables does not depend on the state. On squares it is diagonal (with
  the nodal bases that the spaces have), so each solve is a division; on triangles it is inverted once.

**Spaces.** ``lap_v`` and ``lap_T`` are in the spaces of the velocity (or momentum) and of the thermodynamic density themselves. Then the operator is the square of
a weak Laplacian and has the full order of the space. Other choices that look natural do not converge: the broken H(div) space for the RT velocities on triangles,
although it has no global solve, and the space whose nodes are the points of the quadrature rule (spikes/hyperthermoviscous/README.md).
"""
import dataclasses
import math
import warnings

import numpy as np

from .metric_brackets import MassFluxProjection, pointwise_state_features, smallest_cell_size
from .hamiltonians import pointwise_B_S, pointwise_B_S_aux_names
from .meshes import is_surface_mesh, largest_cell_size
from .network_config import parse_network_config
from .operators import BracketBase, ForcingBase, FunctionalBase
from .rk_tableaux import EXPLICIT_TABLEAUX
from .thermoviscous import DiffusiveTimeStep, TransportNetworkConfig, _number, lie_split_stage, rule_degree
from .ufl_helpers import ufl_attribute

HYPERTHERMOVISCOUSMETRIC = 'hyperthermoviscousmetric'

#: the strengths ``c`` of ``ν₄ = c_nu4 Δ^s`` and ``κ₄ = c_kappa4 Δ^s``, which networks may change
STRENGTHS = ('c_nu4', 'c_kappa4')
#: every optimizable coefficient, in parameter order
HYPER_COEFFS = STRENGTHS + ('divergence', 'exponent')
#: the exponent ``s`` when it is not given: that of the ``hyperviscosity`` of the example cfgs
DEFAULT_EXPONENT = 3.2
#: bounds of an optimized exponent, as for ``hyperviscosity``
EXPONENT_BOUNDS = (2.0, 4.0)
#: optimizer scale of a strength that starts at 0: the value of the double-vortex cfgs for ``hyperviscosity``
_TYPICAL_STRENGTH = 0.018
_BLOCK_KEYS = HYPER_COEFFS + ('penalty', 'treat_as_coeffs', 'coeffs', 'networks')

#: Names of the dependent aux variables: the weighted Laplacians of the velocity and of ``1/T``.
VELOCITY_LAPLACIAN, HEAT_LAPLACIAN = 'lap_v', 'lap_T'


# ----------------------------------------------------------------------------------------- configuration
@dataclasses.dataclass(frozen=True)
class HyperThermoviscousConfig:
    """The parsed ``hyperthermoviscousmetric`` block.

    Attributes:
        values: ``{coefficient: value}`` for every name of HYPER_COEFFS. ``c_nu4`` and ``c_kappa4`` are pure numbers: lengths are in units of the domain
            and velocities in units of ``c``. ``divergence`` is the extra weight of the divergence in the Laplacian of the velocity.
        penalty: ``C >= 1`` of the interior-penalty form.
        coeffs: the optimizable coefficients, in parameter order (empty: none).
        network: TransportNetworkConfig with its outputs resolved, or None.
    """

    values: dict
    penalty: float = 1.0
    coeffs: tuple = ()
    network: TransportNetworkConfig | None = None

    def active(self, name):
        """True when a coefficient acts: it is not zero, or it is optimized."""
        return self.values[name] != 0 or name in self.coeffs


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
    outputs = network.outputs or ()
    if not isinstance(outputs, (list, tuple)):
        raise ValueError(where + '.outputs must be a list of coefficient names, got ' + repr(outputs))
    unknown = [name for name in outputs if name not in STRENGTHS]
    if unknown:
        raise ValueError(where + '.outputs may contain ' + str(list(STRENGTHS)) + ', got ' + str(unknown))
    outputs = tuple(name for name in STRENGTHS if (name in outputs if outputs else values[name] != 0))
    zero = [name for name in outputs if values[name] == 0]
    if zero:
        raise ValueError(where + ' multiplies ' + ', '.join(zero) + ', so the value in the cfg must be positive')
    if not outputs:
        raise ValueError(where + ': every strength is 0, so there is nothing to learn')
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
    values = {name: _number(block, name, 0.0, where) for name in STRENGTHS + ('divergence',)}
    values['exponent'] = _number(block, 'exponent', DEFAULT_EXPONENT, where)
    negative = [name for name in HYPER_COEFFS if values[name] < 0]
    if negative:
        raise ValueError(where + ': ' + ', '.join(negative) + ' must be >= 0')
    penalty = _number(block, 'penalty', 1.0, where)
    if penalty < 1:
        raise ValueError(where + '.penalty must be >= 1, or some fields escape the filter; got ' + repr(penalty))
    coeffs = _select_coeffs(block, values)
    if 'divergence' in coeffs and values['c_nu4'] == 0 and 'c_nu4' not in coeffs:
        raise ValueError(where + ': divergence has no effect while c_nu4 = 0, so it cannot be optimized')
    network = _resolve_network(parse_network_config(where, 'transport', block.get('networks'), TransportNetworkConfig), values)
    return HyperThermoviscousConfig(values, penalty, coeffs, network)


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


def hyperdiffusive_time_step(parameters, config, key, order, cell_size, spacing, dt):
    """The explicit stability rule of the stage: ``dt_sub · λ_max ≤ β_R`` with ``λ_max = C² Δ^s max(c_nu4 ĉ_v, c_kappa4 ĉ_θ)/Δx⁴``.

    Args:
        parameters: the full cfg dict.
        config: HyperThermoviscousConfig.
        key, order: as in hyperdiffusive_constants.
        cell_size: Δx, the smallest cell.
        spacing: Δ, the spacing of the nodes in ``Δ^s``.
        dt: the full time step.

    Returns:
        DiffusiveTimeStep, or None when the rule is not known: orders without constants, a method without tableau, no numeric ``dt``, or no stage for the bracket.
    """
    method = (parameters.get('timestepping') or {}).get('method')
    stage = lie_split_stage(parameters, HYPERTHERMOVISCOUSMETRIC) if method == 'LieSplit' else (method, 1)
    constants = hyperdiffusive_constants(key, order, config.values['divergence'])
    if stage is None or stage[0] not in EXPLICIT_TABLEAUX or constants is None or isinstance(dt, bool) or not isinstance(dt, (int, float)):
        return None
    strongest = max(config.values[name] * constant for name, constant in zip(STRENGTHS, constants))
    rate = config.penalty ** 2 * spacing ** config.values['exponent'] * strongest / cell_size ** 4
    return DiffusiveTimeStep(stage[0], stage[1], dt / stage[1] * rate, EXPLICIT_TABLEAUX[stage[0]].real_limit)


def node_spacing(mesh, degree):
    """``Δ`` of ``Δ^s``: the largest cell spacing over the degree, as in ``hyperviscosity``, so that its strengths can be compared."""
    spacings = [getattr(mesh, name) for name in ('dx', 'dy') if isinstance(getattr(mesh, name, None), (int, float))]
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
        """``lap_v`` and ``lap_T``, those that the bracket has."""
        return [name for name, _ in self.bracket.get_dependent_aux()]

    def get_spacelist(self):
        """Their spaces."""
        return [space for _, space in self.bracket.get_dependent_aux()]

    def compute_dfdx_expressions(self, xvars, t, coeff, xhats, expressions):
        """Their equations."""
        self.bracket.compute_dependent_aux_expressions(xvars, t, coeff, xhats, expressions)


class HyperThermoViscousMetricBracket(BracketBase):
    """Fourth-order viscosity and heat conduction as a metric bracket (module docstring; CF and LP).

    ``ν₄ = c_nu4 Δ^s`` and ``κ₄ = c_kappa4 Δ^s`` with the spacing Δ of the nodes. With ``divergence`` β the Laplacian of the velocity is

        a_v(u, û) = ∫ 2 D'(u):D'(û) + β (∇·u)(∇·û),     D' = D − (tr D/2) I,

    which for β = 0 is that of ``∫ ∇u:∇û`` in the plane; divergent flow is damped ``(1 + β)²`` times as strongly.

    **Learnable coefficients.** ``c_nu4``, ``c_kappa4``, ``divergence`` and ``exponent`` can be optimized (``treat_as_coeffs``, ``coeffs``). With
    ``networks.transport`` the two strengths are functions of the state: they are multiplied by factors ``f(N) > 0`` of a network, whose square roots
    join the weights ``√h`` and ``√W``. Everything in the module docstring holds for any values and any network weights.

    It works for ``tswe`` and ``mtswe``, in buoyancy and entropy form, and with a learned Hamiltonian, whose discrete derivatives it reads. It needs
    ``h > 0`` and ``B_S > 0`` (``B_Eta > 0``). In buoyancy form ``R = dSdS/B_S`` holds the projection ``dSdS = P(η_θ)``. The bracket always takes kinetic
    energy, but the entropy that this produces has the sign of ``dSdS``; the statistic ``dSdS_min`` records its smallest value.

    The depth and the water have no fluxes. Like ``thermoviscousmetric``, conduction acts on the temperature, which contains the depth, so it
    moves a lake with uniform buoyancy over topography; the viscosity does not.

    **Walls** (``essential`` faces without inflow): the velocity slips freely, with no normal component of ``Δu`` (imposed weakly, as the wall terms
    of dissipative_forms), and nothing conducts through them. There are no fluxes through any other boundary face.

    Args:
        parameters: the configuration (``hyperthermoviscousmetric`` block, ``spatial-discretization``, ``timestepping``).
        spaces: the model's spaces (None during symbolic tracing).
        vars: the variable set.
        hamiltonian: the model's Hamiltonian.
        thermodynamics: the model's ModelThermodynamics.
        entropy_functional: the model's MoistEntropy (``dSdS`` is read in buoyancy form).
        initcond: the initial condition (not used; as for the other metric brackets).
        boundary: the model's BoundaryData or H1Boundary (None: a periodic mesh).

    Raises:
        ValueError: an invalid block, an immersed surface, order 1 on CF or LP, a family other than Q, P- and P+, or a ``LieSplit``
            without an entry for the bracket.
    """

    name = HYPERTHERMOVISCOUSMETRIC
    #: names of the derivatives that do not jump between cells (dimswe.dissipative_forms.FunctionalDerivatives)
    continuous = frozenset()

    def __init__(self, parameters, spaces, vars, hamiltonian, thermodynamics, entropy_functional, initcond, boundary=None):
        """Parse and check the block, set up spaces, measures, the time-step check and the network."""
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
        if parameters['timestepping']['method'] == 'LieSplit' and lie_split_stage(parameters, self.name) is None:
            raise ValueError('model.metric_bracket lists ' + self.name + ', but no entry of timestepping.termlist advances it')
        self.viscous, self.conducting = config.active('c_nu4'), config.active('c_kappa4')
        self.coeff_names = config.coeffs
        # H(div) and CG contain the condition of the velocity at walls, but the auxiliary variable's needs the wall terms everywhere
        self.wall_part = 'normal' if boundary is not None and boundary.has_walls else None
        self.time_step = self.network = None
        if spaces is not None:
            from firedrake import FacetNormal, FunctionSpace
            from .dissipative_forms import FunctionalDerivatives, ThermoviscousForces, bracket_measures
            mesh = spaces.mesh
            if is_surface_mesh(mesh):
                raise ValueError(self.name + ' is not available on immersed surfaces (mesh.type: ' + str(parameters['mesh']['type']) + '); use hyperviscosity '
                                 '(H1) or thermoviscousmetric there')
            self.measures = bracket_measures(mesh, self.degree, () if self.wall_part is None else boundary.wall_faces)
            self.normal = FacetNormal(mesh)
            # only the strain rates and their jumps are used, which need no energy derivatives
            self.kinematics = ThermoviscousForces(FunctionalDerivatives(), self.normal)
            self.coeff_spaces = {name: FunctionSpace(mesh, 'R', 0) for name in self.coeff_names}
            self.cell_size, self.spacing = smallest_cell_size(mesh), node_spacing(mesh, self.degree)
            if config.network is not None:
                self._build_network(mesh)
            if parameters['timestepping'].get('dt_type', 'direct') == 'direct':
                self.set_timestep(parameters['timestepping'].get('dt'))

    @staticmethod
    def _layout(vars):
        """(formulation, velocity variable, aux variable of its energy derivative): CF has ``v`` and ``F``, LP ``m`` and ``u``."""
        momentum = vars.momentum
        return 'cf' if momentum.name == 'v' else 'lp', momentum.name, momentum.dfdx_name

    def _space(self, name):
        """The space of a prognostic variable, which is also that of its Laplacian."""
        return dict(zip(self.vars.get_varlist(), self.vars.get_spacelist()))[name]

    def _build_network(self, mesh):
        """The network of the learned strengths (Firedrake main), its weights and its operator.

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
        self.time_step = step = hyperdiffusive_time_step(self.parameters, self.config, self.stiffness_key, self.degree, self.cell_size, self.spacing, dt)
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
        lines = [self.name + ': nu4 = ' + format(values['c_nu4'] * scale, '.3g') + ', kappa4 = ' + format(values['c_kappa4'] * scale, '.3g')
                 + ' c L^3 (c_nu4 = ' + format(values['c_nu4'], '.4g') + ', c_kappa4 = ' + format(values['c_kappa4'], '.4g') + ', exponent '
                 + format(values['exponent'], '.4g') + ', node spacing ' + format(self.spacing, '.3g') + '), divergence = ' + format(values['divergence'], '.4g')]
        if self.time_step is not None:
            lines.append(self.name + ': ' + str(self.time_step))
        if self.config.network is not None:
            lines.append(self.name + ': a network changes ' + ', '.join(self.config.network.outputs) + ' (the values above are the scalars)')
        return lines

    # --- learnable parameters -------------------------------------------------------------

    def get_network_weights(self):
        """The weights of the learned strengths (none without a network)."""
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
        """``[0, ∞)`` for the strengths and ``divergence``, EXPONENT_BOUNDS for the exponent."""
        bounds = [EXPONENT_BOUNDS if name == 'exponent' else (0.0, np.inf) for name in self.coeff_names]
        return np.array([low for low, _ in bounds]), np.array([high for _, high in bounds])

    def get_coeff_scaling_factors(self):
        """The sizes of the configured values as scales for the optimizer, and typical ones where these are 0."""
        return np.array([self.config.values[name] or (_TYPICAL_STRENGTH if name in STRENGTHS else 1.0) for name in self.coeff_names])

    def _coefficient(self, name, coeff):
        """A coefficient: its Function when optimizable, else the block's value."""
        return coeff[name] if name in self.coeff_names and coeff else self.config.values[name]

    def hyperdiffusivity(self, name, coeff):
        """``c Δ^s`` for the strength ``c_nu4`` or ``c_kappa4``, without the network's factor."""
        return self._coefficient(name, coeff) * self.spacing ** self._coefficient('exponent', coeff)

    def factors(self, xvars, coeff):
        """``{strength: f(N)}`` of the learned strengths at a state (empty without a network).

        In mode 'residual' the factors are between ``1/max_factor`` and ``max_factor``, in mode 'rates' they are ``softplus(N)``.
        """
        if self.network is None:
            return {}
        from firedrake import exp, ln, tanh
        config = self.config.network
        features = pointwise_state_features(xvars, self.thermodynamics.entropy_for(coeff), self.hamiltonian.bottom_topography, self.thermo_variable, self.moist)
        outputs = self.network_outputs(*features, self.weights)
        if config.mode == 'rates':
            return {name: ln(1.0 + exp(outputs[i])) for i, name in enumerate(config.outputs)}
        limit = math.log(config.max_factor)
        return {name: exp(limit * tanh(outputs[i] / limit)) for i, name in enumerate(config.outputs)}

    # --- aux variables --------------------------------------------------------------------

    def hamiltonian_aux_names(self):
        """The energy derivatives read: ``F`` or ``u`` with viscosity, and ``B_S`` or ``B_Eta``."""
        if not (self.viscous or self.conducting):
            return []
        return ([self.velocity_derivative] if self.viscous else []) + ['B_' + self.thermo_variable]

    def entropy_aux_names(self):
        """``dSdS`` in buoyancy form with conduction (the viscosity's part of the tendency does not contain the entropy)."""
        return ['dSdS'] if self.thermo_variable == 'S' and self.conducting else []

    def derivative_sources(self):
        """[(functional, aux names)]: the projections that the entropy production needs, the bracket's own variables last."""
        entropy = ['dSdS'] if self.thermo_variable == 'S' and (self.viscous or self.conducting) else []
        fluxes = WeightedLaplacians(self)
        return [(self.hamiltonian, self.hamiltonian_aux_names()), (self.entropy_functional, entropy), (fluxes, fluxes.get_aux_vars_list())]

    def get_dependent_aux(self):
        """``lap_v`` with viscosity and ``lap_T`` with conduction. They depend on the derivatives above, so they are a level of their own."""
        fields = [(VELOCITY_LAPLACIAN, self._space(self.velocity_name))] if self.viscous else []
        return fields + ([(HEAT_LAPLACIAN, self._space(self.thermo_variable))] if self.conducting else [])

    def compute_dependent_aux_expressions(self, xvars, t, coeff, hats, expressions):
        """``(Ŷ, lap_v) = −a_v(√h Ŷ, u)`` and ``(Ŷ, lap_T) = −a_θ(√W Ŷ, R)``, with the bracket's rule in the mass matrix."""
        from firedrake import inner
        weights = self._weights(xvars, coeff)
        if self.viscous:
            test = hats[VELOCITY_LAPLACIAN]
            velocity = self._velocity(xvars[self.velocity_derivative], xvars['h'])
            expressions[VELOCITY_LAPLACIAN] = [inner(test, xvars[VELOCITY_LAPLACIAN]) * self.measures.dx,
                                               -self._velocity_form(weights['c_nu4'] * test, velocity, coeff)]
        if self.conducting:
            test = hats[HEAT_LAPLACIAN]
            expressions[HEAT_LAPLACIAN] = [inner(test, xvars[HEAT_LAPLACIAN]) * self.measures.dx,
                                           -self._heat_form(weights['c_kappa4'] * test, self._entropy_slot(xvars) / self.discrete_heat_derivative(xvars))]

    # --- the bracket ----------------------------------------------------------------------

    def discrete_heat_derivative(self, xvars):
        """The discrete energy derivative of ``S`` or ``Eta``."""
        return xvars['B_' + self.thermo_variable]

    def _entropy_slot(self, xvars):
        """The entropy's derivative in the thermodynamic density: ``dSdS``, or 1 in entropy form."""
        return xvars['dSdS'] if self.thermo_variable == 'S' else 1.0

    def _velocity(self, member, h):
        """``δF/δM`` (M the momentum density) from the derivative in the prognostic variable: ``v = M/h`` on CF and H1."""
        return member if self.formulation == 'lp' else member / h

    def _weights(self, xvars, coeff):
        """``{'c_nu4': √(h f), 'c_kappa4': √(W f)}``, the weights in the test functions, with the factors f of the network."""
        from firedrake import sqrt
        from .onsager import heat_mobility
        h, factors, weights = xvars['h'], self.factors(xvars, coeff), {}
        if self.viscous:
            weights['c_nu4'] = sqrt(h * factors.get('c_nu4', 1.0))
        if self.conducting:
            entropy = self.thermodynamics.entropy_for(coeff)
            qv = xvars['Qv'] / h if self.moist else None
            theta = xvars['S'] / h if self.thermo_variable == 'S' else entropy.vartheta(xvars['Eta'] / h, qv)
            # W = h B_S²/(−η_θθ) with B_S = T η_θ, in both forms
            B_S = self.discrete_heat_derivative(xvars) * (1.0 if self.thermo_variable == 'S' else entropy.eta_theta(theta))
            weights['c_kappa4'] = B_S * sqrt(heat_mobility(entropy, h, theta, factors.get('c_kappa4', 1.0)))
        return weights

    def _velocity_form(self, first, second, coeff):
        """``a_v(first, second)``: the weak negative Laplacian of a velocity (class docstring), with its facet and wall terms."""
        from .dissipative_forms import FunctionalDerivatives, dissipative_form
        divergence = self._coefficient('divergence', coeff)
        # 2 D':D' + β (tr D)² = 2 D:D + (β − 1)(tr D)²; in one dimension it is (1 + β) u_x²
        bulk = None if isinstance(divergence, float) and divergence == 1.0 else divergence - 1.0
        channels = self.kinematics.viscous_channels(shear=2.0, bulk=bulk, walls=self.wall_part)
        slots = [FunctionalDerivatives(velocity=velocity, continuous=self.continuous) for velocity in (first, second)]
        return dissipative_form(channels, *slots, self.measures, self.config.penalty)

    def _heat_form(self, first, second):
        """``a_θ(first, second)``: the weak negative Laplacian of a scalar, with its facet terms."""
        import ufl
        from .dissipative_forms import Channel, dissipative_form, jump_direction
        jump = (lambda value, side: None) if 'thermal' in self.continuous else (lambda value, side: ufl.jump(value) * jump_direction(self.normal, side))
        return dissipative_form([Channel('heat', 1.0, ufl.grad, jump)], first, second, self.measures, self.config.penalty)

    def rhs(self, xvars, t, coeff, xhats):
        """``−(x̂, S)`` (``M ẋ + rhs = 0``): the tendencies of the module docstring with the opposite sign."""
        from firedrake import inner
        from .metric_brackets import _zero_form
        if not (self.viscous or self.conducting):
            # the stage needs a form, one that changes nothing
            return _zero_form(xvars['h'], xhats['h'], self.measures.dx)
        weights, heat_test, form = self._weights(xvars, coeff), xhats[self.thermo_variable] / self.discrete_heat_derivative(xvars), 0
        if self.viscous:
            viscosity, laplacian = self.hyperdiffusivity('c_nu4', coeff), xvars[VELOCITY_LAPLACIAN]
            test = self._velocity(xhats[self.velocity_name], xvars['h'])
            form = form - self._velocity_form(viscosity * weights['c_nu4'] * laplacian, test, coeff)
            form = form - viscosity * heat_test * inner(laplacian, laplacian) * self.measures.dx
        if self.conducting:
            form = form + self._heat_form(self.hyperdiffusivity('c_kappa4', coeff) * weights['c_kappa4'] * xvars[HEAT_LAPLACIAN], heat_test)
        return form

    # --- statistics -----------------------------------------------------------------------

    def production_processes(self):
        """The processes that produce entropy: among ``hyperviscosity`` and ``hyperconduction``."""
        return (('hyperviscosity',) if self.viscous else ()) + (('hyperconduction',) if self.conducting else ())

    def monitored_derivatives(self):
        """``('dSdS',)`` with viscosity in buoyancy form (class docstring): the statistics record its smallest value."""
        return ('dSdS',) if self.viscous and self.thermo_variable == 'S' else ()

    def entropy_production_forms(self, xvars, coeff):
        """``{process: form}``: ``ν₄ ∫ R |lap_v|²`` and ``κ₄ ∫ lap_T²``."""
        from firedrake import inner
        forms = {}
        if self.viscous:
            laplacian, ratio = xvars[VELOCITY_LAPLACIAN], self._entropy_slot(xvars) / self.discrete_heat_derivative(xvars)
            forms['hyperviscosity'] = self.hyperdiffusivity('c_nu4', coeff) * ratio * inner(laplacian, laplacian) * self.measures.dx
        if self.conducting:
            forms['hyperconduction'] = self.hyperdiffusivity('c_kappa4', coeff) * xvars[HEAT_LAPLACIAN] ** 2 * self.measures.dx
        return forms


class HyperThermoViscousMetricPhysics(HyperThermoViscousMetricBracket, ForcingBase):
    """``hyperthermoviscousmetric`` on the H1 model (``advdens-cf-h1``, buoyancy form), as a forcing term.

    The velocity is ``F_v/h`` with ``F_v = P(h v)`` (MassFluxProjection) and ``B_S = h/2 + b`` is pointwise, as for ``thermoviscousmetric``.
    ``v``, ``h`` and ``S`` are continuous, so there are no facet terms between cells, and ``lap_v``, ``lap_T`` are in the CG spaces of ``v`` and ``S``.
    Arguments as HyperThermoViscousMetricBracket.
    """

    continuous = frozenset(('velocity', 'thermal'))

    def __init__(self, parameters, spaces, vars, hamiltonian, thermodynamics, entropy_functional, initcond, boundary=None):
        """As HyperThermoViscousMetricBracket, with the projection of ``h v``."""
        self.lumped = bool(parameters['spatial-discretization'].get('lump_mass', False))
        self.mass_flux = MassFluxProjection(spaces)
        super().__init__(parameters, spaces, vars, hamiltonian, thermodynamics, entropy_functional, initcond, boundary)

    @staticmethod
    def _layout(vars):
        """H1 has the velocity ``v`` and the projected mass flux ``F_v``."""
        return 'h1', 'v', MassFluxProjection.name

    @property
    def stiffness_key(self):
        """``'h1-lumped'`` with ``lump_mass`` on squares."""
        return 'h1-lumped' if self.lumped and self.family == 'Q' else super().stiffness_key

    def discrete_heat_derivative(self, xvars):
        """``h/2 + b`` with the Hamiltonian's (CG) topography, plus ``dB_S`` with a learned energy (pointwise_B_S)."""
        return pointwise_B_S(self.hamiltonian, xvars)

    def hamiltonian_aux_names(self):
        """``['dB_S']`` with a learned energy, else none: the other H1 energy derivatives are pointwise or owned here."""
        return pointwise_B_S_aux_names(self.hamiltonian) if self.viscous or self.conducting else []

    def derivative_sources(self):
        """``F_v``, ``dSdS``, with a learned energy ``dB_S``, and the bracket's own variables, for the statistics."""
        _, entropy, fluxes = super().derivative_sources()
        sources = [(self.mass_flux, [self.mass_flux.name] if self.viscous else []), entropy]
        if self.hamiltonian_aux_names():
            sources.append((self.hamiltonian.h1_derivatives, self.hamiltonian_aux_names()))
        return sources + [fluxes]

    def get_aux_vars_list(self):
        """``F_v`` with viscosity, ``dSdS`` with conduction."""
        return ([self.mass_flux.name] if self.viscous else []) + self.entropy_aux_names()

    def shared_aux_names(self):
        """Both may belong to other metric terms of the H1 model as well, with the same equations."""
        return self.get_aux_vars_list()

    def get_spacelist(self):
        """The spaces of ``get_aux_vars_list``."""
        entropy_spaces = dict(zip(self.entropy_functional.get_aux_vars_list(), self.entropy_functional.get_spacelist()))
        return (self.mass_flux.get_spacelist() if self.viscous else []) + [entropy_spaces[name] for name in self.entropy_aux_names()]

    def compute_aux_expressions(self, x, t, coeff, xhats, expressions):
        """The L2 projections of ``h v`` and of the entropy derivative."""
        if self.viscous:
            self.mass_flux.compute_dfdx_expressions(x, t, coeff, xhats, expressions)
        self.entropy_functional.compute_dfdx_expressions(x, t, coeff, xhats, expressions, names=self.entropy_aux_names())
