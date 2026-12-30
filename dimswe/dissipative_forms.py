"""Interior-penalty forms of metric brackets written as sums of squares (plans/thermoviscous-metric-plan.md, section 3).

A metric bracket ``(F, G) = Σ_k ∫ w_k Z_k[F]·Z_k[G]`` is a list of ``Channel`` objects: a weight ``w_k >= 0`` and a
force ``Z_k`` that is linear in the functional derivatives of its argument and contains first derivatives. On
discontinuous spaces each force comes with a facet jump ``y_k``, and the discrete bracket is

    (F, G)_h = Σ_k { ∫ w_k Z_k[F]·Z_k[G] dx
                     − ∫ Σ_± ½ w_k^± ( y_k^±[F]·Z_k^±[G] + Z_k^±[F]·y_k^±[G] ) dS
                     + C ∫ Σ_± w_k^±/(4 ĥ_±) y_k^±[F]·y_k^±[G] dS }.

It is symmetric, consistent, and positive semidefinite for *any* weights and forces when ``C >= 1``, provided every
facet quadrature point is also a cell quadrature point. The cell integral then contains, at each facet point, the share
``ĥ_± |Z|² w dS`` with ``ĥ_± = t |det J|/|det J_F|``. On quadrilaterals ``t = w_0/d`` (``w_0`` the end weight of the Gauss–Lobatto
rule on the unit interval; ``d`` because a corner point serves ``d`` facets), on triangles it comes with the rule
(dimswe.simplex_rules). Then completing the square at that point bounds the cross terms. No inverse inequality is used, so
the forces may be ratios and the weights exponentials or networks.

At a wall where the velocity, or a part of it, is prescribed to be 0 the wall takes the place of the other cell, with a jump ``y`` from the
cell's value to 0, and the whole share of the cell integral is available for one side:

    ∫ −w ( y[F]·Z[G] + Z[F]·y[G] ) ds + C ∫ w/ĥ y[F]·y[G] ds.

Elsewhere on the boundary there is no term, which is the natural condition: no stress and no flux.

``ThermoviscousForces`` gives the forces and jumps of viscosity, conduction and diffusion. All of them are projected
against the energy: with ``R = F_th/H_th`` for the thermodynamic density, a force is (the operator on F) − R (the same
operator on H), so ``Z_k[H] = y_k[H] = 0`` pointwise and the bracket conserves energy to round-off.

On immersed surfaces the two cells of a facet have different tangent planes. Every jump is then taken in the plane of the side it is seen from: a scalar
jumps by ``(a_s − a_o) n_s``, and the strain rate and the jump of the velocity are those of dimswe.surface_viscosity. The form and its properties
stay the same, because they hold for each side separately. On flat meshes ``(a_s − a_o) n_s`` is ``[[a]] n⁺`` for both sides, which is how it is written there.

The module needs UFL only; the measures come from ``bracket_measures`` (Firedrake).
"""
import dataclasses
import typing

import ufl
from ufl.geometry import FacetJacobianDeterminant, JacobianDeterminant

from .onsager import BULK_REACTIONS, CHANNELS, combine_forces
from .surface_viscosity import SurfaceStrain
from .thermodynamics import REACTIONS
from .ufl_helpers import immersed_domain

#: species letter of this module → name in dimswe.thermodynamics.REACTIONS
_SPECIES_NAMES = {'v': 'Qv', 'c': 'Qc', 'r': 'Qr'}


# ----------------------------------------------------------------------------------------- measures
@dataclasses.dataclass(frozen=True)
class BracketMeasures:
    """The matching cell and facet measures of a dissipative form.

    Attributes:
        dx: cell measure whose rule contains every point of the rule of dS.
        dS: interior-facet measure.
        facet_fraction: t, the cell weight at a facet point per unit facet weight, on the reference cell and facet.
        dim: topological dimension of the cells.
        mesh: the mesh (for the geometric factors).
        walls: measure of the boundary facets where channels with a wall jump act, with the points of dS (None: nowhere).
    """

    dx: object
    dS: object
    facet_fraction: float
    dim: int
    mesh: object
    walls: object = None

    def share(self, side=None):
        """``ĥ_±``: the cell weight available per unit facet weight at a facet point, on one side (None: at the boundary)."""
        cell, facet = abs(JacobianDeterminant(self.mesh)), abs(FacetJacobianDeterminant(self.mesh))
        # the facets of an interval are points, with facet Jacobian 1
        length = self.facet_fraction * _restrict(cell, side)
        return length if self.dim == 1 else length / _restrict(facet, side)


def _wall_measure(faces, rule):
    """The sum of the facet measures of BoundaryFaces with a quadrature rule (None: points), or None without faces."""
    from .boundary_conditions import measure_for
    measure = None
    for face in faces:
        part = measure_for(face, degree=0) if rule is None else measure_for(face, scheme=rule)
        measure = part if measure is None else measure + part
    return measure


def bracket_measures(mesh, degree, walls=()):
    """The matching measures for polynomials of a degree.

    On intervals and quadrilaterals they are the Gauss–Lobatto rules with ``degree + 1`` points per direction. ``degree = order`` is
    the rule the spaces use with ``lump_mass``, and the smallest that keeps the convergence order (plan section 4). On
    triangles they are the rules of the mass-lumping elements (dimswe.simplex_rules), with the same exactness in the cells.

    Args:
        mesh: a Firedrake mesh of intervals, quadrilaterals or triangles.
        degree: polynomial degree, at least 1.
        walls: the BoundaryFaces of ``BracketMeasures.walls``.

    Raises:
        ValueError: another cell type, or degree < 1.
    """
    from firedrake import dS, dx
    from .meshes import gauss_lobatto_legendre_cube_rule
    cell = mesh.ufl_cell().cellname
    cell = cell() if callable(cell) else cell  # a method in the Firedrake release, a property in UFL main
    dims = {'interval': 1, 'quadrilateral': 2, 'triangle': 2}
    if cell not in dims:
        raise ValueError('dissipative forms need interval, quadrilateral or triangle cells, got ' + str(cell))
    degree = int(degree)
    if degree < 1:
        raise ValueError('the quadrature rule needs degree >= 1, got ' + repr(degree))
    if cell == 'triangle':
        from finat.point_set import PointSet
        from finat.quadrature import QuadratureRule
        from .simplex_rules import facet_matched_triangle_rule
        rule = facet_matched_triangle_rule(degree)
        facet_rule = QuadratureRule(PointSet(rule.facet_points), rule.facet_weights)
        return BracketMeasures(dx(scheme=QuadratureRule(PointSet(rule.points), rule.weights)), dS(scheme=facet_rule),
                               rule.facet_fraction, 2, mesh, _wall_measure(walls, facet_rule))
    dim = dims[cell]
    facet_measure = dS(degree=0) if dim == 1 else dS(scheme=gauss_lobatto_legendre_cube_rule(dim - 1, degree))
    return BracketMeasures(dx(scheme=gauss_lobatto_legendre_cube_rule(dim, degree)), facet_measure,
                           1.0 / (degree * (degree + 1) * dim), dim, mesh,
                           _wall_measure(walls, None if dim == 1 else gauss_lobatto_legendre_cube_rule(1, degree)))


# --------------------------------------------------------------------------------- the generic form
@dataclasses.dataclass(frozen=True)
class Channel:
    """One square ``w |Z|²`` of a metric bracket.

    Attributes:
        name: process the channel belongs to (statistics group the entropy production by it).
        weight: non-negative scalar UFL expression, evaluated on each side at facets.
        force: function of a FunctionalDerivatives, the cell force ``Z`` (None when it is identically zero).
        jump: function of (FunctionalDerivatives, side), the facet jump ``y`` seen from a side (None: continuous).
        wall: function of a FunctionalDerivatives, the jump ``y`` from the cell to a wall (None: the walls are free).
    """

    name: str
    weight: object
    force: typing.Callable
    jump: typing.Callable
    wall: typing.Callable = None


def _restrict(value, side):
    """A cell expression on one side of a facet (plain numbers are the same on both; side None: at the boundary)."""
    return value(side) if side is not None and isinstance(value, ufl.core.expr.Expr) else value


def dissipative_form(channels, F, G, measures, penalty=1.0):
    """The discrete bracket ``(F, G)_h`` (see the module docstring) as a UFL form.

    Args:
        channels: list of Channel.
        F: FunctionalDerivatives of the first slot (test functions, for the equations of motion).
        G: FunctionalDerivatives of the second slot (the entropy's).
        measures: BracketMeasures.
        penalty: ``C >= 1`` (smaller values lose the positivity; tests use them as controls).

    Returns:
        a UFL form, or 0 when every channel vanishes.
    """
    form = 0
    for channel in channels:
        force_F, force_G = channel.force(F), channel.force(G)
        if force_F is not None and force_G is not None:
            form = form + channel.weight * ufl.inner(force_F, force_G) * measures.dx
        facet = 0
        for side in ('+', '-'):
            weight = _restrict(channel.weight, side)
            jump_F, jump_G = channel.jump(F, side), channel.jump(G, side)
            if jump_F is not None and force_G is not None:
                facet = facet - 0.5 * weight * ufl.inner(jump_F, force_G(side))
            if jump_G is not None and force_F is not None:
                facet = facet - 0.5 * weight * ufl.inner(force_F(side), jump_G)
            if jump_F is not None and jump_G is not None:
                facet = facet + penalty * weight / (4.0 * measures.share(side)) * ufl.inner(jump_F, jump_G)
        if not isinstance(facet, int):
            form = form + facet * measures.dS
        if measures.walls is not None and channel.wall is not None:
            form = form + _wall_terms(channel, F, G, measures, penalty)
    return form


def _wall_terms(channel, F, G, measures, penalty):
    """The boundary terms of a channel at the walls (see the module docstring), or 0."""
    force_F, force_G, jump_F, jump_G = channel.force(F), channel.force(G), channel.wall(F), channel.wall(G)
    terms = 0
    if jump_F is not None and force_G is not None:
        terms = terms - channel.weight * ufl.inner(jump_F, force_G)
    if jump_G is not None and force_F is not None:
        terms = terms - channel.weight * ufl.inner(force_F, jump_G)
    if jump_F is not None and jump_G is not None:
        terms = terms + penalty * channel.weight / measures.share() * ufl.inner(jump_F, jump_G)
    return terms if isinstance(terms, int) else terms * measures.walls


# ---------------------------------------------------------------------- viscosity, conduction, diffusion
@dataclasses.dataclass(frozen=True)
class FunctionalDerivatives:
    """The functional derivatives of one slot of the bracket.

    Attributes:
        velocity: ``δF/δM`` with M the momentum density: the test function of ``m`` (LP), or that of ``v`` divided by
            ``h`` (CF, H1). None when zero.
        thermal: ``δF/δS`` or ``δF/δEta``. None when zero.
        species: ``{'v': δF/δQ_v, 'c': ..., 'r': ...}``; missing entries are zero.
        continuous: names among ``'velocity'``, ``'thermal'``, ``'v'``, ``'c'``, ``'r'`` that do not jump between cells.
    """

    velocity: object = None
    thermal: object = None
    species: dict = dataclasses.field(default_factory=dict)
    continuous: frozenset = frozenset()


def _rotate_transpose(vector):
    """``J_⊥ᵀ (x, y) = (y, −x)``."""
    return ufl.as_vector([vector[1], -vector[0]])


def strain_rate(velocity):
    """``sym ∇v`` (``∇v`` for the scalar velocity of a one-dimensional model)."""
    return ufl.sym(ufl.grad(velocity)) if velocity.ufl_shape else ufl.grad(velocity)


def trace(strain):
    """The trace of a strain (the only component in one dimension)."""
    return ufl.tr(strain) if len(strain.ufl_shape) == 2 else strain[0]


def jump_direction(normal, side):
    """The vector ``e`` for which ``(a⁺ − a⁻) e`` is the jump ``(a_s − a_o) n_s`` seen from a side: ``n⁺``, and on surfaces ``−n⁻`` for side '-'."""
    return -normal('-') if side == '-' and immersed_domain(normal) is not None else normal('+')


def _add(a, b):
    """a + b where None is zero."""
    return b if a is None else a if b is None else a + b


class ThermoviscousForces:
    """Energy-projected forces and jumps of the thermoviscous bracket (plan sections 2.1 and 3.1).

    With ``R = F_th/H_th``:

    - strain ``D[F] = sym∇F_M − R sym∇u``;  jump ``sym(([[F_M]] − {R}[[u]]) ⊗ n)``; at a wall ``sym((F_M − R u) ⊗ n)`` or a
      part of it (strain_wall);
    - heat ``X_θ[F] = H_th ∇R``;  jump ``H_th^± [[R]] n``;
    - water ``X_α[F] = ∇F_α − R ∇H_α``;  jump ``([[F_α]] − {R}[[H_α]]) n``;
    - reactions ``N_ρ[F] = Σ_α ν^ρ_α (F_α − R H_α)``;  no jump.

    Args:
        energy: FunctionalDerivatives of the energy (velocity ``u``, ``B_S`` or ``T``, ``L_α`` or ``μ_α``). These must
            be the *discrete* derivatives, members of the test spaces, for energy to be exact.
        normal: the facet normal.
        uniform: species whose energy derivative is a constant in space (its gradient and jump are skipped).
        conversion: None in buoyancy form. In entropy form the pair ``(η_θ, η_{q_v})`` (the second None without
            moisture), which turns the heat and vapour forces of entropy-form derivatives into those of buoyancy form,

                X_θ → η_θ X_θ,     X_v → X_v + η_{q_v} X_θ

            (the chain rule of ``Eta = h η(S/h, Q_v/h)``). So the mobilities of dimswe.onsager are the same in both
            forms: the bracket is one operator in two sets of variables (``K̂ = J K Jᵀ``). A pointwise combination of
            forces that annihilate the energy still does.
        surface: the SurfaceStrain on an immersed surface (default there: without the correction for rotations); None on flat meshes.
        odd_profile: on a surface, the Coriolis parameter over its reference value, which the odd slopes are multiplied by. It changes sign across
            the equator, and with it the sense of the rotation that they stand for.
    """

    def __init__(self, energy, normal, uniform=('c', 'r'), conversion=None, surface=None, odd_profile=1.0):
        """Store the energy derivatives, the conversion to buoyancy form and the geometry."""
        domain = immersed_domain(normal)
        self.surface = SurfaceStrain(domain, normal) if surface is None and domain is not None else surface
        self.odd_profile = odd_profile
        self.energy = energy
        self.normal = normal
        self.uniform = frozenset(uniform)
        self.conversion = conversion

    def _to_buoyancy_form(self, forces, side=None):
        """Apply ``conversion`` to a dict of forces (side None) or of jumps seen from a side."""
        heat = forces['theta']
        if self.conversion is None or heat is None:
            return forces
        eta_theta, eta_qv = self.conversion if side is None else [_restrict(value, side) for value in self.conversion]
        converted = dict(forces, theta=eta_theta * heat)
        if eta_qv is not None:
            converted['v'] = _add(forces['v'], eta_qv * heat)
        return converted

    # --- geometry
    def _strain_rate(self, velocity):
        """``sym ∇v``, on a surface its tangential part."""
        return strain_rate(velocity) if self.surface is None else self.surface.strain(velocity)

    def _rotate_transpose(self, side=None):
        """The function ``J_⊥ᵀ``. On a surface it is ``X → −k × X``, times odd_profile, with the normal ``k`` of the cell (on a side of a facet)."""
        if self.surface is None:
            return _rotate_transpose
        k, profile = _restrict(self.surface.cell_normal, side), _restrict(self.odd_profile, side)
        return lambda vector: -profile * ufl.cross(k, vector)

    # --- cells
    def ratio(self, F):
        """``R = F_th/H_th`` (None when F has no thermal derivative)."""
        return None if F.thermal is None else F.thermal / self.energy.thermal

    def strain(self, F):
        """``D[F]``."""
        own = None if F.velocity is None else self._strain_rate(F.velocity)
        ratio = self.ratio(F)
        heating = None if ratio is None or self.energy.velocity is None else -ratio * self._strain_rate(self.energy.velocity)
        return _add(own, heating)

    def transport(self, F):
        """``{channel: X_a[F]}`` for heat and the species."""
        ratio = self.ratio(F)
        forces = {'theta': None if ratio is None else self.energy.thermal * ufl.grad(ratio)}
        for species in CHANNELS[1:]:
            value = F.species.get(species)
            force = None if value is None else ufl.grad(value)
            if ratio is not None and species not in self.uniform and species in self.energy.species:
                force = _add(force, -ratio * ufl.grad(self.energy.species[species]))
            forces[species] = force
        return self._to_buoyancy_form(forces)

    def reaction(self, F, reaction):
        """``N_ρ[F]``."""
        ratio, total = self.ratio(F), None
        for species in BULK_REACTIONS[reaction]:
            nu = REACTIONS[reaction][_SPECIES_NAMES[species]]
            value = F.species.get(species)
            if value is not None:
                total = _add(total, nu * value)
            if ratio is not None and species in self.energy.species:
                total = _add(total, -nu * ratio * self.energy.species[species])
        return total

    # --- facets
    def _projected_jump(self, value, energy_value, ratio, jump=ufl.jump):
        """``[[F]] − {R}[[H]]`` (None when both parts are absent), for a linear jump operator."""
        own = None if value is None else jump(value)
        heating = None if ratio is None or energy_value is None else -ufl.avg(ratio) * jump(energy_value)
        return _add(own, heating)

    def strain_jump(self, F, side='+'):
        """``sym(([[F_M]] − {R}[[u]]) ⊗ n)``: on flat meshes the same seen from both sides, on surfaces in the plane of the side's cell."""
        if 'velocity' in F.continuous:
            return None
        if self.surface is not None:
            jump = self._projected_jump(F.velocity, self.energy.velocity, self.ratio(F), lambda v: self.surface.jump(v, side))
            return None if jump is None else ufl.sym(ufl.outer(jump, self.normal(side)))
        jump = self._projected_jump(F.velocity, self.energy.velocity, self.ratio(F))
        if jump is None:
            return None
        normal = self.normal('+')
        return ufl.sym(ufl.outer(jump, normal)) if jump.ufl_shape else jump * normal

    def strain_wall(self, F, part='full'):
        """The strain jump to a wall at rest: ``sym((F_M − R u) ⊗ n)``, for a part of the velocity.

        For the energy it is 0, so the work of the wall's friction becomes heat.

        Args:
            F: FunctionalDerivatives.
            part: ``'full'``; ``'normal'`` (free slip); or ``'tangential'`` (no slip in a space whose members have no normal
                component at the walls).
        """
        ratio, value = self.ratio(F), F.velocity
        if ratio is not None and self.energy.velocity is not None:
            value = _add(value, -ratio * self.energy.velocity)
        if value is None:
            return None
        if not value.ufl_shape:  # one dimension: the velocity is a number, and normal to the wall
            return value * self.normal
        if part != 'full':
            normal = ufl.dot(value, self.normal) * self.normal
            value = normal if part == 'normal' else value - normal
        return ufl.sym(ufl.outer(value, self.normal))

    def transport_jumps(self, F, side):
        """``{channel: y_a^±[F]}`` for heat and the species."""
        ratio, normal = self.ratio(F), jump_direction(self.normal, side)
        heat = None
        if ratio is not None and 'thermal' not in F.continuous:
            heat = self.energy.thermal(side) * ufl.jump(ratio) * normal
        jumps = {'theta': heat}
        for species in CHANNELS[1:]:
            energy_value = None if species in self.uniform else self.energy.species.get(species)
            jump = None
            if species not in F.continuous:
                jump = self._projected_jump(F.species.get(species), energy_value, ratio)
            jumps[species] = None if jump is None else jump * normal
        return self._to_buoyancy_form(jumps, side)

    # --- channels
    def viscous_channels(self, shear=None, bulk=None, coupling=None, walls=None):
        """The shear channel ``|D|²`` and the bulk channel ``(tr D + Σ_ρ a_ρ N_ρ)²``.

        Args:
            shear: weight ``2 ν h T`` (None: no shear viscosity).
            bulk: weight ``λ h T`` (None: no bulk channel).
            coupling: ``{reaction: a_ρ}`` (the limited couplings of dimswe.onsager; missing: 0).
            walls: the part of the velocity that is set to 0 at the walls (BracketMeasures.walls), see strain_wall; None: no term. The
                bulk channel has none for ``'tangential'``, because the trace of that jump is 0.
        """
        wall = None if walls is None else (lambda F: self.strain_wall(F, walls))
        channels = []
        if shear is not None:
            channels.append(Channel('shear', shear, self.strain, self.strain_jump, wall))
        if bulk is not None:
            coupling = dict(coupling or {})

            def force(F):
                """``tr D[F] + Σ_ρ a_ρ N_ρ[F]``."""
                strain = self.strain(F)
                total = None if strain is None else trace(strain)
                for reaction, a in coupling.items():
                    term = self.reaction(F, reaction)
                    total = _add(total, None if term is None else a * term)
                return total

            def jump(F, side):
                """The trace of the strain jump (the reactions have none)."""
                strain = self.strain_jump(F, side)
                return None if strain is None else trace(strain)

            def wall_jump(F):
                """The trace of the strain jump to a wall."""
                strain = self.strain_wall(F, walls)
                return None if strain is None else trace(strain)

            channels.append(Channel('bulk', bulk, force, jump, wall_jump if walls in ('full', 'normal') else None))
        return channels

    def transport_channels(self, diagonal, slopes=None, odd_slopes=None):
        """The heat and water channels ``D_b |Σ_a (s_ab + s'_ab J_⊥ᵀ) X_a|²``.

        Args:
            diagonal: ``{channel: D_b}``, mobilities (dimswe.onsager.heat_mobility, vapour_mobility); missing or None:
                the channel is not built.
            slopes, odd_slopes: ``{name: value}`` as in dimswe.onsager.combine_forces.
        """
        slopes, odd_slopes = dict(slopes or {}), dict(odd_slopes or {})
        channels = []
        for channel in CHANNELS:
            weight = diagonal.get(channel)
            if weight is None:
                continue

            def force(F, channel=channel):
                """The combined force of this channel."""
                return combine_forces(self.transport(F), slopes, odd_slopes, self._rotate_transpose())[channel]

            def jump(F, side, channel=channel):
                """The same combination of the jumps, with this side's slopes."""
                return combine_forces(self.transport_jumps(F, side), {k: _restrict(v, side) for k, v in slopes.items()},
                                      {k: _restrict(v, side) for k, v in odd_slopes.items()}, self._rotate_transpose(side))[channel]

            channels.append(Channel('heat' if channel == 'theta' else 'water', weight, force, jump))
        return channels


def neutral_diffusion_form(test, density, h, diffusivity, normal, measures, penalty=1.0):
    """``−(test, ∇·(h D ∇(Q/h)))`` for a species without entropy (cloud, rain), as a symmetric interior-penalty form.

    It is outside the metric bracket: with a constant latent energy and an entropy independent of the species, the flux
    ``J = −h D ∇q`` changes neither energy nor entropy, and it conserves the species (plan section 2.4). The sign is
    that of ``dissipative_form`` (positive for smoothing): the equation of motion is ``(test, ∂_t Q) = −form``.

    Args:
        test: test function of the density Q.
        density: ``Q = h q``.
        h: depth.
        diffusivity: ``D >= 0``.
        normal: facet normal.
        measures: BracketMeasures.
        penalty: as in dissipative_form.
    """
    ratio, weight = density / h, h * diffusivity
    form = weight * ufl.inner(ufl.grad(ratio), ufl.grad(test)) * measures.dx
    facet = 0
    for side in ('+', '-'):
        n = jump_direction(normal, side)
        facet = facet - 0.5 * weight(side) * (ufl.jump(test) * ufl.dot(ufl.grad(ratio)(side), n)
                                              + ufl.jump(ratio) * ufl.dot(ufl.grad(test)(side), n))
        facet = facet + penalty * weight(side) / (4.0 * measures.share(side)) * ufl.jump(test) * ufl.jump(ratio)
    return form + facet * measures.dS
