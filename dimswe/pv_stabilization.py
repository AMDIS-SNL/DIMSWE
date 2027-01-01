"""Stabilization of the potential vorticity of the CF q variant (``spatial-discretization.pv_stabilization``).

With ``upwind_v: false`` the vorticity term of the curl-form bracket is (vtest, q F^perp), with the potential vorticity q
in CG. Nothing in it damps grid-scale vorticity. The stabilized term uses another q in the same place,

    q* = q - tau (r - pi),     r = F . grad(q) / rho,     tau = c Delta / (k sqrt(abs(F / rho)^2 + delta^2)),

with the cell size Delta, the order k and the width delta of the upwind switch (dimswe.dg_forms). F . F^perp = 0
pointwise, so energy is conserved for any q*.

- ``apvm``: pi = 0, the anticipated potential vorticity method. First order, no solve.
- ``projected``: pi in CG solves (qhat, tau rho pi) = (qhat, tau rho r) for all qhat. Only the part of r that CG cannot
  represent is left, so the term is of high order. pi depends on q and F, which are auxiliary variables themselves, so it is a
  dependent one (dimswe.timestepping.DependentAux).

Potential enstrophy Z = (q, rho q) / 2: if h is transported by the mass flux F that q sees, dh/dt = -div F, and the buoyancy is
uniform, the brackets conserve Z, and the stabilization changes it by -(tau rho, r (r - pi)). For ``projected`` that is
-(tau rho, (r - pi)^2), and for ``apvm`` -(tau rho, r^2), so it never grows (``enstrophy_dissipation``).
"""
import dataclasses

from firedrake import grad, inner, sqrt

#: allowed values of spatial-discretization.pv_stabilization
PV_STABILIZATIONS = ('none', 'projected', 'apvm')
#: default of spatial-discretization.pv_stabilization_c, the constant c of tau
DEFAULT_CONSTANT = 0.5
#: name of the dependent aux variable pi of the projected form
PROJECTED_ADVECTION = 'q_advection'


def pv_stabilization_kind(parameters):
    """The validated ``spatial-discretization.pv_stabilization`` ('none' if it is absent or null)."""
    kind = parameters['spatial-discretization'].get('pv_stabilization')
    if kind is None:
        return 'none'
    if kind not in PV_STABILIZATIONS:
        raise ValueError("spatial-discretization.pv_stabilization must be one of " + str(list(PV_STABILIZATIONS)) + ", got " + repr(kind))
    return kind


@dataclasses.dataclass
class PVStabilization:
    """The stabilized potential vorticity q* of the CF q variant in 2D (module docstring).

    Attributes:
        kind: 'projected' or 'apvm'.
        constant: the constant c of tau, positive.
        width: the velocity scale delta, that of the upwind switch.
        order: the order k of the spaces.
        cell_size: a DG0 Function with the size of every cell (dimswe.meshes.cell_sizes), or None during symbolic tracing.
    """
    kind: str
    constant: float
    width: float
    order: int = 1
    cell_size: object = None

    @classmethod
    def from_parameters(cls, parameters, width, spaces=None):
        """The stabilization of a cfg, or None if it is off.

        Args:
            parameters: the cfg dict; reads ``pv_stabilization`` and ``pv_stabilization_c``.
            width: the width of the bracket's upwind switch.
            spaces: DeRhamComplex, or None during symbolic tracing.
        """
        disc = parameters['spatial-discretization']
        kind, constant = pv_stabilization_kind(parameters), disc.get('pv_stabilization_c')
        if kind == 'none':
            if constant is not None:
                raise ValueError("spatial-discretization.pv_stabilization_c needs pv_stabilization: projected or apvm")
            return None
        constant = DEFAULT_CONSTANT if constant is None else constant
        if isinstance(constant, bool) or not isinstance(constant, (int, float)) or not constant > 0:
            raise ValueError("spatial-discretization.pv_stabilization_c must be a positive number, got " + repr(constant))
        if spaces is None:
            return cls(kind, float(constant), width)
        from .meshes import cell_sizes
        return cls(kind, float(constant), width, spaces.order, cell_sizes(spaces.mesh))

    def time_scale(self, F, rho):
        """tau: the time in which the flow crosses c / k of a cell. It stays finite, and smooth, where the flow vanishes."""
        speed = sqrt(inner(F, F) / rho ** 2 + self.width ** 2)
        return self.constant / self.order * self.cell_size / speed

    def projection_expressions(self, q, F, rho, projected, qhat, dx):
        """[lhs, rhs] of the equation of pi: (qhat, tau rho pi) = (qhat, tau rho r), where rho r = F . grad(q)."""
        tau = self.time_scale(F, rho)
        return [inner(qhat, tau * rho * projected) * dx, inner(qhat, tau * inner(F, grad(q))) * dx]

    def unresolved_advection(self, q, F, rho, projected=None):
        """r - pi for ``projected`` (projected: pi), r for ``apvm``."""
        advection = inner(F, grad(q)) / rho
        return advection if self.kind == 'apvm' else advection - projected

    def stabilized(self, q, F, rho, projected=None):
        """q* = q - tau (r - pi)."""
        return q - self.time_scale(F, rho) * self.unresolved_advection(q, F, rho, projected)

    def enstrophy_dissipation(self, q, F, rho, projected=None):
        """The density tau rho (r - pi)^2 (apvm: tau rho r^2) of the rate at which the stabilization removes potential enstrophy."""
        return self.time_scale(F, rho) * rho * self.unresolved_advection(q, F, rho, projected) ** 2
