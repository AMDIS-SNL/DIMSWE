"""Entropy functional classes for the metriplectic framework.

In a metriplectic system the entropy functional plays a dual role: it enters the
metric (symmetric) bracket as a degeneracy condition, and its functional derivatives
are needed alongside those of the Hamiltonian when assembling the right-hand side.

Currently only ``EmptyEntropy`` is implemented; it is a no-op placeholder used when
no explicit entropy functional is required (e.g. in purely Hamiltonian runs or while
the entropy coupling is under development).
"""

from .operators import FunctionalBase

class EmptyEntropy(FunctionalBase):
    """Placeholder entropy functional that contributes nothing to the dynamics.

    The entropy is identically zero: ``compute_total_entropy`` returns a zero entropy
    density, and ``compute_dfdx_expressions`` and ``get_aux_vars_list`` inherit the
    no-op defaults from ``FunctionalBase`` (no derivatives, no auxiliary variables).
    """

    # def __init__(self, spaces, vars):
    #     self.spaces = spaces
    #     self.vars = vars
    #     self.entropy_name = vars.entropy_name
    def __init__(self):
        pass

    def compute_total_entropy(self, state=None):
        """Return the pointwise entropy density of the empty entropy, which is zero.

        Mirrors ``compute_total_energy(state)`` of the Hamiltonians, whose result the
        statistics integrate over the domain.

        Args:
            state: dict of state UFL functions (unused; the empty entropy depends on nothing).

        Returns:
            ``0.0``. It is a plain number, not a UFL expression with a domain, so callers that
            integrate it must handle the zero (or simply record a total entropy of 0).
        """
        return 0.0


class MoistEntropy(FunctionalBase):
    """The entropy ``S = ∫ h η(θ, q_v)`` of the thermal shallow-water models (plan section 5).

    It is the entropy of the metric bracket ``threewaymetric``. In buoyancy form its derivatives are
    projected aux variables, so the second law holds exactly before time discretization:

    - ``dSdS = P(η_θ(S/h))`` in the ``S`` space and ``dSdQv = P(η_{q_v}(Q_v/h))`` in the ``Qv`` space;
    - then ``dS/dt = (dSdS, Ṡ) + (dSdQv, Q̇_v)`` at fixed depth, and with these same projections in the bracket
      ``dS/dt = Σ ∫ Λ A² ≥ 0``.

    With ``depth_derivative`` there is also ``dSdh = P(η − θ η_θ − q_v η_{q_v})`` in the ``h`` space, for a bracket that moves mass (``wavespeedmetric``).

    In entropy form ``δS/δEta = 1`` and ``δS/δQ = 0``: there are no aux variables.

    It owns no coefficients: ``L`` and ``alpha`` belong to the model's thermodynamics.

    Args:
        spaces: the model's spaces (None during symbolic tracing).
        vars: the variable set (``entropy_name`` 'S' or 'Eta'; ``Qv`` for moist models).
        thermodynamics: the model's ModelThermodynamics.
        depth_derivative: also provide ``dSdh`` (buoyancy form).
    """

    def __init__(self, spaces, vars, thermodynamics, depth_derivative=False):
        """Record the form and, in buoyancy form, the aux variables and their spaces."""
        self.spaces = spaces
        self.vars = vars
        self.thermodynamics = thermodynamics
        self.thermo_variable = vars.entropy_name
        self.aux = []
        if self.thermo_variable == 'S':
            self.aux.append(('dSdS', 'S'))
            if thermodynamics.moist:
                self.aux.append(('dSdQv', 'Qv'))
            if depth_derivative:
                self.aux.append(('dSdh', 'h'))

    def get_aux_vars_list(self):
        """``['dSdS', 'dSdQv']`` in buoyancy form (``['dSdS']`` without moisture), and ``'dSdh'`` with depth_derivative; none in entropy form."""
        return [name for name, _ in self.aux]

    def get_spacelist(self):
        """The spaces of the aux variables: those of ``S`` and ``Qv`` (CF/LP form variables, or the H1 spacelist)."""
        if hasattr(self.vars, 'get_variable'):
            return [self.vars.get_variable(variable).space(self.spaces) for _, variable in self.aux]
        varlist = self.vars.get_varlist()
        return [self.vars.get_spacelist()[varlist.index(variable)] for _, variable in self.aux]

    def raw_derivatives(self, xvars, coeff=None):
        """Pointwise ``{'dSdS': η_θ, 'dSdQv': η_{q_v}, 'dSdh': η − θ η_θ − q_v η_{q_v}}`` (buoyancy form)."""
        entropy = self.thermodynamics.entropy_for(coeff)
        h = xvars['h']
        theta, qv = xvars['S'] / h, xvars['Qv'] / h if entropy.moist else None
        derivatives = {'dSdS': entropy.eta_theta(theta)}
        derivatives['dSdh'] = entropy.eta(theta, qv) - theta * derivatives['dSdS']
        if entropy.moist:
            derivatives['dSdQv'] = entropy.eta_q('Qv', qv)
            derivatives['dSdh'] = derivatives['dSdh'] - qv * derivatives['dSdQv']
        return derivatives

    def compute_dfdx_expressions(self, xvars, t, coeff, xhats, expressions, names=None):
        """L2 projections of the entropy derivatives (buoyancy form; nothing in entropy form).

        names: only these aux variables (default: all), for a term that does not read every one (H1).
        """
        if not self.aux:
            return
        from firedrake import inner
        raw = self.raw_derivatives(xvars, coeff)
        dx = self.spaces.dx
        for name in self.get_aux_vars_list() if names is None else names:
            expressions[name] = [inner(xhats[name], xvars[name])*dx, inner(xhats[name], raw[name])*dx]

    def compute_total_entropy(self, state, coeff=None):
        """The entropy density ``h η``: ``Eta`` in entropy form, else ``h η(S/h, Q_v/h)``."""
        from .statistics import total_entropy_density
        return total_entropy_density(self.thermodynamics, state, coeff)
