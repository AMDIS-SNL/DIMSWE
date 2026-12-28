"""The phase-change stage of ``threewaymetric`` on arrays of point values, for the offline fit of its learned mobility.

A model runs the bracket as a stage of its own: some substeps of an explicit Runge-Kutta method, in which the depth is fixed
and every evaluation projects the entropy derivatives again. In a finite-rate stage the rates change much within one step, so
a mobility cannot be read off the change that a truth's physics made. It is fitted by running the
stage itself and comparing the change (``workflows/pretrain_nn.py``, ``target: truth``).

``MetricStage`` does that with JAX, on the values at the bracket's quadrature points, cell by cell. The bracket's
expressions are those of the model (``ThreeWayMetricBracket.terms``), evaluated on arrays. The projections are given as
functions, so nothing couples cells except where a continuous ``S`` does. Buoyancy form only.

With lumped mass (H1) the model projects with the same quadrature rule, and the stage equals the model's to round-off. Without,
the model projects the entropy derivatives with a rule of its own, so the two differ by quadrature errors.
"""

from .jax_setup import import_jax

jax = import_jax()
import jax.numpy as jnp  # noqa: E402

from ..metric_brackets import ThreeWayMetricBracket  # noqa: E402

#: the variables that the phase change moves
STAGE_VARIABLES = ('S', 'Qv', 'Qc', 'Qr')


class PointwiseBracket(ThreeWayMetricBracket):
    """The bracket ``threewaymetric`` with its fields given as arrays, in buoyancy form.

    ``xvars`` holds the arrays ``h``, ``S``, ``Qv``, ``Qc``, ``Qr``, the topography ``b``, ``B_S`` and the projected ``dSdS``,
    ``dSdQv``. The scalar coefficients have the values of the cfg.

    Args:
        bracket: the model's bracket, whose configuration, thermodynamics and mobility network are used.
        weights: the network's weights, an array.
    """

    def __init__(self, bracket, weights):
        """Take over what the bracket's expressions read."""
        self.config = bracket.config
        self.thermodynamics = bracket.thermodynamics
        self.thermo_variable = bracket.thermo_variable
        self.slopes = bracket.slopes
        self.coeff_names = ()
        self.k_rv = bracket.k_rv
        self.mobility_factors = bracket.mobility_factors
        self.weights = weights

    def discrete_B_S(self, xvars):
        """``B_S``, given with the fields."""
        return xvars['B_S']

    def mobility_factor(self, reaction, xvars, theta, qsat):
        """The learned factor of a reaction's mobility at every point."""
        h = xvars['h']
        z = jnp.stack([xvars['Qv'] / h, xvars['Qc'] / h, xvars['Qr'] / h, theta, h, qsat, xvars['b']], axis=-1)
        factor = self.mobility_factors[reaction]
        return jax.vmap(lambda point: factor(point, self.weights))(z.reshape(-1, z.shape[-1])).reshape(h.shape)

    def sources(self, xvars):
        """{variable: its pointwise source per volume and time} of the phase change and the autoconversion."""
        fluxes, autoconversion = self.terms(xvars, None)
        sources = {'S': 0., 'Qv': 0., 'Qc': -autoconversion, 'Qr': autoconversion}
        for name in STAGE_VARIABLES:
            test = {other: float(other == name) for other in STAGE_VARIABLES}
            for flux, reaction, condensate in fluxes:
                sources[name] = sources[name] + flux * self.coupled_force(xvars, None, reaction, condensate, test)
        return sources


class MetricStage:
    """The stage of a model that runs its bracket ``threewaymetric``, on arrays (module docstring).

    Args:
        bracket: the model's bracket, with a mobility network, in buoyancy form.
        tableau: the stage's explicit Runge-Kutta method (dimswe.rk_tableaux.ButcherTableau).
        substeps: its number of substeps in one time step.
        dt: the time step.
        project_water: function applying the L2 projection onto the space of the water variables to an array of point values.
        project_thermo: the same for the space of ``S``.
        projected_B_S: True for a model that reads the projected ``B_S`` (CF, LP), False for ``h/2 + b`` pointwise (H1).
    """

    def __init__(self, bracket, tableau, substeps, dt, project_water, project_thermo, projected_B_S):
        """Store the arguments."""
        if bracket.thermo_variable != 'S':
            raise ValueError("the stage of threewaymetric on arrays is written for the buoyancy form")
        self.bracket = bracket
        self.tableau = tableau
        self.substeps = int(substeps)
        self.dt = float(dt)
        self.project = {name: project_thermo if name == 'S' else project_water for name in STAGE_VARIABLES}
        self.projected_B_S = projected_B_S

    def tendencies(self, bracket, state, fixed):
        """{variable: its tendency} of the discrete model at a state."""
        entropy = bracket.thermodynamics.entropy
        xvars = {**fixed, **state}
        xvars['dSdS'] = self.project['S'](entropy.eta_theta(state['S'] / fixed['h']))
        xvars['dSdQv'] = self.project['Qv'](entropy.eta_q('Qv', state['Qv'] / fixed['h']))
        return {name: self.project[name](source) for name, source in bracket.sources(xvars).items()}

    def run(self, state, h, b, weights):
        """Return the state after the stage.

        Args:
            state: {variable: array} of the densities ``S``, ``Qv``, ``Qc`` and ``Qr`` before the stage.
            h, b: depth and topography, which the stage does not change.
            weights: the mobility network's weights.
        """
        bracket = PointwiseBracket(self.bracket, weights)
        B_S = h / 2. + b
        fixed = {'h': h, 'b': b, 'B_S': self.project['S'](B_S) if self.projected_B_S else B_S}
        dt = self.dt / self.substeps
        A, weights_b = self.tableau.A, self.tableau.b

        def advance(start, coefficients, slopes):
            """start + dt sum_j coefficients_j slopes_j, leaving out zero coefficients."""
            result = dict(start)
            for coefficient, slope in zip(coefficients, slopes):
                if coefficient != 0.:
                    result = {name: result[name] + dt * float(coefficient) * slope[name] for name in result}
            return result

        for _ in range(self.substeps):
            slopes = []
            for row in A:
                slopes.append(self.tendencies(bracket, advance(state, row, slopes), fixed))
            state = advance(state, weights_b, slopes)
        return state
