"""Learned coefficients of the metric bracket ``thermoviscousmetric`` (plans/thermoviscous-metric-plan.md, section 5.2).

One MLP of the pointwise state has one output per learned coefficient. Any real outputs give an admissible bracket, because its
coefficients are triangular factors (dimswe.onsager):

- a viscosity or diffusivity c becomes ``c · f(N)`` with a positive factor: ``f = exp(l tanh(N/l))``, ``l = ln(max_factor)``, in
  mode 'residual' (``exp(N)`` for small N, between 1/max_factor and max_factor) or ``f = softplus(N)`` in mode 'rates'.
  The bound keeps an explicit time step stable that is stable for ``c · max_factor``. The constants ``C_s``, ``Pr_t`` and ``Sc_t`` of the
  eddy viscosity change in the same way (C_s enters squared);
- a slope or coupling c becomes ``c + c0 N``, with the fixed scale c0 of the coefficient, and may take either sign. It has no
  bound: a large one also raises the largest eigenvalue, which the time-step check of the scalar values does not see.

In residual mode the last layer is zero, so training starts at the scalar coefficients.

The features are the seven of the mobility network (dimswe.ml.mobilities),

    (h − 1, θ − 1, q_v, q_c, q_r, q_sat − q_v, b),

in the units of ``dimswe.nondimensional`` (without the water ones in the dry model) and, with ``strain_features``,
``ln(1 + |D|²)`` and ``ln(1 + (∇·u)²)`` of the strain rate. These are unchanged by rotations and reflections. The vorticity
is not a feature: it changes sign under a reflection, and so would coefficients that must not.
"""
from .networks import MLP

#: names of the features, in input order
MOIST_FEATURES = ('depth', 'buoyancy', 'vapour', 'cloud', 'rain', 'saturation_deficit', 'topography')
DRY_FEATURES = ('depth', 'buoyancy', 'topography')
STRAIN_FEATURES = ('strain', 'divergence')


def transport_features(moist, strain_features):
    """The feature names of a model."""
    return (MOIST_FEATURES if moist else DRY_FEATURES) + (STRAIN_FEATURES if strain_features else ())


def transport_network(config, moist):
    """The MLP of the learned coefficients: one output per name of ``config.outputs``.

    Args:
        config: dimswe.thermoviscous.TransportNetworkConfig.
        moist: True for ``mtswe``.
    """
    return MLP(n_inputs=len(transport_features(moist, config.strain_features)), hidden=tuple(config.hidden),
               n_outputs=len(config.outputs), scalar_output=False, activation=config.activation,
               zero_last_layer=(config.mode == 'residual'))
