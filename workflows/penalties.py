"""Weak conservation for black-box moist physics: penalties on the defects of its sources.

``blackboxphysics`` has free sources ``s`` of ``S``, ``Qv``, ``Qc`` and ``Qr`` (per volume and time), so nothing
keeps water or energy. Their defects at a point are::

    water:    d_w = s_v + s_c + s_r
    energy:   d_e = ϖ s_S − L s_v                 ϖ = B_S = h/2 + b, L the latent energy
    entropy:  σ = η_θ s_S + η_q s_v               a defect where σ < 0

A spec with a ``penalties`` section adds to the loss::

    ½ [ λ_w ⟨d_w²⟩/D_w² + λ_e ⟨d_e²⟩/D_e² + λ_s ⟨min(σ, 0)²⟩/D_s² ]

where ``⟨·⟩`` is the mean over the domain and over the sampled states. The sizes are those of the truth's own physics
at the same states: ``D_w`` the RMS of its source of vapour, ``D_e = L D_w`` and ``D_s`` the RMS of ``η_θ L s_v/ϖ``, the entropy
of the heating alone. So each mean is the square of a relative defect, and λ = 1 counts a defect of 100 % as much as the
normalized loss counts an error of 100 % in one variable. (The truth's entropy production itself would be no useful size: it
is the small difference of two large terms, so an energy error of 1 % would already exceed it.)

The states are one of (``sampling``):

- ``truth``: those that the physics stage sees one step after observed truth states (workflows/physics_stage.py). The
  penalties then depend on the network weights only and cost next to nothing, but say nothing about states that only
  the trained model reaches.
- ``trajectory``: those that the physics sees in every step of the model's own run. The loss then has a running cost
  (dimswe.running_cost), whose derivative in the state goes through the adjoint model. No Hessian-vector products.

The sizes ``D`` are those at the truth's states in both cases, so the same strengths mean the same.

.. code-block:: yaml

    penalties:
      sampling: truth   # or trajectory
      water: 1.0        # λ_w
      energy: 1.0       # λ_e
      entropy: 0.0      # λ_s
      outputs: null     # truth output indices for the truth's states and sizes; null: those the loss uses

With all three at 0 the loss is unchanged. ``result.yaml`` always has the defects at both kinds of states, before and
after training.

``normalize_penalties``, ``check_penalties`` and ``source_defects`` need neither JAX nor Firedrake.
"""

from __future__ import annotations

import math
from typing import Any

from workflows.learned import BLACK_BOX_BLOCK, LEARNED_HAMILTONIAN_SUFFIX, active_learned_blocks
from workflows.physics_stage import physics_stage_substeps

PENALTIES = ("water", "energy", "entropy")
SAMPLINGS = ("truth", "trajectory")


def normalize_penalties(penalties: Any) -> dict[str, Any] | None:
    """Return a spec's penalties with defaults, or None without a penalties section.

    Raises:
        ValueError: unknown keys, an unknown sampling, a strength that is not a nonnegative number, or bad outputs.
    """
    if penalties is None:
        return None
    if not isinstance(penalties, dict):
        raise ValueError(f"penalties must be a mapping with {', '.join(PENALTIES)}, got {penalties!r}")
    unknown = sorted(set(penalties) - {"sampling", "outputs", *PENALTIES})
    if unknown:
        raise ValueError(f"penalties has unknown keys {unknown}; use sampling, outputs, {', '.join(PENALTIES)}")
    sampling = penalties.get("sampling", "truth")
    if sampling not in SAMPLINGS:
        raise ValueError(f"penalties.sampling must be one of {list(SAMPLINGS)}, not {sampling!r}")
    normalized: dict[str, Any] = {"sampling": sampling}
    for name in PENALTIES:
        value = penalties.get(name, 0.0)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value < math.inf:
            raise ValueError(f"penalties.{name} must be a nonnegative number, got {value!r}")
        normalized[name] = float(value)
    outputs = penalties.get("outputs")
    if outputs is not None and (not isinstance(outputs, list) or not outputs
                                or any(isinstance(index, bool) or not isinstance(index, int) or index < 0 for index in outputs)):
        raise ValueError(f"penalties.outputs must be a list of truth output indices, got {outputs!r}")
    normalized["outputs"] = None if outputs is None else sorted(set(outputs))
    return normalized


def check_penalties(spec: dict[str, Any], truth_parameters: dict[str, Any], model_parameters: dict[str, Any]) -> None:
    """Check that a spec's penalties apply to the trained model and can be sampled on a truth run.

    Args:
        spec: the loaded optimization spec.
        truth_parameters: cfg of the truth run, whose physics stage gives the states.
        model_parameters: cfg of the trained model.

    Raises:
        ValueError: no trained black box, optimized or learned thermodynamics that the defects would depend on, a truth
            or model whose physics cannot be separated, outputs that the run does not have, or an optimizer that needs
            Hessian-vector products with penalties along the trajectory.
    """
    penalties = spec.get("penalties")
    if penalties is None:
        return
    if BLACK_BOX_BLOCK not in active_learned_blocks(model_parameters):
        raise ValueError(f"penalties are for {BLACK_BOX_BLOCK}, which the model does not use; the other moist physics conserve "
                         "water and energy exactly")
    if spec["target"] not in ("coeffs", "coeffs+ic-field") or (spec["networks"].get(BLACK_BOX_BLOCK) or {}).get("fixed"):
        raise ValueError(f"penalties need a trained {BLACK_BOX_BLOCK}: target coeffs, and its network not fixed")
    free = [path for path, entry in spec["parameters"].items() if path.startswith("thermodynamics.") and not entry["fixed"]]
    if free or str(model_parameters["model"].get("hamiltonian", "")).endswith(LEARNED_HAMILTONIAN_SUFFIX):
        raise ValueError("penalties measure the defects with the cfg's thermodynamics and energy, so these cannot be optimized "
                         f"or learned at the same time (free: {free or 'the Hamiltonian'})")
    physics_stage_substeps(truth_parameters)
    physics_stage_substeps(model_parameters)
    if penalties["sampling"] == "trajectory" and any(penalties[name] for name in PENALTIES):
        optimizer = spec["optimizer"]
        for stage in [optimizer, *(optimizer.get("stages") or [])]:
            if stage.get("use_hessp") or needs_hessian_products({**optimizer, **stage}):
                raise ValueError("penalties.sampling: trajectory has no Hessian-vector products; use a first-order method such "
                                 f"as L-BFGS-B, not {stage.get('method')!r}, and leave optimizer.use_hessp out")
    if penalties["outputs"] is not None:
        available = truth_parameters["timestepping"]["num_steps"] // truth_parameters["output"]["output_freq"]
        if penalties["outputs"][-1] > available:
            raise ValueError(f"penalties.outputs must lie in [0, {available}]")


def needs_hessian_products(optimizer: dict[str, Any]) -> bool:
    """Return True if the optimizer's method cannot run without Hessian-vector products."""
    from workflows.optimize_params import method_table, normalize_method

    if not isinstance(optimizer.get("method"), str):
        return False
    table = method_table(optimizer)
    return normalize_method(table, optimizer["method"]) in table["hessp_required"]


def source_defects(sources: Any, varpi: Any, latent_energy: float, eta_theta: Any, eta_q: Any) -> tuple[Any, Any, Any]:
    """Return (d_w, d_e, σ) of sources (s_S, s_v, s_c, s_r): numbers, NumPy or JAX arrays (see the module docstring)."""
    s_S, s_v, s_c, s_r = sources
    return s_v + s_c + s_r, varpi * s_S - latent_energy * s_v, eta_theta * s_S + eta_q * s_v


class SourcePenalties:
    """The penalties of a black box at fixed states, as a function of its weights.

    Every rank keeps its own states; values and derivatives are summed over the ranks, so all methods are collective.

    Args:
        owner: the BlackBoxPhysics term (its pointwise sources and thermodynamics).
        data: this rank's arrays from pretrain_nn.physics_stage_points: ``points``, ``changes``, ``weights``.
        strengths: {'water': λ_w, 'energy': λ_e, 'entropy': λ_s}.
        comm: MPI communicator.

    Attributes:
        sizes: {'water': D_w, 'energy': D_e, 'entropy': D_s}.
        active: False when all strengths are 0.

    Raises:
        ValueError: the truth's physics changes no vapour at these states, so that the defects have no size to be compared with.
    """

    def __init__(self, owner: Any, data: dict[str, Any], strengths: dict[str, float], comm: Any):
        """Evaluate what does not depend on the weights, and compile the rest."""
        import jax
        import jax.numpy as jnp
        import numpy as np

        self.comm = comm
        self.strengths = {name: float(strengths[name]) for name in PENALTIES}
        self.active = any(self.strengths.values())
        points = np.asarray(data["points"]).reshape(-1, data["points"].shape[-1])
        weights = np.asarray(data["weights"]).reshape(-1)
        vapour = np.asarray(data["changes"])[..., 1].reshape(-1)
        qv, s, h, b = (points[:, k] for k in (0, 3, 4, 6))
        entropy = owner.thermodynamics.entropy
        latent = float(entropy.L)
        varpi, eta_theta, eta_q = h / 2. + b, entropy.eta_theta(s), entropy.eta_q("Qv", qv)
        self.volume = comm.allreduce(float(np.sum(weights)))
        squares = {"water": vapour ** 2, "energy": (latent * vapour) ** 2, "entropy": (eta_theta * latent * vapour / varpi) ** 2}
        self.sizes = {name: math.sqrt(comm.allreduce(float(np.sum(weights * square))) / self.volume)
                      for name, square in squares.items()}
        if not self.sizes["water"] > 0:
            raise ValueError("the truth's physics does not change the vapour at the penalties' states, so there is no size to "
                             "measure the defects by; use other penalties.outputs")
        functions = [jax.vmap(function, in_axes=(0, None)) for function in owner.output_functions().values()]
        z, w, depth, varpi, eta_theta, eta_q = (jnp.asarray(value) for value in (points, weights, h, varpi, eta_theta, eta_q))

        def local_terms(theta):
            """This rank's part of the squared relative defects, and of the share of the domain where σ < 0."""
            sources = [depth * function(z, theta) for function in functions]
            water, energy, sigma = source_defects(sources, varpi, latent, eta_theta, eta_q)
            defects = {"water": water, "energy": energy, "entropy": jnp.minimum(sigma, 0.0)}
            terms = {name: jnp.sum(w * (defects[name] / self.sizes[name]) ** 2) / self.volume for name in PENALTIES}
            # σ of a source without defect is round-off where nothing condenses
            return terms, jnp.sum(jnp.where(sigma < -1e-12 * self.sizes["entropy"], w, 0.0)) / self.volume

        def local_value(theta):
            """This rank's part of the penalty."""
            terms, _ = local_terms(theta)
            return 0.5 * sum(self.strengths[name] * terms[name] for name in PENALTIES)

        gradient = jax.grad(local_value)
        self._terms = jax.jit(local_terms)
        self._value = jax.jit(local_value)
        self._gradient = jax.jit(gradient)
        self._hessp = jax.jit(lambda theta, direction: jax.jvp(gradient, (theta,), (direction,))[1])

    def _sum(self, values: Any) -> Any:
        """Sum an array over the ranks."""
        import numpy as np

        return self.comm.allreduce(np.array(values, dtype=float))

    def value(self, theta: Any) -> float:
        """The penalty."""
        return self.comm.allreduce(float(self._value(theta)))

    def gradient(self, theta: Any) -> Any:
        """Its gradient with respect to the weights."""
        return self._sum(self._gradient(theta))

    def hessp(self, theta: Any, direction: Any) -> Any:
        """Its Hessian times a direction."""
        return self._sum(self._hessp(theta, direction))

    def report(self, theta: Any) -> dict[str, Any]:
        """The penalty, the relative defects (roots of the squared means) and the share of the domain where σ < 0."""
        terms, negative = self._terms(theta)
        return {"value": self.value(theta),
                "relative_defects": {name: math.sqrt(self.comm.allreduce(float(terms[name]))) for name in PENALTIES},
                "negative_entropy_fraction": self.comm.allreduce(float(negative))}


def penalties_on_truth(model: Any, truth_runs: list[dict[str, Any]], states_per_run: list[dict[int, Any]],
                       penalties: dict[str, Any]) -> SourcePenalties:
    """Take one step of each truth from the given states and return the penalties at the states its physics sees.

    Args:
        model: the trained model with ``blackboxphysics``.
        truth_runs: the job's truth runs (their cfgs).
        states_per_run: per run {output index: [state, None]} on the model's mesh.
        penalties: the spec's normalized penalties.
    """
    from workflows.physics_stage import physics_stage_states
    from workflows.pretrain_nn import join_physics_stage_points, physics_stage_points

    owner = next(o for o in model.dynamics.parameter_owners if getattr(o, "name", None) == BLACK_BOX_BLOCK)
    parts = []
    for run, states in zip(truth_runs, states_per_run, strict=True):
        pairs = physics_stage_states(run["parameters"], model.mesh, {index: state[0] for index, state in states.items()})
        parts.append(physics_stage_points(model, owner, pairs, float(run["parameters"]["timestepping"]["dt"])))
    return SourcePenalties(owner, join_physics_stage_points(parts), {name: penalties[name] for name in PENALTIES}, model.mesh.comm)


def penalties_on_trajectory(model: Any, strengths: dict[str, float], sizes: dict[str, float]) -> Any:
    """Return the penalties at the states that the model's own physics stage receives, as a RunningCost.

    Its densities are the squared relative defects, and ``negative_entropy``, 1 where σ < 0, which is only measured. The
    features and thermodynamics are those of SourcePenalties, so both agree at equal states.

    Args:
        model: the trained model with ``blackboxphysics``.
        strengths: {'water': λ_w, 'energy': λ_e, 'entropy': λ_s}.
        sizes: the sizes D of SourcePenalties.
    """
    import ufl

    from dimswe.running_cost import RunningCost
    from workflows.pretrain_nn import physics_expressions

    owner = next(o for o in model.dynamics.parameter_owners if getattr(o, "name", None) == BLACK_BOX_BLOCK)
    entropy = owner.thermodynamics.entropy

    def densities(xvars):
        """The squared relative defects at a point, as UFL expressions of the state and the weights."""
        features = physics_expressions(owner, xvars)
        qv, _, _, s, h, _, b = features
        sources = [h * operator(*features, owner.weights) for operator in owner.rate_operators]
        water, energy, sigma = source_defects(sources, h / 2. + b, float(entropy.L), entropy.eta_theta(s), entropy.eta_q("Qv", qv))
        return {"water": (water / sizes["water"]) ** 2, "energy": (energy / sizes["energy"]) ** 2,
                "entropy": ufl.min_value(sigma / sizes["entropy"], 0.0) ** 2,
                # as in SourcePenalties, not where σ is round-off
                "negative_entropy": ufl.conditional(ufl.lt(sigma, -1e-12 * sizes["entropy"]), 1.0, 0.0)}

    return RunningCost(model, BLACK_BOX_BLOCK, densities, {name: strengths[name] for name in PENALTIES}, owner.physics_dx)


def trajectory_report(cost: Any) -> dict[str, Any]:
    """Return the entries of SourcePenalties.report for the last loss evaluation with a cost of penalties_on_trajectory."""
    means = cost.means()
    return {"value": cost.value(), "relative_defects": {name: math.sqrt(means[name]) for name in PENALTIES},
            "negative_entropy_fraction": means["negative_entropy"]}
