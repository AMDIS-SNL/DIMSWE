"""Convert a dimensional shallow-water cfg to the equivalent nondimensional one.

    python workflows/nondimensionalize_cfg.py mtswe-cf-physics.cfg mtswe-cf-physics-nd.cfg

The converted cfg describes the same run in the gravity-wave units of ``dimswe.nondimensional``: the
flow numbers ``Bu`` and ``Ro`` replace the physical constants of the initial condition, and the time
step, rates, thresholds and widths are divided by their units. Values are written at full precision, so
the two runs agree to round-off. The tests compare them while both forms exist, and the repository's
cfgs are migrated with it (``plans/nondimensional-tswe-plan.md``).

The physical constants of every initial condition are listed here (``CASES``) rather than read from the
classes, because the classes lose them when the dimensional form is removed; a test checks the two
against each other until then. Comments of the input file are not kept.
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import sys
from pathlib import Path
from typing import Any, Callable

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dimswe.nondimensional import FLOW_NUMBER_KEYS, Units, is_nondimensional, read_flow_numbers, setup_report
from workflows.common import deep_copy_parameters, dump_yaml, load_yaml, metric_bracket_names

G = 9.80616
F0 = 6.147e-5
EARTH_RADIUS_TC = 6371120.0  # TC2, TC5
EARTH_RADIUS_GALEWSKY = 6.37122e6
OMEGA = 7.292e-5
SHALLOW_WATER_MODELS = ("metriplectic", "advdens-cf-h1")
# default of the dimensional models (dimswe.dg_forms.DEFAULT_UPWIND_WIDTH), m/s
DEFAULT_UPWIND_WIDTH = 1e-2
# dimensional defaults of the threewaymetric block that have a unit
THREEWAYMETRIC_DEFAULTS = {"k_cv": 1.0 / 600.0, "k_r": 2.5e-6, "q_p": 1e-4, "switch_scale": 1e-7}


@dataclasses.dataclass(frozen=True)
class PhysicalCase:
    """The physical constants of one initial condition, as its cfg section sets them.

    Attributes:
        length: domain length Lx (m).
        depth: mean depth H0 (m).
        gravity: g (m/s^2).
        coriolis: Coriolis parameter (1/s); None for the 1D case, which has none.
        flow_length: the flow length of Ro and Bu (m).
        velocity: the velocity scale of Ro and Fr (m/s); None for a case that starts from rest.
        humidity: default reference saturation humidity q0.
        scaled: new cfg keys (relative to the units) replacing dimensional ones.
        removed: dimensional cfg keys without a direct replacement.
    """

    length: float
    depth: float
    coriolis: float | None
    flow_length: float
    velocity: float | None
    gravity: float = G
    humidity: float = 0.002
    scaled: dict[str, float] = dataclasses.field(default_factory=dict)
    removed: tuple[str, ...] = ()


def value_of(section: dict[str, Any], key: str, default: float) -> float:
    """Return a numeric key of an initial-conditions section (absent or null: the default)."""
    value = section.get(key)
    return float(default if value is None else value)


def _double_vortex(ics: dict[str, Any]) -> PhysicalCase:
    """doublevortex: flow length = Gaussian width, velocity = peak geostrophic speed of one vortex."""
    length, width, anomaly = 5.0e6, 3.0 / 40.0 * 5.0e6, 75.0
    peak = G * anomaly / (F0 * width) * math.exp(-0.5)
    return PhysicalCase(length, 750.0, F0, width, peak)


def _tc2(ics: dict[str, Any]) -> PhysicalCase:
    """TC2 and TC5: flow length = Earth radius (Lx / 2 pi), velocity = jet maximum."""
    return PhysicalCase(2.0 * math.pi * EARTH_RADIUS_TC, 5960.0, F0, EARTH_RADIUS_TC, 20.0, humidity=0.007)


def _density_wave(ics: dict[str, Any]) -> PhysicalCase:
    """densitywave: a unit box with g = 5, f = 5; flow length = the box, velocity = its amplitude 1."""
    return PhysicalCase(1.0, 1.0, 5.0, 1.0, 1.0, gravity=5.0)


def _gaussian(ics: dict[str, Any]) -> PhysicalCase:
    """gaussian: a 1D pulse from rest, without rotation."""
    return PhysicalCase(1.0, 750.0, None, 1.0, None)


def _isolated_vortices(ics: dict[str, Any]) -> PhysicalCase:
    """isolatedvortices: flow length = vortex radius, velocity = peak wind."""
    radius = value_of(ics, "radius", 0.1) * 5.0e6
    return PhysicalCase(5.0e6, 750.0, F0, radius, value_of(ics, "Ro", 0.3) * F0 * radius)


def _vortex_over_topography(ics: dict[str, Any]) -> PhysicalCase:
    """vortexovertopography: as isolatedvortices, with its own default radius."""
    radius = value_of(ics, "radius", 0.05) * 5.0e6
    return PhysicalCase(5.0e6, 750.0, F0, radius, value_of(ics, "Ro", 0.3) * F0 * radius)


def _galewsky(ics: dict[str, Any]) -> PhysicalCase:
    """galewsky: flow length = Bickley width of the jet, velocity = jet maximum."""
    length = value_of(ics, "Lx", 2.0 * math.pi * EARTH_RADIUS_GALEWSKY * math.cos(math.pi / 4.0))
    depth = value_of(ics, "H0", 1.0e4)
    width = value_of(ics, "jet_width", 657.0e3)
    scaled = {
        "Ly": value_of(ics, "Ly", length / 2.0) / length,
        "jet_width": width / length,
        "perturbation_height": value_of(ics, "perturbation_height", 120.0) / depth,
        "perturbation_width_x": value_of(ics, "perturbation_width_x", 1502.0e3) / length,
        "perturbation_width_y": value_of(ics, "perturbation_width_y", 425.0e3) / length,
    }
    coriolis = value_of(ics, "f0", 2.0 * OMEGA * math.sin(math.pi / 4.0))
    return PhysicalCase(length, depth, coriolis, width, value_of(ics, "u0", 80.0), scaled=scaled,
                        removed=("Lx", "H0", "f0", "u0"))


def _gravity_wave(ics: dict[str, Any]) -> PhysicalCase:
    """gravitywave: flow length = pulse width, or 1/|k| for the plane wave; from rest."""
    length = 5.0e6
    if (ics.get("mode") or "pulse") == "plane-wave":
        flow_length = length / (2.0 * math.pi * math.hypot(*(ics.get("wave_numbers") or [1, 0])))
    else:
        flow_length = value_of(ics, "width", 0.05) * length
    return PhysicalCase(length, 750.0, value_of(ics, "f0", F0), flow_length, None, removed=("f0",))


def _geostrophic_turbulence(ics: dict[str, Any]) -> PhysicalCase:
    """geostrophicturbulence: flow length = 1/(peak wave number), velocity = RMS geostrophic speed."""
    flow_length = 5.0e6 / (2.0 * math.pi * value_of(ics, "k0", 3))
    return PhysicalCase(5.0e6, 750.0, F0, flow_length, value_of(ics, "U_rms", 5.0), removed=("U_rms",))


CASES: dict[str, Callable[[dict[str, Any]], PhysicalCase]] = {
    "doublevortex": _double_vortex,
    "TC2": _tc2,
    "TC5": _tc2,
    "densitywave": _density_wave,
    "gaussian": _gaussian,
    "isolatedvortices": _isolated_vortices,
    "vortexovertopography": _vortex_over_topography,
    "galewsky": _galewsky,
    "gravitywave": _gravity_wave,
    "geostrophicturbulence": _geostrophic_turbulence,
}


def physical_case(parameters: dict[str, Any]) -> PhysicalCase:
    """Return the physical constants of a cfg's initial condition.

    Raises:
        ValueError: an initial condition that is not a thermal shallow-water case.
    """
    ics = parameters["initial-conditions"]
    if ics["name"] not in CASES:
        raise ValueError(f"no nondimensional form of the initial condition {ics['name']!r}; known: {sorted(CASES)}")
    return CASES[ics["name"]](ics)


def case_units(parameters: dict[str, Any]) -> Units:
    """Return the gravity-wave units of a dimensional cfg (its Lx, H0, g and q0)."""
    case = physical_case(parameters)
    humidity = value_of(parameters["initial-conditions"], "q0", case.humidity)
    return Units(length=case.length, depth=case.depth, gravity=case.gravity, humidity=humidity)


def flow_number_keys(case: PhysicalCase, units: Units) -> dict[str, float]:
    """Return the Bu and Ro (or Fr, without rotation) that describe a physical case."""
    if case.coriolis is None:
        return {}
    keys = {"Bu": math.inf if case.coriolis == 0 else (units.velocity / (case.coriolis * case.flow_length)) ** 2}
    if case.velocity is not None:
        if case.coriolis == 0:
            keys["Fr"] = case.velocity / units.velocity
        else:
            keys["Ro"] = case.velocity / (case.coriolis * case.flow_length)
    return keys


def convert_initial_conditions(ics: dict[str, Any], case: PhysicalCase, units: Units) -> dict[str, Any]:
    """Return the nondimensional initial-conditions section.

    q0 is dropped: it is the humidity unit, and enters through thermodynamics.L.
    """
    drop = set(case.removed) | {"q0"}
    converted = {key: value for key, value in ics.items() if key not in drop}
    converted.update(case.scaled)
    converted.update(flow_number_keys(case, units))
    if converted.get("beta") is not None:
        converted["beta"] = float(converted["beta"]) / units.beta
    return converted


def scale_keys(block: dict[str, Any], factors: dict[str, float]) -> None:
    """Multiply the listed keys of a cfg block in place (absent and null keys are left alone)."""
    for key, factor in factors.items():
        if block.get(key) is not None:
            block[key] = float(block[key]) * factor


def convert_parameters(parameters: dict[str, Any]) -> tuple[dict[str, Any], Units]:
    """Convert a dimensional shallow-water cfg.

    Args:
        parameters: the cfg dict (not modified).

    Returns:
        (the nondimensional cfg dict, the Units that relate the two runs).

    Raises:
        ValueError: the cfg is nondimensional already, or is not one of a thermal shallow-water model.
    """
    if is_nondimensional(parameters):
        raise ValueError("the cfg is nondimensional already")
    if parameters["model"]["type"] not in SHALLOW_WATER_MODELS:
        raise ValueError(f"only the shallow-water models ({', '.join(SHALLOW_WATER_MODELS)}) have a nondimensional "
                         f"form, not model.type {parameters['model']['type']!r}")
    present = [key for key in FLOW_NUMBER_KEYS if key != "Ro" and parameters["initial-conditions"].get(key) is not None]
    if present:
        raise ValueError(f"a dimensional cfg does not take initial-conditions.{', '.join(present)}")
    if "thermoviscousmetric" in metric_bracket_names(parameters):
        raise ValueError("thermoviscousmetric runs only in nondimensional models, so a dimensional cfg cannot use it: "
                         "add it to the converted cfg")
    case, units = physical_case(parameters), case_units(parameters)
    new = {"nondimensional": True, **deep_copy_parameters(parameters)}
    new["initial-conditions"] = convert_initial_conditions(new["initial-conditions"], case, units)
    # the units themselves, so that the plots of the converted run can still show physical values
    new["physical_scales"] = {"length": units.length, "depth": units.depth, "gravity": units.gravity,
                              "humidity": units.humidity}

    scale_keys(new.get("timestepping") or {}, {"dt": 1.0 / units.time})

    # the upwind width always has a value; its default is dimensional, so it is written out
    disc = new["spatial-discretization"]
    width = DEFAULT_UPWIND_WIDTH if disc.get("upwind_width") is None else float(disc["upwind_width"])
    disc["upwind_width"] = width / units.velocity

    # the dimensional path has no positivity limiter (it resolves densities: auto to []); the limiter is on
    # by default on the nondimensional path, so the equivalent cfg switches it off explicitly
    limiter = dict(disc.get("positivity_limiter") or {})
    if limiter.get("densities", "auto") == "auto":
        limiter["densities"] = []
    disc["positivity_limiter"] = limiter

    # nu = c0 Delta^s, so c0 has the unit (L^4/T)/L^s of its own exponent s
    hyperviscosity = new.get("hyperviscosity") or {}
    if hyperviscosity.get("s") is not None:
        scale_keys(hyperviscosity, {"c0": units.length ** (float(hyperviscosity["s"]) - 4.0) * units.time})

    per_humidity = 1.0 / units.humidity
    scale_keys(new.get("thermodynamics") or {},
               {"L": 1.0 / units.latent_energy, "R_v": units.humidity, "q_star": per_humidity})

    rates = {key: units.time for key in ("k_cv", "k_rv", "k_r")}
    thresholds = {key: per_humidity for key in ("q_p", "switch_scale")}
    if "threewaymetric" in metric_bracket_names(new):
        block = new["threewaymetric"] = dict(new.get("threewaymetric") or {})
        for key, default in THREEWAYMETRIC_DEFAULTS.items():
            if block.get(key) is None:
                block[key] = default
    for name in ("threewaymetric", "threewayphysics", "neuralthreewayphysics"):
        scale_keys(new.get(name) or {}, {**rates, **thresholds, "rate_scale": units.time * per_humidity})

    # explicit feature scales of the learned Hamiltonian; the defaults follow the initial condition. The
    # ideal-gas entropy has its own unit, which does not change
    entropy_unit = 1.0 if new["model"].get("entropy") == "idealgas" else units.gravity
    scale_keys(new.get("neural_hamiltonian") or {},
               {"reference_depth": 1.0 / units.depth, "reference_buoyancy": 1.0 / units.gravity,
                "reference_moisture": per_humidity, "reference_entropy": 1.0 / entropy_unit})
    return new, units


def flow_numbers(parameters: dict[str, Any]):
    """Return the FlowNumbers of a dimensional cfg, as the nondimensional model will read them."""
    case, units = physical_case(parameters), case_units(parameters)
    keys = flow_number_keys(case, units)
    defaults = {} if case.coriolis is None else {"Bu": 1.0} if case.velocity is None else {"Bu": 1.0, "Ro": 1.0}
    return read_flow_numbers(keys, case.flow_length / units.length, defaults, parameters["initial-conditions"]["name"])


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cfg", help="dimensional shallow-water cfg")
    parser.add_argument("output", help="path of the nondimensional cfg to write")
    return parser.parse_args()


def main() -> None:
    """Convert one cfg file and print its units and flow numbers."""
    args = parse_args()
    parameters = load_yaml(args.cfg)
    converted, units = convert_parameters(parameters)
    dump_yaml(converted, args.output)
    print(f"wrote {args.output}")
    print(f"units: L = {units.length:.6g} m, c = {units.velocity:.6g} m/s, L/c = {units.time:.6g} s, "
          f"H0 = {units.depth:.6g} m, q0 = {units.humidity:.6g}")
    dt = converted["timestepping"].get("dt") if converted["timestepping"].get("dt_type") == "direct" else None
    for line in setup_report(flow_numbers(parameters), dt):
        print(line)


if __name__ == "__main__":
    main()
