"""Converting states between the H1, curl-form and Lie-Poisson models on spheres (convert_state.py), and training LP on an H1 run there."""

import pytest

pytest.importorskip("firedrake")

from firedrake import SpatialCoordinate, as_vector, assemble, cross, dot

from tests.tangential_helpers import MODELS, surface_parameters
from tests.workflow_runs import run_optimization, run_workflow_main
from workflows.common import dump_yaml, load_run_directory, load_yaml, read_csv
from workflows.convert_state import StateConverter, converted_parameters, velocity

pytestmark = pytest.mark.integration

NUM_STEPS = 2


def sphere_cfg(name, moist=False, **mesh):
    """A cfg of H1, LP or CF of order 3 on a cubed sphere of 24 cells: tilted, thermal Williamson 2, whose velocity is a solid-body rotation.

    Args:
        name: 'H1', 'LP' or 'CF'; moist: the moist model; mesh: more keys of the mesh section.
    """
    parameters = surface_parameters("LP" if name == "CF" else name, order=3, lump_mass=name == "H1")
    if name == "CF":
        parameters["model"]["poisson_bracket"] = "cf"
        parameters["spatial-discretization"].pop("upwind_width")
        parameters["spatial-discretization"]["upwind_v"] = True
    if moist:
        parameters["model"]["hamiltonian"] = "mtswe"
    parameters["mesh"].update(mesh)
    return parameters


def convert_initial_state(source_cfg, target_cfg):
    """Convert the initial state of one model to another; returns (converter, its report, the converted cfg)."""
    from dimswe.logger import EmptyLogger
    from dimswe.models import get_model

    source = get_model(source_cfg, EmptyLogger(), has_dynamics_statistics=False)
    state, state_sub, _ = source.get_x_var("state")
    source.initialize(state_sub, source.get_t_var())
    parameters = converted_parameters(source_cfg, target_cfg)
    target = get_model(parameters, EmptyLogger(), mesh=source.mesh, has_dynamics_statistics=False)
    target.initialize(target.get_x_var("initial")[1], target.get_t_var())
    converter = StateConverter(target, source.get_x_var_list(), state, source_cfg)
    converter.convert(state)
    return converter, converter.report(), parameters


def velocity_change(converter):
    """The relative L2 change of the velocity, v or m / h."""
    old, new = velocity(converter.source), velocity(converter.xn_sub)
    return float(assemble(dot(new - old, new - old) * converter.dx) / assemble(dot(old, old) * converter.dx)) ** 0.5


@pytest.mark.parametrize("source, target", [(a, b) for a in ("H1", "LP", "CF") for b in ("H1", "LP", "CF") if a != b])
def test_every_direction(source, target):
    """Totals are kept, velocities are tangential, and the flow is the same up to the discretization error."""
    converter, report, parameters = convert_initial_state(sphere_cfg(source, moist=True), sphere_cfg(target, moist=True))
    change = velocity_change(converter)
    print(source, target, "velocity", change, report)
    # the mesh of the source: its degree is that of the source's velocity, or 1 for CF
    assert parameters["mesh"]["degree"] == {"H1": 3, "LP": 2, "CF": 1}[source]
    for name in ("h", "S", "Qv", "Qc", "Qr"):
        assert abs(report[f"total_{name}__change"]) < 1e-12, name
    # 24 cells; flat ones limit H1 and LP to a lower order
    tolerance = 0.1 if source == "CF" else 1e-2
    assert change < tolerance and abs(report["angular_momentum__change"]) < tolerance
    tangency = converter.model.get_x_tangency()
    assert (tangency is None) == (target == "CF")
    if tangency is not None:
        assert tangency.normal_part(converter.xn) < 1e-13


@pytest.mark.parametrize("source, target", [("H1", "LP"), ("LP", "H1")])
def test_solid_body_rotation_stays_one(source, target):
    """With mesh.degree 2 both velocity spaces contain the rotation: LP's transport velocity P(m / h) and v are it to round-off."""
    from firedrake import Function

    converter, _, _ = convert_initial_state(sphere_cfg(source, degree=2), sphere_cfg(target))
    space = converter.xn_sub[converter.names[0]].function_space().collapse()
    u = Function(space)
    if target == "LP":
        # u = dH/dm as the model computes it, with the model's own measure (m / h is not a polynomial)
        from firedrake import TestFunction, TrialFunction, inner
        from dimswe.assembly import MassSolver
        z, dx = TestFunction(space), converter.model.spaces.dx
        mass = MassSolver(inner(TrialFunction(space), z) * dx, {"ksp_type": "preonly", "pc_type": "lu"}, tangency=converter.model.get_tangency("m"))
        mass.solve(u, assemble(inner(velocity(converter.xn_sub), z) * dx))
    else:
        u.assign(converter.xn_sub["v"])
    x = SpatialCoordinate(converter.model.mesh)
    # the angular velocity of the flow, from its angular momentum with h = 1
    axis = [float(assemble(dot(u, cross(as_vector([float(i == k) for k in range(3)]), x)) * converter.dx)) for i in range(3)]
    unit = float(assemble(dot(cross(as_vector([0.0, 0.0, 1.0]), x), cross(as_vector([0.0, 0.0, 1.0]), x)) * converter.dx))
    rotation = Function(space).interpolate(cross(as_vector([a / unit for a in axis]), x))
    error = float(assemble(dot(u - rotation, u - rotation) * converter.dx) / assemble(dot(u, u) * converter.dx)) ** 0.5
    print(source, target, "distance from a rotation", error)
    assert error < 1e-10


def test_optimization_and_validation_on_a_converted_run(tmp_path, monkeypatch):
    """The viscosity of LP is trained on a viscous H1 run on a sphere, on the mesh of H1, and validated from the same state."""
    from run_model import run_model
    from workflows import convert_state, validate

    cfgs = {name: sphere_cfg(name) for name in MODELS}
    for parameters in cfgs.values():
        parameters["initial-conditions"].update(name="sphere-galewsky", tilt=0.0)
        parameters["model"]["metric_bracket"] = "thermoviscousmetric"
        parameters["thermoviscousmetric"] = {"nu": 2.0e-3, "treat_as_coeffs": False}
        parameters["timestepping"].update(method="LieSplit", termlist=[["model"], ["thermoviscousmetric"]], timestepper_list=["SSPRK33", "SSPRK22"],
                                          subcycle_list=[1, 1], num_steps=NUM_STEPS)
        parameters["spatial-discretization"]["positivity_limiter"] = {"densities": []}
    run_dir = tmp_path / "h1"
    run_dir.mkdir()
    cfgs["H1"]["output"].update(outfile_name=str(run_dir / "sim"), output_freq=1, stat_freq=1)
    dump_yaml(cfgs["H1"], run_dir / "run.cfg")
    run_model(cfgs["H1"])
    dump_yaml(cfgs["LP"], tmp_path / "lp.cfg")
    run_workflow_main(monkeypatch, convert_state, run_dir, "--target", tmp_path / "lp.cfg", "--out", tmp_path / "converted")
    summary = load_yaml(tmp_path / "converted" / "conversion.yaml")
    assert summary["variables"] == ["m", "h", "S"] and abs(summary["largest"]["total_energy__change"]) < 1e-2
    assert load_run_directory(tmp_path / "converted")["parameters"]["mesh"]["degree"] == 3

    spec = {"optimization_name": "lp", "truth": {"runs": [str(tmp_path / "converted")]}, "target": "coeffs",
            "parameters": {"thermoviscousmetric.nu": {"initial": 1.0e-3}},
            "window": {"num_steps": NUM_STEPS}, "losses": [{"type": "final"}], "optimizer": {"maxiter": 1}}
    name, result = next(iter(run_optimization(monkeypatch, tmp_path, spec).items()))
    assert result["parameters"]["thermoviscousmetric.nu"]["true"] == 2.0e-3
    job_dir = tmp_path / "opt" / "lp" / name
    run_workflow_main(monkeypatch, validate, job_dir, "--no-initial-guess", "--fields", "h", "S", "m")
    first = read_csv(job_dir / "validation" / "optimal" / "errors.csv")[0]
    assert all(first[f"{field}__rel_l2"] < 1e-13 for field in ("h", "S", "m"))
