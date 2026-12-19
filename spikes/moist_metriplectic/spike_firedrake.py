"""Phase 0 spike (Firedrake): energy exactness of the `threewaymetric` weak form on CF, LP and H1, with
and without `lump_mass`, and the cost of the thermodynamic aux variables of the two forms.

Plan: `plans/metriplectic-moist-tswe-plan.md` (project doc), sections 3.1, 5, 6.2 and 13. The forms here are
prototypes written from the plan, on the fields of the existing test models; Phases 3 and 4 implement them.

1. **Energy exactness.** On each test model (`tests/mtswe-{cf,lp,h1}.cfg`, lump_mass false and true) the
   `cv` tendencies

       (Ṡ, v)_dx  = ∫ j L v / B_S dx_P,      (Q̇_v, ψ)_dx = ∫ j ψ dx_P,      j = h k (q_sat − q_v) m

   are solved with the model's mass matrices (measure `dx`, GLL with lump_mass), from a moist state with cloud
   edges. `B_S` is the discrete one: the projected aux on CF/LP, the raw `h/2 + b` on H1 (in the `S` space
   there). The energy rate `∫ ϖ Ṡ dx − L ∫ Q̇_v dx` (the derivative of `∫ ϖ S + Σ L_α Q_α` at fixed `h`, on the
   model's measure) must be round-off relative to `L ∫ |j| dx_P`. A second variant integrates the `Q_v` form
   with a different degree from the `S` form, to show that one physics measure is what makes it exact.
2. **Aux cost.** Per stage, the buoyancy form solves `dSdS = P(η_θ)` and `dSdQv = P(η_qv)` besides the
   Hamiltonian aux; the entropy form solves `B_Eta = P(T)` and `B_Qv = P(μ_v)` instead of `B_S` and needs no
   entropy aux. Each projection is timed (prebuilt solver, direct LU as the tests use; first solve includes form
   compilation, then the mean of 20 solves) on the CF and LP test meshes.

Run from the repository root:  python spikes/moist_metriplectic/spike_firedrake.py
Results: `results_firedrake.json` next to this script.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.getcwd())
from firedrake import (Function, LinearVariationalProblem, LinearVariationalSolver, SpatialCoordinate,  # noqa: E402
                       TestFunction, TrialFunction, assemble, dx, inner, pi, sin, tanh)
from ufl import as_ufl  # noqa: E402

from dimswe import thermodynamics as thermo  # noqa: E402
from dimswe.parameters import get_parameters  # noqa: E402
from tests.gradient_helpers import SOLVER_PARAMETERS, build_model  # noqa: E402

CFGS = {'cf': 'tests/mtswe-cf.cfg', 'lp': 'tests/mtswe-lp.cfg', 'h1': 'tests/mtswe-h1.cfg'}
DIRECT = SOLVER_PARAMETERS['erkstage-aux']
L_D = 10.0
K_CV = 1.0 / 600.0
REPEATS = 20


def setup_for(kind, lump_mass):
    parameters = get_parameters(CFGS[kind])
    parameters['spatial-discretization']['lump_mass'] = lump_mass
    return build_model(parameters=parameters)


def moist_state(setup, entropy, varpi):
    """(θ, q_v, q_c) expressions of a moist state with cloud edges, built on the model's depth and buoyancy."""
    model, x = setup.model, setup.x0_sub
    ic = model.initcond
    X = SpatialCoordinate(model.mesh)
    theta = x['S'] / x['h']
    qs = entropy.qsat(theta, varpi)
    phase = 2 * pi * X[0] / ic.Lx
    qv = qs * (1 + 0.05 * sin(3 * phase))
    qc = 2e-4 * (1 + tanh(8 * sin(phase)))
    return theta, qv, qc


def mass_solve(space, rhs_form, measure):
    u, v = TrialFunction(space), TestFunction(space)
    out = Function(space)
    LinearVariationalSolver(LinearVariationalProblem(inner(u, v) * measure, rhs_form, out),
                            solver_parameters=DIRECT).solve()
    return out


def energy_check(kind, lump_mass):
    setup = setup_for(kind, lump_mass)
    model, x = setup.model, setup.x0_sub
    ic = model.initcond
    order = setup.parameters['spatial-discretization']['order']
    measure = model.spaces.dx
    physics_dx = measure if lump_mass else dx(degree=2 * order + 2)
    L = thermo.latent_energy_from_dimswe(L_D, ic.g, ic.H0)
    entropy = thermo.DimsweEntropy(g=ic.g, q0=ic.q0, H0=ic.H0, L=L)
    h = x['h']
    b = model.dynamics.hamiltonian.bottom_topography if kind != 'h1' else model.dynamics.bottom_topography
    S_space, Q_space = x['S'].function_space(), x['Qv'].function_space()
    varpi_expr = h / 2 + b
    if kind == 'h1':
        B_S = varpi_expr                                   # raw: h, b and S share one CG space
    else:
        v = TestFunction(S_space)
        B_S = mass_solve(S_space, inner(varpi_expr, v) * measure, measure)   # the projected aux
    theta, qv, qc = moist_state(setup, entropy, B_S)
    qs = entropy.qsat(theta, B_S)
    j = h * K_CV * (qs - qv) * thermo.mobility_switch(qv, qs, qc, 1e-7, 'rational', 1.0)
    v, psi = TestFunction(S_space), TestFunction(Q_space)
    S_dot = mass_solve(S_space, j * L * v / B_S * physics_dx, measure)
    scale = L * float(assemble(abs(j) * physics_dx))
    out = {}
    for label, q_measure in (('one physics measure', physics_dx),
                             ('Q form on another degree', dx(degree=2 * order + 1))):
        Qv_dot = mass_solve(Q_space, j * psi * q_measure, measure)
        rate = float(assemble(varpi_expr * S_dot * measure)) - L * float(assemble(Qv_dot * measure))
        out[label + ': |dE/dt| / (L int|j|)'] = abs(rate) / scale
    out['scale: L int|j| dx_P'] = scale
    return out


def time_projection(space, expr, measure):
    v = TestFunction(space)
    u = TrialFunction(space)
    out = Function(space)
    solver = LinearVariationalSolver(LinearVariationalProblem(inner(u, v) * measure, inner(expr, v) * measure, out),
                                     solver_parameters=DIRECT)
    start = time.perf_counter()
    solver.solve()
    first = time.perf_counter() - start
    start = time.perf_counter()
    for _ in range(REPEATS):
        solver.solve()
    return first, (time.perf_counter() - start) / REPEATS


def aux_cost(kind):
    setup = setup_for(kind, False)
    model, x = setup.model, setup.x0_sub
    ic = model.initcond
    measure = model.spaces.dx
    L = thermo.latent_energy_from_dimswe(L_D, ic.g, ic.H0)
    entropy = thermo.DimsweEntropy(g=ic.g, q0=ic.q0, H0=ic.H0, L=L)
    h, b = x['h'], model.dynamics.hamiltonian.bottom_topography
    varpi = h / 2 + b
    theta, qv, _ = moist_state(setup, entropy, varpi)
    S_space, Q_space = x['S'].function_space(), x['Qv'].function_space()
    T = entropy.temperature(varpi, theta)
    rows = {
        'B_S = P(h/2 + b) [both forms today]': (S_space, varpi),
        'dSdS = P(eta_theta) [buoyancy form]': (S_space, entropy.eta_theta(theta)),
        'dSdQv = P(eta_qv) [buoyancy form]': (Q_space, entropy.eta_q('Qv', qv)),
        'B_Eta = P(T) [entropy form]': (S_space, T),
        'B_Qv = P(mu_v) [entropy form]': (Q_space, entropy.chemical_potential('Qv', varpi, theta, qv)),
    }
    out = {'dofs S': S_space.dim(), 'dofs Qv': Q_space.dim()}
    for label, (space, expr) in rows.items():
        first, mean = time_projection(space, as_ufl(expr), measure)
        out[label] = {'first solve incl. compile [s]': first, 'mean solve [s]': mean}
    return out


def main():
    results = {'energy': {}, 'aux_cost': {}}
    for kind in CFGS:
        for lump_mass in (False, True):
            key = '%s, lump_mass %s' % (kind, lump_mass)
            results['energy'][key] = energy_check(kind, lump_mass)
            print(key, results['energy'][key], flush=True)
    for kind in ('cf', 'lp'):
        results['aux_cost'][kind] = aux_cost(kind)
        print(kind, json.dumps(results['aux_cost'][kind], indent=1), flush=True)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results_firedrake.json')
    with open(path, 'w') as f:
        json.dump(results, f, indent=1)
    print('wrote', path)


if __name__ == '__main__':
    main()
