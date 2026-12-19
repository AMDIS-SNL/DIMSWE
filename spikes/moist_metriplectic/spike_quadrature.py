"""Phase 0 spike (numpy, 1D analogue): quadrature of `threewaymetric`'s buoyancy-form weak form, whose
`S` test function is divided by the discrete `B_S`.

Plan: `plans/metriplectic-moist-tswe-plan.md` (project doc) sections 6.2 and 13. The `S` and `Qv`
tendency vectors of the `cv` reaction are

    F_S[i]  = ∫ j L φ_i / B_S dx_P,      F_Qv[i] = ∫ j ψ_i dx_P,      j = h k (q_sat − q_v) m

on one physics measure `dx_P` (Gauss–Legendre with n points per cell, exact to degree 2n − 1). Two
questions:

1. structure: the energy pairing `Σ_i B_S,i F_S[i] − L Σ_i F_Qv[i]` (B_S in the S space, the constant
   in the Qv space) must vanish to round-off for every n, because the integrand is `L j − L j` pointwise;
2. accuracy: the relative quadrature error of `F_S` (against n = 24) at the plan's default degree
   `2r + 2` and at `3r` (DIMSWE's `quadrature_degree` default), for P_r elements, r = 1, 2, 3, and
   16–128 cells, next to the size of the P_r interpolation error of `j` itself.

Two cases: a moist section with topography whose vapour crosses saturation (cloud edges, where the
mobility switch has kinks inside cells), and the same section supersaturated everywhere (smooth integrand);
`S` and `B_S` are in DG P_r (the CF/LP case; on H1 they are CG of the same degree, which changes
nothing here since the integrals are cellwise). Results: `results_quadrature.json` next to this script.

    python spikes/moist_metriplectic/spike_quadrature.py
"""
import importlib.util
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
spec = importlib.util.spec_from_file_location('_spike_thermo', os.path.join(ROOT, 'dimswe', 'thermodynamics.py'))
thermo = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = thermo
spec.loader.exec_module(thermo)

G, H0, Q0, L_D, ALPHA = 9.80616, 750.0, 0.002, 10.0, 20.0
L = thermo.latent_energy_from_dimswe(L_D, G, H0)
ENTROPY = thermo.DimsweEntropy(g=G, q0=Q0, H0=H0, L=L, alpha=ALPHA)
K = 1.0 / 600.0


CASE = {'cloud_edges': True}


def fields(x):
    """Exact fields on [0, 1): depth, topography, buoyancy, vapour, cloud.

    With ``CASE['cloud_edges']`` the vapour crosses saturation (the switch's kinks lie inside cells);
    otherwise it is supersaturated everywhere and the integrand is smooth.
    """
    h = H0 * (1 + 0.1 * np.sin(2 * np.pi * x))
    b = 0.05 * H0 * (1 + np.cos(2 * np.pi * x))
    theta = G * (1 + 0.02 * np.sin(4 * np.pi * x + 0.3))
    qsat = ENTROPY.qsat(theta, h / 2 + b)
    if CASE['cloud_edges']:
        qv = qsat * (1 + 0.05 * np.sin(6 * np.pi * x))
    else:
        qv = qsat * (1.05 + 0.03 * np.sin(6 * np.pi * x))
    qc = 2e-4 * (1 + np.tanh(8 * np.sin(2 * np.pi * x)))
    return h, b, theta, qv, qc


def lagrange_basis(nodes, x):
    """Values of the Lagrange basis on ``nodes`` at points ``x`` (reference [0, 1]), shape (len(x), r+1)."""
    V = np.ones((len(x), len(nodes)))
    for i, xi in enumerate(nodes):
        for j, xj in enumerate(nodes):
            if i != j:
                V[:, i] *= (x - xj) / (xi - xj)
    return V


def tendencies(r, cells, npts):
    nodes = np.linspace(0, 1, r + 1)                       # equispaced P_r nodes on the reference cell
    gx, gw = np.polynomial.legendre.leggauss(npts)
    gx, gw = 0.5 * (gx + 1), 0.5 * gw
    phi = lagrange_basis(nodes, gx)                        # (npts, r+1)
    width = 1.0 / cells
    FS = np.zeros((cells, r + 1))
    FQ = np.zeros((cells, r + 1))
    BS_nodes = np.zeros((cells, r + 1))
    for c in range(cells):
        xn = (c + nodes) * width
        h_n, b_n, th_n, qv_n, qc_n = fields(xn)
        # P_r interpolants (the discrete fields), evaluated at the quadrature points
        h = phi @ h_n
        S = phi @ (h_n * th_n)
        Qv, Qc = phi @ (h_n * qv_n), phi @ (h_n * qc_n)
        BS_n = h_n / 2 + b_n                               # B_S lies in P_r exactly (h, b in P_r)
        BS = phi @ BS_n
        theta, qv, qc = S / h, Qv / h, Qc / h
        qsat = ENTROPY.qsat(theta, BS)
        j = h * K * (qsat - qv) * thermo.mobility_switch(qv, qsat, qc, 1e-7, 'rational', 1.0)
        FS[c] = width * (gw * j * L / BS) @ phi
        FQ[c] = width * (gw * j) @ phi
        BS_nodes[c] = BS_n
    pairing = np.sum(BS_nodes * FS) - L * np.sum(FQ)
    scale = L * np.sum(np.abs(FQ))
    return FS, pairing / scale


def interpolation_error(r, cells):
    """Relative L2 error of the P_r interpolant of j (the discretisation error scale)."""
    nodes = np.linspace(0, 1, r + 1)
    gx, gw = np.polynomial.legendre.leggauss(24)
    gx, gw = 0.5 * (gx + 1), 0.5 * gw
    phi = lagrange_basis(nodes, gx)
    err = ref = 0.0
    for c in range(cells):
        def j_of(x):
            h, b, theta, qv, qc = fields(x)
            BS = h / 2 + b
            qs = ENTROPY.qsat(theta, BS)
            return h * K * (qs - qv) * thermo.mobility_switch(qv, qs, qc, 1e-7, 'rational', 1.0)
        xn = (c + nodes) / cells
        xq = (c + gx) / cells
        exact = j_of(xq)
        err += np.sum(gw * (phi @ j_of(xn) - exact) ** 2)
        ref += np.sum(gw * exact ** 2)
    return float(np.sqrt(err / ref))


def main():
    out = {}
    for edges in (True, False):
        CASE['cloud_edges'] = edges
        out['cloud edges (saturation crossed)' if edges else 'smooth (supersaturated everywhere)'] = study()
    path = os.path.join(HERE, 'results_quadrature.json')
    with open(path, 'w') as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    print('written', path)


def study():
    out = {}
    for r in (1, 2, 3):
        for cells in (16, 32, 64, 128):
            reference, _ = tendencies(r, cells, 24)
            row = {'interpolation error of j (rel. L2)': interpolation_error(r, cells)}
            worst_pairing = 0.0
            for label, degree in (('2r+2', 2 * r + 2), ('3r', 3 * r), ('2r', 2 * r)):
                npts = (degree + 2) // 2                    # Gauss–Legendre exact to degree 2n − 1 ≥ degree
                FS, pairing = tendencies(r, cells, npts)
                row['quadrature error of F_S at degree %s=%d (rel.)' % (label, degree)] = float(
                    np.linalg.norm(FS - reference) / np.linalg.norm(reference))
                worst_pairing = max(worst_pairing, abs(pairing))
            row['max |energy pairing| / scale over the degrees'] = float(worst_pairing)
            out['P%d, %d cells' % (r, cells)] = row
    return out


if __name__ == '__main__':
    main()
