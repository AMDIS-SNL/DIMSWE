"""Phase 0 spike (Firedrake): the viscous channels of `thermoviscousmetric` on spheres, without friction for solid-body rotation.

Plan: `plans/embedded-manifolds-plan.md` (project doc), section 3. `SurfaceForces` holds the forms of sections 3.1 and 3.2; the bracket is
tested with the velocity test function itself (section 3.3), and reads the velocity `v`.

1. **Rotation.** For `v = Σ ω_i R_i` the viscous tendency and the heating vanish to round-off, whatever the viscosity, depth and temperature.
   Controls: without the correction, and with `F/h` in place of `v`.
2. **Structure.** Symmetry, energy (the bracket applied to the energy derivatives) and positivity of the assembled bracket; the number of
   its zero eigenvalues for a velocity in H(div).
3. **Convergence** of the shear dissipation of a smooth flow, with and without the correction.
4. **Cost** of the forward, adjoint and second-order forms (first assembly, mostly compiling, and later ones; peak memory), plain
   and corrected. The compiled-kernel caches are redirected to a new directory, so the first assembly really compiles.

Run from the repository root:  python spikes/embedded_surfaces/spike_viscous.py [--part structure cost]
Results: printed, and written to `results_viscous.json` in the working directory.
"""
import argparse
import importlib.util
import json
import os
import resource
import sys
import tempfile
import time

_CACHE = tempfile.mkdtemp(prefix='surface-kernels-')
for _name in ('PYOP3_CACHE_DIR' if importlib.util.find_spec('pyop3') else 'PYOP2_CACHE_DIR', 'FIREDRAKE_TSFC_KERNEL_CACHE_DIR'):
    os.environ[_name] = _CACHE
os.environ.setdefault('OMP_NUM_THREADS', '1')
sys.path.insert(0, os.getcwd())

import numpy as np  # noqa: E402
import ufl  # noqa: E402
from firedrake import (CellNormal, Constant, CubedSphereMesh, FacetNormal, Function, FunctionSpace, IcosahedralSphereMesh,  # noqa: E402
                       MixedFunctionSpace, SpatialCoordinate, TestFunction, TrialFunction, as_vector, assemble, cross, derivative, dot,
                       inner, split, sqrt)

from dimswe import dissipative_forms as forms  # noqa: E402
from dimswe.assembly import PersistentAssembler  # noqa: E402
from dimswe.dissipative_forms import FunctionalDerivatives, bracket_measures, dissipative_form  # noqa: E402

OTHER = {'+': '-', '-': '+'}
OMEGA = (0.3, -0.5, 0.8)
LU = {'ksp_type': 'preonly', 'pc_type': 'lu'}


class SurfaceForces(forms.ThermoviscousForces):
    """The strain and its jumps on an immersed surface, relative to the local solid-body rotation.

    Args:
        energy: FunctionalDerivatives of the energy (velocity `v`, and `B_S`).
        normal: the facet normal.
        mesh: the sphere.
        rotations: the discrete rotations `R_i` (members of H(div)), or None for the plain strain of section 3.1.
    """

    def __init__(self, energy, normal, mesh, rotations=None):
        """Store the geometry and the rotations."""
        super().__init__(energy, normal)
        self.x, self.rotations = SpatialCoordinate(mesh), rotations
        k = CellNormal(mesh)
        self.projection = ufl.Identity(3) - ufl.outer(k, k)

    def rotation_rate(self, v):
        """`w[v]`: the angular velocity of the flow at a point, from its value and its vorticity."""
        grad, x = ufl.grad(v), self.x
        curl = as_vector([grad[2, 1] - grad[1, 2], grad[0, 2] - grad[2, 0], grad[1, 0] - grad[0, 1]])
        return (cross(x, v) + 0.5 * x * dot(x, curl)) / dot(x, x)

    def rotation_coefficients(self, v):
        """`c[v] = W^{-1} w[v]`, which is exactly `ω` for `v = Σ ω_i R_i`."""
        columns = [self.rotation_rate(R) for R in self.rotations]
        W = ufl.as_matrix([[column[i] for column in columns] for i in range(3)])
        return dot(ufl.inv(W), self.rotation_rate(v))

    def _strain(self, v):
        """`P (sym ∇v − Σ c_i sym ∇R_i) P`."""
        strain = ufl.sym(ufl.grad(v))
        if self.rotations is not None:
            c = self.rotation_coefficients(v)
            strain = strain - sum((c[i] * ufl.sym(ufl.grad(R)) for i, R in enumerate(self.rotations[1:], 1)), c[0] * ufl.sym(ufl.grad(self.rotations[0])))
        return self.projection * strain * self.projection

    def _jump(self, v, side):
        """`J_s(v) − Σ {c_i} J_s(R_i)`: the neighbour's value is turned into this cell's tangent plane before it is subtracted."""
        n, other = self.normal, OTHER[side]

        def plain(w):
            """`w_s − w_o + (w_o · n_o)(n_s + n_o)`."""
            return w(side) - w(other) + dot(w(other), n(other)) * (n(side) + n(other))
        if self.rotations is None:
            return plain(v)
        c = ufl.avg(self.rotation_coefficients(v))
        return plain(v) - sum((c[i] * plain(R) for i, R in enumerate(self.rotations[1:], 1)), c[0] * plain(self.rotations[0]))

    def strain(self, F):
        """`D[F]`, energy projected."""
        own, ratio = None if F.velocity is None else self._strain(F.velocity), self.ratio(F)
        return own if ratio is None else forms._add(own, -ratio * self._strain(self.energy.velocity))

    def strain_jump(self, F, side='+'):
        """The jump of the strain channel seen from a side."""
        jump, ratio = None if F.velocity is None else self._jump(F.velocity, side), self.ratio(F)
        if ratio is not None:
            jump = forms._add(jump, -ufl.avg(ratio) * self._jump(self.energy.velocity, side))
        return None if jump is None else ufl.sym(ufl.outer(jump, self.normal(side)))

    def channels(self, shear, bulk):
        """The shear and the bulk channel with side-dependent jumps."""
        def trace_of(function):
            """The trace of a strain or jump function (None stays None)."""
            def value(*args):
                """The trace."""
                strain = function(*args)
                return None if strain is None else ufl.tr(strain)
            return value
        return [forms.Channel('shear', shear, self.strain, self.strain_jump),
                forms.Channel('bulk', bulk, trace_of(self.strain), trace_of(self.strain_jump))]


class Setup:
    """A sphere with a random depth and temperature, the discrete rotations, and the viscous bracket.

    Args:
        name: 'cubed' or 'icosahedral'; refinement, degree: of the mesh; order: of the spaces.
        element: the H(div) element (default RTCF or RT).
    """

    def __init__(self, name, refinement, degree, order=2, element=None):
        """Build the mesh, the spaces and the fields."""
        mesh = (CubedSphereMesh if name == 'cubed' else IcosahedralSphereMesh)(1.0, refinement_level=refinement, degree=degree)
        mesh.init_cell_orientations(SpatialCoordinate(mesh))
        self.mesh, self.normal, self.measures = mesh, FacetNormal(mesh), bracket_measures(mesh, order)
        self.Hdiv = FunctionSpace(mesh, element or ('RTCF' if name == 'cubed' else 'RT'), order)
        self.DG = FunctionSpace(mesh, 'DQ' if name == 'cubed' else 'DG', order - 1)
        x, rng = SpatialCoordinate(mesh), np.random.default_rng(2)
        self.rotations = [self.project(cross(as_vector([float(i == j) for j in range(3)]), x)) for i in range(3)]
        self.h, self.theta = Function(self.DG).interpolate(1 + 0.3 * x[0] * x[2]), Function(self.DG).interpolate(1 + 0.2 * x[1])
        self.B_S, self.dSdS = Function(self.DG), Function(self.DG)
        for field, center, width in ((self.h, None, 0.05), (self.B_S, 0.5, 0.1), (self.dSdS, 1.0, 0.3)):
            noise = width * rng.uniform(-1, 1, size=field.dat.data_ro.shape)
            field.dat.data[...] = (field.dat.data_ro if center is None else center) + noise

    def project(self, expression):
        """The projection into H(div) with a direct solve, as for the model's initial velocity."""
        return Function(self.Hdiv).project(expression, solver_parameters=LU)

    def rotation(self):
        """The discrete solid-body rotation about a tilted axis."""
        v = Function(self.Hdiv)
        v.dat.data[...] = sum(w * R.dat.data_ro for w, R in zip(OMEGA, self.rotations))
        return v

    def bracket(self, F, G, velocity, corrected=True, uniform=False, penalty=1.0):
        """`(F, G)_h` with the energy derivatives (velocity, B_S)."""
        forces = SurfaceForces(FunctionalDerivatives(velocity, self.B_S), self.normal, self.mesh, self.rotations if corrected else None)
        weight = Constant(1.0) if uniform else self.h * self.theta
        return dissipative_form(forces.channels(2 * weight, Constant(0.0) * weight if uniform else 2 * weight), F, G, self.measures, penalty)


def largest(form):
    """The largest entry of an assembled 1-form."""
    return float(np.abs(np.concatenate([np.ravel(part.dat.data_ro) for part in assemble(form).subfunctions])).max())


def friction(setup):
    """The viscous force and heating of solid-body rotation, relative to those of a noisy flow of the same size."""
    entropy, z, phi = FunctionalDerivatives(None, setup.dSdS), TestFunction(setup.Hdiv), TestFunction(setup.DG)
    v = setup.rotation()
    noisy = Function(setup.Hdiv)
    noisy.dat.data[...] = v.dat.data_ro * (1 + 0.1 * np.random.default_rng(1).uniform(-1, 1, size=v.dat.data_ro.shape))
    # F/h with F the projection of h v, as today's bracket
    F = setup.project(setup.h * v)
    force = lambda u, corrected=True: largest(setup.bracket(FunctionalDerivatives(z), entropy, u, corrected))  # noqa: E731
    heat = lambda u, corrected=True: largest(setup.bracket(FunctionalDerivatives(None, phi), entropy, u, corrected))  # noqa: E731
    reference = force(noisy), heat(noisy)
    return {'force': force(v) / reference[0], 'heating': heat(v) / reference[1], 'force, no correction': force(v, False) / reference[0],
            'force, F/h': force(F / setup.h) / reference[0]}


def structure(setup):
    """Symmetry, energy, positivity and the zero eigenvalues of the assembled bracket."""
    space = MixedFunctionSpace([setup.Hdiv, setup.DG])
    noisy = setup.rotation()
    noisy.dat.data[...] += np.random.default_rng(4).normal(size=noisy.dat.data_ro.shape)
    dense = lambda form: np.array(assemble(form, mat_type='aij').petscmat.convert('dense').getDenseArray())  # noqa: E731
    slot = lambda f: FunctionalDerivatives(*split(f))  # noqa: E731
    A = dense(setup.bracket(slot(TestFunction(space)), slot(TrialFunction(space)), noisy))
    energy = np.concatenate([noisy.dat.data_ro, setup.B_S.dat.data_ro])
    eigenvalues, scale = np.linalg.eigvalsh((A + A.T) / 2), np.abs(A).max()
    control = dense(setup.bracket(slot(TestFunction(space)), slot(TrialFunction(space)), noisy, penalty=0.05))
    control = np.linalg.eigvalsh((control + control.T) / 2)
    velocity = dense(setup.bracket(FunctionalDerivatives(TestFunction(setup.Hdiv)), FunctionalDerivatives(TrialFunction(setup.Hdiv)), noisy))
    plain = dense(setup.bracket(FunctionalDerivatives(TestFunction(setup.Hdiv)), FunctionalDerivatives(TrialFunction(setup.Hdiv)), noisy, False))
    values = np.linalg.eigvalsh((velocity + velocity.T) / 2)
    import scipy.linalg as sl
    mass = dense(inner(TestFunction(setup.Hdiv), TrialFunction(setup.Hdiv)) * setup.measures.dx)
    return {'asymmetry': float(np.abs(A - A.T).max() / scale), 'energy': float(np.abs(A @ energy).max() / scale / np.abs(energy).max()),
            'smallest / largest eigenvalue': float(eigenvalues[0] / eigenvalues[-1]), 'the same, penalty 0.05': float(control[0] / control[-1]),
            'zero eigenvalues, velocity block': int((np.abs(values) < 1e-10 * values[-1]).sum()),
            'largest eigenvalue, corrected / plain': float(sl.eigh((velocity + velocity.T) / 2, mass, eigvals_only=True)[-1]
                                                           / sl.eigh((plain + plain.T) / 2, mass, eigvals_only=True)[-1])}


def smooth_flow(mesh):
    """`n × ∇(xyz) + ∇(x² − y²)/2` on the unit sphere, and its exact `∫ 2|D|²`."""
    X = SpatialCoordinate(mesh)
    s = X / sqrt(dot(X, X))
    x, y, z = s
    tangential = lambda g: g - dot(g, s) * s  # noqa: E731
    flow = cross(s, tangential(as_vector([y * z, x * z, x * y]))) + 0.5 * tangential(as_vector([2 * x, -2 * y, 0 * z]))
    return flow, 12 * 10 * 4 * np.pi / 105 + 10 * 6 * 0.25 * 16 * np.pi / 15


def convergence(name, degree):
    """Errors of the shear dissipation of the smooth flow for three refinements, plain and corrected."""
    out = {'corrected': [], 'plain': []}
    for refinement in (1, 2, 3):
        setup = Setup(name, refinement, degree)
        flow, exact = smooth_flow(setup.mesh)
        F = FunctionalDerivatives(setup.project(flow))
        for key in out:
            out[key].append(float(assemble(setup.bracket(F, F, F.velocity, key == 'corrected', uniform=True))) / exact - 1)
    return out


def timed(form, repeats=10):
    """First and mean later assembly time of a 1-form through DIMSWE's persistent assembler, and the peak memory so far."""
    assembler = PersistentAssembler(form)
    start = time.perf_counter()
    assembler.assemble_flat()
    first = time.perf_counter() - start
    for _ in range(3):  # its validation calls
        assembler.assemble_flat()
    start = time.perf_counter()
    for _ in range(repeats):
        assembler.assemble_flat()
    return {'first [s]': round(first, 2), 'later [ms]': round(1e3 * (time.perf_counter() - start) / repeats, 2),
            'peak memory [GB]': round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 2)}


def cost(name, corrected):
    """Cost of the forward, adjoint and second-order forms, with the velocity, h and the derivatives as the state."""
    setup = Setup(name, 4 if name == 'cubed' else 3, 2)
    space = MixedFunctionSpace([setup.Hdiv, setup.DG, setup.DG, setup.DG, setup.DG])
    state, adjoint_state, direction, test = Function(space), Function(space), Function(space), TestFunction(space)
    for part, field in zip(state.subfunctions, (setup.rotation(), setup.h, setup.theta, setup.B_S, setup.dSdS)):
        part.assign(field)
    rng = np.random.default_rng(6)
    for function in (adjoint_state, direction):
        for part in function.subfunctions:
            part.dat.data[...] = rng.normal(size=part.dat.data_ro.shape)
    v, setup.h, setup.theta, setup.B_S, dSdS = split(state)
    tendency = lambda f: setup.bracket(FunctionalDerivatives(split(f)[0], split(f)[1]), FunctionalDerivatives(None, dSdS), v, corrected)  # noqa: E731
    adjoint = derivative(tendency(adjoint_state), state, test)
    return {'cells': setup.mesh.num_cells(), 'forward': timed(tendency(test)), 'adjoint': timed(adjoint),
            'second order': timed(derivative(adjoint, state, direction))}


def main():
    """Run the chosen parts, print and store the results."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--part', nargs='+', default=['structure', 'cost'], choices=['structure', 'cost'])
    parser.add_argument('--cost-case', nargs=2, metavar=('SPHERE', 'FORM'), help='time only this case (cubed or icosahedral; plain or corrected)')
    parser.add_argument('--output', default='results_viscous.json')
    args = parser.parse_args()
    results = {}

    def report(key, value):
        """Store and print one result."""
        results[key] = value
        print(key, json.dumps(value), flush=True)
        with open(args.output, 'w') as handle:
            json.dump(results, handle, indent=1)
    if 'structure' in args.part:
        for name in ('cubed', 'icosahedral'):
            for degree in (1, 2):
                report(f'friction of rotation, {name}, degree {degree}', friction(Setup(name, 1, degree)))
                report(f'structure, {name}, degree {degree}', structure(Setup(name, 1 if name == 'cubed' else 0, degree)))
                report(f'smooth flow, relative errors, {name}, degree {degree}', convergence(name, degree))
    if 'cost' in args.part:
        cases = [args.cost_case] if args.cost_case else [(name, form) for name in ('cubed', 'icosahedral') for form in ('plain', 'corrected')]
        for name, form in cases:
            report(f'cost, {name}, {form}', cost(name, form == 'corrected'))


if __name__ == '__main__':
    main()
