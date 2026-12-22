"""Phase 0 spike (Firedrake): cost of the thermoviscous bracket's forms, and networks on the facets.

Plan: `plans/thermoviscous-metric-plan.md` (project doc), sections 3, 5.2, 10 and 11.

1. **Form cost.** The entropy tendency `(φ, S)_h` of the buoyancy form on LP, CF and H1 (order 2) with state-dependent
   mobilities, for four sets of channels: the diagonal processes only, momentum only, transport only, everything with
   all cross effects. For each, the forward 1-form, the adjoint-weighted derivative in the state and its second
   derivative (the three forms the time steppers build): time of the first assembly (form compiler, C compiler, one
   evaluation) and mean time of the following ones. This decides whether the bracket needs to be split in two stages.
2. **Networks on facets** (Firedrake main). A network evaluated at the nodes of the discontinuous Gauss–Lobatto space of
   degree `order`, which are the points of the bracket's cell and facet rules, supplies diagonals and slopes. Checks: the
   values on both sides of a facet are those of the network at the facet points; symmetry, energy and the sign of the
   bracket for random weights; the weight gradient (cell and facet terms) against central differences.

The compiled-kernel caches are redirected to a new temporary directory, so the first assembly really compiles.

Run from the repository root:  python spikes/thermoviscous_metric/spike_firedrake.py [--cells 32]
Results: printed, and written to `results.json` in the working directory (`results_firedrake.json` next to this script
holds those of the CI runners, for the Firedrake release and main).
"""
import argparse
import importlib.util
import json
import os
import sys
import tempfile
import time

_CACHE = tempfile.mkdtemp(prefix='tvm-kernels-')
_BACKEND = 'PYOP3_CACHE_DIR' if importlib.util.find_spec('pyop3') else 'PYOP2_CACHE_DIR'  # Firedrake main, release
for _name in (_BACKEND, 'FIREDRAKE_TSFC_KERNEL_CACHE_DIR'):
    os.environ[_name] = _CACHE
os.environ.setdefault('OMP_NUM_THREADS', '1')
sys.path.insert(0, os.getcwd())

import numpy as np  # noqa: E402
from firedrake import (FacetNormal, Function, FunctionSpace, MixedFunctionSpace, TestFunction, TrialFunction, assemble,  # noqa: E402
                       derivative, inner, split)

from dimswe.assembly import PersistentAssembler  # noqa: E402
from dimswe.dissipative_forms import (FunctionalDerivatives, ThermoviscousForces, bracket_measures,  # noqa: E402
                                      dissipative_form)
from dimswe.onsager import (BULK_REACTIONS, CHANNELS, SLOPE_NAMES, heat_mobility, limited_bulk_coupling,  # noqa: E402
                            limited_slopes, species_factors, vapour_mobility)
from dimswe.thermodynamics import DimsweEntropy, latent_energies  # noqa: E402
from tests.dissipative_helpers import distorted_mesh, flat, model_spaces, randomize  # noqa: E402

ENTROPY = DimsweEntropy(g=1.0, q0=1.0, H0=1.0, L=0.01, alpha=20.0)
SPECIES = CHANNELS[1:]
DIAGONAL = ('nu', 'lam', 'kappa', 'D_v')
#: channel sets: name → (viscous channels, transport channels, cross effects)
SETS = {'diagonal processes': (True, True, False), 'momentum only': (True, False, False), 'transport only': (False, True, True),
        'everything': (True, True, True)}


class EntropyTendency:
    """The bracket with the entropy in its second slot, on the prognostic space (velocity, h, S, Q_v, Q_c, Q_r)."""

    def __init__(self, kind, order, mesh, seed=0):
        """Random state, energy derivatives and coefficients (R Functions, as a model's learnable scalars)."""
        rng = np.random.default_rng(seed)
        self.kind, self.mesh = kind, mesh
        slots, depth_space = model_spaces(mesh, kind, order)
        parts = [slots.sub(i) for i in range(5)]
        self.space = MixedFunctionSpace([parts[0], depth_space] + parts[1:])
        self.state = Function(self.space, name='state')
        for part, (center, width) in zip(self.state.subfunctions, ((0, 0.2), (1, 0.05), (1, 0.05), (0.7, 0.1), (0.1, 0.1), (0.05, 0.05))):
            randomize(part, rng, center, width)
        # discrete energy derivatives (the aux variables of the models): velocity member and B_S
        self.aux = Function(MixedFunctionSpace([parts[0], parts[1]]), name='aux')
        randomize(self.aux.subfunctions[0], rng, 0, 0.2)
        randomize(self.aux.subfunctions[1], rng, 0.5, 0.02)
        real = FunctionSpace(mesh, 'R', 0)
        names = DIAGONAL + SLOPE_NAMES[:5] + tuple('o_' + name for name in SLOPE_NAMES[:5]) + tuple(BULK_REACTIONS)
        self.coefficients = {name: Function(real, name=name).assign(1e-3 if name in DIAGONAL else 0.5) for name in names}
        self.measures, self.normal = bracket_measures(mesh, order), FacetNormal(mesh)
        self.continuous = frozenset(('velocity', 'thermal')) if kind == 'h1' else frozenset()

    def velocity(self, member, h):
        """``δF/δM`` from a member of the velocity space."""
        return member if self.kind == 'lp' else member / h

    def slot(self, function):
        """Test (or trial) functions as a slot of the bracket."""
        parts = split(function)
        return FunctionalDerivatives(self.velocity(parts[0], split(self.state)[1]), parts[2], dict(zip(SPECIES, parts[3:])),
                                     self.continuous)

    def form(self, test, viscous=True, transport=True, cross=True, entropy_slot=None, network=None):
        """``(test, S)_h``, or ``(test, entropy_slot)_h`` when given.

        network: optional pair (functions of the coefficient names), multiplying the diagonals and adding to the slopes.
        """
        _, h, S, Qv, Qc, Qr = split(self.state)
        member, B_S = split(self.aux)
        c = dict(self.coefficients)
        if network is not None:
            for name, value in network.items():
                c[name] = c[name] * value if name in DIAGONAL else c[name] + value
        latent = latent_energies(0.01)
        energy = FunctionalDerivatives(self.velocity(member, h), B_S, dict(zip(SPECIES, (latent[k] for k in ('Qv', 'Qc', 'Qr')))),
                                       self.continuous)
        forces = ThermoviscousForces(energy, self.normal, uniform=SPECIES)
        theta, q = S / h, {'v': Qv / h, 'c': Qc / h, 'r': Qr / h}
        factors, T, channels = species_factors(q, 0.01), ENTROPY.temperature(B_S, theta), []
        if viscous:
            coupling = limited_bulk_coupling({k: c[k] for k in BULK_REACTIONS}, factors) if cross else {}
            channels += forces.viscous_channels(2 * c['nu'] * h * T, c['lam'] * h * T, coupling)
        if transport:
            slopes = limited_slopes({k: c[k] for k in SLOPE_NAMES[:5]}, factors) if cross else {}
            odd = limited_slopes({k: c['o_' + k] for k in SLOPE_NAMES[:5]}, factors) if cross else {}
            channels += forces.transport_channels({'theta': heat_mobility(ENTROPY, h, theta, c['kappa']),
                                                   'v': vapour_mobility(ENTROPY, h, q['v'], c['D_v'])}, slopes, odd)
        if entropy_slot is None:
            entropy_slot = FunctionalDerivatives(None, ENTROPY.eta_theta(theta), {'v': ENTROPY.eta_moist_qv(q['v'])},
                                                 self.continuous)
        return dissipative_form(channels, self.slot(test), entropy_slot, self.measures)


def timed(form, repeats=10):
    """First and mean later assembly time of a 1-form, through DIMSWE's persistent assembler."""
    assembler = PersistentAssembler(form)
    start = time.perf_counter()
    assembler.assemble_flat()
    first = time.perf_counter() - start
    for _ in range(3):  # its validation calls
        assembler.assemble_flat()
    start = time.perf_counter()
    for _ in range(repeats):
        assembler.assemble_flat()
    return {'first [s]': round(first, 2), 'later [ms]': round(1e3 * (time.perf_counter() - start) / repeats, 2)}


def form_cost(kind, cells):
    """Times of the forward, adjoint and second-order forms of every channel set."""
    setup, out = EntropyTendency(kind, 2, distorted_mesh(cells)), {}
    rng = np.random.default_rng(1)
    adjoint_state, direction = Function(setup.space), Function(setup.space)
    for function in (adjoint_state, direction):
        for part in function.subfunctions:
            randomize(part, rng)
    test = TestFunction(setup.space)
    mass = sum(inner(a, b) for a, b in zip(split(setup.state), split(test))) * setup.measures.dx
    out['reference: (test, state)'] = {'forward': timed(mass)}
    for name, (viscous, transport, cross) in SETS.items():
        adjoint = derivative(setup.form(adjoint_state, viscous, transport, cross), setup.state, test)
        out[name] = {'forward': timed(setup.form(test, viscous, transport, cross)), 'adjoint': timed(adjoint),
                     'second order': timed(derivative(adjoint, setup.state, direction))}
        print(kind, name, json.dumps(out[name]), flush=True)
    return out


def facet_networks(kind):
    """Check a network on the nodes of the discontinuous Gauss–Lobatto space (see the module docstring)."""
    import jax.numpy as jnp
    from finat.ufl import BrokenElement, FiniteElement, TensorElement, VectorElement
    from firedrake import exp

    from dimswe.ml.networks import MLP
    from dimswe.ml.point_spaces import PointSpace
    from dimswe.ml.pointwise_operator import ParameterGradient, network_operator, pointwise_operator
    from dimswe.ml.weights import set_weights, weights_function

    class NodalPointSpace(PointSpace):
        """Point space whose element is nodal at the Gauss–Lobatto points, so that its members have facet values."""

        def space(self, shape=()):
            """The broken Gauss–Lobatto element of the given value shape."""
            shape = tuple(int(n) for n in shape)
            if shape not in self._spaces:
                element = BrokenElement(FiniteElement('Q', self.mesh.ufl_cell(), self.degree, variant='spectral'))
                if len(shape) == 1:
                    element = VectorElement(element, dim=shape[0])
                elif shape:
                    element = TensorElement(element, shape=shape)
                self._spaces[shape] = FunctionSpace(self.mesh, element)
            return self._spaces[shape]

    order = 2
    setup = EntropyTendency(kind, order, distorted_mesh(3), seed=4)
    points = NodalPointSpace(setup.mesh, order, 'KMV')
    _, h, S, Qv, Qc, Qr = split(setup.state)
    features = (h, S / h, Qv / h, Qc / h, Qr / h)
    dx, dS = setup.measures.dx, setup.measures.dS

    # 1. values at the points of both rules: the same function in JAX and in UFL
    operator = pointwise_operator(lambda z: jnp.exp(z[0] * z[1]) + z[2] * z[3] ** 2, points, 5)(*features)
    exact, one = exp(h * (S / h)) + (Qv / h) * (Qc / h) ** 2, Function(FunctionSpace(setup.mesh, 'DG', 0)).assign(1.0)
    values = {}
    for side in ('+', '-'):
        got = PersistentAssembler(operator(side) * TestFunction(one.function_space())(side) * dS).assemble_flat()
        want = PersistentAssembler(exact(side) * TestFunction(one.function_space())(side) * dS).assemble_flat()
        values['facet values ' + side] = float(np.abs(got - want).max() / np.abs(want).max())
    got = PersistentAssembler(operator * TestFunction(one.function_space()) * dx).assemble_flat()
    want = PersistentAssembler(exact * TestFunction(one.function_space()) * dx).assemble_flat()
    values['cell values'] = float(np.abs(got - want).max() / np.abs(want).max())

    # 2. structure for random weights
    names = tuple(setup.coefficients)
    network = MLP(n_inputs=5, hidden=(8, 8), n_outputs=len(names))
    theta = weights_function(setup.mesh, network.n_params)
    set_weights(theta, 3.0 * network.init_params(7))
    raw = network_operator(network, points)(*features, theta)
    outputs = {name: exp(raw[i]) if name in DIAGONAL else raw[i] for i, name in enumerate(names)}
    test, trial = TestFunction(setup.space), TrialFunction(setup.space)
    from dimswe.assembly import replace_learned_operators
    bilinear, operators = replace_learned_operators(setup.form(test, entropy_slot=setup.slot(trial), network=outputs))
    operators.refresh()
    matrix = np.array(assemble(bilinear, mat_type='aij').petscmat.convert('dense').getDenseArray())
    scale, eigenvalues = np.abs(matrix).max(), np.linalg.eigvalsh((matrix + matrix.T) / 2)
    energy = Function(setup.space)
    energy.subfunctions[0].assign(setup.aux.subfunctions[0])
    energy.subfunctions[2].assign(setup.aux.subfunctions[1])
    energy.subfunctions[3].assign(latent_energies(0.01)['Qv'])
    values.update({'asymmetry': float(np.abs(matrix - matrix.T).max() / scale), 'energy': float(np.abs(matrix @ flat(energy)).max() / scale),
                   'smallest / largest eigenvalue': float(eigenvalues[0] / eigenvalues[-1])})

    # 3. gradient in the weights and in the state
    rng = np.random.default_rng(9)
    adjoint_state = Function(setup.space)
    for part in adjoint_state.subfunctions:
        randomize(part, rng)
    functional = setup.form(adjoint_state, network=outputs)
    gradient = ParameterGradient(functional, [theta]).compute()[0]
    start, direction, eps = 3.0 * network.init_params(7), rng.normal(size=network.n_params), 1e-5
    ones = Function(setup.space)

    def value(weights):
        """The functional at these weights (the action of the 1-form on the adjoint state)."""
        set_weights(theta, weights)
        return float(PersistentAssembler(setup.form(test, network=outputs)).assemble_flat() @ flat(adjoint_state))

    difference = (value(start + eps * direction) - value(start - eps * direction)) / (2 * eps)
    set_weights(theta, start)
    values['weight gradient (relative error)'] = float(abs(gradient @ direction - difference) / abs(difference))
    for part in ones.subfunctions:
        randomize(part, rng)
    in_state = PersistentAssembler(derivative(functional, setup.state, test)).assemble_flat() @ flat(ones)
    original = [np.array(part.dat.data_ro) for part in setup.state.subfunctions]
    sides, eps = [], 1e-6
    for sign in (1, -1):
        for part, array, step in zip(setup.state.subfunctions, original, ones.subfunctions):
            part.dat.data[...] = array + sign * eps * step.dat.data_ro
        sides.append(value(start))
    values['state gradient (relative error)'] = float(abs(in_state - (sides[0] - sides[1]) / (2 * eps)) / abs(in_state))
    return values


def main():
    """Run both parts, print and store the results."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--cells', type=int, default=32, help='cells per direction of the timing meshes')
    parser.add_argument('--kinds', nargs='+', default=['lp', 'cf', 'h1'])
    args = parser.parse_args()
    from dimswe.ml.compat import learned_components_problems
    results = {'cells': args.cells, 'networks': {}, 'form cost': {}}
    problems = learned_components_problems()
    for kind in args.kinds:
        results['networks'][kind] = 'skipped: ' + '; '.join(map(str, problems)) if problems else facet_networks(kind)
        print('networks', kind, json.dumps(results['networks'][kind], indent=1), flush=True)
    for kind in args.kinds:
        results['form cost'][kind] = form_cost(kind, args.cells)
    path = 'results.json'
    with open(path, 'w') as stream:
        json.dump(results, stream, indent=1)
    print('RESULTS ' + json.dumps(results))


if __name__ == '__main__':
    main()
