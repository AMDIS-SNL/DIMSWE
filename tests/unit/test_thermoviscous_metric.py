"""Firedrake tests of the metric bracket ``thermoviscousmetric`` in the CF, LP and H1 models
(plans/thermoviscous-metric-plan.md, phases 2 to 4).

- structure at a model state, with the aux variables solved as the dynamics solves them (buoyancy and entropy form,
  moist and dry): energy, total water and, on LP, momentum to round-off; entropy production positive in every process
  and equal to its forms;
- the tendencies converge to the strong form of the equations, the same one in both thermodynamic forms;
- equilibria: rest with uniform temperature; a lake over topography, which conduction moves and viscosity does not;
- walls; the stage step; the statistics; both metric brackets in one run;
- cross effects: the same structure, strong form and derivatives with every coupling on; none where the water is missing;
  condensation driven by convergence; their part in the time-step rule and the setup report;
- on H1: the projected mass flux ``F_v`` that energy needs, and the entropy derivatives both brackets share;
- the largest eigenvalues behind the time-step rule;
- gradients and Hessian-vector products in the coefficients and the initial state;
- configuration errors.
"""
import copy

import numpy as np
import pytest

pytest.importorskip('firedrake')

from firedrake import (FacetNormal, Function, FunctionSpace, Identity, MixedFunctionSpace, PeriodicRectangleMesh, SpatialCoordinate, TestFunction,  # noqa: E402
                       TrialFunction, VectorFunctionSpace, as_vector, assemble, cos, div, dx, grad, inner, ln, pi, sin,
                       split, sym, tr)

from dimswe.dissipative_forms import (FunctionalDerivatives, ThermoviscousForces, bracket_measures,  # noqa: E402
                                      dissipative_form)
from dimswe.logger import EmptyLogger  # noqa: E402
from dimswe.metric_brackets import smallest_cell_size  # noqa: E402
from dimswe.models import get_model, metric_bracket_names  # noqa: E402
from dimswe.parameters import get_parameters  # noqa: E402
from dimswe.thermoviscous import STIFFNESS_CONSTANTS, THERMOVISCOUSMETRIC  # noqa: E402
from tests.gradient_helpers import (assert_repeatable, assert_taylor_convergence, build_model, flat,  # noqa: E402
                                    hessian_taylor_test, reduced_taylor_test, setup_problem)
from tests.dissipative_helpers import matrix, stiffness_constants  # noqa: E402
from tests.moist_helpers import direction, physics_integrator, state_with_aux  # noqa: E402

CFG = 'tests/mtswe-lp-thermoviscous.cfg'
TERMS = [THERMOVISCOUSMETRIC]
#: every cross effect, of a size that changes the tendencies
COUPLINGS = {'s_v_theta': 2.0, 's_c_theta': -1.5, 's_r_theta': 1.0, 's_c_v': 0.5, 's_r_v': -0.7, 'o_v_theta': 1.0, 'o_c_theta': 0.8,
             'o_r_theta': -0.6, 'o_c_v': 0.4, 'o_r_v': 0.3, 'a_cv': -60.0, 'a_rv': 30.0, 'a_cr': 40.0}
COEFFICIENTS = {'nu': 2.0e-3, 'lam': 1.0e-3, 'kappa': 1.5e-3, 'D_v': 1.0e-3}


def parameters_for(bracket='lp', form='S', moist=True, n=6, family='Q', **block):
    """The test cfg with thermoviscousmetric as its only metric bracket and the given block (default COEFFICIENTS).

    bracket 'h1' is the model advdens-cf-h1 at order 3 with lumped mass, the setting of the shipped H1 cfgs. The families 'P-'
    and 'P+' are on triangles, at the lowest order with linear densities (H1: order 2, consistent mass).
    """
    parameters = get_parameters(CFG)
    parameters['mesh'].update(nx=n, ny=n)
    parameters['model'].update(poisson_bracket=bracket, metric_bracket=THERMOVISCOUSMETRIC, forcing_terms=[],
                               thermo_variable='entropy' if form == 'Eta' else 'buoyancy')
    parameters['spatial-discretization']['positivity_limiter'] = {'densities': []}
    if bracket == 'h1':
        parameters['model'].update(type='advdens-cf-h1', poisson_bracket='none')
        parameters['spatial-discretization'].update(order=3, lump_mass=True, use_split_form={'h': True, 'S': True})
    if family != 'Q':
        parameters['mesh']['simplicial_cells'] = True
        parameters['spatial-discretization'].update(family=family, lump_mass=False, order=3 if family == 'P+' and bracket != 'h1' else 2)
    if not moist:
        parameters['model']['hamiltonian'] = 'tswe'
        block = block or {name: value for name, value in COEFFICIENTS.items() if name != 'D_v'}
    parameters[THERMOVISCOUSMETRIC] = block or dict(COEFFICIENTS)
    parameters['timestepping'].update(termlist=[['model'], TERMS], timestepper_list=['SSPKG64', 'SSPRK33'], subcycle_list=[1, 1])
    return parameters


class SmoothState:
    """A smooth moist state on the periodic unit square, as UFL expressions of the coordinates."""

    def __init__(self, mesh, entropy, topography=True):
        """Depth, buoyancy, water, velocity and topography, all varying."""
        x, y = (2 * pi * X for X in SpatialCoordinate(mesh))
        self.entropy = entropy
        self.b = 0.05 * cos(x) * cos(y) if topography else 0.0 * x
        self.h = 1.0 + 0.1 * sin(x) * cos(y)
        self.theta = 1.0 + 0.02 * cos(y) + 0.01 * sin(x)
        self.q = {'Qv': 0.6 + 0.2 * sin(x + y), 'Qc': 0.2 * (1 + 0.5 * cos(x)), 'Qr': 0.1 * (1 + 0.5 * sin(y))}
        self.u = 0.2 * as_vector([sin(y) + 0.3 * cos(x), cos(x) + 0.2 * sin(x + y)])
        self.varpi = self.h / 2 + self.b

    def values(self):
        """Every prognostic variable of the CF and LP models."""
        qv = self.q['Qv'] if self.entropy.moist else None
        return {'v': self.u, 'm': self.h * self.u, 'h': self.h, 'S': self.h * self.theta,
                'Eta': self.h * self.entropy.eta(self.theta, qv), **{name: self.h * q for name, q in self.q.items()}}

    def tendencies(self, c):
        """The strong form of the dissipative tendencies, for the coefficients c (a dict, missing: 0).

        ``∂t m = ∇·τ``, ``∂t v = (∇·τ)/h``, ``∂t S = [τ:∇u − ∇·(ϖ J_θ)]/ϖ``, ``∂t Q_v = −∇·J_v`` and, for the entropy
        density at fixed h, ``∂t Eta = η_θ ∂t S + η_{q_v} ∂t Q_v``. With the cross effects the fluxes carry each other and
        the reactions run with the viscous pressure p at the rates ``a_ρ p``, releasing latent heat.
        """
        c = {name: c.get(name, 0.0) for name in ('nu', 'lam', 'kappa', 'D_v', 'D_c', 'D_r', *COUPLINGS)}
        entropy, h, theta, varpi = self.entropy, self.h, self.theta, self.varpi
        chi = {a: self.q['Q' + a] / (self.q['Q' + a] + 0.01) for a in 'vcr'}  # the default coupling_scale
        strain = sym(grad(self.u))
        temperature = varpi / entropy.eta_theta(theta)
        affinity = {'cv': 0.0, 'rv': 0.0, 'cr': 0.0}
        if entropy.moist:
            affinity['cv'] = affinity['rv'] = entropy.eta_q('Qv', self.q['Qv']) + entropy.L / temperature
        a = {'cv': c['a_cv'] * chi['c'] * chi['v'], 'rv': c['a_rv'] * chi['r'] * chi['v'], 'cr': c['a_cr'] * chi['c'] * chi['r']}
        pressure = c['lam'] * h * (-tr(strain) + temperature * sum(a[name] * affinity[name] for name in a))
        stress = 2 * c['nu'] * h * strain - pressure * Identity(2)

        def carried(name, flux):
            """The flux of a species that a slope and its odd partner derive from a channel's flux: ``χ (s + o J_⊥) flux``."""
            return chi[name[0]] * (c['s_' + name] * flux + c['o_' + name] * as_vector([-flux[1], flux[0]]))

        def driving(name, force):
            """The part of a channel's force from the force of a carried species: ``χ (s + o J_⊥ᵀ) force``."""
            return chi[name[0]] * (c['s_' + name] * force + c['o_' + name] * as_vector([force[1], -force[0]]))

        ratio = entropy.eta_theta(theta) / entropy.eta_thetatheta(theta)
        heat_flux = -h * c['kappa'] * (grad(theta) - ratio * grad(ln(varpi)))
        vapour_flux = -h * c['D_v'] * grad(self.q['Qv'])
        if entropy.moist:
            mobility = h * c['kappa'] / (-entropy.eta_thetatheta(theta))
            heat_flux = heat_flux + mobility * driving('v_theta', grad(entropy.eta_q('Qv', self.q['Qv'])))
        fluxes = {'v': vapour_flux + carried('v_theta', heat_flux)}
        fluxes.update({name: -h * c['D_' + name] * grad(self.q['Q' + name]) + carried(name + '_theta', heat_flux)
                       + carried(name + '_v', vapour_flux) for name in 'cr'})
        rates = {name: a[name] * pressure for name in a}
        latent = (rates['cv'] + rates['rv']) * entropy.L if entropy.moist else 0.0
        out = {'m': div(stress), 'v': div(stress) / h, 'S': (inner(stress, strain) - div(varpi * heat_flux) + latent) / varpi}
        sources = {'v': rates['cv'] + rates['rv'], 'c': -rates['cv'] - rates['cr'], 'r': rates['cr'] - rates['rv']}
        out.update({'Q' + name: sources[name] - div(fluxes[name]) for name in 'vcr'})
        out['Eta'] = entropy.eta_theta(theta) * out['S']
        if entropy.moist:
            out['Eta'] = out['Eta'] + entropy.eta_q('Qv', self.q['Qv']) * out['Qv']
        return out


def fill_smooth(model, sub, thermo_variable, topography=True):
    """Project the smooth state (and its topography) into a model's state."""
    state = SmoothState(model.mesh, model.dynamics.thermodynamics.entropy, topography)
    model.dynamics.hamiltonian.bottom_topography.interpolate(state.b)
    for name, value in state.values().items():
        if name in sub:
            sub[name].project(value, solver_parameters={'ksp_type': 'preonly', 'pc_type': 'lu'})


def fill_rough(model, sub, thermo_variable):
    """The smooth state with discontinuous random perturbations, so every facet term acts."""
    fill_smooth(model, sub, thermo_variable)
    rng = np.random.default_rng(8)
    for name, field in sub.items():
        if name in ('v', 'm', 'h', 'S', 'Eta', 'Qv', 'Qc', 'Qr'):
            data = field.dat.data
            data[...] = data + 0.02 * np.abs(data).max() * rng.uniform(-1, 1, data.shape)


def metric_term(model):
    """The model's thermoviscousmetric: a metric bracket on CF and LP, a forcing term on H1."""
    terms = getattr(model.dynamics, 'metric_brackets', None) or model.dynamics.forcing_terms
    return next(term for term in terms if term.name == THERMOVISCOUSMETRIC)


def assembled(setup, form='S', fill=fill_rough, bcs=()):
    """(rhs vector, full, full_sub, full_split) of the bracket's stage at a state."""
    full, full_sub, full_split, xhats = state_with_aux(setup, TERMS, form, fill, bcs)
    rhs = flat(assemble(setup.model.rhs(full_split, setup.t0, setup.coeff_sub, xhats, terms=TERMS)))
    return rhs, full, full_sub, full_split


def functional_derivatives(model, full_sub, form):
    """The discrete derivatives of the energy and of the entropy, as vectors of the state space."""
    dynamics = model.dynamics
    moist = dynamics.thermodynamics.moist
    if not hasattr(dynamics, 'vars'):  # H1: B_S is pointwise, and a member of the S space
        B_S = Function(full_sub['S'].function_space()).interpolate(full_sub['h'] / 2 + dynamics.hamiltonian.bottom_topography)
        latent = {'Qv': -float(dynamics.thermodynamics.latent_energy())} if moist else {}
        entropy = {'S': full_sub['dSdS'], **({'Qv': full_sub['dSdQv']} if 'dSdQv' in full_sub else {})}
        return direction(model, {'v': full_sub['F_v'], 'S': B_S, **latent}), direction(model, entropy)
    momentum = dynamics.vars.momentum
    if form == 'S':
        energy = {'S': full_sub['B_S'], **({'Qv': -float(dynamics.thermodynamics.latent_energy())} if moist else {})}
        entropy = {'S': full_sub['dSdS'], **({'Qv': full_sub['dSdQv']} if moist else {})}
    else:
        energy = {'Eta': full_sub['B_Eta'], **({'Qv': full_sub['B_Qv']} if moist else {})}
        entropy = {'Eta': 1.0}
    return direction(model, {momentum.name: full_sub[momentum.dfdx_name], **energy}), direction(model, entropy)


def assert_annihilated(rhs, vector, name, tolerance=1e-12):
    """``rhs · vector`` vanishes relative to the sum of its terms."""
    scale = float(np.sum(np.abs(rhs * vector)))
    assert scale > 0, name
    assert abs(float(rhs @ vector)) <= tolerance * scale, (name, float(rhs @ vector), scale)


# ------------------------------------------------------------------------------------------ structure
@pytest.mark.parametrize('coupled', [False, True])
@pytest.mark.parametrize('bracket, form, moist', [('lp', 'S', True), ('cf', 'S', True), ('lp', 'Eta', True), ('cf', 'Eta', True),
                                                  ('cf', 'S', False), pytest.param('lp', 'Eta', False, marks=pytest.mark.slow),
                                                  ('h1', 'S', True), pytest.param('h1', 'S', False, marks=pytest.mark.slow)])
def test_bracket_conserves_energy_and_water_and_produces_entropy(bracket, form, moist, coupled):
    """``(H, ·) = 0``, water and LP momentum to round-off; ``(S, S)`` positive by process and equal to its forms.

    coupled: with every cross effect, ten times larger than elsewhere (the dry model has none).
    """
    if coupled and not moist:
        pytest.skip('every cross effect needs water')
    check_structure(bracket, form, moist, coupled)


@pytest.mark.parametrize('bracket, form, family', [('lp', 'S', 'P-'), ('cf', 'Eta', 'P-'), ('cf', 'S', 'P+'), ('h1', 'S', 'P-'),
                                                   pytest.param('lp', 'Eta', 'P+', marks=pytest.mark.slow)])
def test_structure_on_triangles(bracket, form, family):
    """The same on the simplicial families, with every cross effect."""
    check_structure(bracket, form, True, True, family)


def check_structure(bracket, form, moist, coupled, family='Q'):
    """Energy, water, momentum and entropy production of the bracket at a rough state."""
    block = dict(COEFFICIENTS, **{name: 10 * value for name, value in COUPLINGS.items()}) if coupled else {}
    setup = build_model(parameters=parameters_for(bracket, form, moist, family=family, **block))
    model, metric = setup.model, metric_term(setup.model)
    rhs, _, full_sub, full_split = assembled(setup, form)
    energy, entropy = functional_derivatives(model, full_sub, form)
    assert_annihilated(rhs, energy, 'energy')
    if moist:
        assert_annihilated(rhs, direction(model, {'Qv': 1.0, 'Qc': 1.0, 'Qr': 1.0}), 'water')
    if bracket == 'lp':
        uniform, uniform_sub, _ = model.get_x_var('uniform')
        uniform_sub['m'].dat.data[:, 0] = 1.0
        assert_annihilated(rhs, flat(uniform), 'momentum')
    production = {name: float(assemble(form_)) for name, form_ in metric.entropy_production_forms(full_split, {}).items()}
    assert set(production) == set(metric.production_processes()) == {'shear', 'bulk', 'heat'} | ({'water'} if moist else set())
    assert min(production.values()) > 0
    assert -float(rhs @ entropy) == pytest.approx(sum(production.values()), rel=1e-10)


@pytest.mark.jax
@pytest.mark.parametrize('bracket, form', [('lp', 'S'), ('cf', 'Eta'), ('h1', 'S')])
def test_structure_with_a_learned_energy(bracket, form):
    """With a learned internal energy (random weights) the bracket reads its discrete derivatives: energy stays exact."""
    from dimswe.ml.compat import learned_components_problems
    from tests.nondimensional_helpers import randomize_weights
    problems = learned_components_problems()
    if problems:
        pytest.skip('learned components unsupported here: ' + '; '.join(map(str, problems)))
    parameters = parameters_for(bracket, form)
    parameters['model']['hamiltonian'] = 'mtswe-nn'
    parameters['neural_hamiltonian'] = {'architecture': 'residual', 'hidden': [6], 'residual_scale': 0.05}
    setup = build_model(parameters=parameters)
    assert randomize_weights(setup.model) > 0
    rhs, _, full_sub, full_split = assembled(setup, form)
    if bracket == 'h1':
        assert np.abs(full_sub['dB_S'].dat.data_ro).max() > 1e-3
    elif form == 'S':
        # the learned part is there: B_S is not the projection of h/2 + b
        analytic = full_sub['h'] / 2 + setup.model.dynamics.hamiltonian.bottom_topography
        assert float(assemble((full_sub['B_S'] - analytic) ** 2 * dx)) ** 0.5 > 1e-3
    energy, _ = functional_derivatives(setup.model, full_sub, form)
    if bracket == 'h1':
        energy = energy + direction(setup.model, {'S': full_sub['dB_S']})
    assert_annihilated(rhs, energy, 'energy')
    forms = metric_term(setup.model).entropy_production_forms(full_split, {})
    assert min(float(assemble(form_)) for form_ in forms.values()) > 0


def test_depth_and_unselected_terms_are_untouched():
    """The bracket has no tendency of h, 'model' does not include it, and it solves only the derivatives it reads."""
    setup = build_model(parameters=parameters_for('cf'))
    model = setup.model
    assert sorted(model.get_aux_var_list(terms=TERMS)) == ['B_S', 'F', 'dSdQv', 'dSdS']
    assert 'dSdS' not in model.get_aux_var_list(terms=['model'])
    rhs, *_ = assembled(setup)
    assert np.all(rhs[direction(model, {'h': 1.0}) != 0] == 0)


# ---------------------------------------------------------------------------------------------------- H1
def test_h1_needs_the_projected_mass_flux():
    """With ``h v`` in place of ``F_v = P(h v)`` the energy error is far above round-off, so the aux variable is needed."""
    setup = build_model(parameters=parameters_for('h1', nu=2e-3))
    model = setup.model
    # a rough state: for a few smooth waves on a uniform periodic mesh the errors of the cells cancel in the sum
    _, full_sub, full_split, xhats = state_with_aux(setup, TERMS, 'S', fill_rough)
    energy, _ = functional_derivatives(model, full_sub, 'S')
    errors = []
    for flux in (full_split['F_v'], full_split['h'] * full_split['v']):
        rhs = flat(assemble(model.rhs(dict(full_split, F_v=flux), setup.t0, {}, xhats, terms=TERMS)))
        errors.append(abs(float(rhs @ energy)) / float(np.sum(np.abs(rhs * energy))))
    assert errors[0] < 1e-13 and errors[1] > 1e-6, errors


def test_h1_metric_brackets_share_the_entropy_derivatives():
    """With both brackets dSdS and dSdQv exist once, each stage solves what it reads, and the tendencies do not change."""
    alone = build_model(parameters=parameters_for('h1'))
    parameters = parameters_for('h1')
    parameters['model']['metric_bracket'] = [THERMOVISCOUSMETRIC, 'threewaymetric']
    parameters['timestepping'].update(termlist=[TERMS, ['threewaymetric']], timestepper_list=['SSPRK33', 'SSPRK33'])
    both = build_model(parameters=parameters)
    names = both.model.dynamics.auxvarlist
    assert sorted(names) == ['B_h', 'F', 'F_v', 'dSdQv', 'dSdS'] and len(both.model.dynamics.auxspacelist) == 5
    assert both.model.get_aux_var_list(terms=TERMS) == ['F_v', 'dSdS', 'dSdQv']
    assert both.model.get_aux_var_list(terms=['threewaymetric']) == ['dSdS', 'dSdQv']
    np.testing.assert_allclose(assembled(both)[0], assembled(alone)[0], rtol=0, atol=1e-15)


def test_h1_solves_only_what_it_reads():
    """Conduction alone reads dSdS only, viscosity F_v and dSdS, and neutral diffusion nothing."""
    for block, names in (({'kappa': 1e-3}, ['dSdS']), ({'nu': 1e-3}, ['F_v', 'dSdS']), ({'D_c': 1e-3}, [])):
        setup = build_model(parameters=parameters_for('h1', **block))
        assert setup.model.get_aux_var_list(terms=TERMS) == names
        # F and B_h belong to the model term
        assert setup.model.dynamics.auxvarlist == ['F', 'B_h'] + names
        if names:  # (the helper solves for the aux variables, which a model without any does not have)
            assert np.abs(assembled(setup)[0]).max() > 0


# -------------------------------------------------------------------------------------- continuous limit
@pytest.mark.parametrize('coupled', [False, True])
@pytest.mark.parametrize('bracket, form', [('lp', 'S'), ('cf', 'S'), ('cf', 'Eta'), ('h1', 'S'), pytest.param('lp', 'Eta', marks=pytest.mark.slow)])
def test_tendencies_converge_to_the_strong_form(bracket, form, coupled):
    """``⟨φ, ẋ⟩`` for smooth φ, variable by variable, against the strong form at order >= 1.7.

    Both thermodynamic forms are compared with one strong form, so they are the same bracket.
    """
    check_strong_form(bracket, form, coupled, (4, 8) if bracket == 'h1' else (6, 12))


@pytest.mark.parametrize('bracket, family', [('lp', 'P-'), ('cf', 'P+'), pytest.param('cf', 'P-', marks=pytest.mark.slow),
                                             pytest.param('h1', 'P-', marks=pytest.mark.slow)])
def test_tendencies_converge_to_the_strong_form_on_triangles(bracket, family):
    """The same on the simplicial families, with every cross effect."""
    check_strong_form(bracket, 'S', True, (6, 12), family)


def check_strong_form(bracket, form, coupled, cells, family='Q'):
    """Errors of the tendencies on two meshes: small on the fine one, and of second order."""
    block = dict(COEFFICIENTS, D_c=2.0e-3, D_r=1.0e-3, **(COUPLINGS if coupled else {}))
    names = ['m' if bracket == 'lp' else 'v', form, 'Qv', 'Qc', 'Qr']
    errors = []
    for n in cells:
        setup = build_model(parameters=parameters_for(bracket, form, n=n, family=family, **block))
        model = setup.model
        rhs, *_ = assembled(setup, form, fill_smooth)
        exact = SmoothState(model.mesh, model.dynamics.thermodynamics.entropy).tendencies(block)
        x, y = (2 * pi * X for X in SpatialCoordinate(model.mesh))
        scalar = cos(x + 0.3) * sin(y - 0.4) + 0.5 * sin(2 * x + y) + 0.4 * cos(y + 0.2) + 0.3 * sin(x)
        row = []
        for name in names:
            smooth = as_vector([scalar, sin(x - 0.5) + 0.7 * cos(x + y + 0.1)]) if name in 'mv' else scalar
            test, test_sub, _ = model.get_x_var('test')
            test_sub[name].project(smooth, solver_parameters={'ksp_type': 'preonly', 'pc_type': 'lu'})
            value = float(assemble(inner(smooth, exact[name]) * dx(degree=12)))
            size = float(assemble(abs(inner(smooth, exact[name])) * dx(degree=12)))
            row.append(abs(-float(rhs @ flat(test)) - value) / size)
        errors.append(row)
    errors = np.array(errors)
    print(names, errors)
    assert np.all(errors[1] < 0.05), errors
    # the combined rate: single functionals can be accurate by cancellation on the coarse mesh
    assert np.log2(np.linalg.norm(errors[0]) / np.linalg.norm(errors[1])) > 1.7, errors


# ------------------------------------------------------------------------------------------ cross effects
@pytest.mark.parametrize('bracket, form', [('lp', 'S'), ('cf', 'Eta'), ('h1', 'S')])
def test_couplings_vanish_with_the_water_they_move(bracket, form):
    """Without cloud and rain, no cross flux or coupled rate touches them, and the vapour does not react."""
    def fill(model, sub, thermo_variable):
        """The rough state without condensate."""
        fill_rough(model, sub, thermo_variable)
        sub['Qc'].assign(0.0)
        sub['Qr'].assign(0.0)

    alone = {name: value for name, value in COUPLINGS.items() if name in ('s_v_theta', 'o_v_theta')}
    results = []
    for couplings in (alone, COUPLINGS):
        setup = build_model(parameters=parameters_for(bracket, form, **COEFFICIENTS, **couplings))
        results.append(assembled(setup, form, fill)[0])
    condensate = direction(setup.model, {'Qc': 1.0, 'Qr': 1.0}) != 0
    assert np.all(results[1][condensate] == 0)
    np.testing.assert_allclose(results[1], results[0], rtol=0, atol=1e-14 * np.abs(results[0]).max())


@pytest.mark.parametrize('bracket, form', [('lp', 'S'), ('h1', 'S')])
def test_convergence_condenses_with_a_negative_coupling(bracket, form):
    """In saturated uniform air the coupled rate is ``a_cv χ_c χ_v λ h (−∇·u)``: cloud grows where the flow converges."""
    lam, a_cv, q_c = 1e-3, -100.0, 0.2

    def fill(model, sub, thermo_variable):
        """Uniform saturated air (h = θ = 1, q_v = q_sat = 1) with cloud, in a divergent flow."""
        x, y = (2 * pi * X for X in SpatialCoordinate(model.mesh))
        model.dynamics.hamiltonian.bottom_topography.assign(0.0)
        for name, value in (('h', 1.0), ('S', 1.0), ('Qv', 1.0), ('Qc', q_c), ('Qr', 0.0)):
            sub[name].assign(value)
        sub['m' if bracket == 'lp' else 'v'].project(0.1 * as_vector([sin(x), sin(y)]))

    setup = build_model(parameters=parameters_for(bracket, form, nu=0.0, lam=lam, a_cv=a_cv))
    model = setup.model
    rhs, *_ = assembled(setup, form, fill)
    x, y = (2 * pi * X for X in SpatialCoordinate(model.mesh))
    convergence = -0.1 * 2 * pi * (cos(x) + cos(y))
    test, test_sub, _ = model.get_x_var('test')
    test_sub['Qc'].project(convergence)
    growth = -float(rhs @ flat(test))
    factors = q_c / (q_c + 0.01) * 1.0 / (1.0 + 0.01)
    expected = -a_cv * lam * factors * float(assemble(convergence ** 2 * dx(degree=8)))
    assert growth > 0 and growth == pytest.approx(expected, rel=2e-2)


@pytest.mark.parametrize('formulation, order', [('lp', 2), ('cf', 2), ('h1-lumped', 3)])
@pytest.mark.parametrize('block', [{'kappa': 1e-3, 'D_v': 1e-3, 's_v_theta': 40.0, 'o_v_theta': 30.0}, {'nu': 0.0, 'lam': 1e-3, 'a_cv': -500.0},
                                   {'nu': 1e-3, 'kappa': 2e-3, 'D_v': 1e-3, 's_v_theta': 30.0, 'a_cv': -300.0, 'a_rv': 100.0}])
def test_time_step_rule_bounds_the_coupled_operator(formulation, order, block):
    """The eigenvalues of the bracket linearized at rest are below the rule's, which is not more than three times too large."""
    from scipy.linalg import eigvals
    from dimswe.nondimensional import FlowNumbers
    from dimswe.onsager import heat_mobility, limited_bulk_coupling, limited_slopes, species_factors, vapour_mobility
    from dimswe.thermodynamics import DimsweEntropy
    from dimswe.thermoviscous import diffusive_time_step, parse_thermoviscous_config
    entropy, n, qv = DimsweEntropy(g=1.0, q0=1.0, H0=1.0, L=0.01, alpha=20.0), 4, 1.0
    config = parse_thermoviscous_config({THERMOVISCOUSMETRIC: block}, FlowNumbers(Bu=1.0, Ro=None, Fr=None, flow_length=1.0))
    mesh = PeriodicRectangleMesh(n, n, 1.0, 1.0, quadrilateral=True)
    thermal = FunctionSpace(mesh, 'CG', order) if formulation.startswith('h1') else FunctionSpace(mesh, 'DG', order - 1)
    water = FunctionSpace(mesh, 'DG', 1) if formulation.startswith('h1') else thermal
    velocity = {'lp': lambda: VectorFunctionSpace(mesh, 'DG', order - 1), 'cf': lambda: FunctionSpace(mesh, 'RTCF', order),
                'h1-lumped': lambda: VectorFunctionSpace(mesh, 'CG', order)}[formulation]()
    space = MixedFunctionSpace([velocity, thermal, water])
    continuous = frozenset(('velocity', 'thermal')) if formulation.startswith('h1') else frozenset()
    one = 1.0 + 0.0 * SpatialCoordinate(mesh)[0]
    # rest with h = θ = 1: ϖ = 1/2, T = ϖ/η_θ; cloud and rain present
    T, values = 0.5 / float(entropy.eta_theta(1.0)), config.values
    factors = species_factors({'v': qv, 'c': 1e6, 'r': 1e6}, config.coupling_scale)
    forces = ThermoviscousForces(FunctionalDerivatives(thermal=0.5 * one, species={'v': -0.01}), FacetNormal(mesh), uniform=('v', 'c', 'r'))
    bulk = limited_bulk_coupling({name: values['a_' + name] * one for name in config.couplings('a_')}, factors)
    slopes, odd_slopes = (limited_slopes({name: values[prefix + name] * one for name in config.couplings(prefix)}, factors) for prefix in ('s_', 'o_'))
    diagonal = {'theta': heat_mobility(entropy, one, 1.0, values['kappa']) if values['kappa'] else None,
                'v': vapour_mobility(entropy, one, qv, values['D_v']) if values['D_v'] else None}
    channels = forces.viscous_channels(2 * values['nu'] * T * one if values['nu'] else None, values['lam'] * T * one if values['lam'] else None, bulk)
    channels = channels + forces.transport_channels(diagonal, slopes, odd_slopes)
    test, trial = split(TestFunction(space)), split(TrialFunction(space))
    F = FunctionalDerivatives(test[0], test[1], {'v': test[2]}, continuous)
    # the linearized entropy derivatives; −R ∇u of the strain, with R = 1/T, is written as a velocity
    G = FunctionalDerivatives(-trial[0] / T, float(entropy.eta_thetatheta(1.0)) * trial[1],
                              {'v': float(entropy.eta_moist_qvqv(qv)) * trial[2]}, continuous)
    measures = bracket_measures(mesh, order)

    mass = matrix(inner(TestFunction(space), TrialFunction(space)) * (measures.dx if formulation == 'h1-lumped' else dx))
    decay = np.linalg.solve(mass, -matrix(dissipative_form(channels, F, G, measures)))
    largest = eigvals(decay).real.max()
    assert eigvals(decay).real.min() > -1e-9 * largest
    stage = {'timestepping': {'method': 'LieSplit', 'termlist': [TERMS], 'timestepper_list': ['SSPRK33']}}
    rate = diffusive_time_step(stage, config, formulation, order, 1.0 / n, 1.0, entropy).product
    print(formulation, block, largest / rate)
    assert rate / 3 < largest <= rate * (1 + 1e-9)


def test_setup_report_gives_the_full_matrices():
    """The log of a coupled model has the matrices, the reaction rates and the time-step ratio."""
    model = get_model(parameters_for('lp', **COEFFICIENTS, **COUPLINGS), EmptyLogger(), has_dynamics_statistics=False)
    report = '\n'.join(model.term_reports())
    assert 'flux of each row' in report and 'rotation-odd' in report and 'cv = -0.06' in report and 'lambda_max' in report


# --------------------------------------------------------------------------------------------- equilibria
def fill_lake(model, sub, thermo_variable):
    """A lake at rest: uniform buoyancy, humid air, ``h + b = 1`` over topography."""
    x, y = (2 * pi * X for X in SpatialCoordinate(model.mesh))
    b = model.dynamics.hamiltonian.bottom_topography.interpolate(0.1 * cos(x) * cos(y))
    sub['h'].project(1.0 - b)
    sub['S'].assign(sub['h'])
    for name, q in (('Qv', 0.6), ('Qc', 0.1), ('Qr', 0.0)):
        if name in sub:
            sub[name].dat.data[...] = q * sub['h'].dat.data_ro


def test_uniform_rest_is_an_equilibrium():
    """Uniform temperature and vapour at rest: every tendency vanishes."""
    def fill(model, sub, thermo_variable):
        """h = θ = 1, q_v = 0.6."""
        model.dynamics.hamiltonian.bottom_topography.assign(0.0)
        for name, value in (('h', 1.0), ('S', 1.0), ('Qv', 0.6), ('Qc', 0.1), ('Qr', 0.0)):
            sub[name].assign(value)

    rhs, *_ = assembled(build_model(parameters=parameters_for('lp')), fill=fill)
    assert np.abs(rhs).max() < 1e-13


def test_conduction_moves_a_lake_over_topography_and_viscosity_does_not():
    """The temperature ``ϖ/η_θ`` contains the depth, so uniform buoyancy over topography conducts heat (plan section 0)."""
    still, *_ = assembled(build_model(parameters=parameters_for('cf', nu=1e-3, D_v=1e-3)), fill=fill_lake)
    moving, *_ = assembled(build_model(parameters=parameters_for('cf', kappa=1e-3)), fill=fill_lake)
    assert np.abs(moving).max() > 1e-7
    assert np.abs(still).max() < 1e-10 * np.abs(moving).max()


# -------------------------------------------------------------------------------------------------- walls
def test_walls_keep_energy_exact():
    """CF between two walls: free slip, closed to heat. The rows of the essential condition carry no energy."""
    parameters = get_parameters('tests/tswe-cf-walls.cfg')
    parameters['model']['metric_bracket'] = THERMOVISCOUSMETRIC
    parameters[THERMOVISCOUSMETRIC] = {'nu': 2e-3, 'kappa': 1e-3}
    parameters['timestepping'].update(method='LieSplit', termlist=[['model'], TERMS], timestepper_list=['RK4', 'SSPRK33'],
                                      subcycle_list=[1, 1])
    setup = build_model(parameters=parameters)
    model = setup.model
    rhs, full, full_sub, _ = assembled(setup, bcs=model._essential_aux_bcs)
    energy, _ = functional_derivatives(model, full_sub, 'S')
    wall, wall_sub, _ = model.get_x_var('wall')
    for part in wall.subfunctions:
        part.dat.data[...] = 1.0
    for bc in model._essential_bcs:
        bc.zero(wall)
    interior = flat(wall)
    assert 0 < np.sum(interior == 0) < interior.size
    assert np.abs(energy[interior == 0]).max() < 1e-13
    assert_annihilated(rhs * interior, energy, 'energy with walls')


# ----------------------------------------------------------------------------------- stage, statistics, run
@pytest.mark.parametrize('bracket', ['lp', 'cf', 'h1'])
def test_conduction_and_diffusion_conserve_energy_in_a_stage_step(bracket):
    """In buoyancy form the energy is linear in S and Q_v, so an SSPRK33 step keeps it, and water, to round-off."""
    setup = build_model(parameters=parameters_for(bracket, kappa=1.5e-3, D_v=1e-3, D_c=1e-3))
    model = setup.model
    state, state_sub, _ = model.get_x_var('state')
    fill_smooth(model, state_sub, 'S')
    x1, x1_sub, _ = model.get_full_var('x1', split_x_and_aux=True)
    physics_integrator(setup.timestepper, THERMOVISCOUSMETRIC).take_forward_step(x1, x1_sub, [state, setup.x0[1]], setup.t0, setup.dt)
    measure, L = model.spaces.dx, float(model.dynamics.thermodynamics.latent_energy())
    varpi = state_sub['h'] / 2. + model.dynamics.hamiltonian.bottom_topography
    increments = {name: x1_sub[name] - state_sub[name] for name in ('S', 'Qv', 'Qc')}
    exchanged = float(assemble(varpi * abs(increments['S']) * measure))
    assert exchanged > 1e-7
    assert abs(float(assemble((varpi * increments['S'] - L * increments['Qv']) * measure))) < 1e-11 * exchanged
    for name in ('Qv', 'Qc'):
        moved = float(assemble(abs(increments[name]) * measure))
        assert moved > 1e-7 and abs(float(assemble(increments[name] * measure))) < 1e-11 * moved


@pytest.mark.parametrize('bracket', ['lp', 'h1'])
def test_statistics_record_the_production_by_process(bracket):
    """The statistics equal the bracket's production at the state, in total and by process."""
    setup = build_model(parameters=parameters_for(bracket))
    rhs, _, full_sub, _ = assembled(setup)
    _, entropy = functional_derivatives(setup.model, full_sub, 'S')
    model = get_model(setup.parameters, EmptyLogger(), has_dynamics_statistics=True, mesh=setup.model.mesh)
    state, state_sub, _ = model.get_x_var('state')
    for name, sub in state_sub.items():
        sub.dat.data[:] = full_sub[name].dat.data_ro
    model.dynamics.hamiltonian.bottom_topography.assign(setup.model.dynamics.hamiltonian.bottom_topography)
    model.create_statistics(state_sub, model.get_t_var(), {})
    model.compute_statistics(0, 0)
    values = {name: float(array[0]) for name, array in model.get_statistics().items() if name.startswith('entropy_production')}
    parts = [values['entropy_production_' + process] for process in ('shear', 'bulk', 'heat', 'water')]
    assert min(parts) > 0 and len(values) == 5
    assert values['entropy_production'] == pytest.approx(sum(parts), rel=1e-12)
    assert values['entropy_production'] == pytest.approx(-float(rhs @ entropy), rel=1e-8)
    assert 0 < model.get_statistics()['dSdS_min'][0] == pytest.approx(full_sub['dSdS'].dat.data_ro.min(), rel=1e-8)


@pytest.mark.parametrize('bracket, form', [('lp', 'S'), ('cf', 'Eta'), ('h1', 'S')])
@pytest.mark.parametrize('block', [{'D_c': 1e-3}, {'nu': 0.0}])
def test_statistics_without_entropy_production(bracket, form, block):
    """Only cloud diffusion, or every coefficient 0: no derivatives are read, and the recorded production is 0."""
    model = get_model(parameters_for(bracket, form, **block), EmptyLogger(), has_dynamics_statistics=True)
    state, state_sub, _ = model.get_x_var('state')
    fill_smooth(model, state_sub, form)
    model.create_statistics(state_sub, model.get_t_var(), {})
    model.compute_statistics(0, 0)
    values = {name: array[0] for name, array in model.get_statistics().items() if name.startswith('entropy_production')}
    assert values == {'entropy_production': 0.0} and 'dSdS_min' not in model.get_statistics()


@pytest.mark.parametrize('bracket', ['lp', 'h1'])
def test_flow_numbers_that_change_the_viscosity_are_rejected(bracket):
    """With Re the viscosity follows Fr, but a model's viscosity is fixed: optimizing Ro, other initial conditions and
    joint truth runs with another Ro raise. With nu they are fine."""
    from dimswe.optimize_common import ParametricInitialCondition
    from workflows.opt_helpers import check_joint_initial_conditions
    for block, fixed in (({'Re': 50.0, 'Pr': 1.0}, True), ({'nu': 1e-3}, False)):
        parameters = parameters_for(bracket, **block)
        parameters['initial-conditions'].update(Bu=13.8, Ro=0.84)
        model = build_model(parameters=parameters).model
        stronger = get_changed(parameters, Ro=0.9)
        model.get_initial_expressions(parameters, model.get_t_var())  # its own
        check_joint_initial_conditions(model, ['a', 'b'], [parameters, get_changed(parameters, ox=0.12)])
        checks = [lambda: ParametricInitialCondition(model, parameters, ['Ro']),
                  lambda: model.get_initial_expressions(stronger, model.get_t_var()),
                  lambda: check_joint_initial_conditions(model, ['a', 'b'], [parameters, stronger])]
        for check in checks:
            if fixed:
                with pytest.raises(ValueError, match='from Re'):
                    check()
            else:
                check()


@pytest.mark.parametrize('bracket, form, limited', [('lp', 'buoyancy', ['Qc', 'Qr']),
                                                    pytest.param('cf', 'entropy', 'auto', marks=pytest.mark.slow)])
def test_both_metric_brackets_run_together(bracket, form, limited):
    """Two steps of the test cfg: phase change, dissipation and the positivity limiter; water is kept, entropy grows."""
    from dimswe.optimize_common import compute_states, create_states
    from dimswe.statistics import total_entropy_density
    parameters = get_parameters(CFG)
    parameters['model'].update(poisson_bracket=bracket, thermo_variable=form)
    parameters['spatial-discretization']['positivity_limiter'] = {'densities': limited}
    setup = build_model(parameters=parameters)
    model = setup.model
    assert [term.name for term in model.dynamics.metric_brackets] == ['threewaymetric', THERMOVISCOUSMETRIC]
    fill_smooth(model, setup.x0_sub, model.dynamics.vars.entropy_name, topography=False)
    xns, xn_subs, tns = create_states(model, 2)
    compute_states(xns, xn_subs, tns, model, setup.timestepper, 2, setup.dt, setup.x0, setup.t0)
    measure = model.spaces.dx
    water = [float(assemble((sub['Qv'] + sub['Qc'] + sub['Qr']) * measure)) for sub in xn_subs]
    entropy = [float(assemble(total_entropy_density(model.dynamics.thermodynamics, sub) * measure)) for sub in xn_subs]
    assert water[-1] == pytest.approx(water[0], rel=1e-12)
    assert np.all(np.diff(entropy) > 0), entropy


def test_h1_runs_with_both_metric_brackets():
    """Two steps of the H1 cfg with every stage: hyperviscosity, water transport, both brackets, the limiter."""
    from dimswe.optimize_common import compute_states, create_states
    parameters = get_parameters('tests/mtswe-h1-threewaymetric.cfg')
    parameters['mesh'].update(nx=4, ny=4)
    parameters['model'].update(metric_bracket=[THERMOVISCOUSMETRIC, 'threewaymetric'],
                               forcing_terms=['hyperviscosity', 'dg1limiter', 'positivitylimiter'])
    parameters['spatial-discretization']['positivity_limiter'] = {'densities': 'auto'}
    parameters[THERMOVISCOUSMETRIC] = dict(COEFFICIENTS, D_c=1e-3)
    parameters['timestepping'].update(
        num_steps=2, dt=0.25 * parameters['timestepping']['dt'], subcycle_list=[1] * 6,
        termlist=[['model'], ['hyperviscosity'], ['dg1limiter'], TERMS, ['positivitylimiter'], ['threewaymetric']],
        timestepper_list=['RK4', 'Euler', 'SSPRK33', 'SSPRK33', 'Euler', 'SSPRK33'])
    setup = build_model(parameters=parameters)
    model = setup.model
    xns, xn_subs, tns = create_states(model, 2)
    compute_states(xns, xn_subs, tns, model, setup.timestepper, 2, setup.dt, setup.x0, setup.t0)
    assert np.all(np.isfinite(flat(xns[2][0])))
    assert np.abs(flat(xns[2][0]) - flat(xns[0][0])).max() > 0
    water = [float(assemble((sub['Qv'] + sub['Qc'] + sub['Qr']) * model.spaces.dx)) for sub in xn_subs]
    assert water[-1] == pytest.approx(water[0], rel=1e-12)


def test_zero_coefficients_change_nothing():
    """A block with every coefficient 0 is a stage without a tendency."""
    setup = build_model(parameters=parameters_for('lp', nu=0.0))
    assert setup.model.get_aux_var_list(terms=TERMS) == []
    rhs, *_ = assembled(setup)
    assert np.all(rhs == 0)


# ----------------------------------------------------------------------------------------------- stiffness
@pytest.mark.parametrize('formulation, order', [('lp', 2), ('cf', 2), ('h1-lumped', 3), ('h1', 3), ('h1-lumped', 2), ('h1', 2),
                                                pytest.param('lp', 3, marks=pytest.mark.slow),
                                                pytest.param('cf', 3, marks=pytest.mark.slow)])
def test_time_step_constants_are_the_largest_eigenvalues(formulation, order):
    """``λ_max Δx²`` of ν, λ, κ and D on a uniform mesh, against STIFFNESS_CONSTANTS (0.5 %).

    On H1 the velocity and the buoyancy are CG and the water is DG1, with the lumped or the consistent mass matrix.
    """
    n = 4
    mesh = PeriodicRectangleMesh(n, n, 1.0, 1.0, quadrilateral=True)
    constants = stiffness_constants(formulation.removesuffix('-lumped'), order, mesh, 1.0 / n, lumped=formulation == 'h1-lumped')
    for largest, expected in zip(constants, STIFFNESS_CONSTANTS[formulation, order]):
        assert largest == pytest.approx(expected, rel=5e-3)
        assert largest <= expected * (1 + 1e-9)


@pytest.mark.parametrize('kind, order', [('lp', 2), ('cf', 2), ('cf-bdm', 2), ('h1', 2), pytest.param('cf-bdm', 3, marks=pytest.mark.slow)])
@pytest.mark.parametrize('diagonal', ['left', 'crossed'])
def test_time_step_constants_on_triangles(kind, order, diagonal):
    """The constants bound the eigenvalues on squares cut along one or both diagonals, with the model's cell size, within 45 %."""
    n = 4
    mesh = PeriodicRectangleMesh(n, n, 1.0, 1.0, diagonal=diagonal)
    size = smallest_cell_size(mesh)
    assert size == pytest.approx(1.0 / n if diagonal == 'left' else 1.0 / (n * 2 ** 0.5))
    key = kind if kind == 'cf-bdm' else kind + '-triangle'
    for largest, bound in zip(stiffness_constants(kind, order, mesh, size), STIFFNESS_CONSTANTS[key, order]):
        assert bound / 1.45 < largest <= bound * 1.001


@pytest.mark.parametrize('bracket, family, key', [('lp', 'P-', 'lp-triangle'), ('lp', 'P+', 'lp-triangle'), ('cf', 'P-', 'cf-triangle'),
                                                  ('cf', 'P+', 'cf-bdm'), ('h1', 'P-', 'h1-triangle')])
def test_models_on_triangles_check_their_time_step(bracket, family, key):
    """The rule uses the constants of the family, at the degree of the densities' spaces, and the size of the triangles."""
    parameters = parameters_for(bracket, family=family, nu=1e-3, lam=0.0)
    metric = metric_term(get_model(parameters, EmptyLogger(), has_dynamics_statistics=False))
    assert (metric.stiffness_key, metric.degree) == (key, 2) and metric.cell_size == pytest.approx(1 / 6)
    expected = parameters['timestepping']['dt'] * STIFFNESS_CONSTANTS[key, 2][0] * 1e-3 * 36
    assert metric.time_step.product == pytest.approx(expected)


# --------------------------------------------------------------------------------------------- derivatives
def optimization(bracket, form='S', **couplings):
    """An adjoint problem of three steps of the bracket's stage with optimizable ν, κ, D_v, D_c (λ tied to ν) and couplings.

    The 'model' stage is left out: its derivatives have their own tests, and compiling them takes most of the time.
    """
    parameters = parameters_for(bracket, form, nu=2e-3, kappa=1.5e-3, D_v=1e-3, D_c=1e-3, treat_as_coeffs=True, **couplings)
    parameters['timestepping'].update(termlist=[TERMS], timestepper_list=['SSPRK33'], subcycle_list=[1])
    variable = 'Eta' if form == 'Eta' else 'S'
    return setup_problem(3, obs_steps=[1, 3], parameters=parameters,
                         prepare=lambda setup: fill_smooth(setup.model, setup.x0_sub, variable))


@pytest.mark.parametrize('bracket, form', [('lp', 'S'), ('h1', 'S')])
def test_gradient_in_the_coefficients(bracket, form):
    """Taylor test of the gradient in [nu, kappa, D_v, D_c] with the model's own scales."""
    setup = optimization(bracket, form)
    assert setup.model.get_coeff_list() == ['nu', 'kappa', 'D_v', 'D_c']
    x, scale = 1.2 * flat(setup.coeff), setup.model.get_coeff_scaling_factors()
    np.testing.assert_allclose(x / scale, 1.2)
    vector = np.random.default_rng(3).standard_normal(x.size)

    def run_test():
        """Remainders and rates of the first-order Taylor expansion."""
        make_problem = lambda: setup.optimizer.reduced_problem(x, opt_type='coeffs', scaling_factors=scale)
        return reduced_taylor_test(make_problem, vector, eps_list=list(5e-2 * 0.5 ** np.arange(6)))

    _, remainders, rates = assert_repeatable(run_test)
    print(remainders, rates)
    assert_taylor_convergence(rates)


def test_gradient_in_a_single_coefficient():
    """The viscosity alone, whose jump terms are facet integrals (Firedrake 2026.10 cannot assemble them over a mixed space of one Real component)."""
    parameters = parameters_for('lp', nu=2e-3, treat_as_coeffs=True)
    parameters['timestepping'].update(termlist=[TERMS], timestepper_list=['SSPRK22'], subcycle_list=[1])
    setup = setup_problem(2, parameters=parameters, prepare=lambda setup: fill_smooth(setup.model, setup.x0_sub, 'S'))
    assert setup.model.get_coeff_list() == ['nu']
    x = 1.2 * flat(setup.coeff)
    problem = lambda: setup.optimizer.reduced_problem(x, opt_type='coeffs', scaling_factors=setup.model.get_coeff_scaling_factors())
    _, remainders, rates = reduced_taylor_test(problem, np.array([1.0]), eps_list=list(5e-2 * 0.5 ** np.arange(5)))
    print(remainders, rates)
    assert_taylor_convergence(rates)


@pytest.mark.slow
@pytest.mark.parametrize('bracket, form', [('lp', 'S'), ('h1', 'S'), ('cf', 'Eta')])
def test_gradient_in_the_couplings(bracket, form):
    """Taylor tests in one coupling of each kind, of any sign, and in the diagonal coefficients with the couplings on.

    Two directions: in a mixture the second-order terms can nearly cancel, and the rates are then above 2.
    """
    couplings = {'s_v_theta': 2.0, 's_c_v': -0.5, 'o_c_theta': 0.8, 'a_cv': -60.0}
    setup = optimization(bracket, form, **couplings)
    assert setup.model.get_coeff_list() == ['nu', 'kappa', 'D_v', 'D_c'] + list(couplings)
    x, scale = 1.2 * flat(setup.coeff), setup.model.get_coeff_scaling_factors()
    np.testing.assert_allclose(np.abs(x) / scale, 1.2)
    problem = lambda: setup.optimizer.reduced_problem(x, opt_type='coeffs', scaling_factors=scale)
    for vector in ([0.0] * 4 + [1.0, -0.7, 0.8, 0.6], list(np.random.default_rng(3).standard_normal(4)) + [0.0] * 4):
        _, remainders, rates = reduced_taylor_test(problem, np.array(vector), eps_list=list(5e-2 * 0.5 ** np.arange(6)))
        print(remainders, rates)
        assert_taylor_convergence(rates)


def test_gradient_without_auxiliary_variables():
    """Neutral diffusion alone on H1: its stage reads no aux variables, which the adjoint must handle."""
    parameters = parameters_for('h1', D_c=1e-3, D_r=5e-4, treat_as_coeffs=True)
    parameters['timestepping'].update(termlist=[TERMS], timestepper_list=['SSPRK33'], subcycle_list=[1])
    setup = setup_problem(3, obs_steps=[1, 3], parameters=parameters, prepare=lambda setup: fill_smooth(setup.model, setup.x0_sub, 'S'))
    assert setup.model.get_aux_var_list(terms=TERMS) == [] and setup.model.get_coeff_list() == ['D_c', 'D_r']
    x, scale = 1.2 * flat(setup.coeff), setup.model.get_coeff_scaling_factors()
    problem = lambda: setup.optimizer.reduced_problem(x, opt_type='coeffs', scaling_factors=scale)
    _, _, rates = reduced_taylor_test(problem, np.array([1.0, -0.7]), eps_list=list(5e-2 * 0.5 ** np.arange(5)))
    assert_taylor_convergence(rates)


@pytest.mark.slow
def test_hessian_vector_product_in_the_coefficients():
    """The second-order adjoint through the bracket's stage, against gradient differences."""
    setup = optimization('lp')
    x = 1.2 * flat(setup.coeff)
    vector = x * np.random.default_rng(4).standard_normal(x.size)
    make = lambda: setup.optimizer.reduced_problem(x, opt_type='coeffs', scaling_factors=np.ones(x.size))
    _, remainders, rates, change = assert_repeatable(
        lambda: hessian_taylor_test(make().full_jac, setup.optimizer.full_hessp('coeffs'), x, vector,
                                    eps_list=list(5e-2 * 0.5 ** np.arange(5))))
    print(remainders, rates)
    assert_taylor_convergence(rates, remainders=remainders, change=change)


# -------------------------------------------------------------------------------------------- configuration
@pytest.mark.parametrize('value, names', [('none', ()), (None, ()), ('threewaymetric', ('threewaymetric',)),
                                          ([THERMOVISCOUSMETRIC, 'threewaymetric'], (THERMOVISCOUSMETRIC, 'threewaymetric'))])
def test_metric_bracket_names(value, names):
    """One name, a list, or none."""
    assert metric_bracket_names({'model': {'metric_bracket': value}}) == names


@pytest.mark.parametrize('value, message', [('viscosity', 'viscosity'), (['threewaymetric'] * 2, 'twice')])
def test_bad_metric_bracket_names(value, message):
    """Unknown and repeated names."""
    with pytest.raises(ValueError, match=message):
        metric_bracket_names({'model': {'metric_bracket': value}})


def get_changed(parameters, **values):
    """A copy of a parameter dict with other initial-condition entries."""
    changed = copy.deepcopy(parameters)
    changed['initial-conditions'].update(values)
    return changed


def _change(parameters, change):
    """Apply {dotted name: value} to a parameter dict."""
    for name, value in change.items():
        section, key = name.split('.')
        parameters[section][key] = value
    return parameters


@pytest.mark.parametrize('change, message', [
    ({'timestepping.termlist': [['model'], ['model']]}, 'no entry of timestepping.termlist'),
    ({'spatial-discretization.order': 1}, 'order >= 2'),
    ({'thermoviscousmetric.s_r_c': 0.1}, 'no effect'),
    ({'model.hamiltonian': 'tswe'}, 'moist model'),
])
def test_unsupported_models_are_rejected(change, message):
    """Every model the bracket does not support is an error with the reason."""
    with pytest.raises(ValueError, match=message):
        get_model(_change(parameters_for('lp'), change), EmptyLogger(), has_dynamics_statistics=False)


def test_time_step_beyond_the_limit_warns():
    """ν = 0.05 on 6 × 6 cells with dt = 5e-3: the warning names the substeps, and they are enough."""
    parameters = parameters_for('lp', nu=0.05)
    with pytest.warns(UserWarning, match='use at least 2 substeps'):
        model = get_model(parameters, EmptyLogger(), has_dynamics_statistics=False)
    assert model.dynamics.metric_brackets[0].time_step.ratio > 1
    report = '\n'.join(model.term_reports())
    assert 'nu = 0.05' in report and 'lambda_max' in report and 'Re = ' in report
