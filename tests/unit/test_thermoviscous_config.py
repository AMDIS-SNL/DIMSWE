"""Tests of the ``thermoviscousmetric`` block and of the transport numbers Re, Pr and Sc (pure Python)."""
import math

import numpy as np
import pytest

from dimswe.nondimensional import FlowNumbers, read_transport_numbers, transport_report
from dimswe.onsager import transport_matrix
from dimswe.thermodynamics import DimsweEntropy, IdealGasEntropy
from dimswe.thermoviscous import (SMOOTH_STRAIN, STIFFNESS_CONSTANTS, THERMOVISCOUS_COEFFS, bulk_stiffness, check_thermoviscous_setup, coupling_report,
                                  diffusive_time_step, eddy_viscosity, lie_split_stage, parse_thermoviscous_config, rule_degree,
                                  transport_stiffness, warn_if_unstable, water_limiter_advice)

FLOW = FlowNumbers(Bu=13.8, Ro=0.84, Fr=0.226, flow_length=0.075)
REST = FlowNumbers(Bu=31.1, Ro=None, Fr=None, flow_length=0.05)


def parse(flow=FLOW, **block):
    """parse_thermoviscous_config on a block given as keywords."""
    return parse_thermoviscous_config({'thermoviscousmetric': block}, flow)


# ------------------------------------------------------------------------------ transport numbers
def test_numbers_and_coefficients_describe_the_same_run():
    by_number = read_transport_numbers({'Re': 1000, 'Pr': 0.5, 'Sc': '2'}, FLOW)
    nu = 0.226 * 0.075 / 1000
    assert by_number == pytest.approx({'nu': nu, 'kappa': 2 * nu, 'D_v': nu / 2}, rel=1e-14)
    assert read_transport_numbers(by_number, FLOW) == by_number
    assert read_transport_numbers({'nu': nu, 'Pr': 0.5, 'D_v': 0.0}, REST) == pytest.approx({'nu': nu, 'kappa': 2 * nu, 'D_v': 0.0})
    assert read_transport_numbers({}, FLOW) == {'nu': 0.0, 'kappa': 0.0, 'D_v': 0.0}


@pytest.mark.parametrize('section, flow, message', [
    ({'Re': 10, 'nu': 1e-3}, FLOW, 'not both'), ({'nu': 1e-3, 'Pr': 1, 'kappa': 1e-3}, FLOW, 'not both'),
    ({'Re': 10}, REST, 'velocity scale'), ({'Pr': 1}, FLOW, 'viscosity'), ({'nu': 0, 'Sc': 1}, FLOW, 'viscosity'),
    ({'Re': 0}, FLOW, 'positive'), ({'Re': math.inf}, FLOW, 'finite'), ({'nu': -1}, FLOW, '>= 0'), ({'nu': 'thick'}, FLOW, 'number'),
])
def test_inconsistent_numbers_are_rejected(section, flow, message):
    with pytest.raises(ValueError, match=message):
        read_transport_numbers(section, flow)


def test_report_recovers_the_numbers():
    text = '\n'.join(transport_report(FLOW, read_transport_numbers({'Re': 1000, 'Pr': 0.5}, FLOW), cell_size=0.02))
    assert 'Re = 1000' in text and 'Pr = 0.5' in text and 'grid Re = 266.7' in text and 'Ek = ' in text and 'Sc' not in text
    assert len(transport_report(REST, {'nu': 0.0, 'kappa': 0.0, 'D_v': 0.0})) == 1


# ------------------------------------------------------------------------------------- the block
def test_defaults_switch_everything_off():
    config = parse()
    assert set(config.values) == set(THERMOVISCOUS_COEFFS) and not any(config.values.values())
    assert not config.dissipates and config.coeffs == () and config.penalty == 1.0


def test_bulk_viscosity_is_tied_to_the_shear_viscosity():
    tied = parse(nu=1e-4)
    assert tied.bulk_tied and tied.values['lam'] == 2e-4 and tied.active('lam')
    free = parse(nu=1e-4, lam=0.0)
    assert not free.bulk_tied and free.values['lam'] == 0 and not free.active('lam')


def test_empty_coeffs_select_the_nonzero_entries():
    config = parse(nu=1e-4, kappa=1e-5, s_v_theta=0.3, treat_as_coeffs=True)
    assert config.coeffs == ('nu', 'kappa', 's_v_theta') and config.bulk_tied
    lower, upper = config.bounds()
    np.testing.assert_array_equal(lower, [0, 0, -np.inf])
    assert np.all(np.isinf(upper))


def test_listed_coeffs_may_start_at_zero_and_untie_the_bulk_viscosity():
    config = parse(nu=1e-4, treat_as_coeffs=True, coeffs=['a_cv', 'lam', 'D_v', 's_c_v'])
    assert config.coeffs == ('lam', 'D_v', 's_c_v', 'a_cv')
    assert not config.bulk_tied and config.values['lam'] == 2e-4
    assert parse(nu=1e-4, coeffs=['nu']).coeffs == ()  # treat_as_coeffs is the switch


@pytest.mark.parametrize('block, message', [
    ({'viscosity': 1.0}, 'unknown'), ({'s_theta_v': 1.0}, 'unknown'), ({'s_r_c': 1.0}, 'no effect'), ({'o_r_c': 1.0}, 'no effect'),
    ({'a_vc': 1.0, 'nu': 1.0}, 'unknown'), ({'s_v_theta': 'large', 'kappa': 1.0}, 'must be a number'),
    ({'nu': -1e-4}, '>= 0'), ({'D_c': -1e-4}, '>= 0'), ({'lam': -1e-4}, '>= 0'), ({'D_r': math.nan}, 'finite'),
    ({'penalty': 0.5}, 'penalty'), ({'coupling_scale': 0}, 'positive'), ({'treat_as_coeffs': 'yes'}, 'true or false'),
    ({'treat_as_coeffs': True}, 'every coefficient is 0'), ({'treat_as_coeffs': True, 'coeffs': ['s_r_c']}, 'may contain'),
    ({'treat_as_coeffs': True, 'coeffs': ['s_v_theta']}, 'kappa = 0'), ({'networks': {'transport': {}, 'x': {'mode': 1}}}, 'unknown entries'),
])
def test_bad_blocks_are_rejected(block, message):
    with pytest.raises(ValueError, match=message):
        parse(**block)


@pytest.mark.parametrize('block, carrier', [({'s_v_theta': 0.1}, 'kappa'), ({'s_c_v': 0.1, 'kappa': 1e-4}, 'D_v'),
                                            ({'a_cv': 1.0, 'kappa': 1e-4}, 'lam'), ({'o_r_theta': 0.1, 'nu': 1e-4}, 'kappa'),
                                            ({'a_cv': 1.0, 'nu': 1e-4, 'lam': 0}, 'lam')])
def test_couplings_without_their_channel_are_off_with_a_warning(block, carrier):
    """An optimization may end with kappa = 0 and a slope: its result must run. Optimizing such a slope is an error."""
    with pytest.warns(UserWarning, match='no effect while ' + carrier + ' = 0'):
        config = parse(**block)
    assert not config.coupled and not config.reads_vapour
    name = next(iter(block))
    with pytest.raises(ValueError, match='no effect while ' + carrier + ' = 0'):
        parse(**block, treat_as_coeffs=True, coeffs=[name])
    assert parse(**block, treat_as_coeffs=True, coeffs=[name, carrier]).coupled


def test_the_couplings_that_act_and_what_they_read():
    config = parse(kappa=1e-4, s_c_theta=1.0, o_r_theta=2.0, s_c_v=0.0)
    assert config.couplings('s_') == ('c_theta',) and config.couplings('o_') == ('r_theta',) and config.couplings('a_') == ()
    assert config.coupled and not config.reads_vapour
    assert parse(kappa=1e-4, o_v_theta=1.0).reads_vapour and parse(nu=1e-4, a_rv=1.0).reads_vapour
    assert not parse(nu=1e-4, a_cr=1.0).reads_vapour  # its affinity is 0


# ----------------------------------------------------------------------------------- learned coefficients
def network(**entries):
    """A ``networks`` entry with the given settings of the transport network."""
    return {'transport': entries}


def test_the_network_learns_the_coefficients_that_are_on():
    assert parse(nu=1e-4).network is None
    config = parse(nu=1e-4, D_v=1e-4, kappa=1e-4, s_v_theta=-0.5, networks=network(hidden=[4]))
    assert config.network.outputs == ('nu', 'kappa', 'D_v', 's_v_theta') and config.bulk_tied
    assert config.network.hidden == (4,) and config.network.mode == 'residual' and not config.network.strain_features


def test_listed_outputs_may_switch_couplings_on_and_untie_the_bulk_viscosity():
    config = parse(nu=1e-4, kappa=1e-4, networks=network(outputs=['s_c_theta', 'lam']))
    assert config.network.outputs == ('lam', 's_c_theta') and not config.bulk_tied
    assert config.couplings('s_') == ('c_theta',) and config.coeffs == ()


@pytest.mark.parametrize('block, message', [
    ({'nu': 1e-4, 'networks': network(outputs=['kappa'])}, 'multiplies kappa'), ({'networks': network()}, 'nothing to learn'),
    ({'nu': 1e-4, 'networks': network(outputs=['s_v_theta'])}, 'kappa = 0'), ({'nu': 1e-4, 'networks': network(outputs='nu')}, 'must be a list'),
    ({'nu': 1e-4, 'networks': network(outputs=['viscosity'])}, 'may contain'), ({'nu': 1e-4, 'networks': network(mode='direct')}, 'residual or rates'),
    ({'nu': 1e-4, 'networks': network(width=8)}, 'unknown'), ({'nu': 1e-4, 'networks': network(strain_features='yes')}, 'true or false'),
    ({'kappa': 1e-4, 'networks': network(strain_features=True)}, 'need viscosity'),
    ({'nu': 1e-4, 'networks': {'transport': True}}, 'must be a mapping'), ({'nu': 1e-4, 'networks': network(max_factor=1)}, 'must be > 1'),
    ({'nu': 1e-4, 'networks': network(max_factor='x')}, 'networks.transport.max_factor must be a number'),
])
def test_bad_network_entries_are_rejected(block, message):
    with pytest.raises(ValueError, match=message):
        parse(**block)


# ------------------------------------------------------------------------------------------- eddy viscosity
def test_the_eddy_viscosity_is_smagorinskys_away_from_rest():
    assert eddy_viscosity(0.2, 0.01, 4.0) == pytest.approx(0.2 ** 2 * 0.01 * 2.0, rel=1e-3)
    assert eddy_viscosity(0.2, 0.01, 0.0) == 0.0
    small = 1e-3 * SMOOTH_STRAIN
    assert eddy_viscosity(1.0, 1.0, small ** 2) == pytest.approx(small ** 2 / (2 * SMOOTH_STRAIN), rel=1e-6)


def test_the_eddy_viscosity_switches_on_what_it_feeds():
    config = parse(C_s=0.2)
    assert config.eddy and [name for name in THERMOVISCOUS_COEFFS if config.active(name)] == ['nu', 'lam', 'C_s']
    assert parse(C_s=0.2, lam=0.0).active('lam') is False
    config = parse(C_s=0.2, Pr_t=1.0, Sc_t=0.7, s_v_theta=0.5)
    assert all(config.active(name) for name in ('kappa', 'D_v', 'D_c', 'D_r')) and config.couplings('s_') == ('v_theta',)
    assert config.dissipates and config.reads_vapour
    assert not parse(nu=1e-4).eddy and parse(nu=1e-4).values['C_s'] == 0.0


def test_the_constants_of_the_eddy_viscosity_are_coefficients():
    config = parse(nu=1e-4, C_s=0.2, Pr_t=1.0, treat_as_coeffs=True)
    assert config.coeffs == ('nu', 'C_s', 'Pr_t')
    lower, upper = config.bounds()
    assert list(lower) == [0.0, 0.0, 0.05] and np.all(np.isinf(upper))
    with pytest.warns(UserWarning, match='gradient is 0'):
        parse(nu=1e-4, treat_as_coeffs=True, coeffs=['C_s'])
    with pytest.warns(UserWarning, match='Pr_t has no effect while C_s = 0'):
        parse(nu=1e-4, Pr_t=1.0)


@pytest.mark.parametrize('block, message', [
    ({'C_s': -0.1}, 'C_s must be >= 0'), ({'C_s': 0.1, 'Pr_t': 0.0}, 'Pr_t must be positive'), ({'C_s': 0.1, 'Sc_t': -1}, 'Sc_t must be positive'),
    ({'C_s': 0.1, 'treat_as_coeffs': True, 'coeffs': ['Sc_t']}, 'without a value to start from'), ({'C_s': 'strong'}, 'must be a number'),
    ({'nu': 1e-4, 'networks': network(outputs=['C_s'])}, 'multiplies C_s'),
])
def test_bad_eddy_constants_are_rejected(block, message):
    with pytest.raises(ValueError, match=message):
        parse(**block)


def test_a_constant_eddy_viscosity_adds_to_every_coefficient_it_feeds():
    config = parse(nu=1e-3, kappa=2e-3, C_s=0.2, Pr_t=0.5, Sc_t=2.0).with_eddy_viscosity(1e-3)
    assert {name: config.values[name] for name in ('nu', 'lam', 'kappa', 'D_v', 'D_c', 'D_r')} == pytest.approx(
        {'nu': 2e-3, 'lam': 4e-3, 'kappa': 4e-3, 'D_v': 5e-4, 'D_c': 5e-4, 'D_r': 5e-4})
    fixed = parse(nu=1e-3, lam=1e-3, C_s=0.2).with_eddy_viscosity(1e-3).values
    assert fixed['lam'] == 1e-3 and fixed['kappa'] == 0.0


def test_walls_are_free_slip_unless_asked():
    assert not parse(nu=1e-4).no_slip and not parse(nu=1e-4, walls='free-slip').no_slip and parse(nu=1e-4, walls='no-slip').no_slip
    with pytest.raises(ValueError, match='walls must be one of'):
        parse(nu=1e-4, walls='sticky')
    with pytest.warns(UserWarning, match='no effect without shear viscosity'):
        parse(kappa=1e-4, walls='no-slip')
    for formulation, larger in (('h1-lumped', True), ('cf', False)):  # the walls' penalty limits the step on H1
        free, no_slip = (diffusive_time_step(stepping(), parse(nu=1e-3, walls=walls), formulation, 2, 0.1, 0.01).product for walls in ('free-slip', 'no-slip'))
        assert (no_slip > free) == larger and no_slip >= free
    check_thermoviscous_setup(parse(C_s=0.1, walls='no-slip'), **{**SETUP, 'formulation': 'cf'}, walls=True)


SETUP = dict(moist=True, dim=2, rotation=True, formulation='lp', order=2)


@pytest.mark.parametrize('block, change, message', [
    ({'nu': 1e-4, 'D_v': 1e-4}, {'moist': False}, 'moist model'), ({'D_c': 1e-4}, {'moist': False}, 'moist model'),
    ({'C_s': 0.1, 'Sc_t': 1.0}, {'moist': False}, 'moist model'), ({'kappa': 1e-4, 'o_v_theta': 0.1}, {'dim': 1}, 'two-dimensional'),
    ({'kappa': 1e-4, 'o_v_theta': 0.1}, {'rotation': False}, 'Coriolis'),
    ({'nu': 1e-4, 'walls': 'no-slip'}, {'formulation': 'cf'}, 'needs walls'), ({'nu': 1e-4, 'walls': 'no-slip'}, {'dim': 1, 'walls': True}, 'needs walls'),
    ({'nu': 1e-4}, {'order': 1}, 'order >= 2'), ({'nu': 1e-4}, {'order': 1, 'formulation': 'cf'}, 'order >= 2'),
    ({'nu': 1e-4}, {'family': 'S'}, 'families Q, P- and P[+]'),
    ({'nu': 1e-4}, {'family': 'P-', 'order': 1}, 'order >= 2'), ({'nu': 1e-4}, {'family': 'P+', 'order': 2}, 'order >= 3'),
])
def test_setup_errors(block, change, message):
    config = parse(**block)
    with pytest.raises(ValueError, match=message):
        check_thermoviscous_setup(config, **{**SETUP, **change})


def test_admissible_setups_pass():
    everything = parse(nu=1e-4, kappa=1e-4, D_v=1e-4, D_c=1e-5, s_v_theta=0.1, s_r_v=-3.0, o_c_theta=1.0, a_cv=-10.0, a_cr=1.0)
    check_thermoviscous_setup(everything, **SETUP)
    check_thermoviscous_setup(parse(nu=1e-4, kappa=1e-4), moist=False, dim=1, rotation=False, formulation='h1', order=1)
    check_thermoviscous_setup(everything, **{**SETUP, 'family': 'P-'})
    check_thermoviscous_setup(parse(nu=1e-4, networks=network()), **{**SETUP, 'family': 'P-'})
    check_thermoviscous_setup(everything, **{**SETUP, 'family': 'P+', 'order': 3})
    assert [rule_degree(*case) for case in (('cf', 3, 'Q'), ('cf', 3, 'P-'), ('cf', 3, 'P+'), ('h1', 3, 'P+'))] == [3, 3, 2, 3]


# --------------------------------------------------------------------------------- the time-step rule
def stepping(method='SSPRK33', substeps=2):
    """A LieSplit cfg whose second entry advances the bracket."""
    return {'timestepping': {'method': 'LieSplit', 'termlist': [['model'], ['thermoviscousmetric'], 'positivitylimiter'],
                             'timestepper_list': ['SSPKG64', method, 'Euler'], 'subcycle_list': [1, substeps, 1]}}


def test_the_stage_that_advances_a_term_is_found():
    assert lie_split_stage(stepping(), 'thermoviscousmetric') == ('SSPRK33', 2)
    assert lie_split_stage(stepping(), 'positivitylimiter') == ('Euler', 1)
    assert lie_split_stage(stepping(), 'threewaymetric') is None
    assert lie_split_stage({'timestepping': {'method': 'RK4'}}, 'thermoviscousmetric') is None
    every_term = {'timestepping': {'method': 'LieSplit', 'termlist': ['all'], 'timestepper_list': ['RK4']}}
    assert lie_split_stage(every_term, 'thermoviscousmetric') == ('RK4', 1)


def test_diffusive_time_step_takes_the_fastest_process():
    shear, bulk, heat, _ = STIFFNESS_CONSTANTS['lp', 2]
    config = parse(nu=1e-3, kappa=1e-3)
    step = diffusive_time_step(stepping(), config, 'lp', 2, cell_size=0.1, dt=0.01)
    assert step.product == pytest.approx(0.005 * (shear + 2 * bulk) * 1e-3 / 0.01)
    assert step.limit == pytest.approx(2.5127, rel=1e-3) and step.needed_substeps == 1
    conducting = diffusive_time_step(stepping(), parse(nu=1e-3, kappa=1e-2, penalty=2.0), 'lp', 2, 0.1, 0.01)
    assert conducting.product == pytest.approx(0.005 * 2 * heat * 1e-2 / 0.01)
    # on H1 conduction and water diffusion have different constants, and lumping the mass matters
    lumped, consistent = (diffusive_time_step(stepping(), parse(kappa=1e-3, D_v=1e-3), key, 3, 0.1, 0.01) for key in ('h1-lumped', 'h1'))
    assert lumped.product == pytest.approx(0.005 * 264 * 1e-3 / 0.01) and consistent.product == pytest.approx(0.005 * 791 * 1e-3 / 0.01)
    conducting = diffusive_time_step(stepping(), parse(kappa=1e-3), 'h1-lumped', 3, 0.1, 0.01)
    assert conducting.product == pytest.approx(0.005 * 149 * 1e-3 / 0.01)
    large = diffusive_time_step(stepping(), config, 'lp', 2, cell_size=0.1, dt=0.4)
    assert large.ratio > 1 and diffusive_time_step(stepping(substeps=large.needed_substeps), config, 'lp', 2, 0.1, 0.4).ratio <= 1
    with pytest.warns(UserWarning, match='use at least ' + str(large.needed_substeps)):
        warn_if_unstable(large)


def test_the_log_names_the_limiter_that_diffusing_water_needs():
    def advice(method, after, entropy_form, substeps=1, **block):
        """The advice for a stage with this method, followed by these terms."""
        terms = [['model'], ['thermoviscousmetric']] + [[term] for term in after]
        stage = {'method': 'LieSplit', 'termlist': terms, 'timestepper_list': ['SSPKG64', method] + ['Euler'] * len(after),
                 'subcycle_list': [1, substeps] + [1] * len(after)}
        return ' '.join(water_limiter_advice({'timestepping': stage}, parse(**block), entropy_form))

    both = ['ratiolimiter', 'positivitylimiter']
    assert '[ratiolimiter], [positivitylimiter]' in advice('Euler', [], True, D_v=1e-4, D_c=1e-4)
    assert '[ratiolimiter]' in advice('Euler', ['positivitylimiter'], True, D_v=1e-4)
    assert '[positivitylimiter]' in advice('Euler', ['ratiolimiter'], False, D_v=1e-4)
    assert 'one Euler step' in advice('SSPRK33', both, True, D_v=1e-4) and 'one Euler step' in advice('Euler', both, True, 2, D_v=1e-4)
    assert advice('Euler', both, True, D_v=1e-4, D_c=1e-4) == '' and advice('SSPRK33', [], True, nu=1e-4) == ''
    # water that diffuses only with the eddy viscosity counts as well
    assert '[ratiolimiter], [positivitylimiter]' in advice('Euler', [], True, C_s=0.1, Sc_t=0.7) and advice('Euler', [], True, C_s=0.1) == ''


# ------------------------------------------------------------------------- cross effects in the time step and the report
ENTROPIES = [DimsweEntropy(g=1.0, q0=1.0, H0=1.0, L=0.01, alpha=20.0), IdealGasEntropy(c=1.0, R_v=0.01, q_star=0.05, L=0.01)]


def test_stiffness_without_cross_effects_is_the_largest_diffusivity():
    config = parse(nu=1e-3, kappa=2e-3, D_v=1e-3)
    for entropy in ENTROPIES:
        assert transport_stiffness(config, entropy, 100.0, 300.0) == pytest.approx(0.3)
        assert bulk_stiffness(config, entropy, 50.0, 0.1) == pytest.approx(0.1)


@pytest.mark.parametrize('entropy', ENTROPIES)
def test_slopes_raise_the_stiffness_to_that_of_the_full_matrix(entropy):
    """Against the eigenvalues of ``𝔻 = (K + iK') diag(−η_θθ, −η_vv)``, with one constant for both processes."""
    config = parse(kappa=1e-3, D_v=2e-3, s_v_theta=30.0, o_v_theta=-20.0, s_c_v=50.0)
    largest = []
    for qv in np.linspace(0.05, 1.2, 24):
        curvature = [-entropy.eta_thetatheta(1.0), -float(entropy.eta_moist_qvqv(qv))]
        factor = qv / (qv + 0.01)
        K, K_odd = transport_matrix({'theta': 1e-3 / curvature[0], 'v': 2e-3 / curvature[1]}, {'v_theta': 30.0 * factor},
                                    {'v_theta': -20.0 * factor})
        largest.append(np.linalg.eigvals((K + 1j * K_odd)[:2, :2] * curvature).real.max())
    assert transport_stiffness(config, entropy, 120.0, 120.0) == pytest.approx(120.0 * max(largest), rel=1e-10)
    assert max(largest) > 2.1e-3
    step = diffusive_time_step(stepping(), config, 'lp', 2, 0.1, 0.01, entropy)
    assert step.product == pytest.approx(0.005 * 120.0 * max(largest) / 0.01, rel=1e-10)


@pytest.mark.parametrize('entropy', ENTROPIES)
def test_coupled_reactions_raise_the_stiffness(entropy):
    plain, coupled = parse(nu=0.0, lam=1e-3), parse(nu=0.0, lam=1e-3, a_cv=-200.0)
    stiffness = [bulk_stiffness(config, entropy, 72.0, 0.02) for config in (plain, coupled)]
    assert stiffness[0] == pytest.approx(0.072) and stiffness[1] > stiffness[0]
    assert bulk_stiffness(parse(nu=0.0, lam=1e-3, a_cr=-200.0), entropy, 72.0, 0.02) == stiffness[0]  # c → r has no affinity


def test_the_report_gives_the_full_matrices():
    entropy = ENTROPIES[0]
    lines = coupling_report(parse(nu=1e-3, kappa=1e-3, D_v=2e-3, s_v_theta=0.5, o_c_v=2.0, a_cv=-100.0), entropy)
    assert len(lines) == 3 and 'rotation-odd' in lines[1] and 'cv = -0.2' in lines[2]
    # J_v = s J_θ − h D_v ∇q_v: the first entry of the vapour row is the slope times kappa
    assert 'v: 0.0005, ' in lines[0] and 'theta: 0.001, ' in lines[0]
    assert coupling_report(parse(nu=1e-3, kappa=1e-3), entropy) == []


def test_a_network_that_could_exceed_the_time_step_warns():
    step = diffusive_time_step(stepping(substeps=1), parse(nu=1e-3), 'lp', 2, 0.1, 0.02)
    assert 0.2 < step.ratio < 0.3
    warn_if_unstable(step)
    warn_if_unstable(step, 3.0)
    with pytest.warns(UserWarning, match='max_factor <= 3.8 or at least 3 substeps'):
        warn_if_unstable(step, 10.0)
    with pytest.warns(UserWarning, match='max_factor <= 1.9 or at least 26 substeps'):  # a learned C_s enters squared
        warn_if_unstable(step, 10.0, 2)
    assert parse(C_s=0.1, networks=network()).network.power == 2 and parse(nu=1e-4, networks=network()).network.power == 1


@pytest.mark.parametrize('parameters, order, dt', [(stepping('Implicit'), 2, 0.1), (stepping(), 5, 0.1), (stepping(), 2, None),
                                                   ({'timestepping': {'method': 'LieSplit', 'termlist': []}}, 2, 0.1)])
def test_unknown_cases_are_not_checked(parameters, order, dt):
    assert diffusive_time_step(parameters, parse(nu=1e-3), 'cf', order, 0.1, dt) is None


# ------------------------------------------------------------------------- numbers relative to other parameters
@pytest.mark.parametrize('relative, message', [({'Pr': 1}, 'Pr cannot give kappa'), ({'Sc': 2}, 'Sc cannot give D_v'),
                                               ({'Pr': 1, 'Sc': 2}, 'Pr and Sc cannot give kappa and D_v')])
def test_an_optimized_viscosity_excludes_numbers_relative_to_it(relative, message):
    """Training would keep kappa and D_v, but the cfg with the optimal nu would derive new ones."""
    for coeffs in (['nu'], []):  # listed, or selected because it is nonzero
        with pytest.raises(ValueError, match=message):
            parse(nu=1e-4, treat_as_coeffs=True, coeffs=coeffs, **relative)
    # without an optimized nu they are fine, and so are the values the message gives
    assert parse(nu=1e-4, **relative).values['nu'] == 1e-4
    values = parse(nu=1e-4, **relative).values
    assert parse(nu=1e-4, kappa=values['kappa'], D_v=values['D_v'], treat_as_coeffs=True, coeffs=['nu']).values == values


def test_the_viscosity_of_a_reynolds_number_follows_the_flow():
    other = FlowNumbers(Bu=13.8, Ro=1.68, Fr=0.452, flow_length=0.075)
    config = parse(Re=50)
    assert config.flow_viscosity(FLOW) == config.values['nu'] and config.flow_viscosity(other) == pytest.approx(2 * config.values['nu'])
    assert parse(nu=1e-4).flow_viscosity(other) is None


@pytest.mark.parametrize('block, message', [
    ({'networks': True}, 'networks must be a mapping'), ({'networks': ['transport']}, 'networks must be a mapping'),
    ({'nu': True}, 'nu must be a number'), ({'D_c': True}, 'D_c must be a number'), ({'penalty': True}, 'penalty must be a number'),
    ({'treat_as_coeffs': True, 'coeffs': 'nu', 'nu': 1e-4}, 'coeffs must be a list'),
    ({'treat_as_coeffs': True, 'coeffs': True, 'nu': 1e-4}, 'coeffs must be a list'),
])
def test_values_of_the_wrong_type_are_config_errors(block, message):
    with pytest.raises(ValueError, match=message):
        parse(**block)


def test_a_block_that_is_not_a_mapping_is_a_config_error():
    with pytest.raises(ValueError, match='must be a mapping'):
        parse_thermoviscous_config({'thermoviscousmetric': ['nu']}, FLOW)
