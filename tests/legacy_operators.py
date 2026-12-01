"""Frozen copies of the transport operators and Poisson brackets before the differential-forms refactor.

TODO-diff-forms steps 2 and 4 rewrote dimswe.transport_operators and dimswe.poisson_brackets on
the differential-forms operators. These copies of the previous code are the reference of the
equivalence tests (tests/unit/test_transport_operators.py, tests/unit/test_poisson_brackets.py):
the new code must assemble the same vectors to round-off. They are only correct for what the old
code supported (2D, top-form densities, the Lie-Poisson momentum, upwind_v = True) and must not be
changed.
"""
from firedrake import dot, grad, inner, outer, sign

from dimswe.ufl_helpers import rot2D, skewgrad


def legacy_sv_lie_derivative(degree, dim, u, a, ahat, afac_edge, afac, v, alpha_s, n, order, dx, dS):
    """SVLieDerivative before TODO-diff-forms step 2 (top forms only), copied verbatim."""
    alpha = alpha_s * sign(dot(v('+'), n('+')))
    atilde = 0.5 * ((1. + alpha) * a('+') + (1. - alpha) * a('-'))
    uavg = (u('+') + u('-')) / 2.0
    assert degree == dim
    expr = (ahat('+') * inner(uavg, n('+')) + ahat('-') * inner(uavg, n('-'))) * atilde / afac_edge * dS
    if order > 1:
        expr = expr - inner(grad(ahat), a / afac * u) * dx
    return expr


def legacy_cv_lie_derivative(degree, dim, u, a, ahat, afac_edge, afac, v, alpha_s, n, order, dx, dS):
    """CVLieDerivative before TODO-diff-forms step 2 (top forms only), copied verbatim."""
    alpha = alpha_s * sign(dot(v('+'), n('+')))
    atilde = 0.5 * ((1. + alpha) * a('+') + (1. - alpha) * a('-'))
    uavg = (u('+') + u('-')) / 2.0
    ahatavg = (ahat('+') + ahat('-')) / 2.0
    assert degree == dim
    expr = (dot(ahat('+'), atilde / afac_edge) * inner(uavg, n('+')) + dot(ahat('-'), atilde / afac_edge) * inner(uavg, n('-'))) * dS
    expr = expr - (dot(u('+'), atilde / afac_edge) * inner(ahatavg, n('+')) + dot(u('-'), atilde / afac_edge) * inner(ahatavg, n('-'))) * dS
    if order > 1:
        expr = expr - inner(outer(a / afac, u), grad(ahat)) * dx
        expr = expr + inner(outer(a / afac, ahat), grad(u)) * dx
    return expr


def legacy_lp_rhs(xvars, xhats, active, dhdx, inactive, total_dens, coriolis, alpha_s, n, order, dx, dS):
    """LiePoisson_AdvectedQuantities_Bracket.rhs before TODO-diff-forms step 4 (2D, densities).

    active / dhdx: names of the active densities and of their functional derivatives;
    inactive: names of the inactive densities.
    """
    m = xvars['m']
    u = xvars['u']
    mtest = xhats['m']
    rhs_expr = legacy_cv_lie_derivative(2, 2, u, m, mtest, 1, 1, u, alpha_s, n, order, dx, dS)
    for name, dhdx_name in zip(active, dhdx):
        rhs_expr = rhs_expr + legacy_sv_lie_derivative(2, 2, u, xvars[name], xhats[name], 1, 1, u, alpha_s, n, order, dx, dS)
        rhs_expr = rhs_expr - legacy_sv_lie_derivative(2, 2, mtest, xvars[name], xvars[dhdx_name], 1, 1, u, alpha_s, n, order, dx, dS)
    for name in inactive:
        rhs_expr = rhs_expr + legacy_sv_lie_derivative(2, 2, u, xvars[name], xhats[name], 1, 1, u, alpha_s, n, order, dx, dS)
    rhs_expr = rhs_expr + inner(mtest, total_dens * coriolis * rot2D(u)) * dx
    return rhs_expr


def legacy_cf_rhs(xvars, xhats, active, dhdx, inactive, total_dens, coriolis, alpha_s, n, order, dx, dS):
    """CurlForm_AdvectedQuantities_Bracket.rhs (upwind_v = True) before TODO-diff-forms step 4 (2D)."""
    v = xvars['v']
    F = xvars['F']
    vtest = xhats['v']
    alpha = alpha_s * sign(dot(v('+'), n('+')))
    nperp = rot2D(n)
    vtilde = 0.5 * ((1. + alpha) * v('+') + (1. - alpha) * v('-'))
    Fperp = rot2D(F)
    rhs_expr = inner(vtest, coriolis / total_dens * Fperp) * dx
    Fpart = inner(vtest, Fperp) / total_dens
    rhs_expr = rhs_expr - inner(skewgrad(Fpart), v) * dx
    jump_term = Fpart('+') * nperp('+') + Fpart('-') * nperp('-')
    rhs_expr = rhs_expr + inner(jump_term, vtilde) * dS
    total_dens_avg = 0.5 * (total_dens('+') + total_dens('-'))
    for name, dhdx_name in zip(active, dhdx):
        rhs_expr = rhs_expr + legacy_sv_lie_derivative(2, 2, F, xvars[name], xhats[name], total_dens_avg, total_dens, v, alpha_s, n, order, dx, dS)
        rhs_expr = rhs_expr - legacy_sv_lie_derivative(2, 2, vtest, xvars[name], xvars[dhdx_name], total_dens_avg, total_dens, v, alpha_s, n, order, dx, dS)
    for name in inactive:
        rhs_expr = rhs_expr + legacy_sv_lie_derivative(2, 2, F, xvars[name], xhats[name], total_dens_avg, total_dens, v, alpha_s, n, order, dx, dS)
    return rhs_expr
