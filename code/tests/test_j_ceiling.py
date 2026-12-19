"""Audit ceiling through J (HLL + Alg 1b) · under the ideal-hash model · not ε_LB"""

import math

import numpy as np
import pytest

from dpsketch.stats import eps_lb
from experiments.j_ceiling import j_ceiling, j_logpmfs

LN2 = math.log(2)


@pytest.mark.parametrize("eps", [0.5, LN2, 2.0])
@pytest.mark.parametrize("n", [1, 5, 32, 1000, 32768])
def test_lr_at_j0_is_one_minus_pi0(n, eps):
    log0, log1 = j_logpmfs(n, eps)
    pi0 = 1 - math.exp(-eps)
    assert math.exp(log0[0] - log1[0]) == pytest.approx(1 - pi0, rel=1e-9)
    # general formula: LR(j) = (n+1)(1−π₀)/(n+1−j) · J = n+1 occurs only under D₀
    for j in {1, n // 2, n}:
        assert math.exp(log0[j] - log1[j]) == pytest.approx((n + 1) * (1 - pi0) / (n + 1 - j), rel=1e-6)
    assert log1[n + 1] == -math.inf and log0[n + 1] > -math.inf
    assert len(log0) == len(log1) == n + 2


ALPHA = 0.01 / 60  # same α_point as the oracle audit / full_grid
TS = [10**k for k in range(2, 13)]


@pytest.mark.parametrize("eps", [0.5, LN2, 2.0])
@pytest.mark.parametrize("n", [1, 4, 32, 128, 4096])
def test_remove_ceiling_at_most_eps_and_nondecreasing_in_T(n, eps):
    ceilings = [j_ceiling(n, eps, T, ALPHA).remove.eps_lb for T in TS]
    assert all(0 <= c <= eps for c in ceilings)
    assert all(a <= b + 1e-12 for a, b in zip(ceilings, ceilings[1:]))


@pytest.mark.parametrize("eps", [0.5, LN2, 2.0])
def test_remove_ceiling_approaches_eps_via_empty_sketch_at_huge_T(eps):
    # n = 4: Pr(J = 0 | D₀) = e^{−5ε} is not tiny → a large enough T sees ε
    c = j_ceiling(4, eps, 10**15, ALPHA).remove
    assert c.eps_lb == pytest.approx(eps, abs=0.01)
    assert c.event == "J <= 0"  # = empty sketch
    assert c.p0 == pytest.approx(math.exp(-5 * eps)) and c.p1 == pytest.approx(math.exp(-4 * eps))


def test_overall_ceiling_is_what_harness_eps_lb_reads():
    # max of 2 directions = the usual eps_lb (which includes O^C) on each direction's best event
    for n, T in [(4, 10**4), (32, 10**5), (128, 10**9)]:
        c = j_ceiling(n, LN2, T, ALPHA)
        best = c.add if c.add.eps_lb >= c.remove.eps_lb else c.remove
        assert eps_lb(round(T * best.p0), round(T * best.p1), T, ALPHA) == pytest.approx(c.eps_lb)


@pytest.mark.parametrize("n", [1, 32, 128, 4096])
def test_add_ceiling_nondecreasing_in_T(n):
    ceilings = [j_ceiling(n, LN2, T, ALPHA).add.eps_lb for T in TS]
    assert all(c >= 0 for c in ceilings)
    assert all(a <= b + 1e-12 for a, b in zip(ceilings, ceilings[1:]))


def test_add_ceiling_exceeds_eps_at_large_T_because_J_pair_is_not_eps_dp():
    # J = n+1 occurs only under D₀ and LR(j) > e^ε for j > (n+1)(1−(1−π₀)²) → the add-direction J ceiling grows past ε
    # = J is looser than the sketch (the sketch's true add-direction ε = ln((n+1)/(n+1−m)) < ε at n ≥ n₀), not a violation
    assert j_ceiling(32, LN2, 10**7, ALPHA).add.eps_lb > LN2
    assert j_ceiling(4, LN2, 10**15, ALPHA).add.event == "J > 4"  # J = n+1: P₁ = 0


# oracle audit at p = 4, ε = ln 2, T_eval = 10⁵, α_point = 0.01/60 · direction ln P₀/P₁ (the one direction the harness measures)
ORACLE_EPS_LB = {32: 0.10645927065522676, 64: 0.0, 128: 0.0}
ORACLE_MC_CEILING = {32: 0.14392906308487863, 64: 0.04768891967765443, 128: 0.004040837142511133}
MC_TOL = 0.02  # Monte Carlo 10⁶ states/world · P differences of order 10⁻³ → ε_LB fluctuates ~10⁻² at n = 32


@pytest.mark.parametrize("n", [32, 64, 128])
def test_cross_check_combined_ceiling_dominates_oracle_audit_at_p4(n):
    c = j_ceiling(n, LN2, 10**5, ALPHA).eps_lb  # the oracle audit reads with eps_lb = max of 2 directions
    assert c >= ORACLE_EPS_LB[n]
    assert c >= ORACLE_MC_CEILING[n] - MC_TOL


def test_pi0_one_is_rejected():
    with pytest.raises(ValueError):
        j_ceiling(32, math.inf, 10**5, ALPHA)


def test_experiment_config_covers_full_grid_ns_and_T_range():
    from experiments.full_grid import GRID
    from experiments.j_ceiling import CONFIG, grid_ns

    assert set(grid_ns()) == {pt.n for pt in GRID.points()} and {32, 64, 128, 32768} <= set(grid_ns())
    assert CONFIG.eps_values[0] == pytest.approx(LN2) and {0.5, 2.0} <= set(CONFIG.eps_values)
    assert min(CONFIG.Ts) == 10**4 and max(CONFIG.Ts) == 10**9
    assert CONFIG.alpha_point == pytest.approx(GRID.alpha_point)


def test_rows_carry_claim_and_model_labels():
    """Labels like the other summaries (`claim_under_test`, `model` as the first 2 columns) · a computation, not ε_LB"""
    import dataclasses

    from experiments.j_ceiling import CLAIM, MODEL, JCeilingRow

    assert [f.name for f in dataclasses.fields(JCeilingRow)][:2] == ["claim_under_test", "model"]
    assert CLAIM == "pure ε · Dickens Thm 2.4 + Alg 1b"
    assert "ideal random hash" in MODEL and "computation, not ε_LB" in MODEL
