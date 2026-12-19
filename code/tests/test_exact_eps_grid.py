"""Exact true ε at every p of the main grid — pure ε · Dickens Thm 2.4 + Alg 1b · ideal-hash model (not `keyed_mix`)"""

import math

import pytest

from experiments.exact_eps_grid import SimConfig, exact_point, grid_points, register_head_checks

LN2 = math.log(2)


def test_grid_points_cover_full_grid_plus_threshold_points():
    points = grid_points()
    assert len(points) == 30 + 5 + 5
    assert sum(role == "full_grid" for _, _, role in points) == 30
    assert (4, 128, "full_grid") in points and (12, 1024, "full_grid") in points
    assert (4, 31, "n0-1") in points and (12, 8191, "n0-1") in points  # n₀ = 2^{p+1} at ε = ln 2
    assert (6, 126, "n0-2") in points


def test_n_equals_m_gives_ln_of_n_plus_one():
    """p = 4, n = 16 = m: true ε = ln 17 · the exact witness must give the same value"""
    res = exact_point(4, 16, eps_lb=0.242, enum_R=2)
    assert res.failures == []
    assert res.row.eps_true == pytest.approx(math.log(17))
    assert res.row.eps_witness == pytest.approx(math.log(17), abs=1e-6)


def test_support_mismatch_below_m():
    res = exact_point(6, 32, eps_lb=0.5)
    assert res.failures == []
    assert res.row.eps_true == math.inf and res.row.eps_witness == math.inf


@pytest.mark.parametrize("p", [4, 6])
def test_threshold_is_n0_minus_one(p):
    """n = n₀ − 1: item-addition privacy loss does not exceed ln 2 · n = n₀ − 2: it really exceeds ln 2 (exact witness)"""
    n0 = 2 << p
    at = exact_point(p, n0 - 1, eps_lb=0.0, enum_R=2)
    assert at.failures == []
    assert at.row.eps_true == pytest.approx(LN2)
    assert at.row.top_all_equal_log_ratio < LN2
    below = exact_point(p, n0 - 2, eps_lb=0.0, enum_R=2)
    assert below.failures == []
    assert below.row.eps_witness > LN2


def test_wrong_closed_form_is_reported():
    res = exact_point(6, 256, eps_lb=0.0, closed_form=lambda n, m, eps: eps + 0.1)
    assert any("formula" in f for f in res.failures)


def test_marginal_of_real_mechanism_matches_exact_probs():
    """First J registers of the real `DownsampledHLL` (keyed_mix) → exact P₀, P₁ inside the CP CI for both worlds"""
    checks = register_head_checks(6, 128, alpha=0.01, sim=SimConfig(T_select=1_000, T_eval=4_000))
    assert len(checks) >= 2 * 5
    assert {c.world for c in checks} == {"D0", "D1"}
    assert all(c.ok for c in checks)


def test_eps_lb_above_witness_is_reported():
    res = exact_point(6, 256, eps_lb=1.0)
    assert any("ε_LB" in f for f in res.failures)
