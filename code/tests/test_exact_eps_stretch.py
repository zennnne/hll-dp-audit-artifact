"""True ε of the stretch points (p = 14 · ε ∈ {0.5, 2}) — π₀ = 1 − e^{−ε} is irrational → witnesses use high-precision Decimal

pure ε · Dickens Thm 2.4 + Alg 1b · ideal-hash model (not `keyed_mix`)
"""

import math
from fractions import Fraction

import pytest

from experiments import exact_eps
from experiments.exact_eps_stretch import (
    SimConfig, alt_binomial_sum, exact_point, ladder_log_ratio, register_head_checks, stretch_points,
)


def test_ladder_matches_fraction_exact_at_ln2():
    """π₀ = ½: Decimal must match the exact Fraction calculator of `exact_eps` (an independent source)"""
    m, n, k, r = 16, 40, 5, 3
    exact = math.log(exact_eps.exact_ratio((r,) * k + (0,) * (m - k), n, m, Fraction(1, 2)))
    assert ladder_log_ratio(n, m, eps=math.log(2), k=k, rank=r) == pytest.approx(exact, abs=1e-12)


def test_alt_binomial_sum_is_survival_of_coverage():
    """k = 1: Σ = (1−base)^N − (1−base−step)^N exactly · k = 0: (1−base)^N"""
    from decimal import Decimal as D
    assert alt_binomial_sum(7, 0, D("0.25"), D("0.1"), prec=50) == D("0.75") ** 7
    got = alt_binomial_sum(7, 1, D("0.25"), D("0.1"), prec=50)
    assert abs(got - (D("0.75") ** 7 - D("0.65") ** 7)) < D("1e-45")


@pytest.mark.parametrize("eps", [0.5, 2.0])
def test_n_between_m_and_threshold_gives_add_item_loss(eps):
    """p = 4: n ≥ m but n < ⌈n₀⌉ − 1 → true ε = ln((n+1)/(n+1−m)) > ε · the witness must approach it"""
    m = 16
    n0 = m / (1 - math.exp(-eps))
    n = max(m, math.ceil(n0) - 3)
    res = exact_point(4, eps, n, eps_lb=0.0)
    assert res.failures == []
    assert res.row.eps_true == pytest.approx(max(eps, math.log((n + 1) / (n + 1 - m))))
    assert res.row.eps_witness == pytest.approx(res.row.eps_true, abs=1e-6)


@pytest.mark.parametrize("eps", [0.5, 2.0])
@pytest.mark.parametrize("p", [4, 6])
def test_threshold_is_ceil_n0_minus_one(p, eps):
    """n = ⌈n₀⌉ − 1: true ε = ε · n = ⌈n₀⌉ − 2: the witness really exceeds ε (if n ≥ m)"""
    m = 1 << p
    n0 = m / (1 - math.exp(-eps))
    at = exact_point(p, eps, math.ceil(n0) - 1, eps_lb=0.0)
    assert at.failures == []
    assert at.row.eps_true == eps
    below = exact_point(p, eps, math.ceil(n0) - 2, eps_lb=0.0)
    assert below.failures == []
    assert below.row.eps_witness > eps


def test_support_mismatch_below_m():
    res = exact_point(6, 0.5, 40, eps_lb=0.3)
    assert res.failures == []
    assert res.row.eps_true == math.inf and res.row.eps_witness == math.inf


def test_large_p_falls_back_to_analytic_witness():
    res = exact_point(14, math.log(2), 65536, eps_lb=0.0)
    assert res.failures == []
    assert res.row.witness_method.startswith("analytic")
    assert res.row.eps_true == pytest.approx(math.log(2))


def test_wrong_closed_form_is_reported():
    res = exact_point(4, 0.5, 50, eps_lb=0.0, closed_form=lambda n, m, eps: eps + 0.1)
    assert any("formula" in f for f in res.failures)


def test_eps_lb_above_witness_is_reported():
    res = exact_point(4, 2.0, 60, eps_lb=2.5)
    assert any("ε_LB" in f for f in res.failures)


def test_stretch_points_cover_all_new_runs_plus_threshold_points():
    pts = stretch_points()
    runs = {pt.run for pt in pts}
    assert runs == {"p14_grid", "eps05_grid", "eps2_grid"}
    assert sum(pt.role == "grid" for pt in pts) == 6 + 30 + 30
    assert sum(pt.role != "grid" for pt in pts) == 2 * (1 + 5 + 5)


def test_marginal_of_real_mechanism_matches_model_at_irrational_pi0():
    """First J registers of the real `DownsampledHLL` (keyed_mix) at ε = 2 → exact P (Decimal) inside the CP CI"""
    checks = register_head_checks(6, 2.0, 80, alpha=0.01, sim=SimConfig(T_select=1_000, T_eval=4_000))
    assert len(checks) >= 2 * 5
    assert {c.world for c in checks} == {"D0", "D1"}
    assert all(c.ok for c in checks)


@pytest.mark.parametrize("eps", [0.5, 2.0])
def test_remove_item_loss_is_exactly_eps(eps):
    # item-removal direction: empty sketch P₀/P₁ = 1 − π₀ = e^{−ε} → |ln| = ε exactly
    assert exact_point(4, eps, 80, eps_lb=0.0).row.remove_item_loss == eps


def test_threshold_points_at_integer_n0():
    # ε = ln 2 at p = 14: n₀ = 2^15 is an integer → threshold n = n₀ − 1 = 32767, n₀ − 2 = 32766
    pts = {pt.role: pt.n for pt in stretch_points() if pt.run == "p14_grid" and pt.role != "grid"}
    assert pts == {"n0-1": 32767, "n0-2": 32766}


def test_runs_without_audit_csv_are_marked_as_deliberately_not_run():
    # only ε = 2 was run · p14 and ε = 0.5 were not → the config must say why ε_LB = nan
    from experiments.exact_eps_stretch import eps_lb_pending

    note = eps_lb_pending({"eps2_grid"})
    assert set(note) == {"p14_grid", "eps05_grid"}
    assert all("intentionally not run" in reason for reason in note.values())
    assert eps_lb_pending({"p14_grid", "eps05_grid", "eps2_grid"}) == {}
