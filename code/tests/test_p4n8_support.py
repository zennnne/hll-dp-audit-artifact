"""Confirm support mismatch at p=4 n=8 — O locked in advance = "n+1 non-empty registers", no search set"""

from dataclasses import replace

import numpy as np
import pytest

from dpsketch.stats import cp_lower, cp_upper, eps_lb
from experiments.full_grid import GRID
from experiments.p4n8_support import (
    POINT, check_support_mismatch, one_sided_eps_lb, p_support_event, run_support_point, support_event,
)

LN2 = float(np.log(2))


def test_point_matches_issue_14():
    assert (POINT.p, POINT.n_over_n0, POINT.n) == (4, 0.25, 8)
    assert POINT.eps == LN2
    assert POINT.T == 10**6
    assert POINT.hash_backend == "keyed_mix"
    assert POINT.alpha_point == pytest.approx(0.01 / 60)  # as strict as the grid but outside its family


def test_point_uses_fresh_seeds_not_the_full_grid_ones():
    assert POINT.data_seed != GRID.data_seed
    assert POINT.key_seed != GRID.key_seed


def test_support_event_is_exactly_n_plus_1_nonzero_registers():
    states = np.array([[0, 0, 0, 0], [1, 2, 0, 0], [1, 2, 3, 0], [1, 2, 3, 4]], dtype=np.uint8)
    assert support_event(states, n=2).tolist() == [False, False, True, False]


def test_p_support_event_matches_issue_and_p4n4_record():
    expected = 0.5**9 * np.prod([(16 - i) / 16 for i in range(9)])
    assert p_support_event(4, 8, LN2) == pytest.approx(expected)
    assert p_support_event(4, 8, LN2) == pytest.approx(1.18e-4, rel=0.01)
    # values recorded in p4n4_mechanism.config.json
    assert p_support_event(4, 4, LN2) == pytest.approx(0.015621185302734375)


def test_one_sided_eps_lb_spends_whole_alpha_on_direction_O_only():
    alpha = 0.01 / 60
    expected = np.log(cp_lower(118, 10**6, alpha / 2) / cp_upper(0, 10**6, alpha / 2))
    assert one_sided_eps_lb(118, 0, 10**6, alpha) == pytest.approx(expected)
    assert one_sided_eps_lb(118, 0, 10**6, alpha) == pytest.approx(2.16, abs=0.01)  # the number the issue predicted
    # ct₁ = 0 → direction O already wins, same value as the max of 2 directions (only the guarantee differs, not the number)
    assert one_sided_eps_lb(118, 0, 10**6, alpha) == pytest.approx(eps_lb(118, 0, 10**6, alpha))


def test_one_sided_eps_lb_ignores_O_complement_and_clips_at_zero():
    # ct₀ ≈ T → O^C separates strongly (1 vs 5000) but direction O gives only ≈ ln 2 · the one-sided version must not pick O^C
    assert eps_lb(9999, 5000, 10**4, 0.01) > 5
    assert one_sided_eps_lb(9999, 5000, 10**4, 0.01) < np.log(2)
    # ct₀ < ct₁ → direction O is negative → clipped at 0 · ct₀ = 0 → CP lower = 0 → 0, not -inf
    assert one_sided_eps_lb(100, 5000, 10**4, 0.01) == 0.0
    assert one_sided_eps_lb(0, 0, 10**4, 0.01) == 0.0


def test_check_support_mismatch_stops_when_d1_reaches_the_event():
    check_support_mismatch(0)
    with pytest.raises(RuntimeError):
        check_support_mismatch(1)


def test_run_support_point_d1_never_reaches_n_plus_1_registers():
    # p=4 n=4 (n/n₀ = ⅛) so the event is frequent enough at small T (≈1.56%)
    config = replace(POINT, n_over_n0=0.125, T=20_000, data_seed=1, key_seed=2)
    result = run_support_point(config)
    assert result.ct1 == 0
    assert 200 < result.ct0 < 430  # expected ≈ 312
    assert result.eps_lb > LN2
    assert sum(r.in_O_d0 for r in result.breakdown) == result.ct0
    assert all(r.in_O_d1 == 0 for r in result.breakdown)
