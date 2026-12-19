"""Experiment — multi-run audit with the oracle scorer at p=4, n ∈ {32, 64, 128} + the ceiling on ε_LB at this T"""

import math
from fractions import Fraction

import numpy as np
import pytest

from dpsketch.stats import cp_lower, cp_upper, eps_lb
from experiments.exact_eps import state_prob
from experiments.full_grid import GRID
from experiments.oracle_audit import CONFIG, eps_lb_ceiling, ideal_states

LN2 = math.log(2)


def test_config_matches_issue_20_and_full_grid():
    assert CONFIG.p == 4 and CONFIG.ns == (32, 64, 128)
    assert CONFIG.eps == LN2
    assert (CONFIG.T_search, CONFIG.T_eval) == (GRID.T_search, GRID.T_eval) == (10**4, 10**5)
    assert CONFIG.hash_backend == "keyed_mix"
    # outside the full_grid family but equally strict → directly comparable with full_grid (only the scorer differs)
    assert CONFIG.alpha_point == pytest.approx(GRID.alpha_point) == pytest.approx(0.01 / 60)
    # same seeds as full_grid → exactly the same states (paired) · only the scorer differs
    assert (CONFIG.data_seed, CONFIG.key_seed) == (GRID.data_seed, GRID.key_seed)


def test_ceiling_reads_best_threshold_at_expected_counts():
    # 3 score levels · world 0: {2: 10%, 1: 40%, 0: 50%} · world 1: {2: 5%, 1: 40%, 0: 55%}
    s0 = np.repeat([2.0, 1.0, 0.0], [100, 400, 500])
    s1 = np.repeat([2.0, 1.0, 0.0], [50, 400, 550])
    T, alpha = 10**5, 0.01 / 60
    candidates = [
        eps_lb(10_000, 5_000, T, alpha),  # O = {score ≥ 2}
        eps_lb(50_000, 45_000, T, alpha),  # O = {score ≥ 1}
        eps_lb(50_000, 55_000, T, alpha),  # O = {score < 1}
        eps_lb(10_000 + 40_000 + 50_000, 100_000, T, alpha),  # O = every state (separates nothing)
    ]
    assert eps_lb_ceiling(s0, s1, T, alpha) == pytest.approx(max(candidates))
    assert eps_lb_ceiling(s0, s1, T, alpha) == pytest.approx(math.log(cp_lower(10_000, T, alpha / 2)
                                                                       / cp_upper(5_000, T, alpha / 2)))


def test_ideal_states_follow_exact_state_probabilities():
    # n = 3, m = 16 · state (multiset) frequencies from the sampler must lie in the CP CI of the exact P
    N, n = 200_000, 3
    states = ideal_states(n, 4, LN2, N, np.random.default_rng(1))
    assert states.shape == (N, 16) and states.dtype == np.uint8
    multisets = np.sort(states, axis=1)
    for target in [(0,) * 16, (0,) * 15 + (1,), (0,) * 15 + (2,), (0,) * 14 + (1, 1), (0,) * 14 + (1, 3)]:
        ct = int(np.all(multisets == np.array(target), axis=1).sum())
        orderings = math.factorial(16) // math.prod(math.factorial(target.count(v)) for v in set(target))
        p = float(orderings * state_prob(target, n, 16, Fraction(1, 2)))
        assert cp_lower(ct, N, 1e-4) <= p <= cp_upper(ct, N, 1e-4), (target, ct, p * N)


def test_p6_config_is_paired_with_full_grid_scoring_only():
    # stretch: p=6 · oracle scorer only, no ceiling step · result file separate from p=4
    from experiments.oracle_audit import CONFIGS

    p6 = CONFIGS[6]
    assert CONFIGS[4] is CONFIG and CONFIG.name == "oracle_audit"
    assert p6.p == 6 and p6.name != CONFIG.name
    full_grid_ns = {pt.n for pt in GRID.points() if pt.p == 6}
    assert set(p6.ns) <= full_grid_ns and {128, 256, 512} <= set(p6.ns)  # n₀ × {1, 2, 4} as for p=4
    assert (p6.data_seed, p6.key_seed, p6.T_search, p6.T_eval) == (GRID.data_seed, GRID.key_seed, 10**4, 10**5)
    assert p6.alpha_point == pytest.approx(CONFIG.alpha_point)
    assert p6.ceiling_N == 0


def test_ceiling_skipped_when_ceiling_N_is_zero():
    from experiments.oracle_audit import CONFIGS, ceiling_event

    event = ceiling_event(CONFIGS[6], 128)
    assert math.isnan(event.eps_lb) and math.isnan(event.p0) and math.isnan(event.p1)
