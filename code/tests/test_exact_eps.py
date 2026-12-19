"""Exact true ε of Alg 1b + HLL under a perfectly random hash — ideal model, not `keyed_mix`"""

import math
from collections import Counter
from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from experiments.exact_eps import (
    eps_true_closed_form,
    exact_ratio,
    log_ratio,
    log_ratio_extremes,
    multiset_counts,
    register_marginal_prob,
    state_prob,
)

HALF = Fraction(1, 2)


def _brute_force(n, m, pi0, R):
    """Enumerate every item outcome (dropped / lands in register j with rank r ≤ R) → P of every state with rank ≤ R

    items with rank > R push the state out of this set, so they need not be enumerated — P of states within ≤ R stays exact
    """
    outcomes = [(None, 1 - pi0)] + [((j, r), pi0 / m / 2**r) for j in range(m) for r in range(1, R + 1)]
    probs = Counter()
    for combo in product(outcomes, repeat=n):
        regs = [0] * m
        prob = Fraction(1)
        for cell, q in combo:
            prob *= q
            if cell is not None:
                regs[cell[0]] = max(regs[cell[0]], cell[1])
        probs[tuple(sorted(regs))] += prob
    return probs


def test_state_prob_matches_brute_force_on_tiny_sketch():
    m, n, R = 2, 3, 2
    brute = _brute_force(n, m, HALF, R)
    for state, prob in brute.items():
        # brute force counts multisets over all orderings → dividing by the number of orderings gives P of a single register vector
        orderings = math.factorial(m) // math.prod(math.factorial(c) for c in Counter(state).values())
        assert state_prob(state, n, m, HALF) == prob / orderings


def test_state_prob_is_order_invariant():
    assert state_prob((0, 3, 1, 1), 5, 4, HALF) == state_prob((1, 0, 1, 3), 5, 4, HALF)


def test_mass_of_states_up_to_rank_R_is_cdf_power():
    """Σ_{s ≤ R} P(s) = P(every item dropped or rank ≤ R)^n = (1 − π₀·2^{−R})^n — an exact identity"""
    m, n, R = 3, 5, 3
    total = sum(state_prob(s, n, m, HALF) for s in product(range(R + 1), repeat=m))
    assert total == (1 - HALF / 2**R) ** n


def test_support_mismatch_when_d0_fills_more_registers_than_d1_has_items():
    m, n = 4, 2
    state = (1, 1, 1, 0)  # n+1 non-empty registers
    assert state_prob(state, n, m, HALF) == 0
    assert state_prob(state, n + 1, m, HALF) > 0


def test_closed_form():
    m, eps = 16, math.log(2)
    assert eps_true_closed_form(n=15, m=m, eps=eps) == math.inf  # n < m → support mismatch
    assert eps_true_closed_form(n=16, m=m, eps=eps) == pytest.approx(math.log(17))
    assert eps_true_closed_form(n=30, m=m, eps=eps) > eps  # (n+1)/(n+1−m) = 31/15 > 2
    assert eps_true_closed_form(n=31, m=m, eps=eps) == pytest.approx(eps)  # 32/16 = 2 exactly
    assert eps_true_closed_form(n=128, m=m, eps=eps) == pytest.approx(eps)


@pytest.mark.parametrize("n", [4, 5, 7, 12])
def test_closed_form_matches_exact_ratios_of_real_states(n):
    """The formula versus exact ratios of concrete states (not hardcoded numbers): lower side = empty state · upper side = all registers with high rank"""
    m = 4
    witness = max(abs(log_ratio((0,) * m, n, m, HALF)), log_ratio((40,) * m, n, m, HALF))
    assert eps_true_closed_form(n, m, math.log(2)) == pytest.approx(witness, abs=1e-9)


def test_truncated_extremes_agree_with_closed_form():
    """min = ln(1−π₀) exactly at the empty state · max < ln((n+1)/(n+1−m)) and approaches it as R grows · argmax = every register = R"""
    m, n = 4, 9
    sup = math.log((n + 1) / (n + 1 - m))
    prev = -math.inf
    for R in (2, 4, 8):
        ext = log_ratio_extremes(n, m, HALF, R)
        assert ext.min_state == (0,) * m
        assert ext.min_log_ratio == pytest.approx(math.log(1 / 2), abs=1e-15)
        assert ext.max_state == (R,) * m
        assert prev < ext.max_log_ratio < sup
        prev = ext.max_log_ratio
    assert sup - prev < 0.01


def test_multiset_counts_sorts_each_row():
    states = np.array([[0, 2, 1], [1, 0, 2], [3, 3, 0]], dtype=np.uint8)
    assert multiset_counts(states) == Counter({(0, 1, 2): 2, (0, 3, 3): 1})


@pytest.mark.parametrize("state, n", [((0,) * 8, 15), ((3,) * 8, 15), ((0, 0, 1, 2, 2, 5, 5, 5), 9), ((1,) * 8, 8)])
def test_exact_ratio_is_ratio_of_state_probs(state, n):
    """P₀/P₁ must equal the exact quotient of the two worlds' state_prob (D₀ = n+1 items, D₁ = n items)"""
    m = len(state)
    expected = state_prob(state, n + 1, m, HALF) / state_prob(state, n, m, HALF)
    assert exact_ratio(state, n, m, HALF) == expected
    assert log_ratio(state, n, m, HALF) == pytest.approx(math.log(expected), abs=1e-12)


def test_empty_state_ratio_is_exactly_one_minus_pi0_at_large_m():
    m = 4096
    assert exact_ratio((0,) * m, 8191, m, HALF) == 1 - HALF


def test_exact_ratio_is_none_on_support_mismatch():
    assert exact_ratio((1, 1, 1, 0), 2, 4, HALF) is None


def test_register_marginal_of_all_registers_is_state_prob():
    assert register_marginal_prob((1, 0, 2), 4, 3, HALF) == state_prob((1, 0, 2), 4, 3, HALF)


def test_register_marginal_sums_out_the_last_register():
    """Σ_t P(head, t) over t = 0..T + tail (last register > T) = P(head) · tail ≤ P(last register > T)"""
    m, n, T = 3, 4, 30
    head = (1, 2)
    partial = sum(state_prob(head + (t,), n, m, HALF) for t in range(T + 1))
    marginal = register_marginal_prob(head, n, m, HALF)
    tail = 1 - (1 - HALF / m / 2**T) ** n
    assert 0 <= marginal - partial <= tail


def test_register_marginal_of_one_empty_register():
    """P(register 0 empty) = (1 − π₀/m)^n — every item dropped or landing in another register (worked example)"""
    assert register_marginal_prob((0,), 5, 4, HALF) == Fraction(7, 8) ** 5
