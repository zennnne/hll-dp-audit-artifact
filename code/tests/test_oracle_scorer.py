"""Oracle scorer = exact ln P₀(s)/P₁(s) under the ideal-hash model — must match the exact calculator of `exact_eps` and take only states"""

import inspect
import math
from fractions import Fraction

import numpy as np
import pytest

from dpsketch.audit.oracle import ExactLRScorer
from experiments.exact_eps import log_ratio

LN2 = math.log(2)
PI0 = Fraction(1, 2)


def _states(rows):
    return np.array(rows, dtype=np.uint8)


@pytest.mark.parametrize("n", [16, 32, 64, 128])
def test_oracle_score_matches_exact_calculator(n):
    m = 16
    rng = np.random.default_rng(n)
    rows = [
        (0,) * m,  # empty sketch → ln ½ exactly
        (5,) * m,  # all registers equal
        (61,) * m,  # the highest rank keyed_mix can produce at p = 4 (worst cancellation)
        (1, 2, 3) + (0,) * (m - 3),
        *(tuple(rng.integers(0, 9, size=m)) for _ in range(5)),
        *(tuple(rng.integers(0, 23, size=m)) for _ in range(3)),
    ]
    score = ExactLRScorer(n=n, p=4, eps=LN2).fit(None, None)
    got = score(_states(rows))
    expected = [log_ratio(tuple(sorted(int(v) for v in r)), n, m, PI0) for r in rows]  # Python ints (big int)
    np.testing.assert_allclose(got, expected, rtol=1e-9, atol=1e-12)


def test_oracle_score_ignores_register_order():
    score = ExactLRScorer(n=32, p=4, eps=LN2).fit(None, None)
    row = [3, 0, 1, 7, 2, 2, 0, 0, 4, 1, 1, 0, 5, 0, 0, 2]
    a, b = score(_states([row, row[::-1]]))
    assert a == b


def test_support_mismatch_gives_plus_inf():
    # n = 8 < m: 9 non-empty registers → D₁ cannot produce it (P₁ = 0) → +inf · matches exact_eps
    score = ExactLRScorer(n=8, p=4, eps=LN2).fit(None, None)
    row = (0,) * 7 + (1,) * 9
    assert score(_states([row]))[0] == math.inf == log_ratio(row, 8, 16, PI0)


def test_fit_ignores_search_states_and_score_sees_only_state():
    # the oracle knows D₀/D₁ (n) like the LLR histogram but learns nothing from the search set · the score function takes only states
    scorer = ExactLRScorer(n=32, p=4, eps=LN2)
    rng = np.random.default_rng(0)
    junk = rng.integers(0, 10, size=(50, 16)).astype(np.uint8)
    probe = _states([(0,) * 16, (2,) * 16])
    np.testing.assert_array_equal(scorer.fit(junk, junk[::-1])(probe), scorer.fit(None, None)(probe))
    assert list(inspect.signature(scorer.fit(None, None)).parameters) == ["states"]
    assert scorer.name == "exact_lr_oracle"
