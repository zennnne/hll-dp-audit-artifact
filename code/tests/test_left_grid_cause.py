"""Locks config + predictions before the run — cause attribution for the 4 left_grid points where O ≠ the support-mismatch event

pure ε · Dickens Thm 2.4 + Alg 1b · expected values/ranges of the event = literals computed under the ideal-hash model
(β and 1−β quantiles of Bin(10⁵, P) with β = α_point = 0.01/24, as in `pred45_left_events`) · not ε_LB
"""

import json
from pathlib import Path

import pytest

from experiments import left_grid_cause as lgc

SUMMARY = Path(__file__).resolve().parent.parent / "results" / "summary"


def test_points_are_the_4_left_grid_points_where_O_was_not_the_event():
    assert lgc.POINTS == ((4, 2), (4, 1), (6, 8), (8, 8))


def test_arms_share_one_eval_set_and_differ_only_in_T_search():
    assert lgc.T_EVAL == 10**5  # same as left_grid
    assert lgc.T_SEARCH_ARMS == (10**4, 10**5)  # 10⁴ = replicates left_grid · 10⁵ = ×10 larger
    assert lgc.SCORERS == ("hll_estimate", "llr_histogram")  # same as left_grid
    assert lgc.HASH_BACKEND == "keyed_mix"


def test_family_is_24_separate_from_left_grid():
    # 4 points × 3 arms (T_search 10⁴ · 10⁵ · fixed event) × 2 directions · α not pooled with left_grid (28)
    assert lgc.FAMILY_SIZE == 24
    assert lgc.ALPHA_POINT == pytest.approx(0.01 / 24)


def _seeds(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("data_seed", "key_seed") and isinstance(v, int):
                yield k, v
            else:
                yield from _seeds(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _seeds(v)


def test_seed_is_new():
    used = {s for path in SUMMARY.glob("*.config.json") if path.name != f"{lgc.NAME}.config.json"
            for s in _seeds(json.loads(path.read_text(encoding="utf-8")))}
    assert ("data_seed", 20261215) in used  # left_grid was really read
    assert ("data_seed", lgc.DATA_SEED) not in used
    assert ("key_seed", lgc.KEY_SEED) not in used


# locked predictions: (range of the fixed event arm's ct₀ at T_eval = 10⁵, does the T_search = 10⁴ arm's O equal the event
# (None = no prediction), does the T_search = 10⁵ arm's O equal the event)
# 10⁴ at p = 6 n = 8 / p = 8 n = 8: the event's expected count on the search set = 10.8 / 16.9 → the selection criterion (ε_LB on the search set)
# of the event = 0 at the expected value and ≤ 0.14 / 0.62 at the upper end of the range → loses to other events LLR finds (left_grid: 0.840 / 1.317)
# 10⁴ at p = 4: the event scores ≈ 4.7 / 5.6, but a wider event with ct₁ = 0 on the search set by chance can win → no prediction
EXPECTED_PREDICTIONS = {
    (4, 2): ((9935, 10576), None, True),
    (4, 1): ((22991, 23886), None, True),
    (6, 8): ((75, 145), False, True),
    (8, 8): ((128, 215), False, True),
}


def test_predictions_are_locked():
    assert lgc.PREDICTIONS == EXPECTED_PREDICTIONS


@pytest.mark.parametrize(
    ("same_O_1e4", "same_O_1e5", "expected"),
    [
        (False, True, lgc.Cause.T_SEARCH),
        (False, False, lgc.Cause.SCORER),
        (True, False, lgc.Cause.SCORER),
        (True, True, lgc.Cause.NOT_REPLICATED),
    ],
)
def test_cause_rule(same_O_1e4, same_O_1e5, expected):
    assert lgc.cause(same_O_1e4, same_O_1e5) == expected


def test_small_run_puts_three_arms_on_the_same_eval_set():
    rows = lgc.run_cause_point(6, 2, T_search_arms=(500, 2000), T_eval=3000)
    assert [r.arm for r in rows] == ["search_500", "search_2000", "event"]
    fixed = rows[-1]
    assert fixed.ct1 == 0 and fixed.same_O_as_event
    assert fixed.scorer == "support_event" and fixed.T_search == 0
    assert all(r.T_eval == 3000 and r.alpha_point == lgc.ALPHA_POINT for r in rows)
    for r in rows[:2]:
        if r.same_O_as_event:  # same O on the same eval set → exactly equal counts
            assert (r.ct0, r.ct1) == (fixed.ct0, 0)
    # p = 6 n = 2: the event is frequent (P ≈ 0.12) → T_search 2000 is enough to select the event (left_grid selected it at 10⁴)
    assert rows[1].same_O_as_event
