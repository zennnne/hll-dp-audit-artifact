"""Predictions locked before the runs · under the ideal-hash model · not ε_LB"""

import csv
import math
from pathlib import Path

import pytest

from experiments.pred45 import (
    FAMILIES, LABEL, SWEEP_EPS, ceiling_rows, exact_rows, left_event_rows, left_points, support_mismatch_prob, verdict,
)

LN2 = math.log(2)


def test_left_side_has_14_points_after_dropping_duplicate_p_n():
    # n = round(n/n₀ · n₀), then forced ≥ 1 · ε = ln 2 → n₀ = 2^{p+1} (spec implementation decisions)
    pts, dropped = left_points()
    assert [(p, n) for p, n, _ in pts] == [
        (4, 2), (4, 1),
        (6, 8), (6, 4), (6, 2),
        (8, 32), (8, 16), (8, 8),
        (10, 128), (10, 64), (10, 32),
        (12, 512), (12, 256), (12, 128),
    ]
    assert dropped == [(4, 1 / 64, 1)]  # p = 4: 1/64 · 32 = 0.5 → rounds to 0 → forced 1 = same as 1/32


def test_support_mismatch_event_matches_documented_values():
    # p = 4, n = 4 → P ≈ 0.0156 · 1,562 at T = 10⁵ · n = 8 → 1.18×10⁻⁴ · p = 6 n = 16 → 7.38×10⁻⁷
    assert support_mismatch_prob(4, 4, LN2) == pytest.approx(0.015621, rel=1e-4)
    assert round(10**5 * support_mismatch_prob(4, 4, LN2)) == 1562
    assert support_mismatch_prob(4, 8, LN2) == pytest.approx(1.18e-4, rel=5e-3)
    assert support_mismatch_prob(6, 16, LN2) == pytest.approx(7.38e-7, rel=5e-3)
    assert support_mismatch_prob(4, 16, LN2) == 0.0  # n + 1 > m → this event does not exist


def test_alpha_point_matches_each_family():
    # ×10 = 30 points × 2 directions · sweep = 20 points × 2 directions · left = 14 points × 2 directions (review 2026-12-08)
    assert FAMILIES["x10"].alpha_point == pytest.approx(0.01 / 60)
    assert FAMILIES["sweep"].alpha_point == pytest.approx(0.01 / 40)
    assert FAMILIES["left"].alpha_point == pytest.approx(0.01 / 28)


SUMMARY = Path(__file__).resolve().parent.parent / "results" / "summary"


def _csv(name: str) -> list[dict]:
    with (SUMMARY / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="module")
def ceilings():
    return ceiling_rows()


REL = 1e-12  # recomputed values versus the old file: they differ only at the 1e-16 level


def test_every_ceiling_row_is_labelled_ideal_hash_not_eps_lb(ceilings):
    assert ceilings and all(r.label == LABEL == "ideal hash · not ε_LB" for r in ceilings)


def test_x10_ceilings_at_ln2_reproduce_old_j_ceiling_file(ceilings):
    old = {int(r["n"]): r for r in _csv("j_ceiling.csv")
           if float(r["eps"]) == LN2 and int(r["T"]) == 10**6}
    x10 = [r for r in ceilings if r.family == "x10"]
    assert len(x10) == 30
    for r in x10:
        assert (r.eps, r.T, r.alpha_point) == (LN2, 10**6, 0.01 / 60)
        o = old[r.n]
        # the last decimal may differ across numpy/scipy · rel 1e-12 still catches a real change of criterion
        assert (r.ceiling, r.ceiling_remove, r.ceiling_add) == pytest.approx(
            (float(o["ceiling"]), float(o["ceiling_remove"]), float(o["ceiling_add"])), rel=REL, abs=0)
        assert r.add_event == o["add_event"]


def test_existing_eps2_ceilings_at_n0_reproduce_old_sketch_file(ceilings):
    old = {int(r["p"]): float(r["ceiling_j"]) for r in _csv("j_ceiling_sketch.csv")
           if float(r["eps"]) == 2.0 and int(r["T"]) == 10**5 and float(r["n_over_n0"]) == 1.0 and int(r["p"]) <= 12}
    got = {r.p: r.ceiling for r in ceilings if r.family == "existing" and r.eps == 2.0 and r.n_over_n0 == 1.0}
    assert got.keys() == old.keys()
    assert got == pytest.approx(old, rel=REL, abs=0)


def test_sweep_and_left_rows_cover_the_points_to_be_run(ceilings):
    sweep = [r for r in ceilings if r.family == "sweep"]
    assert sorted({r.eps for r in sweep}) == [0.1, 0.25, 0.5, 1.0] and len(sweep) == 20
    assert all(r.n >= r.n0 and r.T == 10**5 and r.alpha_point == pytest.approx(0.01 / 40) for r in sweep)
    assert {r.n for r in sweep if r.eps == 0.1 and r.p == 12} == {43043}  # ⌈4096/(1 − e^{−0.1})⌉ (≈ 10.5m)
    left = [r for r in ceilings if r.family == "left"]
    assert [(r.p, r.n) for r in left] == [(p, n) for p, n, _ in left_points()[0]]
    assert all(r.alpha_point == pytest.approx(0.01 / 28) for r in left)


def test_abnormal_threshold_sits_above_expected_count_ceiling(ceilings):
    assert all(r.abnormal_above >= r.ceiling for r in ceilings)
    # p = 4 n = n₀ = 32 · T = 10⁵: ceiling 0.352 → the abnormal threshold sits above it
    r = next(r for r in ceilings if r.family == "existing" and r.eps == LN2 and (r.p, r.n) == (4, 32))
    assert r.ceiling == pytest.approx(0.352, abs=1e-3)
    assert r.abnormal_above > 0.352


def test_already_measured_eps_lb_never_exceeds_ceiling(ceilings):
    # overlapping points: full_grid (ln 2) + eps2_grid (ε = 2) at T = 10⁵ · α_point = 0.01/60 → 60 rows, all ≤ ceiling
    existing = [r for r in ceilings if r.family == "existing"]
    assert len(existing) == 60
    assert {r.verdict for r in existing} == {"≤ ceiling"}


def test_left_side_numeric_predictions_confirm_scrutinize_estimates():
    # review estimate 2026-12-08 (T = 10⁵ · α = 0.01/28) from the event "n+1 non-empty registers" (ct₁ = 0)
    expected = {(4, 2): 7.0, (4, 1): 7.9, (6, 8): 2.2, (6, 4): 5.7, (6, 2): 7.2, (8, 8): 2.7}
    rows = {(r.p, r.n): r for r in left_event_rows()}
    assert len(rows) == 14
    for key, r in rows.items():
        assert r.label == LABEL
        if key in expected:
            assert r.predicted_eps_lb_event == pytest.approx(expected[key], abs=0.05)
            assert r.event_exceeds_ln2
        else:  # the other 8 points: the event is expected < 1 time → this event cannot be read
            assert r.expected_count < 1 and r.predicted_eps_lb_event == 0.0 and not r.event_exceeds_ln2
    assert {p for (p, _), r in rows.items() if r.event_exceeds_ln2} == {4, 6, 8}  # "above ln 2 expected only for p ≤ 8"


@pytest.fixture(scope="module")
def exact():
    return exact_rows()


def test_exact_eps_at_new_eps_equals_eps_at_n0(exact):
    # true ε = max(ε, ln((n+1)/(n+1−m))) = ε exactly when n ≥ n₀ — confirmed at ε ∈ {0.1, 0.25, 1} (+ 0.5 of the sweep)
    sweep = [r for r in exact if r.eps in SWEEP_EPS]
    assert len(sweep) == 20
    for r in sweep:
        assert r.label == LABEL
        assert r.n >= r.n0 and r.add_item_loss_sup < r.eps
        assert r.eps_true == r.eps and r.remove_item_loss == pytest.approx(r.eps, abs=1e-15)


def test_exact_eps_at_ln2_reproduces_old_exact_grid_file(exact):
    old = {int(r["p"]): r for r in _csv("exact_eps_grid.csv") if r["role"] == "full_grid" and float(r["n_over_n0"]) == 1.0}
    got = {r.p: r for r in exact if r.eps == LN2}
    assert set(got) == set(old) == {4, 6, 8, 10, 12}
    for p, r in got.items():
        assert (r.n, r.eps_true, r.add_item_loss_sup) == (
            int(old[p]["n"]), float(old[p]["eps_true"]), float(old[p]["add_item_loss_sup"]))


def test_exact_witness_at_p4_matches_closed_form_at_new_eps(exact):
    # exact ratios of concrete states (not the formula): empty sketch = −ε exactly · all registers = 32 converges to sup from below
    for r in (r for r in exact if r.p == 4):
        assert r.witness_empty_log_ratio == pytest.approx(-r.eps, abs=1e-12)
        assert r.witness_all_equal_log_ratio < r.add_item_loss_sup
        assert r.add_item_loss_sup - r.witness_all_equal_log_ratio < 1e-6


def test_verdict_classifies_against_ceiling_and_abnormal_threshold():
    assert verdict(0.3, ceiling=0.35, abnormal_above=0.5) == "≤ ceiling"
    assert verdict(0.4, ceiling=0.35, abnormal_above=0.5) == "above ceiling within count noise"
    assert verdict(0.6, ceiling=0.35, abnormal_above=0.5) == "abnormally above"
    assert verdict(math.nan, ceiling=0.35, abnormal_above=0.5) == ""  # no result yet


def test_sweep_eps_half_at_n0_matches_old_eps05_results(ceilings, exact):
    # ε = 0.5 at n/n₀ = 1 already has results: exact ε in exact_eps_stretch (run eps05_grid) · J ceiling in j_ceiling_sketch
    # (T = 10⁵ but α_point = 0.01/60, not the sweep's 0.01/40 → compare n + the direction of the value, not exact values)
    old_exact = {int(r["p"]): r for r in _csv("exact_eps_stretch.csv")
                 if r["run"] == "eps05_grid" and 1.0 <= float(r["n_over_n0"]) < 1.1}
    got_exact = {r.p: r for r in exact if r.eps == 0.5}
    assert set(got_exact) == set(old_exact) == {4, 6, 8, 10, 12}
    for p, r in got_exact.items():
        assert (r.n, r.eps_true, r.add_item_loss_sup) == (
            int(old_exact[p]["n"]), float(old_exact[p]["eps_true"]), float(old_exact[p]["add_item_loss_sup"]))
    old_j = {int(r["p"]): r for r in _csv("j_ceiling_sketch.csv")
             if float(r["eps"]) == 0.5 and int(r["T"]) == 10**5 and float(r["n_over_n0"]) == 1.0}
    sweep = {r.p: r for r in ceilings if r.family == "sweep" and r.eps == 0.5}
    assert set(sweep) == {4, 6, 8, 10, 12}
    for p, r in sweep.items():
        assert r.n == int(old_j[p]["n"])
        assert r.ceiling >= float(old_j[p]["ceiling_j"])  # larger α_point → narrower CP → ceiling does not drop


def test_verdict_past_true_eps_is_a_guarantee_violation_not_just_abnormal():
    # 2026-12-09 (before any result came back): at n ≥ n₀ true ε = ε exactly → above ε = guarantee violated at 1−α (same stop check as runner)
    # p = 4 n = 32 ×10: abnormal_above 0.994 > ln 2 → a value of 0.8 used to be "within count noise", now it must stop
    assert verdict(0.8, ceiling=0.578, abnormal_above=0.994, eps_bound=LN2) == "above ε = guarantee violated (1−α) · stop and check"
    assert verdict(0.6, ceiling=0.578, abnormal_above=0.994, eps_bound=LN2) == "above ceiling within count noise"
    # the J ceiling is looser than the sketch in the add direction → can exceed ε at n ≥ n₀ (ε = 2 p = 4 n = 19: 6.3) · above ε must still stop, not "≤ ceiling"
    assert verdict(3.0, ceiling=6.3, abnormal_above=6.4, eps_bound=2.0) == "above ε = guarantee violated (1−α) · stop and check"
    # ε_bound = ∞ (n < n₀ · true ε = ∞) → the original criterion
    assert verdict(1.0, ceiling=0.578, abnormal_above=0.994, eps_bound=math.inf) == "abnormally above"


def test_abnormal_effective_caps_at_eps_only_where_n_reaches_n0(ceilings):
    for r in ceilings:
        if r.n_over_n0 >= 1:
            assert r.abnormal_effective == min(r.abnormal_above, r.eps)
        else:
            assert r.abnormal_effective == r.abnormal_above
    r = next(r for r in ceilings if r.family == "x10" and (r.p, r.n) == (4, 32))
    assert r.abnormal_effective == LN2 < r.abnormal_above


def test_left_point_p8_n16_may_exceed_ln2_via_other_events():
    # the support-mismatch event is expected 0.44 times (unreadable) but J ceiling 0.728 > ln 2 → other events can carry it above ln 2, not abnormal
    rows = left_event_rows()
    flagged = {(r.p, r.n) for r in rows if r.may_exceed_ln2_via_other_events}
    assert flagged == {(8, 16)}
    assert all(r.may_exceed_ln2_via_other_events == (r.ceiling_exceeds_ln2 and not r.event_exceeds_ln2) for r in rows)


def test_x10_and_sweep_points_that_may_exceed_eps_via_other_events(ceilings):
    # ×10 (T = 10⁶): p = 4 n = 16 → n+1 > m, no support-mismatch event, but ceiling 1.17 · p = 6 n = 16 → event expected 0.74 times
    # but ceiling 1.17 · p = 4 n = 4/8 → the event itself already exceeds ln 2 · the sweep is at n ≥ n₀ → above ε = violation, not "legitimate"
    flagged = {(r.family, r.p, r.n) for r in ceilings if r.may_exceed_eps_via_other_events and r.family != "existing"}
    assert flagged == {("x10", 4, 16), ("x10", 6, 16), ("left", 8, 16)}


def test_sweep_rows_persist_measured_eps_lb_and_all_sit_within_ceiling():
    # measured ε_LB of eps_sweep (multi-run · T = 10⁵ · α_point = 0.01/40) must be stored in the result file with its verdict → 20/20 ≤ ceiling
    measured = {(float(r["eps"]), int(r["p"]), int(r["n"])): float(r["eps_lb"]) for r in _csv("eps_sweep.csv")}
    sweep = [r for r in _csv("pred45_j_ceiling.csv") if r["family"] == "sweep"]
    assert len(sweep) == 20
    for r in sweep:
        assert float(r["eps_lb_measured"]) == measured[(float(r["eps"]), int(r["p"]), int(r["n"]))]
    assert {r["verdict"] for r in sweep} == {"≤ ceiling"}
