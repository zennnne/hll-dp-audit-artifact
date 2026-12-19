"""Part B — scorers on multi-version release states (width T·m) · see only states · fit returns a pure function"""

import inspect

import numpy as np
import pytest

from dpsketch.audit.scorers import (
    ChangedRegistersScorer, EstimateDiffScorer, HistogramLLRScorer, HLLEstimateScorer, LastVersionScorer,
)

M = 4  # small m so examples can be written by hand


def test_fit_sees_only_states_no_key():
    scorer = ChangedRegistersScorer(m=M)
    assert list(inspect.signature(scorer.fit).parameters) == ["states0", "states1"]
    assert list(inspect.signature(scorer.fit(None, None)).parameters) == ["states"]
    assert ChangedRegistersScorer.name == "registers_changed"


def test_counts_registers_changed_between_last_two_versions():
    #                S_1           S_2           S_3
    states = np.array([
        [0, 1, 2, 3,   0, 1, 2, 3,   0, 1, 2, 3],   # no change at all
        [0, 1, 2, 3,   0, 1, 2, 3,   4, 1, 5, 3],   # 2 registers changed
        [0, 0, 0, 0,   1, 1, 1, 1,   1, 1, 1, 2],   # S_1→S_2 changes 4 but the last pair changes 1
    ], dtype=np.uint8)
    score = ChangedRegistersScorer(m=M).fit(states, states)
    np.testing.assert_array_equal(score(states), [0, 2, 1])


def test_single_version_compares_against_empty_sketch():
    # T = 1 → previous version = empty sketch (S_0) → score = number of non-empty registers
    states = np.array([[0, 0, 0, 0], [3, 0, 1, 0], [1, 2, 3, 4]], dtype=np.uint8)
    score = ChangedRegistersScorer(m=M).fit(states, states)
    np.testing.assert_array_equal(score(states), [0, 2, 4])


def test_fitted_fn_is_pure_and_frozen_after_refit():
    rng = np.random.default_rng(0)
    s0 = rng.integers(0, 6, size=(50, 2 * M), dtype=np.uint8)
    s1 = rng.integers(0, 6, size=(50, 2 * M), dtype=np.uint8)
    probe = rng.integers(0, 6, size=(20, 2 * M), dtype=np.uint8)
    scorer = ChangedRegistersScorer(m=M)
    score = scorer.fit(s0, s1)
    before = score(probe)
    scorer.fit(s1, s0)
    np.testing.assert_array_equal(score(probe), before)
    np.testing.assert_array_equal(score(probe[5:9]), before[5:9])  # per row, independent of other rows


# ---- Ê difference between the last 2 versions + baseline adapter ----

def _states(rows, n_versions, seed=0):
    """Random states of width T·16 (m = 16 → `hll_estimate`/LLR actually work)"""
    return np.random.default_rng(seed).integers(0, 8, size=(rows, n_versions * 16), dtype=np.uint8)


def test_new_scorers_fit_sees_only_states_no_key():
    for scorer in (EstimateDiffScorer(16), LastVersionScorer(16, HLLEstimateScorer())):
        assert list(inspect.signature(scorer.fit).parameters) == ["states0", "states1"]
        states = _states(5, 2)
        assert list(inspect.signature(scorer.fit(states, states)).parameters) == ["states"]


def test_estimate_diff_uses_only_last_two_versions():
    v1 = np.full(16, 7, dtype=np.uint8)            # first version, should have no effect
    prev = np.zeros(16, dtype=np.uint8)            # empty sketch → Ê = 0
    last = np.array([0] * 8 + [1] * 8, dtype=np.uint8)  # 8 of 16 empty → Ê = 16·ln(16/8)
    states = np.stack([np.concatenate([v1, prev, last]), np.concatenate([v1, last, last])])
    score = EstimateDiffScorer(16).fit(states, states)
    np.testing.assert_allclose(score(states), [16 * np.log(2), 0.0])


def test_estimate_diff_single_version_equals_estimate():
    # T = 1 → previous version = empty sketch (Ê = 0) → score = Ê of the single version
    states = np.array([[0] * 8 + [1] * 8, [0] * 16], dtype=np.uint8)
    score = EstimateDiffScorer(16).fit(states, states)
    np.testing.assert_allclose(score(states), [16 * np.log(2), 0.0])


@pytest.mark.parametrize("inner", [HLLEstimateScorer, HistogramLLRScorer])
@pytest.mark.parametrize("n_versions", [1, 3])
def test_baseline_adapter_equals_part_a_scorer_on_last_version(inner, n_versions):
    s0, s1, probe = (_states(200, n_versions, seed) for seed in (1, 2, 3))
    adapted = LastVersionScorer(16, inner()).fit(s0, s1)(probe)
    part_a = inner().fit(s0[:, -16:], s1[:, -16:])(probe[:, -16:])
    np.testing.assert_array_equal(adapted, part_a)


def test_baseline_adapter_ignores_earlier_versions():
    states = _states(50, 3)
    changed = states.copy()
    changed[:, :32] = 0  # modify only S_1, S_2
    score = LastVersionScorer(16, HistogramLLRScorer()).fit(states, states[::-1])
    np.testing.assert_array_equal(score(changed), score(states))
    assert LastVersionScorer(16, HistogramLLRScorer()).name == "last_llr_histogram"
