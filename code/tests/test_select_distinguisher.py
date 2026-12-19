"""`select_distinguisher` — sample splitting by construction (Jagielski §4.1.1)

The signature takes only search-set states as input, so there is no way to "accidentally" feed it the eval set, whether the caller
means to or not — tested directly on this function (not through `multirun`) with fake states/scorers that record what they were called with
"""

import numpy as np
import pytest

from dpsketch.audit.multirun import Distinguisher, select_distinguisher
from dpsketch.stats import bonferroni_alpha

ALPHA_POINT = bonferroni_alpha(1)


class _RecordingScorer:
    """Fake scorer that records the states every time fit/score is called — used to check what select_distinguisher feeds it"""

    def __init__(self, name: str):
        self.name = name
        self.fit_calls: list[tuple[np.ndarray, np.ndarray]] = []
        self.score_calls: list[np.ndarray] = []

    def fit(self, states0: np.ndarray, states1: np.ndarray):
        self.fit_calls.append((states0.copy(), states1.copy()))

        def score(states: np.ndarray) -> np.ndarray:
            self.score_calls.append(states.copy())
            return states[:, 0].astype(np.float64)

        return score


def _bit_states(bits: np.ndarray) -> np.ndarray:
    return bits.astype(np.uint8)[:, None]


def test_select_distinguisher_fit_never_sees_more_than_the_search_arrays_given():
    search0, search1 = _bit_states(np.ones(50)), _bit_states(np.zeros(50))
    # the eval set is never passed to select_distinguisher — its size deliberately differs from the search set
    eval0, eval1 = _bit_states(np.full(999, 7)), _bit_states(np.full(999, 7))

    scorer = _RecordingScorer("bit")
    select_distinguisher(search0, search1, [scorer], ALPHA_POINT)

    # fit is called once, with exactly the search-set states (not a bit of eval)
    assert len(scorer.fit_calls) == 1
    got0, got1 = scorer.fit_calls[0]
    np.testing.assert_array_equal(got0, search0)
    np.testing.assert_array_equal(got1, search1)
    # score is called only during the threshold sweep on the search set — the length must always be 50, never eval's 999
    for called in scorer.score_calls:
        assert len(called) == 50 != len(eval0)


def test_select_distinguisher_picks_scorer_with_higher_search_eps():
    rng = np.random.default_rng(0)
    n = 2000
    # world 0: bit "1" more frequent, world 1: "0" more frequent — separable but not perfectly (like RR at small ε)
    search0 = _bit_states(rng.random(n) < 0.6)
    search1 = _bit_states(rng.random(n) < 0.4)

    class _ConstantScorer:
        """Gives every state the same score — cannot separate the worlds at all → ε_LB on search ≈ 0"""

        name = "constant"

        def fit(self, states0, states1):
            return lambda states: np.zeros(len(states))

    class _BitScorer:
        name = "bit"

        def fit(self, states0, states1):
            return lambda states: states[:, 0].astype(np.float64)

    chosen = select_distinguisher(search0, search1, [_ConstantScorer(), _BitScorer()], ALPHA_POINT)
    assert isinstance(chosen, Distinguisher)
    assert chosen.scorer == "bit"

    # swapping the order passed in must give the same result — the selection criterion is ε_LB, not the order in `scorers`
    chosen_reordered = select_distinguisher(search0, search1, [_BitScorer(), _ConstantScorer()], ALPHA_POINT)
    assert chosen_reordered.scorer == "bit"


def test_select_distinguisher_rejects_empty_scorers():
    states = np.zeros((10, 1), dtype=np.uint8)
    with pytest.raises(ValueError):
        select_distinguisher(states, states, [], 0.005)
