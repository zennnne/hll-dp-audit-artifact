"""RR sanity gate — the multi-run harness must return ε_LB ≤ true ε on a mechanism with known ε

Runs through the real `multirun` (sample splitting + max O^C + α_point), not the estimator directly
All 3 criteria: never above ε (item 1) · sharper as T grows + ≥ 0.9ε at T=10⁵ (item 2) · CI coverage (item 3)
"""

from functools import cache

import numpy as np
import pytest

from dpsketch.audit import OutputBitScorer, multirun
from dpsketch.audit.multirun import _auc
from dpsketch.sketches import RandomizedResponse
from dpsketch.stats import bonferroni_alpha

ALPHA_POINT = bonferroni_alpha(1)
GRID_SEED = 20260923
COVERAGE_SEED = 20260924
EPS_GRID = [0.5, 1.0, 2.0, 4.0]
T_GRID = [10**3, 10**4, 10**5]


def _audit_rr(eps, T, seed):
    return multirun(
        RandomizedResponse(bit=1, eps=eps),  # D₀
        RandomizedResponse(bit=0, eps=eps),  # D₁
        [OutputBitScorer()],
        T_search=T,
        T_eval=T,
        alpha_point=ALPHA_POINT,
        rng_seed=np.random.default_rng(seed),
    )


@cache
def _grid_audit(eps, T):
    # grid results shared by several tests — separate from `_audit_rr` so the determinism test is not fooled by the cache
    return _audit_rr(eps, T, seed=GRID_SEED)


@pytest.mark.parametrize("T", T_GRID)
@pytest.mark.parametrize("eps", EPS_GRID)
def test_rr_eps_lb_never_exceeds_true_eps(eps, T):
    result = _grid_audit(eps, T)
    assert result.T_eval == T
    assert result.eps_lb <= eps
    # guards against a falsely green gate from a harness that always returns 0 — RR has a clear signal in every case here
    assert result.eps_lb > 0


@pytest.mark.parametrize("eps", EPS_GRID)
def test_rr_eps_lb_does_not_decrease_as_T_grows(eps):
    eps_lbs = [_grid_audit(eps, T).eps_lb for T in T_GRID]
    assert eps_lbs == sorted(eps_lbs), f"ε={eps}: ε_LB over T={T_GRID} = {eps_lbs}"


@pytest.mark.parametrize("eps", EPS_GRID)
def test_rr_eps_lb_is_sharp_at_largest_T(eps):
    # conservative alone is not enough — a harness returning values that are too low would also hide HLL's looseness
    assert _grid_audit(eps, T_GRID[-1]).eps_lb >= 0.9 * eps


def test_rr_eps_lb_exceeds_eps_at_most_claimed_rate():
    # CP at α_point per direction × 2 directions → P[ε_LB > ε] ≤ 2·α_point = 1% · allowing for the noise of 2000 runs: 1.5%
    # checks only "not above", not "equal to" α: on RR the actual rate ≈ 0 since both p̂₀ and p̂₁ must miss together
    # (the union bound is very loose) → this test catches α loose by ~20×, but is insensitive to a lost α/2 or ×2 directions
    eps, T, n_runs = 1.0, 10**3, 2000
    rng = np.random.default_rng(COVERAGE_SEED)
    mech0, mech1 = RandomizedResponse(bit=1, eps=eps), RandomizedResponse(bit=0, eps=eps)
    eps_lbs = np.array([
        multirun(mech0, mech1, [OutputBitScorer()], T_search=T, T_eval=T,
                 alpha_point=ALPHA_POINT, rng_seed=rng).eps_lb
        for _ in range(n_runs)
    ])
    assert np.mean(eps_lbs > eps) <= 0.015


def test_multirun_is_deterministic_under_fixed_seed():
    assert _audit_rr(1.0, 10**3, seed=7) == _audit_rr(1.0, 10**3, seed=7)


def test_multirun_flips_orientation_when_d1_scores_higher():
    # swap the two worlds' bits: D₀ lands in output=1 less often → direction "<" must be chosen on search and still catch the signal
    result = multirun(
        RandomizedResponse(bit=0, eps=2.0),
        RandomizedResponse(bit=1, eps=2.0),
        [OutputBitScorer()],
        T_search=10**4,
        T_eval=10**4,
        alpha_point=ALPHA_POINT,
        rng_seed=np.random.default_rng(1),
    )
    assert result.direction == "<"
    assert 0 < result.eps_lb <= 2.0


class _KeyRecorder:
    """Fake mechanism that records every key it receives — checks that the harness hands out keys by the rules"""

    def __init__(self):
        self.batches = []

    def sample(self, keys):
        self.batches.append(keys.copy())
        return (keys % 2).astype(np.uint8)[:, None]


def test_keys_split_disjoint_and_worlds_independent():
    mech0, mech1 = _KeyRecorder(), _KeyRecorder()
    multirun(mech0, mech1, [OutputBitScorer()], T_search=500, T_eval=700,
             alpha_point=ALPHA_POINT, rng_seed=np.random.default_rng(3))

    (s0, e0), (s1, e1) = mech0.batches, mech1.batches
    assert (len(s0), len(e0), len(s1), len(e1)) == (500, 700, 500, 700)
    for keys in (s0, e0, s1, e1):
        assert keys.dtype == np.uint64
    all_keys = np.concatenate([s0, e0, s1, e1])
    assert len(np.unique(all_keys)) == len(all_keys)


# --- several scorers mixed in multirun -------------------------------------------

class _NoiseScorer:
    """Decoy scorer that ignores state content: random but fixed scores depending on input length (certainly key-blind)

    checks that `select_distinguisher` does not pick a signal-free scorer when a better one is available
    """

    name = "noise"

    def fit(self, states0: np.ndarray, states1: np.ndarray):
        def score(states: np.ndarray) -> np.ndarray:
            return np.random.default_rng(len(states)).random(len(states))

        return score


def test_multirun_selects_signal_scorer_over_noise():
    eps, T = 2.0, 10**4
    result = multirun(
        RandomizedResponse(bit=1, eps=eps),
        RandomizedResponse(bit=0, eps=eps),
        [OutputBitScorer(), _NoiseScorer()],
        T_search=T,
        T_eval=T,
        alpha_point=ALPHA_POINT,
        rng_seed=np.random.default_rng(11),
    )
    assert result.scorer == "output_bit"
    assert 0 < result.eps_lb <= eps


# --- AUC (report-only, never enters selection or ε) ------------------------------

def test_auc_well_above_half_when_worlds_separable():
    result = _audit_rr(4.0, 10**4, seed=42)
    assert result.auc > 0.9


def test_auc_near_half_when_worlds_identical():
    # identical worlds → no separation at all → AUC must hover near ½ whichever direction is chosen on search
    eps = 2.0
    result = multirun(
        RandomizedResponse(bit=1, eps=eps),
        RandomizedResponse(bit=1, eps=eps),
        [OutputBitScorer()],
        T_search=10**4,
        T_eval=10**4,
        alpha_point=ALPHA_POINT,
        rng_seed=np.random.default_rng(5),
    )
    assert abs(result.auc - 0.5) < 0.05


def test_auc_counts_ties_as_half():
    # 3×3 = 9 pairs (a from scores0, b from scores1): 2 losses, 5 wins, 2 ties (a tie counts ½ per pair)
    # → AUC = (5 + 2×0.5) / 9 = 6/9
    scores0 = np.array([1.0, 2.0, 3.0])
    scores1 = np.array([2.0, 2.0, 0.5])
    assert np.isclose(_auc(scores0, scores1, ">="), 6 / 9)
    assert np.isclose(_auc(scores0, scores1, "<"), 1 - 6 / 9)
