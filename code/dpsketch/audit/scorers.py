"""Scorers that plug into `multirun` — all see only the sketch state · RR bit · HLL `Ê` (baseline) · LLR on the histogram (main)
· Part B (state of width T·m): number of changed registers / difference in Ê between the last 2 versions · Part A scorer adapter on the last version

`fit` must not mutate the scorer — it returns a fitted score function instead (sample splitting by construction)
"""

import numpy as np
from scipy.optimize import minimize_scalar

from dpsketch.audit.multirun import Scorer
from dpsketch.sketches import hll_estimate
from dpsketch.sketches.hll import DEFAULT_CHUNK_CELLS


class OutputBitScorer:
    """score = the released bit — the optimal distinguisher for randomized response"""

    name = "output_bit"

    def fit(self, states0: np.ndarray, states1: np.ndarray):
        def score(states: np.ndarray) -> np.ndarray:
            return states[:, 0].astype(np.float64)

        return score


class HLLEstimateScorer:
    """score = HLL estimate Ê of the register state — the baseline · D₀ has one more item → higher Ê on average"""

    name = "hll_estimate"

    def fit(self, states0: np.ndarray, states1: np.ndarray):
        def score(states: np.ndarray) -> np.ndarray:
            return hll_estimate(states)

        return score


class HistogramLLRScorer:
    """score = log-likelihood ratio on the histogram of register values — the main multi-run scorer

    Under a random oracle the register vector is exchangeable → the histogram is a sufficient statistic (our inference)
    but P(hist|D) is a distribution over a space too large to estimate directly from T_search samples, so we reduce it with a
    **Poissonized HLL model**: the number of items landing in each register ~ Poisson(λ/m) independently, and ρ ~ geometric(½)
    truncated at 64−p+1 → P(reg ≤ v) = exp(−(λ/m)·P(ρ > v)) · under this model registers are iid → log P(hist|λ)
 Σ_v hist[v]·log q_λ(v) → LLR = Σ_v hist[v]·(log q_λ₀(v) − log q_λ₁(v)) (linear in the histogram)

    `fit` = MLE of λ₀, λ₁ from each world's search-set registers (one parameter each), then fixes per-value weights
    Why not estimate q(v) nonparametrically per value (count + smoothing): the worlds differ by 1 item → q₀/q₁ differ on the order of
    1/n, comparable to the per-value counting noise at T_search = 10⁴ → the weights would be mostly noise as n grows
    · the 1-parameter model pools all values to estimate a single λ
    Model misspecification (fixed n / binomial rather than Poisson, registers not exactly independent) can weaken the attack
    but cannot make ε_LB wrong — the eval set is separate and CP assumes nothing about the score
    """

    name = "llr_histogram"

    def fit(self, states0: np.ndarray, states1: np.ndarray):
        states0, states1 = np.asarray(states0), np.asarray(states1)
        m = states0.shape[1]
        weights = _poisson_log_q(poisson_rate_mle(states0), m) - _poisson_log_q(poisson_rate_mle(states1), m)

        def score(states: np.ndarray) -> np.ndarray:
            return _register_histogram(states, len(weights)) @ weights

        return score


class ChangedRegistersScorer:
    """Part B (S1) — score = number of registers that changed between the last 2 versions (S_{T−1} → S_T) · scorer of the first pair

    state = S_1..S_T concatenated (width T·m) from `NestedReleaseHLL` · `m` = per-version sketch size = an experimental
    parameter, not randomness → consistent with the key-blind rule · T = 1 → previous version = empty sketch → score = non-empty registers
    Nothing to learn: `fit` returns a fixed function (direction chosen by the harness on the search set)
    """

    name = "registers_changed"

    def __init__(self, m: int):
        self.m = m

    def fit(self, states0: np.ndarray, states1: np.ndarray):
        m = self.m  # fixed at fit time → the returned function does not refer to self

        def score(states: np.ndarray) -> np.ndarray:
            prev, last = _last_two_versions(states, m)
            return np.count_nonzero(last != prev, axis=1).astype(np.float64)

        return score


class EstimateDiffScorer:
    """Part B (S1) — score = Ê(S_T) − Ê(S_{T−1}) · scorer of the second pair · T = 1 → S_0 empty (Ê = 0) → score = Ê(S_1)

    Nothing to learn, like `ChangedRegistersScorer`
    """

    name = "estimate_diff"

    def __init__(self, m: int):
        self.m = m

    def fit(self, states0: np.ndarray, states1: np.ndarray):
        m = self.m

        def score(states: np.ndarray) -> np.ndarray:
            prev, last = _last_two_versions(states, m)
            return hll_estimate(last) - hll_estimate(prev)

        return score


class LastVersionScorer:
    """Part B (S1) — baseline adapter: takes the last version S_T and passes it to a Part A scorer (`inner`) for both fit and score"""

    def __init__(self, m: int, inner: Scorer):
        self.m = m
        self.inner = inner
        self.name = f"last_{inner.name}"

    def fit(self, states0: np.ndarray, states1: np.ndarray):
        m = self.m
        inner_score = self.inner.fit(np.asarray(states0)[:, -m:], np.asarray(states1)[:, -m:])

        def score(states: np.ndarray) -> np.ndarray:
            return inner_score(np.asarray(states)[:, -m:])

        return score


def _last_two_versions(states: np.ndarray, m: int) -> tuple[np.ndarray, np.ndarray]:
    """(S_{T−1}, S_T) from a state of width T·m · T = 1 → S_0 = empty sketch"""
    states = np.asarray(states)
    last = states[:, -m:]
    prev = states[:, -2 * m:-m] if states.shape[1] >= 2 * m else np.zeros_like(last)
    return prev, last


def poisson_rate_mle(states: np.ndarray) -> float:
    """λ̂ maximising the joint log-likelihood of all registers in all rows under the Poissonized HLL model (= an ML estimator of n)"""
    states = np.asarray(states)
    m = states.shape[1]
    counts = _register_histogram(states, _n_values(m)).sum(axis=0)
    upper = np.log(m) + (64 - _precision(m)) * np.log(2)  # beyond this λ every register is saturated
    result = minimize_scalar(
        lambda log_lam: -counts @ _poisson_log_q(np.exp(log_lam), m),
        bounds=(np.log(1e-6), upper), method="bounded", options={"xatol": 1e-10},
    )
    return float(np.exp(result.x))


def _poisson_log_q(lam: float, m: int) -> np.ndarray:
    """log P(register = v) for v ∈ [0, 64−p+1] under the model · written as exp·(−expm1) for stability when λ/m is small

    t_v = (λ/m)·P(ρ > v) · q(v) = e^{−t_v} − e^{−t_{v−1}} = e^{−t_v}·(1 − e^{−(t_{v−1} − t_v)}) · q(0) = e^{−t_0}
    """
    width = 64 - _precision(m)
    c = lam / m
    tail = np.concatenate([np.exp2(-np.arange(width + 1.0)), [0.0]])  # P(ρ > v) · v = width+1 → 0
    t = c * tail
    gap = np.concatenate([[np.inf], t[:-1] - t[1:]])
    with np.errstate(divide="ignore"):
        log_q = -t + np.log(-np.expm1(-gap))
    return np.maximum(log_q, np.log(np.finfo(np.float64).tiny))  # values the model calls impossible → finite weight


def _register_histogram(states: np.ndarray, n_values: int) -> np.ndarray:
    """(T, 2^p) → (T, n_values) count of registers with value v per row · integer counts → independent of register order

    Processed in row chunks — an intp index over the whole block (T=10⁵, p=12) takes several GB of RAM
    """
    states = np.asarray(states)
    hist = np.empty((len(states), n_values), dtype=np.int64)
    step = max(1, DEFAULT_CHUNK_CELLS // max(1, states.shape[1]))
    for start in range(0, len(states), step):
        chunk = states[start:start + step]
        flat = (np.arange(len(chunk))[:, None] * n_values + chunk.astype(np.intp)).reshape(-1)
        hist[start:start + len(chunk)] = np.bincount(flat, minlength=len(chunk) * n_values).reshape(-1, n_values)
    return hist


def _precision(m: int) -> int:
    return m.bit_length() - 1


def _n_values(m: int) -> int:
    return 64 - _precision(m) + 2  # register values ∈ [0, 64−p+1]
