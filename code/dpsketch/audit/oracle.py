"""Oracle scorer = the true likelihood ratio ln P₀(s)/P₁(s) under the ideal-hash model — the Neyman–Pearson optimal distinguisher

pure ε · Dickens Thm 2.4 + Alg 1b · D₀ = n+1 distinct items · D₁ = n items · same model as `experiments/exact_eps.py`
The scorer sees only the sketch state · it may know D₀/D₁ (through n), like `HistogramLLRScorer` · `fit` learns nothing from the search set
→ drops into `multirun` in place of the usual scorers, and tells whether the audit gap comes from the scorer or from T

## Why not call `exact_eps.log_ratio` directly
That one is exact (Fraction + inclusion–exclusion on big ints) but slow (~8 ms/state at n = 128 · ~10⁵ distinct states per point)
Here the same formula is computed in float **without subtraction** → no cancellation:
each item is dropped (prob q = 1−π₀) or lands in register j with rank r (prob a·2^{−r}, a = π₀/m) · registers with s_j = 0 can receive no item
b_j[i] = P(a given set of i items all land in j and the max rank = s_j) = c_hi^i − c_lo^i (c_hi = a(1−2^{−s_j}), c_lo = a(1−2^{−s_j+1}))
→ A = binomial convolution of b_j over all non-empty registers (A[i] = P(a given set of i items produces exactly the non-empty registers of s))
→ P_N(s) = Σ_i C(N,i) A[i] q^{N−i} · every term ≥ 0 · b_j[i] is computed as c_hi^i·(−expm1(i·log1p(−a2^{−s}/c_hi))) to avoid cancellation at high s
b_j is divided by b_j[1] (a per-register constant → cancels in P₀/P₁) to avoid underflow · correctness is checked against the exact version in `tests/test_oracle_scorer.py`

`keyed_mix` ranks saturate at 64−p+1 but the model has no rank cap → saturated states are treated like ordinary ranks (probability ~2^{−60}, no effect on the numbers)
P₁ = 0 (non-empty registers > n · support mismatch) → +inf
"""

import math

import numpy as np

from dpsketch.sketches import retention_prob


class ExactLRScorer:
    """score = exact ln P₀(s)/P₁(s) under the ideal-hash model · high score = more like D₀ · independent of register order"""

    name = "exact_lr_oracle"

    def __init__(self, n: int, p: int, eps: float):
        self.n, self.p, self.eps = n, p, eps

    def fit(self, states0, states1):
        """Does not use the search set at all — the LR is known in advance from the model (oracle) · returns a function of the state only"""
        model = _LRModel(self.n, self.p, self.eps)

        def score(states: np.ndarray) -> np.ndarray:
            return model.log_ratio(states)

        return score


class _LRModel:
    def __init__(self, n: int, p: int, eps: float):
        self.n, self.m = n, 1 << p
        pi0 = retention_prob(eps)
        self.q = 1.0 - pi0
        self.a = pi0 / self.m
        self.trunc_len = n + 2  # A[i] is needed only for i ≤ N_max = n+1 · the convolution only flows upward → truncating here is exact
        i = np.arange(self.trunc_len)
        self.binom = np.array([[math.comb(r, c) for c in range(self.trunc_len)] for r in range(self.trunc_len)], dtype=np.float64)
        self.lower = np.subtract.outer(i, i)  # i − l
        self.mats: dict[int, np.ndarray] = {}
        self.cache: dict[tuple, float] = {}
        # final weights P_N = Σ_i C(N,i) q^{N−i} A[i] for N = n+1 (D₀) and N = n (D₁)
        self.tail = np.zeros((2, self.trunc_len))
        for row, N in enumerate((n + 1, n)):
            for k in range(N + 1):
                self.tail[row, k] = math.comb(N, k) * self.q ** (N - k)

    def _matrix(self, s: int) -> np.ndarray:
        """M[i, l] = C(i, l)·b[i−l] (b already divided by b[1]) · A_new = M @ A = add one register with value s"""
        if s not in self.mats:
            i = np.arange(self.trunc_len, dtype=np.float64)
            gap = self.a * 2.0 ** -s
            c_hi = self.a * (1.0 - 2.0 ** -s)
            with np.errstate(divide="ignore", invalid="ignore"):
                b = c_hi ** i * -np.expm1(i * np.log1p(-gap / c_hi))
            b[0] = 0.0
            b = b / b[1]
            lag = self.lower
            self.mats[s] = np.where(lag >= 0, self.binom * b[np.clip(lag, 0, None)], 0.0)
        return self.mats[s]

    def _state_log_ratio(self, key: tuple) -> float:
        A = np.zeros(self.trunc_len)
        A[0] = 1.0
        for s in key:
            if s:
                A = self._matrix(s) @ A
        p0, p1 = self.tail @ A
        with np.errstate(divide="ignore"):
            return float(np.log(p0) - np.log(p1))

    def log_ratio(self, states: np.ndarray) -> np.ndarray:
        states = np.sort(np.asarray(states), axis=1)
        uniq, inverse = np.unique(states, axis=0, return_inverse=True)
        values = np.empty(len(uniq))
        for idx, row in enumerate(uniq):
            key = tuple(int(v) for v in row)
            if key not in self.cache:
                self.cache[key] = self._state_log_ratio(key)
            values[idx] = self.cache[key]
        return values[np.reshape(inverse, -1)]
