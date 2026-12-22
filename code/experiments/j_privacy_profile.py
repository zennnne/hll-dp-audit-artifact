"""Privacy profile through J — (ε', δ) for HLL + Dickens Alg 1b · under the ideal-hash model

**Why:** the true pure ε equals ε at n ≥ n₀, but only the empty sketch, of probability ≤ e^{−m}, attains it.
This asks how small δ is at smaller ε'.

**Reduction (same as `j_ceiling`):** under an ideal hash the sketch is a post-processing of J = the number of kept items
(J ~ Bin(n+1, π₀) under D₀, Bin(n, π₀) under D₁) → by post-processing, if the J pair is (ε', δ)-indistinguishable
then so is the sketch pair. So δ_J(ε') is an **upper bound** on the sketch's δ at ε' for this neighbouring pair (not its exact value).

δ_J(ε') = max over the 2 directions of the hockey-stick divergence:
  add    = Σ_j (P₀(j) − e^{ε'} P₁(j))₊
  remove = Σ_j (P₁(j) − e^{ε'} P₀(j))₊
computed in log space (the pmfs underflow at p = 12).

⚠️ A computation under the ideal-hash model, not an ε_LB · tests pure-ε mechanism Dickens Thm 2.4 + Alg 1b, not Dickens Thm 2.5
Run: `python -m experiments.j_privacy_profile` from `code/` → `results/summary/j_privacy_profile.{csv,config.json}`
"""

import math
import sys
from dataclasses import asdict, dataclass

import numpy as np
from scipy.special import logsumexp

from dpsketch.audit.summary import git_state, write_rows
from dpsketch.sketches import DownsampledHLL, n0
from experiments.j_ceiling import j_logpmfs
from experiments.runner import OUT_DIR, use_utf8_stdout

MODEL = "ideal random hash (not keyed_mix) · sketch = post-processing of J · D₀ = n+1 items, D₁ = n items"


@dataclass(frozen=True)
class ProfileConfig:
    name: str = "j_privacy_profile"
    ps: tuple[int, ...] = (4, 6, 8, 10, 12)
    n_over_n0s: tuple[int, ...] = (1, 2, 4)
    eps: float = math.log(2)
    eps_primes: tuple[float, ...] = (0.1, 0.2, 0.3, 0.5)


CONFIG = ProfileConfig()


def _log_hockey_stick(logp: np.ndarray, logq: np.ndarray, eps_prime: float) -> float:
    """ln Σ_j (p_j − e^{ε'} q_j)₊ · −inf when the sum is 0"""
    with np.errstate(divide="ignore", invalid="ignore"):
        # p − e^{ε'} q = p (1 − e^{ε' + ln q − ln p}) · positive only where ln p > ε' + ln q
        gap = eps_prime + logq - logp
        pos = (logp > -np.inf) & (gap < 0)
        if not pos.any():
            return -math.inf
        terms = logp[pos] + np.log(-np.expm1(gap[pos]))
    return float(logsumexp(terms))


def log_delta_j(n: int, eps: float, eps_prime: float) -> tuple[float, float]:
    """(ln δ_add, ln δ_remove) of the J pair at ε'"""
    log0, log1 = j_logpmfs(n, eps)
    return _log_hockey_stick(log0, log1, eps_prime), _log_hockey_stick(log1, log0, eps_prime)


@dataclass(frozen=True)
class ProfileRow:
    claim_under_test: str
    p: int
    n: int
    n0: float
    n_over_n0: float
    eps: float
    eps_prime: float
    log10_delta_add: float
    log10_delta_remove: float
    log10_delta: float  # max of the 2 directions = upper bound on the sketch's δ at ε'


def rows_for(cfg: ProfileConfig) -> list[ProfileRow]:
    rows = []
    for p in cfg.ps:
        n0_value = n0(p, cfg.eps)
        for k in cfg.n_over_n0s:
            n = math.ceil(k * n0_value)
            for e in cfg.eps_primes:
                la, lr = log_delta_j(n, cfg.eps, e)
                to10 = lambda x: x / math.log(10)
                rows.append(ProfileRow(DownsampledHLL.claim_under_test, p, n, n0_value, n / n0_value, cfg.eps, e,
                                       to10(la), to10(lr), to10(max(la, lr))))
    return rows


def main():
    use_utf8_stdout()
    git = git_state()
    if git["dirty"]:
        sys.exit("🚨 working tree dirty — numbers would not trace back to a commit · commit/stash first")
    rows = rows_for(CONFIG)
    for r in rows:
        print(f"p={r.p:>2} n={r.n:>6} ε'={r.eps_prime:.1f}  log10 δ: add {r.log10_delta_add:9.2f}  "
              f"remove {r.log10_delta_remove:9.2f}  max {r.log10_delta:9.2f}")
    config = {**asdict(CONFIG), "claim_under_test": DownsampledHLL.claim_under_test, "model": MODEL,
              "n_rule": "n = ceil((n/n0) * n0)",
              "meaning": "δ_J(ε') = max over directions of the hockey-stick divergence of the J pair · upper bound on the sketch's δ "
                         "under the ideal-hash model (post-processing) · a computation, not an ε_LB",
              "git": git}
    write_rows(CONFIG.name, rows, config, OUT_DIR)


if __name__ == "__main__":
    main()
