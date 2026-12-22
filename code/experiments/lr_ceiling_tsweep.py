"""LR-scorer ceiling versus T at the running example — how much of the audit gap at T = 10⁶, 10⁷
comes from T itself, and how much from the scorer and T_search?

pure ε · Dickens Thm 2.4 + Alg 1b · ε = ln 2 · p = 4 · n = n₀ = 32 · under the ideal-hash model
Same computation as the ceiling step of `oracle_audit`, at larger T and with more states:
draw N states per world from the ideal model → exact LR score (`ExactLRScorer`, Neyman–Pearson optimal) → fraction of states in every
LR-threshold event → expected count = round(T·P) → ε_LB at α_point → max over thresholds × 2 threshold sides (+O^C inside `eps_lb`)

= the ε_LB that the optimal scorer would give if the best LR threshold were known and counts hit their expected values.
⚠️ Approximate, not a strict upper bound (P comes from Monte Carlo; picking the best threshold on the same sample is slightly optimistic).
MC spread is reported: the ceiling is also computed on each half of the sample.
Search over thresholds is coarse-to-fine (log-spaced ranks from both ends of the pooled sorted scores, then every rank near the best one),
because Clopper–Pearson on all ~10⁸ candidate thresholds is too slow · `oracle_audit.best_expected_event` = the exhaustive version
⚠️ A computation, not an ε_LB

Run: `python -m experiments.lr_ceiling_tsweep` from `code/` → `results/summary/lr_ceiling_tsweep.{csv,config.json}`
"""

import math
import sys
import time
from dataclasses import asdict, dataclass

import numpy as np

from dpsketch.audit.oracle import ExactLRScorer
from dpsketch.audit.summary import git_state, write_rows
from dpsketch.sketches import DownsampledHLL, n0
from dpsketch.stats import FAMILY_ALPHA
from dpsketch.stats import eps_lb
from experiments.oracle_audit import CeilingEvent, ideal_states
from experiments.runner import OUT_DIR, use_utf8_stdout

MODEL = "ideal random hash (not keyed_mix), unbounded rank · D₀ = n+1 items, D₁ = n items"


@dataclass(frozen=True)
class LRCeilingConfig:
    name: str = "lr_ceiling_tsweep"
    p: int = 4
    n: int = 32
    eps: float = math.log(2)
    Ts: tuple[int, ...] = (10**5, 10**6, 10**7)
    alpha_point: float = FAMILY_ALPHA / 60  # as in full_grid, full_grid_x10, full_grid_x100
    N: int = 4 * 10**7  # states per world
    seed: int = 20261222


CONFIG = LRCeilingConfig()


@dataclass(frozen=True)
class LRCeilingRow:
    claim_under_test: str
    p: int
    n: int
    n0: float
    eps: float
    T: int
    alpha_point: float
    N: int
    ceiling_lr: float  # on the full sample
    ceiling_lr_half_a: float  # on each half → MC spread
    ceiling_lr_half_b: float
    direction: str
    threshold: float
    p0: float
    p1: float


def _eval(sorted0, sorted1, cand, T, alpha):
    """ε_LB at expected counts for threshold events {score ≥ t} and {score < t} at each t in `cand`"""
    below0 = np.searchsorted(sorted0, cand, side="left") / len(sorted0)
    below1 = np.searchsorted(sorted1, cand, side="left") / len(sorted1)
    out = []
    for side, q0, q1 in ((">=", 1 - below0, 1 - below1), ("<", below0, below1)):
        e = eps_lb(np.round(T * q0).astype(np.int64), np.round(T * q1).astype(np.int64), T, alpha)
        out.append((side, e, q0, q1))
    return out


def best_event(s0, s1, T: int, alpha: float, ratio: float = 1.0005, window: float = 0.002) -> CeilingEvent:
    """Coarse-to-fine version of `oracle_audit.best_expected_event` on large samples"""
    sorted0, sorted1 = np.sort(s0), np.sort(s1)
    pooled = np.sort(np.concatenate([sorted0, sorted1]))
    M = len(pooled)
    steps = np.unique(np.round(ratio ** np.arange(int(math.log(M) / math.log(ratio)) + 1)).astype(np.int64)) - 1
    ranks = np.unique(np.concatenate([steps, M - 1 - steps]))
    ranks = ranks[(ranks >= 0) & (ranks < M)]
    best = None
    for _ in range(2):  # coarse, then every rank in a window around the best coarse rank
        cand = pooled[ranks]
        for side, e, q0, q1 in _eval(sorted0, sorted1, cand, T, alpha):
            i = int(np.argmax(e))
            if best is None or e[i] > best[0].eps_lb:
                best = (CeilingEvent(float(e[i]), float(cand[i]), side, float(q0[i]), float(q1[i])), int(ranks[i]))
        r = best[1]
        half = max(1000, int(window * min(r, M - 1 - r)))
        ranks = np.arange(max(0, r - half), min(M, r + half + 1))
    return best[0]


def _scores(cfg: LRCeilingConfig, world: int, score) -> np.ndarray:
    n_items = cfg.n + 1 if world == 0 else cfg.n
    chunk, out = 5 * 10**6, []
    for i, start in enumerate(range(0, cfg.N, chunk)):
        rng = np.random.default_rng([cfg.seed, world, i])
        out.append(score(ideal_states(n_items, cfg.p, cfg.eps, min(chunk, cfg.N - start), rng)))
    return np.concatenate(out)


def main():
    use_utf8_stdout()
    git = git_state()
    if git["dirty"]:
        sys.exit("🚨 working tree dirty — numbers would not trace back to a commit · commit/stash first")
    cfg = CONFIG
    start = time.perf_counter()
    score = ExactLRScorer(cfg.n, cfg.p, cfg.eps).fit(None, None)
    s0, s1 = _scores(cfg, 0, score), _scores(cfg, 1, score)
    h = cfg.N // 2
    rows = []
    for T in cfg.Ts:
        full = best_event(s0, s1, T, cfg.alpha_point)
        a = best_event(s0[:h], s1[:h], T, cfg.alpha_point).eps_lb
        b = best_event(s0[h:], s1[h:], T, cfg.alpha_point).eps_lb
        rows.append(LRCeilingRow(DownsampledHLL.claim_under_test, cfg.p, cfg.n, n0(cfg.p, cfg.eps), cfg.eps, T, cfg.alpha_point,
                                 cfg.N, full.eps_lb, a, b, full.direction, full.threshold, full.p0, full.p1))
        print(f"T={T:>9}: LR ceiling ≈ {full.eps_lb:.4f} (halves {a:.4f} / {b:.4f}) · {full.direction} {full.threshold:.4f} "
              f"P₀={full.p0:.4g} P₁={full.p1:.4g}", flush=True)
    seconds = time.perf_counter() - start
    config = {**asdict(cfg), "claim_under_test": DownsampledHLL.claim_under_test, "model": MODEL,
              "scorer": f"{ExactLRScorer.name} — exact ln P₀/P₁ under the model",
              "ceiling": "N states per world → fractions of LR-threshold events → count = round(T·P) → eps_lb at α_point · "
                         "max over thresholds × 2 sides · approximate, not a strict upper bound · halves = MC spread",
              "seconds": round(seconds), "git": git}
    write_rows(cfg.name, rows, config, OUT_DIR)


if __name__ == "__main__":
    main()
