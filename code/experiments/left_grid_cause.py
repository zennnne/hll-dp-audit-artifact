"""Cause attribution — the 4 left_grid points where O ≠ the support-mismatch event: T_search or the scorer?

pure ε · Dickens Thm 2.4 + Alg 1b · ε = ln 2 · hash `keyed_mix` · scorers {Ê, LLR} as in left_grid
Per point, build **one eval set** (T_eval = 10⁵ per world) + a search set of 10⁵ per world, then run 3 arms on the same eval set:
- `search_10000` = choose O from the first 10⁴ trials of the search set (same size as left_grid · replicates the effect with new seeds)
- `search_100000` = choose O from the full 10⁵ search set (differs from the first arm only in T_search)
- `event` = fixed O "n+1 non-empty registers" → the ε_LB this event gives on the same eval set
`same_O_as_event` = the arm's O coincides with the event on **every trial** of both worlds' eval sets (not just equal counts)
Columns `search_eps_*` = the selection criterion (ε_LB on the search set) of the chosen O vs of the event → **not a claimed ε_LB** (explains the selection)
family = 4 points × 3 arms × 2 directions = 24 → α_point = 0.01/24 · separate from left_grid (28), α not pooled · new seeds
Every point has n < 2ᵖ → true ε = ∞ · outside the guarantee · predictions locked in `tests/test_left_grid_cause.py` before the run

Run (from `code/`): `python -m experiments.left_grid_cause` → `results/summary/left_grid_cause.{csv,config.json}`
"""

import sys
import time
from dataclasses import asdict, dataclass
from enum import StrEnum

import numpy as np

from dpsketch.audit.datasets import draw_distinct_uint64, neighbouring_datasets
from dpsketch.audit.grid import HASH_BACKENDS, SCORERS as SCORER_CLASSES
from dpsketch.audit.multirun import select_distinguisher
from dpsketch.audit.summary import git_state, write_rows
from dpsketch.sketches import DownsampledHLL, n0
from dpsketch.stats import bonferroni_alpha, eps_lb
from experiments.p4n8_support import check_support_mismatch, support_event
from experiments.runner import OUT_DIR, use_utf8_stdout

NAME = "left_grid_cause"
EPS = float(np.log(2))
POINTS = ((4, 2), (4, 1), (6, 8), (8, 8))  # (p, n) of left_grid with ct₁ ≠ 0
T_SEARCH_ARMS = (10**4, 10**5)
T_EVAL = 10**5
SCORERS = ("hll_estimate", "llr_histogram")
HASH_BACKEND = "keyed_mix"
N_ARMS = len(T_SEARCH_ARMS) + 1
FAMILY_SIZE = len(POINTS) * N_ARMS * 2
ALPHA_POINT = bonferroni_alpha(len(POINTS) * N_ARMS)
DATA_SEED, KEY_SEED = 20261216, 64

# (range of the event arm's ct₀ at T_eval · does the 10⁴ arm's O equal the event (None = no prediction) · does the 10⁵ arm's O equal the event)
# range = β and 1−β quantiles of Bin(T_eval, P) with β = α_point under the ideal-hash model (not ε_LB) · reasoning → the test
PREDICTIONS = {
    (4, 2): ((9935, 10576), None, True),
    (4, 1): ((22991, 23886), None, True),
    (6, 8): ((75, 145), False, True),
    (8, 8): ((128, 215), False, True),
}


class Cause(StrEnum):
    """Per-point conclusion (rule locked before the run) — the 10⁴ / 10⁵ arms share the eval set and differ only in T_search"""

    T_SEARCH = "T_search"  # 10⁴ misses · 10⁵ finds the event
    SCORER = "scorer"  # 10⁵ still misses the event → not fixed by T_search ×10
    NOT_REPLICATED = "not attributable (10⁴ finds the event · left_grid not replicated)"


def cause(same_O_1e4: bool, same_O_1e5: bool) -> Cause:
    if not same_O_1e5:
        return Cause.SCORER
    return Cause.NOT_REPLICATED if same_O_1e4 else Cause.T_SEARCH


@dataclass(frozen=True)
class CauseRow:
    claim_under_test: str
    p: int
    n: int
    n0: float
    n_over_n0: float
    eps: float
    hash_backend: str
    arm: str
    T_search: int  # 0 = event arm (no search set)
    T_eval: int
    alpha_point: float
    scorer: str
    direction: str
    threshold: float
    ct0: int
    ct1: int
    eps_lb: float
    same_O_as_event: bool
    search_eps_selected: float  # selection criterion on the search set · not a claimed ε_LB
    search_eps_event: float  # the event's criterion on the same search set · not a claimed ε_LB


def _eps(ct0: int, ct1: int, T: int) -> float:
    return float(eps_lb(ct0, ct1, T, ALPHA_POINT))


def run_cause_point(p: int, n: int, T_search_arms=T_SEARCH_ARMS, T_eval=T_EVAL) -> list[CauseRow]:
    """3 arms on one eval set · `rng_data`/`rng_seed` separate objects · 4 disjoint key sets · scorers see only states"""
    rng_data = np.random.default_rng([DATA_SEED, p, n])
    rng_seed = np.random.default_rng([KEY_SEED, p, n])
    hash_fn = HASH_BACKENDS[HASH_BACKEND]
    d0, d1 = neighbouring_datasets(n, rng_data)
    mech0, mech1 = (DownsampledHLL(d, p, EPS, hash=hash_fn) for d in (d0, d1))
    T_s = max(T_search_arms)
    search_keys0, eval_keys0, search_keys1, eval_keys1 = np.split(
        draw_distinct_uint64(rng_seed, 2 * (T_s + T_eval)), np.cumsum([T_s, T_eval, T_s]))
    search0, search1 = mech0.sample(search_keys0), mech1.sample(search_keys1)
    eval0, eval1 = mech0.sample(eval_keys0), mech1.sample(eval_keys1)
    ev0, ev1 = support_event(eval0, n), support_event(eval1, n)
    check_support_mismatch(int(ev1.sum()))

    base = dict(claim_under_test=DownsampledHLL.claim_under_test, p=p, n=n, n0=n0(p, EPS), n_over_n0=n / n0(p, EPS),
                eps=EPS, hash_backend=HASH_BACKEND, T_eval=T_eval, alpha_point=ALPHA_POINT)
    rows = []
    for T in T_search_arms:
        s0, s1 = search0[:T], search1[:T]
        d = select_distinguisher(s0, s1, [SCORER_CLASSES[name]() for name in SCORERS], ALPHA_POINT)
        in0, in1 = d.in_O(eval0), d.in_O(eval1)
        ct0, ct1 = int(in0.sum()), int(in1.sum())
        rows.append(CauseRow(
            **base, arm=f"search_{T}", T_search=T, scorer=d.scorer, direction=d.direction, threshold=d.threshold,
            ct0=ct0, ct1=ct1, eps_lb=_eps(ct0, ct1, T_eval),
            same_O_as_event=bool(np.array_equal(in0, ev0) and np.array_equal(in1, ev1)),
            search_eps_selected=_eps(int(d.in_O(s0).sum()), int(d.in_O(s1).sum()), T),
            search_eps_event=_eps(int(support_event(s0, n).sum()), int(support_event(s1, n).sum()), T),
        ))
    ct0 = int(ev0.sum())
    rows.append(CauseRow(
        **base, arm="event", T_search=0, scorer="support_event", direction=">=", threshold=float(n + 1),
        ct0=ct0, ct1=0, eps_lb=_eps(ct0, 0, T_eval), same_O_as_event=True,
        search_eps_selected=float("nan"), search_eps_event=float("nan"),
    ))
    return rows


def main():
    use_utf8_stdout()
    git = git_state()  # before the run = the code that actually produces the numbers
    if git["dirty"]:
        sys.exit("🚨 working tree dirty — numbers would not trace back to a commit · commit before running")
    print(f"{NAME}: {len(POINTS)} points × {N_ARMS} arms · family {FAMILY_SIZE} · α_point = {ALPHA_POINT:.3g}")
    rows, seconds, causes = [], {}, {}
    for p, n in POINTS:
        start = time.perf_counter()
        point_rows = run_cause_point(p, n)
        seconds[f"p={p},n={n}"] = time.perf_counter() - start
        rows += point_rows
        for r in point_rows:
            print(f"p={p} n={n} {r.arm:>14} {r.scorer:>14} ct₀={r.ct0} ct₁={r.ct1} ε_LB={r.eps_lb:.3f} "
                  f"O=event:{r.same_O_as_event} search: chosen {r.search_eps_selected:.3f} / event {r.search_eps_event:.3f}")
        lo, hi = PREDICTIONS[(p, n)][0]
        inside = lo <= point_rows[-1].ct0 <= hi
        causes[f"p={p},n={n}"] = str(cause(point_rows[0].same_O_as_event, point_rows[1].same_O_as_event))
        print(f"   → cause: {causes[f'p={p},n={n}']} · event ct₀ within the locked range [{lo}, {hi}]: {inside} "
              f"({seconds[f'p={p},n={n}']:.1f}s)", flush=True)
    config = {
        "points": [list(pt) for pt in POINTS], "eps": EPS, "T_search_arms": list(T_SEARCH_ARMS), "T_eval": T_EVAL,
        "scorers": list(SCORERS), "hash_backend": HASH_BACKEND, "data_seed": DATA_SEED, "key_seed": KEY_SEED,
        "family_size": FAMILY_SIZE, "alpha_point": ALPHA_POINT,
        "family": "separate from left_grid (28) · α not pooled",
        "eval_set": "one eval set shared by all 3 arms per point · the 10⁴ arm = the first 10⁴ trials of the 10⁵ search set",
        "event_arm": "O = n+1 non-empty registers (fixed, no search set) · ε_LB = stats.eps_lb (max with O^C)",
        "search_eps": "selection criterion on the search set · not a claimed ε_LB",
        "predictions": {f"p={p},n={n}": list(v) for (p, n), v in PREDICTIONS.items()},
        "causes": causes, "seconds": seconds, "git": git,
    }
    paths = write_rows(NAME, rows, config, OUT_DIR)
    print("wrote " + "\n     ".join(str(path) for path in paths))


if __name__ == "__main__":
    main()
