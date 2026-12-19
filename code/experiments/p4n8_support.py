"""Confirm support mismatch beyond the p=4 n=4 point — run the point p=4, n=8 (n/n₀ = ¼) with a pre-locked O

pure ε · Dickens Thm 2.4 + Alg 1b · ε = ln 2 · hash `keyed_mix` as in `full_grid`
O = "non-empty registers = n+1 = 9", one direction (D₀ ∈ O) · **no search set** — O is fixed by the mechanism `p4n4_mechanism`
explained, not learned from data → no sample splitting needed · ε_LB uses **direction O only** (`one_sided_eps_lb`), no max with O^C
→ the whole α_point goes to one direction (α/2 to each CP bound, as in `stats.eps_lb`)
D₁ has n items → at most n non-empty registers → ct₁ > 0 is impossible; if it happens = harness bug → raise, write nothing

α_point = 0.01/60 (as strict as `full_grid`) but **outside the `full_grid` family** — the locked grid was not reopened
New seeds, not those of `full_grid` → this point's data/keys do not overlap anything seen before · dirty working tree = no run (numbers must trace to a commit)
Output: `p4n8_support.csv` = 1 row (ct₀/ct₁/ε_LB/theory/binomial interval) · `p4n8_support_breakdown.csv` = per number of
non-empty registers (as in `p4n4_mechanism`) · a config JSON alongside each file
"""

import sys
import time
from dataclasses import asdict, dataclass

import numpy as np
from scipy.stats import binom

from dpsketch.audit.datasets import draw_distinct_uint64, neighbouring_datasets
from dpsketch.audit.grid import HASH_BACKENDS
from dpsketch.audit.summary import git_state, write_rows
from dpsketch.sketches import DownsampledHLL, n0, retention_prob
from dpsketch.stats import FAMILY_ALPHA, cp_lower, cp_upper
from experiments.p4n4_mechanism import BreakdownRow, register_breakdown
from experiments.runner import OUT_DIR, use_utf8_stdout

NAME = "p4n8_support"
FAMILY_NOTE = "outside the full_grid family · α_point = 0.01/60"
O_DESCRIPTION = "non-empty registers = exactly n+1 · locked in advance, no search set · one direction (D₀ ∈ O)"
BINOM_INTERVAL_LEVEL = 0.99


@dataclass(frozen=True)
class SupportPointConfig:
    """One point with O locked in advance (no search set) · enough to re-run and get exactly the same numbers"""

    p: int
    n_over_n0: float
    eps: float
    T: int  # trials per world (all of them eval)
    alpha_point: float
    data_seed: int
    key_seed: int
    hash_backend: str = "keyed_mix"

    @property
    def n0(self) -> float:
        return n0(self.p, self.eps)

    @property
    def n(self) -> int:
        return int(round(self.n_over_n0 * self.n0))


POINT = SupportPointConfig(
    p=4, n_over_n0=0.25, eps=float(np.log(2)), T=10**6,
    alpha_point=FAMILY_ALPHA / 60,  # set directly = as strict as full_grid (30 points × 2 directions) · not part of that family
    data_seed=20261109, key_seed=14,
)


@dataclass(frozen=True)
class SupportResult:
    ct0: int
    ct1: int
    eps_lb: float
    breakdown: list[BreakdownRow]


@dataclass(frozen=True)
class SupportSummaryRow:
    """One row of `p4n8_support.csv` · ct₀/ct₁ are in the row → ε_LB can be recomputed at another α without re-running trials"""

    claim_under_test: str
    p: int
    n: int
    n0: float
    n_over_n0: float
    eps: float
    hash_backend: str
    ct0: int
    ct1: int
    T: int
    alpha_point: float
    eps_lb: float
    theory_p_event: float
    theory_ct0: float
    theory_ct0_low: int
    theory_ct0_high: int
    theory_eps_lb: float


def support_event(states: np.ndarray, n: int) -> np.ndarray:
    """(T,) mask — True when exactly n+1 registers are non-empty · sees only the sketch state"""
    return np.count_nonzero(states, axis=1) == n + 1


def p_support_event(p: int, n: int, eps: float) -> float:
    """P(n+1 non-empty registers | D₀) = π₀^{n+1} · ∏_{i=0}^{n} (m−i)/m

    Alg 1b must keep all n+1 items, and they must all land in distinct registers (assuming a random-oracle hash)
    """
    m = 1 << p
    return retention_prob(eps) ** (n + 1) * float(np.prod([(m - i) / m for i in range(n + 1)]))


def one_sided_eps_lb(ct0, ct1, T, alpha) -> float:
    """ε_LB for direction O only = ln(CPlower(ct₀, α/2) / CPupper(ct₁, α/2)), clipped at 0 · k = 1

    For O and direction locked in advance — `stats.eps_lb` also maxes over O^C and spends the full α on each direction
    (so its real budget is 2α) · here the whole α goes to one direction
    """
    p0, p1 = cp_lower(ct0, T, alpha / 2), cp_upper(ct1, T, alpha / 2)
    return float(max(np.log(p0) - np.log(p1), 0.0)) if p0 > 0 else 0.0


def check_support_mismatch(ct1: int) -> None:
    """D₁ cannot produce n+1 registers → ct₁ > 0 means a harness bug; stop and report, never write results"""
    if ct1 > 0:
        raise RuntimeError(f"ct₁ = {ct1} > 0 — D₁ cannot produce n+1 non-empty registers · harness bug, stop and report")


def run_support_point(config: SupportPointConfig) -> SupportResult:
    """`rng_data`/`rng_seed` separate objects · seeds tied to (seed, p, n) as in `grid.run_point` · keys disjoint between the 2 worlds"""
    p, n = config.p, config.n
    rng_data = np.random.default_rng([config.data_seed, p, n])
    rng_seed = np.random.default_rng([config.key_seed, p, n])
    hash_fn = HASH_BACKENDS[config.hash_backend]
    d0, d1 = neighbouring_datasets(n, rng_data)
    keys0, keys1 = np.split(draw_distinct_uint64(rng_seed, 2 * config.T), 2)
    states0 = DownsampledHLL(d0, p, config.eps, hash=hash_fn).sample(keys0)
    states1 = DownsampledHLL(d1, p, config.eps, hash=hash_fn).sample(keys1)
    in_O0, in_O1 = support_event(states0, n), support_event(states1, n)
    ct0, ct1 = int(in_O0.sum()), int(in_O1.sum())
    check_support_mismatch(ct1)
    return SupportResult(
        ct0=ct0, ct1=ct1, eps_lb=one_sided_eps_lb(ct0, ct1, config.T, config.alpha_point),
        breakdown=register_breakdown(states0, states1, in_O0, in_O1),
    )


def main():
    use_utf8_stdout()
    git = git_state()  # before the run = the code that actually produces the numbers
    if git["dirty"]:
        sys.exit("🚨 working tree dirty — numbers would not trace back to a commit · commit/stash first, or run in a clean worktree")
    pt = POINT
    print(f"{NAME}: p={pt.p} n={pt.n} (n/n₀={pt.n_over_n0:g}) T={pt.T} α_point={pt.alpha_point:.3g} · {FAMILY_NOTE}")
    start = time.perf_counter()
    result = run_support_point(pt)

    p_event = p_support_event(pt.p, pt.n, pt.eps)
    lo, hi = (int(x) for x in binom.interval(BINOM_INTERVAL_LEVEL, pt.T, p_event))
    row = SupportSummaryRow(
        claim_under_test=DownsampledHLL.claim_under_test,
        p=pt.p, n=pt.n, n0=pt.n0, n_over_n0=pt.n_over_n0, eps=pt.eps, hash_backend=pt.hash_backend,
        ct0=result.ct0, ct1=result.ct1, T=pt.T, alpha_point=pt.alpha_point, eps_lb=result.eps_lb,
        theory_p_event=p_event, theory_ct0=p_event * pt.T, theory_ct0_low=lo, theory_ct0_high=hi,
        theory_eps_lb=one_sided_eps_lb(round(p_event * pt.T), 0, pt.T, pt.alpha_point),
    )
    config = {
        "point": asdict(pt),
        "family": FAMILY_NOTE,
        "O": O_DESCRIPTION,
        "eps_lb": "direction O only (one_sided_eps_lb) · the whole α_point, α/2 to each CP bound · k = 1",
        "theory_ct0_interval_level": BINOM_INTERVAL_LEVEL,
        "theory_eps_lb": "one_sided_eps_lb at ct₀ = round(theory_ct0), ct₁ = 0",
        "git": git,
    }
    paths = [*write_rows(NAME, [row], config, OUT_DIR), *write_rows(f"{NAME}_breakdown", result.breakdown, config, OUT_DIR)]

    inside = lo <= result.ct0 <= hi
    print(f"ct₀ = {result.ct0} · ct₁ = {result.ct1} ✅ (D₁ never reaches {pt.n + 1} registers) · ε_LB = {result.eps_lb:.4f} "
          f"({time.perf_counter() - start:.1f}s)")
    print(f"theory P = {p_event:.4e} → expected ct₀ ≈ {row.theory_ct0:.1f}, ε_LB ≈ {row.theory_eps_lb:.4f} · "
          f"binomial interval {BINOM_INTERVAL_LEVEL:.0%} = [{lo}, {hi}] → {'inside ✅' if inside else 'outside ⚠️'}")
    print("\nnon-empty regs  | D₀: all       in O | D₁: all       in O")
    for r in result.breakdown:
        print(f"{r.nonzero_registers:>15} | {r.n_d0:>9} {r.in_O_d0:>6} | {r.n_d1:>9} {r.in_O_d1:>6}")
    print("wrote " + "\n     ".join(str(path) for path in paths))


if __name__ == "__main__":
    main()
