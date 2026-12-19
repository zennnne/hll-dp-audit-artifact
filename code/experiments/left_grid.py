"""Left extension — n/n₀ ∈ {1/16, 1/32, 1/64} × p ∈ {4…12} at ε = ln 2

pure ε · Dickens Thm 2.4 + Alg 1b · T = 10⁴/10⁵ as in full_grid · new result file, does not overwrite `full_grid.csv`
n = round(n/n₀ · n₀) ≥ 1 · duplicate (p, n) removed: p = 4 at 1/64 → n = 0.5 → 1 = same as 1/32 → 14 points remain
→ family 28 → α_point = 0.01/28 (separate from full_grid · α not pooled) · one new seed set (points are independent since (p, n) never repeats)
⚠️ Added **after seeing the results** of `full_grid` (decided 2026-12-08) · predictions locked before the run in `pred45_left_events`
Every point has n < 2ᵖ < n₀ → true ε = ∞ · outside the guarantee → the stop check (n ≥ n₀) has no rows to inspect — intended, not a wrong family
ε_LB above ln 2 here = a lower bound, not the true ε (points with ct₁ = 0 are capped by T + CP), and it **contradicts no guarantee** (these points are outside its scope)

Run (from `code/` · about 1 minute): `python -m experiments.left_grid` → `results/shards/left_grid/all/` → `results/summary/left_grid.*`
"""

from dataclasses import replace

from dpsketch.audit import Family
from experiments.full_grid import GRID as FULL
from experiments.runner import merge_shards, run_shard, use_utf8_stdout

_SEEDS = dict(data_seed=20261215, key_seed=35)
FAMILY = Family(
    "left_grid",
    (
        replace(FULL, name="left_grid_p4", ps=(4,), n_over_n0s=(1 / 16, 1 / 32), **_SEEDS),
        replace(FULL, name="left_grid", ps=(6, 8, 10, 12), n_over_n0s=(1 / 16, 1 / 32, 1 / 64), **_SEEDS),
    ),
)


def main():
    use_utf8_stdout()
    run_shard(FAMILY, "all", [pt.key for pt in FAMILY.points()])
    merge_shards(FAMILY)


if __name__ == "__main__":
    main()
