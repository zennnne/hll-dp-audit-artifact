"""full_grid ×10 — the same 30 points as `full_grid` at T ×10 · new result file, does not overwrite `full_grid.csv`

pure ε · Dickens Thm 2.4 + Alg 1b · ε = ln 2 · p ∈ {4…12} × n/n₀ ∈ {⅛ … 4} · T_search = 10⁵ · T_eval = 10⁶
family = 30 points × 2 directions = 60 → α_point = 0.01/60 (unchanged) · new seeds (not reused from any grid with results)
⚠️ Added **after seeing the results** of `full_grid` (decided 2026-12-08) → disclose this whenever it is reported
Family separate from `full_grid` (α not pooled) · the earlier 10⁵ results remain alongside · citing both simultaneously requires your own joint correction
`eval_batch` = 20,000: unchunked state = T_eval × 2¹² uint8 ≈ 4.1 GB per world per call (p = 12) → OOM · does not change the numbers

Shards (`SHARDS`): measured on a cloud machine 2026-12-11 ≈ 0.16 µs per item·trial (cost ∝ n) · p = 12 uses ~7.4 GB RAM during the search set
→ heavy points get their own shard: p12 n/n₀ = 4 ≈ 3.2 h · rest of p12 ≈ 3.1 h · p ≤ 10 split into two chunks
Run: `python -m experiments.shards run full_grid_x10 <shard>` → `python -m experiments.shards merge full_grid_x10`
"""

from dataclasses import replace

from dpsketch.audit import Family
from experiments.full_grid import GRID as FULL

GRID = replace(
    FULL, name="full_grid_x10", T_search=10**5, T_eval=10**6,
    data_seed=20261211, key_seed=31, eval_batch=20_000,
)
FAMILY = Family("full_grid_x10", (GRID,))


def _keys(ps: tuple[int, ...], ratios: tuple[float, ...]) -> list[str]:
    return [pt.key for pt in FAMILY.points() if pt.p in ps and pt.n_over_n0 in ratios]


ALL_RATIOS = GRID.n_over_n0s
SHARDS: dict[str, list[str]] = {
    "p12_r4": _keys((12,), (4.0,)),
    "p12_rest": _keys((12,), (0.125, 0.25, 0.5, 1.0, 2.0)),
    "p10": _keys((10,), ALL_RATIOS),
    "p4_p8": _keys((4, 6, 8), ALL_RATIOS),
}
