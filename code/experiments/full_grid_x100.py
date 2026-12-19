"""full_grid ×100 — the same 30 points as `full_grid` at T_eval = 10⁷ (×100 the original · ×10 `full_grid_x10`) · new result file

pure ε · Dickens Thm 2.4 + Alg 1b · ε = ln 2 · p ∈ {4…12} × n/n₀ ∈ {⅛ … 4} · T_search = 10⁵ · T_eval = 10⁷
⚠️ Added **after seeing the results** of `full_grid` and `full_grid_x10` (decided 2026-12-11) → disclose this whenever it is reported
· the predicted J ceilings at T = 10⁷ were locked in `pred_x100` before the run (predicting that p ≥ 10 barely changes: ceiling ≤ 0.04)
family = 30 points × 2 directions = 60 → α_point = 0.01/60 · family separate from `full_grid` / `full_grid_x10` (α not pooled · citing together requires your own joint correction)
**T_search stays 10⁵** (not ×10): the search set is not chunked → 10⁶ at p = 12 would need roughly 50–70 GB RAM (cloud machine: 15 GB)
`eval_batch` = 20,000 (bounds RAM, does not change the numbers) · new seeds

Shards (`SHARDS`): expected cost ≈ 9.2 × that of ×10 (total T per world 1.01×10⁷ vs 1.1×10⁶) ≈ 50 CPU-hours · p12 n/n₀ = 4 alone ≈ 17 h
p ≥ 10 = one shard per point → commit after every heavy point (a killed container loses only the running point)
Run: `python -m experiments.shards run full_grid_x100 <shard>` → `python -m experiments.shards merge full_grid_x100`
"""

from dataclasses import replace

from dpsketch.audit import Family
from experiments.full_grid_x10 import GRID as X10_GRID

GRID = replace(X10_GRID, name="full_grid_x100", T_eval=10**7, data_seed=20261213, key_seed=33)
FAMILY = Family("full_grid_x100", (GRID,))

SHARDS: dict[str, list[str]] = {
    **{f"p{pt.p}_r{pt.n_over_n0:g}": [pt.key] for pt in FAMILY.points() if pt.p >= 10},
    **{f"p{p}": [pt.key for pt in FAMILY.points() if pt.p == p] for p in (4, 6, 8)},
}
