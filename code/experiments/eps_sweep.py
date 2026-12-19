"""ε sweep at the n₀ column — real audits at ε smaller than ln 2, at n = n₀ for every p

pure ε · Dickens Thm 2.4 + Alg 1b · ε ∈ {0.1, 0.25, 0.5, 1} × p ∈ {4…12} at n/n₀ = 1 · T = 10⁴/10⁵ as in full_grid
**one family** of 20 points × 2 directions = 40 → α_point = 0.01/40 (`Family` · not 60 per ε as in `eps_grid`)
n₀ = 2^p/(1 − e^{−ε}) is not an integer → n = ⌈n₀⌉ (`n_from_ratio`) → every point is under the guarantee → the stop check inspects all 20 rows
One new seed set for the whole family — per-point seeds are tied to (seed, p, n) without ε → points are independent since (p, n) never repeats across ε (tested) · `eps_grid` at ε = 0.5 (30 points) is not run
ε = ln 2 and ε = 2 at n₀ already exist in `full_grid` / `eps2_grid` (different families · α not pooled)

One shard per ε (`eval_batch` = 20,000 as in `eps_grid` · bounds RAM, does not change the numbers) · cost ∝ n ∝ 1/(1 − e^{−ε}) · measured 2026-12-11: whole sweep ≈ 1 CPU-hour · ε = 0.1 ≈ half of it
Run: `python -m experiments.shards run eps_sweep <shard>` → `python -m experiments.shards merge eps_sweep`
"""

from dataclasses import replace

from dpsketch.audit import Family
from experiments.full_grid import GRID as FULL

EPSILONS = (0.1, 0.25, 0.5, 1.0)

FAMILY = Family(
    "eps_sweep",
    tuple(
        replace(FULL, name=f"eps_sweep_{eps:g}", eps=eps, n_over_n0s=(1.0,),
                data_seed=20261212, key_seed=32, eval_batch=20_000)
        for eps in EPSILONS
    ),
)

SHARDS: dict[str, list[str]] = {
    f"eps{grid.eps:g}": [pt.key for pt in grid.points()] for grid in FAMILY.grids
}
