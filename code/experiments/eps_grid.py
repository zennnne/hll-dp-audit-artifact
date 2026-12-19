"""Stretch goal: ε ∈ {0.5, 2} on the same p — the multi-run audit with exactly the `full_grid` setting except ε

pure ε · Dickens Thm 2.4 + Alg 1b · p ∈ {4, 6, 8, 10, 12} × n/n₀ ∈ {⅛ … 4} per ε · n₀ = 2^p/(1 − e^{−ε})
(π₀ = 1 − e^{−ε} is not ½ → n₀ is not an integer · n follows `PointConfig.n`: n/n₀ ≥ 1 rounds up → always n ≥ n₀ · < 1 rounds normally)
**Bonferroni family = per ε** (1 ε = 1 run = 1 CSV) of 30 points × 2 directions = 60 → α_point = 0.01/60 as in full_grid
Not pooled with the `full_grid` family or with the other ε (citing several simultaneously requires your own joint correction)
Cost (measured 2026-11-10, ~0.35 µs per item·trial): ε = 0.5 ≈ 2.3 h · ε = 2 ≈ 1 CPU-hour (cost ∝ Σn · small ε → large n₀)
New seeds per ε · run: `python -m experiments.eps_grid [0.5|2]` (no argument = both ε) · only ε = 2 was run
"""

import sys
from dataclasses import replace

from dpsketch.audit import GridConfig
from experiments.full_grid import GRID as FULL
from experiments.runner import report_violations, run_grid, use_utf8_stdout


def _grid(name: str, eps: float, data_seed: int, key_seed: int) -> GridConfig:
    return replace(FULL, name=name, eps=eps, data_seed=data_seed, key_seed=key_seed, eval_batch=20_000)


GRIDS: dict[float, GridConfig] = {
    0.5: _grid("eps05_grid", 0.5, data_seed=20261112, key_seed=22),
    2.0: _grid("eps2_grid", 2.0, data_seed=20261113, key_seed=23),
}


def main():
    use_utf8_stdout()
    chosen = [GRIDS[float(a)] for a in sys.argv[1:]] or list(GRIDS.values())
    ok = True
    for grid in chosen:
        rows, _, _ = run_grid(grid)
        ok &= report_violations(rows)
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
