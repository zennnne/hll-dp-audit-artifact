"""Stretch goal: p = 14 at ε = ln 2 — the multi-run audit with exactly the `full_grid` setting except p

pure ε · Dickens Thm 2.4 + Alg 1b · ε = ln 2 · p = 14 × n/n₀ ∈ {⅛, ¼, ½, 1, 2, 4} (n₀ = 2^15)
**Bonferroni family = this run alone**: 6 points × 2 directions = 12 → α_point = 0.01/12 · not pooled with the `full_grid` family
(full_grid.csv is untouched · citing both simultaneously requires your own joint correction over 72)
Cost (measured 2026-11-10 on this machine, ~0.38 µs per item·trial): point n/n₀ = 4 ≈ 3 h · whole run ≈ 6 CPU-hours (intentionally not run)
New seeds · `eval_batch` = evaluate the eval set in chunks, since the state is 10⁵ × 2^14 = 1.6 GB per world (numbers unchanged)
"""

import sys
from dataclasses import replace

from experiments.full_grid import GRID as FULL
from experiments.runner import report_violations, run_grid, use_utf8_stdout

GRID = replace(FULL, name="p14_grid", ps=(14,), data_seed=20261111, key_seed=21, eval_batch=10_000)  # FULL's ε = ln 2


def main():
    use_utf8_stdout()
    rows, _, _ = run_grid(GRID)
    if not report_violations(rows):
        sys.exit(1)


if __name__ == "__main__":
    main()
