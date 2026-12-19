"""Full 30-point multi-run grid = the numbers answering RQ1, Part A

pure ε · Dickens Thm 2.4 + Alg 1b · ε = ln 2 · p ∈ {4, 6, 8, 10, 12} × n/n₀ ∈ {⅛, ¼, ½, 1, 2, 4}
Bonferroni family = 30 points × 2 directions = 60 → α_point = 0.01/60 · scorer chosen from {Ê, LLR} on the search set
New seeds, not those of `mini_grid` — the overlapping p=6 points get data/keys not seen during the tracer run
"""

import sys

import numpy as np

from dpsketch.audit import GridConfig
from experiments.runner import report_violations, run_grid, use_utf8_stdout

GRID = GridConfig(
    name="full_grid",
    ps=(4, 6, 8, 10, 12),
    n_over_n0s=(0.125, 0.25, 0.5, 1.0, 2.0, 4.0),
    eps=float(np.log(2)),
    T_search=10**4,
    T_eval=10**5,
    data_seed=20260925,
    key_seed=9,
)


def main():
    use_utf8_stdout()
    rows, _, _ = run_grid(GRID)
    if not report_violations(rows):
        sys.exit(1)  # non-zero exit code → impossible to miss that we must stop


if __name__ == "__main__":
    main()
