"""3-point mini-grid — proves the config + traceability plumbing before running the full grid

pure ε · Dickens Thm 2.4 + Alg 1b · p = 6 · n/n₀ ∈ {½, 1, 2} (straddling n₀) · ε = ln 2 · T as in the main grid
Bonferroni family = 3 points × 2 directions → **never claim these numbers**: α_point does not match the reported grid (30 points)
"""

import numpy as np

from dpsketch.audit import GridConfig
from experiments.runner import run_grid, use_utf8_stdout

GRID = GridConfig(
    name="mini_grid",
    ps=(6,),
    n_over_n0s=(0.5, 1.0, 2.0),
    eps=float(np.log(2)),
    T_search=10**4,
    T_eval=10**5,
    data_seed=20260924,
    key_seed=8,
)


def main():
    use_utf8_stdout()
    run_grid(GRID)


if __name__ == "__main__":
    main()
