"""Full multi-run grid — config matches the spec + grid runner + stop check when ε_LB > ε on the n > n₀ side"""

from dataclasses import replace

import numpy as np
import pytest

from dpsketch.audit import GridConfig, SummaryRow, read_summary
from experiments.full_grid import GRID
from experiments.mini_grid import GRID as MINI_GRID
from experiments.runner import guarantee_violations, run_grid

LN2 = float(np.log(2))


def test_full_grid_matches_i6():
    assert GRID.ps == (4, 6, 8, 10, 12)
    assert GRID.n_over_n0s == (0.125, 0.25, 0.5, 1.0, 2.0, 4.0)
    assert GRID.eps == LN2
    assert (GRID.T_search, GRID.T_eval) == (10**4, 10**5)
    assert GRID.n_points == 30
    assert GRID.family_size == 60
    assert GRID.alpha_point == pytest.approx(0.01 / 60)
    assert set(GRID.scorers) == {"hll_estimate", "llr_histogram"}
    assert [pt.n for pt in GRID.points()[:6]] == [4, 8, 16, 32, 64, 128]  # p=4 → n₀ = 32


def test_full_grid_uses_fresh_seeds_not_the_tracer_ones():
    # points overlapping mini_grid (p=6) must get new data/keys, not numbers already seen during the tracer run
    assert GRID.data_seed != MINI_GRID.data_seed
    assert GRID.key_seed != MINI_GRID.key_seed


def _tiny():
    return GridConfig(
        name="tiny", ps=(4,), n_over_n0s=(0.5, 2.0), eps=LN2,
        T_search=2000, T_eval=3000, data_seed=1, key_seed=2,
    )


def test_run_grid_writes_one_row_per_point(tmp_path):
    grid = _tiny()
    rows, csv_path, json_path = run_grid(grid, tmp_path)
    assert [(r.p, r.n_over_n0) for r in rows] == [(4, 0.5), (4, 2.0)]
    assert json_path.exists()
    assert [rec["eps_lb"] for rec in read_summary(csv_path)] == [r.eps_lb for r in rows]


def _row(n_over_n0, eps_lb):
    return SummaryRow(
        claim_under_test="pure ε · Dickens Thm 2.4 + Alg 1b", p=4, n=int(32 * n_over_n0), n0=32.0,
        n_over_n0=n_over_n0, eps=LN2, hash_backend="keyed_mix", scorer="hll_estimate", direction=">=",
        threshold=0.0, ct0=0, ct1=0, T_search=1, T_eval=1, alpha_point=0.01, eps_lb=eps_lb, auc=0.5,
    )


def test_guarantee_violations_flags_only_n_at_or_above_n0():
    below, above = _row(0.5, 0.1), _row(2.0, 0.1)
    assert guarantee_violations([below, above]) == []
    # no guarantee for n < n₀ → ε_LB > ε is not a violation
    assert guarantee_violations([replace(below, eps_lb=2.0)]) == []
    bad = replace(above, eps_lb=above.eps + 1e-9)
    assert guarantee_violations([below, bad]) == [bad]


def test_guarantee_violations_covers_n_equal_n0():
    # n = n₀ is under the guarantee via Cor 2.7 → the ε sweep (only n/n₀ = 1) must be checked
    at_n0 = _row(1.0, LN2 + 1e-9)
    assert guarantee_violations([at_n0]) == [at_n0]
