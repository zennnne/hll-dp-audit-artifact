"""Locks the config of the left extension before the run — n/n₀ ∈ {1/16, 1/32, 1/64} (pure ε · Dickens Thm 2.4 + Alg 1b)

Expected values are literals from the spec / ticket / `pred45_left_events.csv` (not recomputed with the code's own formula)
"""

import json
from pathlib import Path

import numpy as np
import pytest

from experiments.left_grid import FAMILY

LN2 = float(np.log(2))
SUMMARY = Path(__file__).resolve().parent.parent / "results" / "summary"

# n₀ = 2^{p+1} at ε = ln 2 → n = round(n/n₀ · n₀) · p = 4 at 1/64 → 0.5 → forced ≥ 1 = same n as 1/32 → removed
EXPECTED_PN = {
    (4, 2), (4, 1),
    (6, 8), (6, 4), (6, 2),
    (8, 32), (8, 16), (8, 8),
    (10, 128), (10, 64), (10, 32),
    (12, 512), (12, 256), (12, 128),
}


def test_left_grid_is_the_14_locked_points_after_dropping_duplicates():
    assert FAMILY.name == "left_grid"
    assert {(pt.p, pt.n) for pt in FAMILY.points()} == EXPECTED_PN
    assert FAMILY.n_points == 14
    assert {pt.n_over_n0 for pt in FAMILY.points() if pt.p == 4} == {1 / 16, 1 / 32}
    assert all(pt.n < pt.n0 for pt in FAMILY.points())  # every point outside the guarantee (true ε = ∞)


def test_left_grid_family_is_28_with_alpha_point_0_01_over_28():
    assert FAMILY.family_size == 28
    assert FAMILY.alpha_point == pytest.approx(0.01 / 28)
    assert all(pt.alpha_point == FAMILY.alpha_point for pt in FAMILY.points())


def test_left_grid_uses_ln2_and_the_full_grid_trial_counts():
    for grid in FAMILY.grids:
        assert grid.eps == LN2
        assert (grid.T_search, grid.T_eval) == (10**4, 10**5)  # same as full_grid · matches the T of pred45's left points
        assert set(grid.scorers) == {"hll_estimate", "llr_histogram"}
        assert grid.hash_backend == "keyed_mix"


def _seeds(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("data_seed", "key_seed") and isinstance(v, int):
                yield k, v
            else:
                yield from _seeds(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _seeds(v)


def test_left_grid_seed_is_new():
    used = {s for path in SUMMARY.glob("*.config.json") if path.name != f"{FAMILY.name}.config.json"
            for s in _seeds(json.loads(path.read_text(encoding="utf-8")))}
    assert ("data_seed", 20260925) in used  # full_grid was really read
    assert len({(g.data_seed, g.key_seed) for g in FAMILY.grids}) == 1  # one family, one seed
    for grid in FAMILY.grids:
        assert ("data_seed", grid.data_seed) not in used
        assert ("key_seed", grid.key_seed) not in used
