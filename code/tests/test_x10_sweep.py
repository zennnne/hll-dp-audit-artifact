"""Locks the config before the run — full_grid ×10 + ε sweep (pure ε · Dickens Thm 2.4 + Alg 1b)

Expected values are literals from the spec / ticket (not recomputed with the code's own formula) · new seeds that collide with no grid that has results
"""

import json
from pathlib import Path

import numpy as np
import pytest

from experiments.eps_sweep import FAMILY as SWEEP, SHARDS as SWEEP_SHARDS
from experiments.full_grid_x10 import FAMILY as X10, SHARDS as X10_SHARDS

LN2 = float(np.log(2))
SUMMARY = Path(__file__).resolve().parent.parent / "results" / "summary"


def test_x10_is_the_full_grid_with_ten_times_the_trials():
    (grid,) = X10.grids
    assert X10.name == "full_grid_x10"
    assert grid.ps == (4, 6, 8, 10, 12)
    assert grid.n_over_n0s == (0.125, 0.25, 0.5, 1.0, 2.0, 4.0)
    assert grid.eps == LN2
    assert (grid.T_search, grid.T_eval) == (10**5, 10**6)
    assert X10.n_points == 30
    assert X10.family_size == 60
    assert X10.alpha_point == pytest.approx(0.01 / 60)
    assert set(grid.scorers) == {"hll_estimate", "llr_histogram"}
    assert grid.eval_batch == 20_000  # T_eval 10⁶ × 2¹² uint8 ≈ 4.1 GB per world unchunked → OOM
    ns = {(pt.p, pt.n) for pt in X10.points()}
    assert {n for p, n in ns if p == 4} == {4, 8, 16, 32, 64, 128}  # n₀ = 32
    assert {n for p, n in ns if p == 12} == {1024, 2048, 4096, 8192, 16384, 32768}  # n₀ = 8192


def test_sweep_is_one_family_of_four_eps_at_n0():
    assert SWEEP.name == "eps_sweep"
    assert [g.eps for g in SWEEP.grids] == [0.1, 0.25, 0.5, 1.0]
    for grid in SWEEP.grids:
        assert grid.ps == (4, 6, 8, 10, 12)
        assert grid.n_over_n0s == (1.0,)
        assert (grid.T_search, grid.T_eval) == (10**4, 10**5)  # same as full_grid
        assert set(grid.scorers) == {"hll_estimate", "llr_histogram"}
    assert SWEEP.n_points == 20
    assert SWEEP.family_size == 40
    assert SWEEP.alpha_point == pytest.approx(0.01 / 40)
    assert all(pt.alpha_point == SWEEP.alpha_point for pt in SWEEP.points())
    assert len({(g.data_seed, g.key_seed) for g in SWEEP.grids}) == 1  # one family, one seed


def test_sweep_rounds_n_up_so_every_point_is_under_the_guarantee():
    # n₀ = 2^p / (1 − e^{−ε}) is not an integer → n/n₀ ≥ 1 rounds up (n ≥ n₀) · expected values computed by hand
    n = {(pt.eps, pt.p): pt.n for pt in SWEEP.points()}
    assert n[(0.1, 4)] == 169      # 16 / 0.0951626 = 168.13
    assert n[(0.1, 12)] == 43043   # 4096 / 0.0951626 = 43042.4
    assert n[(0.25, 4)] == 73      # 16 / 0.221199 = 72.33
    assert n[(0.5, 6)] == 163      # 64 / 0.393469 = 162.66
    assert n[(1.0, 4)] == 26       # 16 / 0.632121 = 25.31
    assert n[(1.0, 12)] == 6480    # 4096 / 0.632121 = 6479.8
    assert all(pt.n >= pt.n0 for pt in SWEEP.points())


def _seeds_with_results() -> set[tuple[str, int]]:
    """Seeds of every grid/family that already has results in `results/summary/` (except this ticket's own)"""
    seeds = set()
    for path in SUMMARY.glob("*.config.json"):
        if path.name in {f"{X10.name}.config.json", f"{SWEEP.name}.config.json"}:
            continue
        text = path.read_text(encoding="utf-8")
        for field in ("data_seed", "key_seed"):
            seeds |= {(field, int(v)) for v in _find_all(json.loads(text), field)}
    return seeds


def _find_all(obj, field):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == field and isinstance(v, int):
                yield v
            else:
                yield from _find_all(v, field)
    elif isinstance(obj, list):
        for v in obj:
            yield from _find_all(v, field)


@pytest.mark.parametrize("family", [X10, SWEEP], ids=lambda f: f.name)
def test_new_seeds_do_not_collide_with_any_grid_that_has_results(family):
    used = _seeds_with_results()
    assert ("data_seed", 20260925) in used and ("key_seed", 9) in used  # full_grid was really read
    for grid in family.grids:
        assert ("data_seed", grid.data_seed) not in used
        assert ("key_seed", grid.key_seed) not in used


def test_x10_and_sweep_do_not_share_seeds():
    assert {(g.data_seed, g.key_seed) for g in X10.grids}.isdisjoint({(g.data_seed, g.key_seed) for g in SWEEP.grids})


@pytest.mark.parametrize("family,shards", [(X10, X10_SHARDS), (SWEEP, SWEEP_SHARDS)], ids=["x10", "sweep"])
def test_shards_cover_every_point_exactly_once(family, shards):
    planned = [key for keys in shards.values() for key in keys]
    assert sorted(planned) == sorted(pt.key for pt in family.points())
    assert all(shards.values())


def test_x10_heaviest_point_has_its_own_shard():
    # p = 12, n/n₀ = 4 ≈ 40% of the whole ×10 time → its own shard so it can resume/commit without dragging other points
    assert X10_SHARDS["p12_r4"] == ["eps=0.693147,p=12,n=32768"]


def test_sweep_points_are_independent_despite_one_shared_seed():
    # per-point seeds = (seed, p, n) without ε → if (p, n) repeated across ε, two points would get the same data/keys
    pn = [(pt.p, pt.n) for pt in SWEEP.points()]
    assert len(set(pn)) == len(pn) == 20
