"""full_grid ×100 (T_eval = 10⁷) — locks the config + predicted J ceilings before the run (added after seeing the ×10 results, decided 2026-12-11)

Expected values are literals (the agreed spec · J ceilings at T = 10⁷ computed before writing the code), not recomputed with the code's own formula
"""

import csv
import json
import math
from pathlib import Path

import pytest

from experiments.full_grid_x10 import FAMILY as X10
from experiments.full_grid_x100 import FAMILY as X100, SHARDS
from experiments.pred_x100 import ceiling_rows

LN2 = math.log(2)
SUMMARY = Path(__file__).resolve().parent.parent / "results" / "summary"


def test_x100_is_the_full_grid_with_eval_trials_times_100():
    (grid,) = X100.grids
    assert X100.name == "full_grid_x100"
    assert grid.ps == (4, 6, 8, 10, 12)
    assert grid.n_over_n0s == (0.125, 0.25, 0.5, 1.0, 2.0, 4.0)
    assert grid.eps == LN2
    # T_search stays 10⁵: the search set is not chunked → 10⁶ at p = 12 ≈ 50–70 GB RAM (machine: 15 GB)
    assert (grid.T_search, grid.T_eval) == (10**5, 10**7)
    assert X100.family_size == 60
    assert X100.alpha_point == pytest.approx(0.01 / 60)
    assert grid.eval_batch == 20_000
    assert [pt.key for pt in X100.points()] == [pt.key for pt in X10.points()]  # exactly the same points


def test_x100_uses_seeds_of_its_own():
    (grid,) = X100.grids
    assert (grid.data_seed, grid.key_seed) == (20261213, 33)
    assert (grid.data_seed, grid.key_seed) != (X10.grids[0].data_seed, X10.grids[0].key_seed)


def test_x100_shards_cover_every_point_once_and_p10_p12_go_one_point_per_shard():
    planned = [k for keys in SHARDS.values() for k in keys]
    assert sorted(planned) == sorted(pt.key for pt in X100.points())
    heavy = {pt.key for pt in X100.points() if pt.p >= 10}
    assert all(len(keys) == 1 for keys in SHARDS.values() if set(keys) & heavy)  # commit after every heavy point → a kill loses only one point


@pytest.fixture(scope="module")
def rows():
    return ceiling_rows()


def test_prediction_covers_x100_at_1e7_and_x10_measured(rows):
    x100 = [r for r in rows if r.family == "x100"]
    x10 = [r for r in rows if r.family == "x10"]
    assert len(x100) == len(x10) == 30
    assert all((r.T, r.alpha_point) == (10**7, pytest.approx(0.01 / 60)) for r in x100)
    assert all(math.isnan(r.eps_lb_measured) for r in x100)  # no results yet
    assert all(not math.isnan(r.eps_lb_measured) for r in x10)  # measured ε_LB of ×10
    assert all(r.label == "ideal hash · not ε_LB" for r in rows)


def test_x100_ceilings_match_the_values_quoted_before_running(rows):
    ceiling = {(r.p, r.n): r.ceiling for r in rows if r.family == "x100"}
    assert ceiling[(4, 32)] == pytest.approx(0.8027, abs=1e-4)
    assert ceiling[(10, 2048)] == pytest.approx(0.0381, abs=1e-4)
    assert ceiling[(12, 8192)] == pytest.approx(0.0127, abs=1e-4)
    assert ceiling[(12, 32768)] == pytest.approx(0.0030, abs=1e-4)


def test_x10_measured_results_sit_within_their_ceilings(rows):
    assert {r.verdict for r in rows if r.family == "x10"} == {"≤ ceiling"}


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


def test_x100_seeds_do_not_collide_with_any_other_grid_that_has_results():
    used = {
        s
        for path in SUMMARY.glob("*.config.json")
        if path.name != f"{X100.name}.config.json"
        for s in _seeds(json.loads(path.read_text(encoding="utf-8")))
    }
    assert ("data_seed", 20261211) in used and ("key_seed", 31) in used  # full_grid_x10 was really read
    (grid,) = X100.grids
    assert ("data_seed", grid.data_seed) not in used
    assert ("key_seed", grid.key_seed) not in used


def test_x100_measured_results_sit_within_the_locked_ceilings():
    with open(SUMMARY / "pred_x100_j_ceiling.csv", encoding="utf-8") as f:
        ceil = {(int(r["p"]), int(r["n"])): float(r["ceiling"]) for r in csv.DictReader(f) if r["family"] == "x100"}
    with open(SUMMARY / "full_grid_x100.csv", encoding="utf-8") as f:
        got = list(csv.DictReader(f))
    assert len(got) == len(ceil) == 30
    assert all(float(r["eps_lb"]) <= ceil[(int(r["p"]), int(r["n"]))] for r in got)
