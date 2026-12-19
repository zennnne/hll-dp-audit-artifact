"""Experiment plumbing + traceability — config → run_point → CSV/JSON → ε_LB recomputable from the CSV"""

import json

import numpy as np
import pytest

from dpsketch.audit import GridConfig, read_summary, run_point, write_summary
from dpsketch.audit.summary import git_state
from dpsketch.stats import bonferroni_alpha, eps_lb

LN2 = float(np.log(2))


def _grid(**overrides):
    params = dict(
        name="tiny", ps=(4,), n_over_n0s=(0.5, 2.0), eps=LN2,
        T_search=2000, T_eval=3000, data_seed=1, key_seed=2,
    )
    return GridConfig(**(params | overrides))


def test_alpha_point_is_bonferroni_over_whole_grid():
    grid = _grid(ps=(4, 6, 8), n_over_n0s=(0.5, 1.0))
    assert grid.n_points == 6
    assert grid.family_size == 12
    assert grid.alpha_point == pytest.approx(0.01 / 12)
    assert all(pt.alpha_point == grid.alpha_point for pt in grid.points())


def test_n_follows_n0():
    # ε = ln 2 → n₀ = 2^{p+1}
    points = _grid(ps=(4,), n_over_n0s=(0.125, 2.0)).points()
    assert [pt.n for pt in points] == [4, 64]


def test_point_rejects_empty_d1():
    # p = 4, ε = ln 2 → n₀ = 32 · n/n₀ = 1/128 → n = round(0.25) = 0 → D₁ empty, must raise rather than run silently
    with pytest.raises(ValueError):
        _grid(n_over_n0s=(1 / 128,)).points()


@pytest.mark.parametrize("bad", [dict(hash_backend="mmh3"), dict(scorers=()), dict(scorers=("llr",))])
def test_grid_rejects_unknown_backend_or_scorer(bad):
    with pytest.raises(ValueError):
        _grid(**bad)


def test_run_point_is_deterministic_and_row_is_self_consistent():
    point = _grid().points()[1]
    row = run_point(point)
    assert run_point(point) == row
    assert row.claim_under_test == "pure ε · Dickens Thm 2.4 + Alg 1b"
    assert (row.p, row.n, row.hash_backend) == (4, 64, "keyed_mix")
    assert row.scorer in point.scorers == ("hll_estimate", "llr_histogram")
    assert row.eps_lb == eps_lb(row.ct0, row.ct1, row.T_eval, row.alpha_point)


def test_points_get_independent_randomness():
    a, b = (run_point(pt) for pt in _grid(n_over_n0s=(2.0, 2.0)).points())
    assert a == b  # same point (seed, p, n) = re-running gives the same numbers
    c = run_point(_grid(n_over_n0s=(2.0,), key_seed=3).points()[0])
    assert (c.ct0, c.ct1) != (a.ct0, a.ct1)


def test_csv_roundtrip_recomputes_eps_lb_at_any_alpha(tmp_path):
    grid = _grid()
    rows = [run_point(pt) for pt in grid.points()]
    csv_path, _ = write_summary(grid, rows, git_state(), tmp_path)

    loaded = read_summary(csv_path)
    assert len(loaded) == len(rows)
    for row, rec in zip(rows, loaded):
        # same α → exactly the value in the CSV (floats written via repr)
        assert eps_lb(rec["ct0"], rec["ct1"], rec["T_eval"], rec["alpha_point"]) == rec["eps_lb"] == row.eps_lb
        # another α (e.g. the 30-point family of the main grid) → recomputable without running trials
        stricter = eps_lb(rec["ct0"], rec["ct1"], rec["T_eval"], bonferroni_alpha(30))
        assert stricter <= rec["eps_lb"]


def test_config_json_traces_back_to_commit(tmp_path):
    grid = _grid()
    git = git_state()
    _, json_path = write_summary(grid, [run_point(grid.points()[0])], git, tmp_path)
    config = json.loads(json_path.read_text(encoding="utf-8"))

    assert config["grid"]["data_seed"] == 1
    assert config["grid"]["hash_backend"] == "keyed_mix"
    assert config["alpha_point"] == grid.alpha_point
    assert config["family_size"] == 4
    if config["git"]["commit"] is None:  # running outside git (artifact ZIP)
        assert config["git"]["dirty"] is None
    else:
        assert len(config["git"]["commit"]) == 40
        assert isinstance(config["git"]["dirty"], bool)
    assert config["git"] == git
