"""Running a grid as shards + hand-declared families + merging shards

shards ≡ running the whole family at once (per-point seeds tied to (seed, p, n)) · α_point from the full family · merging rejects mismatched results
· traced by the code's tree hash, not the whole repo's HEAD (one commit per shard result → HEAD changes every shard)
"""

import csv
import json
import subprocess
from dataclasses import replace

import numpy as np
import pytest

from dpsketch.audit import Family, GridConfig, read_summary
from dpsketch.audit.summary import code_state, git_state
from experiments import runner
from experiments.runner import merge_shards, run_grid, run_shard

LN2 = float(np.log(2))


def _grid(**overrides):
    params = dict(
        name="tiny", ps=(4,), n_over_n0s=(0.5, 2.0), eps=LN2,
        T_search=2000, T_eval=3000, data_seed=1, key_seed=2,
    )
    return GridConfig(**(params | overrides))


def _git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True)


def _repo(tmp_path):
    repo = tmp_path / "repo"
    for rel in ("code/dpsketch/a.py", "code/experiments/b.py", "code/results/summary/old.csv"):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text("x\n")
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init")
    return repo


def _commit(repo, rel, text):
    (repo / rel).parent.mkdir(parents=True, exist_ok=True)
    (repo / rel).write_text(text)
    _git(repo, "add", ".")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", rel)


def test_code_state_ignores_commits_and_dirt_under_results(tmp_path):
    repo = _repo(tmp_path)
    before = code_state(repo / "code")
    assert before["dirty"] is False
    _commit(repo, "code/results/shards/s1/rows.csv", "1\n")  # one commit per shard result
    (repo / "code/results/shards/s2.csv").write_text("uncommitted\n")
    after = code_state(repo / "code")
    assert after["commit"] != before["commit"]
    assert after["code_tree"] == before["code_tree"]
    assert after["dirty"] is False


def test_code_state_changes_with_code_and_flags_dirty_code(tmp_path):
    repo = _repo(tmp_path)
    before = code_state(repo / "code")
    (repo / "code/dpsketch/a.py").write_text("y\n")
    assert code_state(repo / "code")["dirty"] is True
    _commit(repo, "code/dpsketch/a.py", "y\n")
    assert code_state(repo / "code")["code_tree"] != before["code_tree"]
    _commit(repo, "code/experiments/b.py", "y\n")
    assert len({str(s["code_tree"]) for s in (before, code_state(repo / "code"))}) == 2


def test_state_outside_git_is_null_not_an_error(tmp_path, monkeypatch, capsys):
    # the artifact unpacked from a ZIP has no .git → run with nulls + a warning instead of crashing
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    (tmp_path / "code").mkdir()
    assert code_state(tmp_path / "code") == {"commit": None, "dirty": None, "code_tree": None}
    assert git_state(tmp_path / "code") == {"commit": None, "dirty": None}
    assert "not inside a git repository" in capsys.readouterr().err


def test_family_of_one_grid_is_the_grid():
    # full_grid wrapped as a single family → exactly the same points and α (numbers unchanged)
    grid = _grid(ps=(4, 6), n_over_n0s=(0.5, 1.0, 2.0))
    family = Family("tiny", (grid,))
    assert family.points() == grid.points()
    assert family.family_size == 12


def test_declared_family_spans_grids_and_sets_alpha():
    # ε sweep: several ε (separate GridConfigs) in one family → α_point = 0.01 / (total points × 2 directions)
    grids = tuple(_grid(eps=e, n_over_n0s=(1.0,), ps=(4, 6)) for e in (0.5, 1.0, LN2))
    family = Family("sweep", grids)
    assert family.n_points == 6
    assert family.alpha_point == pytest.approx(0.01 / 12)
    assert all(pt.alpha_point == family.alpha_point for pt in family.points())
    assert [pt.eps for pt in family.points()] == [0.5, 0.5, 1.0, 1.0, LN2, LN2]


def test_family_rejects_the_same_point_twice():
    # left extension: points with repeated n must be removed before declaring the family, otherwise one point counts twice
    with pytest.raises(ValueError):
        Family("dup", (_grid(n_over_n0s=(1 / 32, 1 / 40)),))  # p = 4: n = round(1) = round(0.8) = 1


# ---- run_shard / merge_shards ------------------------------------------------------------------------


def _force_clean(state):
    """dirty → False only inside git · outside git (artifact ZIP) the nulls stay"""
    return state if state["dirty"] is None else state | {"dirty": False}


@pytest.fixture(autouse=True)
def clean_code_state(monkeypatch):
    """Shards in tests = clean code even if the worktree running the tests is dirty (merge rejects dirty shards) · real commit / code_tree"""
    real = runner.code_state
    monkeypatch.setattr(runner, "code_state", lambda: _force_clean(real()))


def _family(**overrides):
    # eval_batch < T_eval → the chunked eval path is tested too (review 2026-12-08)
    return Family("tiny_family", (_grid(n_over_n0s=(0.5, 1.0, 2.0), eval_batch=1000, **overrides),))


def _shards(family, root, plan=((0,), (1, 2))):
    keys = [pt.key for pt in family.points()]
    for i, idx in enumerate(plan):
        run_shard(family, f"s{i}", [keys[j] for j in idx], root)


def test_shards_merge_to_exactly_the_one_shot_run(tmp_path):
    family = _family()
    once, _, _ = run_grid(family.grids[0], tmp_path / "once")
    _shards(family, tmp_path / "shards", plan=((2,), (0,), (1,)))
    rows, csv_path, json_path = merge_shards(family, tmp_path / "shards", tmp_path / "merged")
    assert rows == once  # ct₀ ct₁ threshold ε_LB AUC in every row, in family order
    assert read_summary(csv_path) == read_summary(tmp_path / "once" / "tiny.csv")
    config = json.loads(json_path.read_text(encoding="utf-8"))
    assert config["family_size"] == 6
    assert set(config["seconds"]) == {pt.key for pt in family.points()}
    assert all(s >= 0 for s in config["seconds"].values())


def test_shard_alpha_comes_from_the_whole_family(tmp_path):
    family = _family()
    run_shard(family, "only_one", [family.points()[0].key], tmp_path)
    with (tmp_path / "tiny_family" / "only_one" / "rows.csv").open(encoding="utf-8") as f:
        (rec,) = list(csv.DictReader(f))
    assert float(rec["alpha_point"]) == pytest.approx(0.01 / 6)  # family of 3 points × 2 directions, not a 1-point shard


def test_shard_config_records_git_and_points(tmp_path):
    family = _family()
    keys = [pt.key for pt in family.points()][:2]
    shard_dir = run_shard(family, "s0", keys, tmp_path)
    config = json.loads((shard_dir / "config.json").read_text(encoding="utf-8"))
    assert config["points"] == keys
    if config["git"]["commit"] is None:  # running outside git (artifact ZIP)
        assert config["git"] == {"commit": None, "dirty": None, "code_tree": None}
    else:
        assert len(config["git"]["commit"]) == 40
        assert isinstance(config["git"]["dirty"], bool)
        assert set(config["git"]["code_tree"]) == {"code/dpsketch", "code/experiments"}
    assert config["alpha_point"] == family.alpha_point


def test_rerun_resumes_point_by_point(tmp_path, monkeypatch, capsys):
    family = _family()
    keys = [pt.key for pt in family.points()]
    real = runner.run_point

    def dies_on_second_point(point):
        if point.key == keys[1]:
            raise KeyboardInterrupt  # cloud session killed in the middle of point 2
        return real(point)

    monkeypatch.setattr(runner, "run_point", dies_on_second_point)
    with pytest.raises(KeyboardInterrupt):
        run_shard(family, "s0", keys, tmp_path)
    assert capsys.readouterr().out.rstrip().endswith("s)")  # per-point log includes the time taken

    ran = []
    monkeypatch.setattr(runner, "run_point", lambda point: ran.append(point.key) or real(point))
    run_shard(family, "s0", keys, tmp_path)
    assert ran == keys[1:]  # the first point was written when it finished, no re-run
    run_shard(family, "s0", keys, tmp_path)
    assert ran == keys[1:]  # shard complete → everything skipped

    rows, _, _ = merge_shards(family, tmp_path, tmp_path / "merged")
    assert rows == [real(pt) for pt in family.points()]


def test_resume_refuses_a_different_family(tmp_path):
    keys = [pt.key for pt in _family().points()]
    run_shard(_family(), "s0", keys[:1], tmp_path)
    with pytest.raises(ValueError):
        run_shard(_family(T_eval=4000), "s0", keys[:1], tmp_path)


def test_merge_rejects_missing_points(tmp_path):
    family = _family()
    _shards(family, tmp_path, plan=((0,), (2,)))
    with pytest.raises(ValueError, match="missing"):
        merge_shards(family, tmp_path, tmp_path / "merged")


def test_merge_rejects_duplicate_points(tmp_path):
    family = _family()
    _shards(family, tmp_path, plan=((0, 1), (1, 2)))
    with pytest.raises(ValueError, match="duplicate"):
        merge_shards(family, tmp_path, tmp_path / "merged")


@pytest.mark.parametrize("change", [dict(T_eval=4000), dict(data_seed=7), dict(key_seed=7), dict(eps=1.0)])
def test_merge_rejects_shards_of_another_config(tmp_path, change):
    family, other = _family(), _family(**change)
    run_shard(family, "s0", [pt.key for pt in family.points()], tmp_path)
    with pytest.raises(ValueError):
        merge_shards(other, tmp_path, tmp_path / "merged")


def test_merge_rejects_another_family_alpha(tmp_path):
    family = _family()
    _shards(family, tmp_path)
    with pytest.raises(ValueError):
        merge_shards(Family(family.name, family.grids, family_alpha=0.05), tmp_path, tmp_path / "merged")


def _edit_git(shard_dir, **change):
    path = shard_dir / "config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    config["git"] |= change
    path.write_text(json.dumps(config), encoding="utf-8")


def test_merge_compares_code_tree_not_commit(tmp_path):
    family = _family()
    _shards(family, tmp_path)
    _edit_git(tmp_path / "tiny_family" / "s1", commit="0" * 40)  # different commit but same code
    merge_shards(family, tmp_path, tmp_path / "merged")
    _edit_git(tmp_path / "tiny_family" / "s1", code_tree={"code/dpsketch": "x", "code/experiments": "y"})
    with pytest.raises(ValueError, match="code"):
        merge_shards(family, tmp_path, tmp_path / "merged2")


def test_merge_flags_guarantee_violation_at_n_equal_n0(tmp_path, monkeypatch, capsys):
    # same stop check as run_grid: n = n₀ is under the guarantee (Dickens Cor 2.7 · n ≥ n₀)
    family = _family()
    real = runner.run_point

    def broken_at_n0(point):
        row = real(point)
        return replace(row, eps_lb=row.eps + 0.1) if row.n_over_n0 == 1.0 else row

    monkeypatch.setattr(runner, "run_point", broken_at_n0)
    _shards(family, tmp_path)
    _, _, json_path = merge_shards(family, tmp_path, tmp_path / "merged")
    assert "🚨" in capsys.readouterr().out
    check = json.loads(json_path.read_text(encoding="utf-8"))["guarantee_check"]
    at_n0 = [pt.key for pt in family.points() if pt.n_over_n0 == 1.0]
    assert check == {"rows_checked": 2, "violations": at_n0}  # n/n₀ = 1, 2 · the 0.5 side has no guarantee


def test_merge_records_a_passing_guarantee_check(tmp_path, capsys):
    family = _family()
    _shards(family, tmp_path)
    _, _, json_path = merge_shards(family, tmp_path, tmp_path / "merged")
    assert "✅" in capsys.readouterr().out
    check = json.loads(json_path.read_text(encoding="utf-8"))["guarantee_check"]
    assert check == {"rows_checked": 2, "violations": []}


def test_merge_refuses_dirty_shards_unless_allowed(tmp_path):
    # code_tree = HEAD → code edited but uncommitted while the shard ran is invisible to the tree-hash comparison
    family = _family()
    _shards(family, tmp_path)
    _edit_git(tmp_path / "tiny_family" / "s1", dirty=True)
    with pytest.raises(ValueError, match="dirty"):
        merge_shards(family, tmp_path, tmp_path / "merged")
    _, _, json_path = merge_shards(family, tmp_path, tmp_path / "merged", allow_dirty=True)
    config = json.loads(json_path.read_text(encoding="utf-8"))
    assert config["allow_dirty"] is True
    assert config["git"]["dirty"] is True


def test_merge_of_shards_run_outside_git_records_null(tmp_path, monkeypatch):
    nulls = {"commit": None, "dirty": None, "code_tree": None}
    monkeypatch.setattr(runner, "code_state", lambda: dict(nulls))
    family = _family()
    _shards(family, tmp_path)
    _, _, json_path = merge_shards(family, tmp_path, tmp_path / "merged")
    git = json.loads(json_path.read_text(encoding="utf-8"))["git"]
    assert git["code_tree"] is None and git["dirty"] is None
    _edit_git(tmp_path / "tiny_family" / "s1", code_tree={"code/dpsketch": "x", "code/experiments": "y"})
    with pytest.raises(ValueError, match="code"):  # one shard from git, one from outside → not the same code
        merge_shards(family, tmp_path, tmp_path / "merged2")


def test_clean_merge_records_allow_dirty_false(tmp_path):
    family = _family()
    _shards(family, tmp_path)
    _, _, json_path = merge_shards(family, tmp_path, tmp_path / "merged")
    assert json.loads(json_path.read_text(encoding="utf-8"))["allow_dirty"] is False
