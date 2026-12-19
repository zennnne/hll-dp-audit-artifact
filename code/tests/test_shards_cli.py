"""Shard CLI — single commands to paste into a cloud session · merge returns a non-zero exit code when the stop check fails

Stop check: ε_LB > ε at n ≥ n₀ = stop · and it must actually inspect rows (rows_checked > 0), otherwise it passes vacuously
"""

import json
from dataclasses import replace

import numpy as np
import pytest

from dpsketch.audit import Family, GridConfig, SummaryRow
from experiments import runner, shards

LN2 = float(np.log(2))


def _force_clean(state):
    """dirty → False only inside git · outside git (artifact ZIP) the nulls stay"""
    return state if state["dirty"] is None else state | {"dirty": False}


@pytest.fixture(autouse=True)
def clean_code_state(monkeypatch):
    real = runner.code_state
    monkeypatch.setattr(runner, "code_state", lambda: _force_clean(real()))


def _family(n_over_n0s=(0.5, 1.0)):
    grid = GridConfig(name="tiny", ps=(4,), n_over_n0s=n_over_n0s, eps=LN2,
                      T_search=2000, T_eval=3000, data_seed=1, key_seed=2)
    return Family("tiny_cli", (grid,))


def _registry(family):
    keys = [pt.key for pt in family.points()]
    return {family.name: (family, {"a": keys[:1], "b": keys[1:]})}


def _main(args, registry, tmp_path):
    return shards.main(args, registry=registry, root=tmp_path / "shards", out_dir=tmp_path / "summary")


def test_run_every_shard_then_merge_writes_one_summary(tmp_path):
    family = _family()
    reg = _registry(family)
    assert _main(["run", family.name, "a"], reg, tmp_path) == 0
    assert _main(["run", family.name, "b"], reg, tmp_path) == 0
    assert _main(["merge", family.name], reg, tmp_path) == 0
    config = json.loads((tmp_path / "summary" / "tiny_cli.config.json").read_text(encoding="utf-8"))
    assert config["guarantee_check"] == {"rows_checked": 1, "violations": []}
    assert (tmp_path / "summary" / "tiny_cli.csv").exists()


def test_unknown_family_or_shard_is_an_error(tmp_path):
    reg = _registry(_family())
    with pytest.raises(SystemExit):
        _main(["run", "nope", "a"], reg, tmp_path)
    with pytest.raises(SystemExit):
        _main(["run", "tiny_cli", "zzz"], reg, tmp_path)


def test_merge_fails_when_guarantee_check_inspected_no_rows(tmp_path):
    family = _family(n_over_n0s=(0.25, 0.5))  # no point with n ≥ n₀ → the check inspects nothing
    reg = _registry(family)
    _main(["run", family.name, "a"], reg, tmp_path)
    _main(["run", family.name, "b"], reg, tmp_path)
    assert _main(["merge", family.name], reg, tmp_path) != 0


def test_merge_fails_on_a_guarantee_violation(tmp_path, monkeypatch):
    family = _family()
    reg = _registry(family)
    real = runner.run_point

    def inflated(point):  # fake harness bug: ε_LB > ε at n = n₀
        row = real(point)
        return replace(row, eps_lb=row.eps + 1.0) if point.n_over_n0 >= 1 else row

    monkeypatch.setattr(runner, "run_point", inflated)
    _main(["run", family.name, "a"], reg, tmp_path)
    _main(["run", family.name, "b"], reg, tmp_path)
    assert _main(["merge", family.name], reg, tmp_path) != 0


def test_registry_holds_x10_sweep_and_x100():
    assert set(shards.FAMILIES) == {"full_grid_x10", "eps_sweep", "full_grid_x100"}
