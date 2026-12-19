"""Central multi-run grid runner — `GridConfig` → `run_point` per point → `write_summary` + stop check on the n ≥ n₀ side

Shards: `run_shard` runs a subset of a `Family`, writing results point by point (resumable) → `merge_shards` merges them into one summary
"""

import csv
import json
import sys
import time
from dataclasses import asdict, fields
from pathlib import Path

from dpsketch.audit import Family, GridConfig, SummaryRow, run_point, write_summary
from dpsketch.audit.summary import code_state, git_state, write_rows

OUT_DIR = Path(__file__).resolve().parent.parent / "results" / "summary"
SHARD_DIR = Path(__file__).resolve().parent.parent / "results" / "shards"


def guarantee_violations(rows: list[SummaryRow]) -> list[SummaryRow]:
    """Rows with ε_LB > ε where the guarantee applies (n ≥ n₀) — even one row = a harness/mechanism bug, not a research result

    n = n₀ is included: Dickens Cor 2.7 states n ≥ n₀ · there is no guarantee for n < n₀ → ε_LB > ε there is not counted
    (that is the very question of RQ1)
    """
    return [row for row in rows if row.n_over_n0 >= 1 and row.eps_lb > row.eps]


def use_utf8_stdout() -> None:
    """Call in an experiment's `main()` · the Windows console is cp1252 → cannot print Greek/non-ASCII text"""
    sys.stdout.reconfigure(encoding="utf-8")


def run_grid(grid: GridConfig, out_dir: Path = OUT_DIR) -> tuple[list[SummaryRow], Path, Path]:
    """Run every point of `grid` with progress output → write CSV + config JSON · returns (rows, CSV path, JSON path)"""
    git = git_state()  # before the run = the code that actually produces the numbers
    if git["dirty"]:
        print("⚠️ working tree dirty — these numbers cannot be traced back to a commit")
    points = grid.points()
    print(f"{grid.name}: {len(points)} points · α_point = {grid.alpha_point:.3g} · hash = {grid.hash_backend}")
    rows = []
    for i, point in enumerate(points, 1):
        start = time.perf_counter()
        row = run_point(point)
        rows.append(row)
        _log_point(f"[{i}/{len(points)}]", row, time.perf_counter() - start)
    csv_path, json_path = write_summary(grid, rows, git, out_dir)
    print(f"wrote {csv_path}\n     {json_path}")
    return rows, csv_path, json_path


def _log_point(prefix: str, row: SummaryRow, seconds: float) -> None:
    print(
        f"{prefix} p={row.p} n={row.n} (n/n₀={row.n_over_n0:g}) {row.scorer} "
        f"ct₀={row.ct0} ct₁={row.ct1} ε_LB={row.eps_lb:.4f} AUC={row.auc:.3f} ({seconds:.1f}s)",
        flush=True,
    )


def _family_config(family: Family) -> dict:
    """Family config as read back from JSON (tuple → list) · directly comparable = T / seed / ε / α all match"""
    return json.loads(json.dumps({"family": asdict(family), "alpha_point": family.alpha_point,
                                  "family_size": family.family_size}))


_SHARD_FIELDS = ["key", *(fld.name for fld in fields(SummaryRow)), "seconds"]


def _read_shard_rows(rows_path: Path) -> list[tuple[str, SummaryRow, float]]:
    if not rows_path.exists():
        return []
    types = {fld.name: fld.type for fld in fields(SummaryRow)}
    with rows_path.open(newline="", encoding="utf-8") as f:
        return [
            (rec.pop("key"), SummaryRow(**{k: types[k](v) for k, v in rec.items() if k != "seconds"}),
             float(rec["seconds"]))
            for rec in csv.DictReader(f)
        ]


def run_shard(family: Family, shard: str, keys: list[str], root: Path = SHARD_DIR) -> Path:
    """Run points `keys` (see `PointConfig.key`) of `family` → `root/<family>/<shard>/` · returns the shard path

    α_point = that of the full family (not the shard) · each row is written to `rows.csv` as soon as its point finishes (+ time taken)
    → re-running the same command skips points that already have results (complete shard = skipped entirely) · `config.json` = family + points run
    + `code_state()` at start · resuming with a family / points / code that differ from the existing config.json = raise
    · dirty code = runs with a warning only, but `merge_shards` will reject the shard (unless `allow_dirty=True`) → commit before running
    """
    by_key = {pt.key: pt for pt in family.points()}
    if unknown := [k for k in keys if k not in by_key]:
        raise ValueError(f"points not in family {family.name!r}: {unknown}")
    shard_dir = root / family.name / shard
    rows_path, config_path = shard_dir / "rows.csv", shard_dir / "config.json"
    git = code_state()  # before the run = the code that actually produces the numbers
    config = _family_config(family) | {"points": list(keys), "git": git}
    if config_path.exists():
        old = json.loads(config_path.read_text(encoding="utf-8"))
        if {k: v for k, v in old.items() if k != "git"} != {k: v for k, v in config.items() if k != "git"}:
            raise ValueError(f"{config_path} belongs to another family/point set — not resuming over it")
        if old["git"]["code_tree"] != git["code_tree"]:
            raise ValueError(f"{config_path}: code changed since the shard started — not resuming over it")
    else:
        shard_dir.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if git["dirty"]:
        print("⚠️ code dirty — these numbers cannot be traced back to a commit · merge_shards will reject this shard (unless allow_dirty=True)")

    done = {key for key, _, _ in _read_shard_rows(rows_path)}
    todo = [k for k in keys if k not in done]
    print(f"{family.name}/{shard}: {len(keys)} points · done {len(keys) - len(todo)} · α_point = {family.alpha_point:.3g}")
    for i, key in enumerate(todo, 1):
        start = time.perf_counter()
        row = run_point(by_key[key])
        seconds = time.perf_counter() - start
        new_file = not rows_path.exists()
        with rows_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=_SHARD_FIELDS)
            if new_file:
                writer.writeheader()
            writer.writerow({"key": key, **asdict(row), "seconds": seconds})
        _log_point(f"[{i}/{len(todo)}] {key}", row, seconds)
    return shard_dir


def _merged_dirty(flags: list) -> bool | None:
    """any shard dirty → True · else any shard run outside git (null) → None · else False"""
    return True if any(f is True for f in flags) else None if any(f is None for f in flags) else False


def merge_shards(
    family: Family, root: Path = SHARD_DIR, out_dir: Path = OUT_DIR, allow_dirty: bool = False,
) -> tuple[list[SummaryRow], Path, Path]:
    """Merge all shards under `root/<family>/` → `out_dir/<family>.csv` + `.config.json` (in family order)

    Rejects (raise): family config (T / seed / ε / α …) differs from `family` · duplicate point across shards · missing point
    · code tree hashes differ (commits may differ — one commit per shard) · a shard whose code was dirty at run time
    (`code_tree` = HEAD cannot see uncommitted edits) unless `allow_dirty=True` (recorded in the config)
    · shards run outside git (`code_tree`/`dirty` null) are merged without a code check · merged `dirty` = null
    Same stop check as `run_grid` (`report_violations`) on the merged rows → config "guarantee_check" =
    number of n ≥ n₀ rows inspected + keys of rows with ε_LB > ε
    """
    expected = _family_config(family)
    rows, seconds, gits = {}, {}, {}
    for shard_dir in sorted(p for p in (root / family.name).iterdir() if (p / "config.json").exists()):
        config = json.loads((shard_dir / "config.json").read_text(encoding="utf-8"))
        if {k: config[k] for k in expected} != expected:
            raise ValueError(f"shard {shard_dir.name}: family config mismatch (T / seed / ε / α …)")
        if config["git"]["dirty"] and not allow_dirty:
            raise ValueError(f"shard {shard_dir.name}: code dirty at run time — cannot be traced back to a commit (allow_dirty=True if intended)")
        gits[shard_dir.name] = config["git"]
        for key, row, sec in _read_shard_rows(shard_dir / "rows.csv"):
            if key in rows:
                raise ValueError(f"duplicate point {key} (shard {shard_dir.name})")
            rows[key], seconds[key] = row, sec
    if len({json.dumps(g["code_tree"], sort_keys=True) for g in gits.values()}) > 1:
        raise ValueError(f"shards come from different code: { {name: g['code_tree'] for name, g in gits.items()} }")
    if missing := [pt.key for pt in family.points() if pt.key not in rows]:
        raise ValueError(f"missing {len(missing)} points: {missing}")
    ordered = [rows[pt.key] for pt in family.points()]
    git = {
        "code_tree": next(iter(gits.values()))["code_tree"],
        "dirty": _merged_dirty([g["dirty"] for g in gits.values()]),
        "shards": gits,
    }
    report_violations(ordered)
    bad = guarantee_violations(ordered)
    check = {"rows_checked": sum(row.n_over_n0 >= 1 for row in ordered),
             "violations": [pt.key for pt, row in zip(family.points(), ordered) if row in bad]}
    csv_path, json_path = write_rows(family.name, ordered, expected | {
        "git": git, "allow_dirty": allow_dirty, "guarantee_check": check, "seconds": seconds}, out_dir)
    print(f"merged {len(gits)} shard → {csv_path}\n     {json_path}")
    return ordered, csv_path, json_path


def report_violations(rows: list[SummaryRow]) -> bool:
    """Print the stop-check result · returns True if it passes · a violation = stop and report, never interpret as a research result"""
    bad = guarantee_violations(rows)
    if not bad:
        print("✅ n ≥ n₀ side: ε_LB ≤ ε at every point")
        return True
    print(f"🚨 ε_LB > ε on the n ≥ n₀ side at {len(bad)} points — harness/mechanism bug, stop and report:")
    for row in bad:
        print(f"   p={row.p} n/n₀={row.n_over_n0:g} ε_LB={row.eps_lb:.4f} > ε={row.eps:.4f}")
    return False
