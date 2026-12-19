"""Traceability — `results/summary/<name>.csv` paired with `<name>.config.json` · all experiment I/O lives here

config JSON = the whole `GridConfig` + values derived from it (α_point, family size) + git commit hash / dirty flag
→ every CSV row points back to the code and config that produced it · dirty means the code that ran does not match the commit — never claim those numbers
"""

import csv
import json
import subprocess
import sys
from dataclasses import asdict, fields
from pathlib import Path

from dpsketch.audit.grid import GridConfig, SummaryRow

_REPO_DIR = Path(__file__).resolve().parent


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


def _inside_git(cwd: Path) -> bool:
    """False = not a git work tree (e.g. the artifact unpacked from a ZIP) or no git binary"""
    try:
        return _git(cwd, "rev-parse", "--is-inside-work-tree") == "true"
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def _warn_untraced() -> None:
    print("⚠️ not inside a git repository — the config records commit/dirty as null (numbers not traceable to a commit)",
          file=sys.stderr)


def git_state(cwd: Path = _REPO_DIR) -> dict:
    """{"commit": HEAD hash, "dirty": whether the working tree has uncommitted changes} · not inside git = both null + warning"""
    if not _inside_git(cwd):
        _warn_untraced()
        return {"commit": None, "dirty": None}
    return {"commit": _git(cwd, "rev-parse", "HEAD"), "dirty": bool(_git(cwd, "status", "--porcelain"))}


CODE_DIRS = ("code/dpsketch", "code/experiments")  # the code that produces numbers (paths from the repo root)


def code_state(cwd: Path = _REPO_DIR) -> dict:
    """`git_state` for shards — + "code_tree": tree hashes of `CODE_DIRS` at HEAD · "dirty" ignores `code/results/`

    shards from different commits (one commit per shard result) with equal `code_tree` = same code → can be merged
    · `code_tree` is read at HEAD → uncommitted edits are not in the hash → `merge_shards` rejects "dirty" shards
    · not inside git = all three null + warning (code identity unknown → `merge_shards` cannot compare it)
    """
    if not _inside_git(cwd):
        _warn_untraced()
        return {"commit": None, "dirty": None, "code_tree": None}
    return {
        "commit": _git(cwd, "rev-parse", "HEAD"),
        "dirty": bool(_git(cwd, "status", "--porcelain", "--", ":(top)", ":(top,exclude)code/results")),
        "code_tree": {d: _git(cwd, "rev-parse", f"HEAD:{d}") for d in CODE_DIRS},
    }


def write_summary(grid: GridConfig, rows: list[SummaryRow], git: dict, out_dir: Path) -> tuple[Path, Path]:
    """Write the CSV (one row per point) + config JSON · returns (CSV path, JSON path)

    `git` = `git_state()` captured **before the run starts** — it cannot be checked at write time, since the freshly written result files always make the tree dirty
    """
    config = {
        "grid": asdict(grid),
        "alpha_point": grid.alpha_point,
        "family_size": grid.family_size,
        "git": git,
    }
    return write_rows(grid.name, rows, config, out_dir)


def write_rows(name: str, rows: list, config: dict, out_dir: Path) -> tuple[Path, Path]:
    """Central writer — rows of one dataclass type → `<name>.csv` · `config` (must contain "git") → `<name>.config.json`

    Experiments that are not a `GridConfig` grid use this directly, but must put enough in config to be re-run on their own
    """
    if "git" not in config:
        raise ValueError("config must contain the git state")
    if not rows:
        raise ValueError("no rows to write")
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{name}.csv"
    json_path = out_dir / f"{name}.config.json"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[fld.name for fld in fields(rows[0])])
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)  # floats are written via repr → read back to the exact same value

    json_path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return csv_path, json_path


def read_summary(csv_path: Path) -> list[dict]:
    """Read a CSV back into one dict per row, typed according to `SummaryRow`"""
    types = {fld.name: fld.type for fld in fields(SummaryRow)}
    with csv_path.open(newline="", encoding="utf-8") as f:
        return [{k: types[k](v) for k, v in row.items()} for row in csv.DictReader(f)]
