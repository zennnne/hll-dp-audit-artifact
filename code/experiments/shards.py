"""Shard CLI — commands ready to paste into a cloud session (run from `code/`)

    python -m experiments.shards list                      # locked families + shards
    python -m experiments.shards run full_grid_x10 p12_r4   # run/resume 1 shard → results/shards/<family>/<shard>/
    python -m experiments.shards merge full_grid_x10        # merge → results/summary/<family>.csv + .config.json

`merge` returns a non-zero exit code when the stop check fails: ε_LB > ε at n ≥ n₀ (= harness/mechanism bug; stop and report, do not interpret)
or when the check inspected no rows (rows_checked = 0 → an empty "pass") · families / shards → `full_grid_x10` · `eps_sweep` · `full_grid_x100`
"""

import argparse
import json
import sys
from pathlib import Path

from dpsketch.audit import Family
from experiments import eps_sweep, full_grid_x10, full_grid_x100
from experiments.runner import OUT_DIR, SHARD_DIR, merge_shards, run_shard, use_utf8_stdout

Registry = dict[str, tuple[Family, dict[str, list[str]]]]

FAMILIES: Registry = {
    mod.FAMILY.name: (mod.FAMILY, mod.SHARDS) for mod in (full_grid_x10, eps_sweep, full_grid_x100)
}


def main(argv: list[str] | None = None, registry: Registry = FAMILIES,
         root: Path = SHARD_DIR, out_dir: Path = OUT_DIR) -> int:
    parser = argparse.ArgumentParser(prog="python -m experiments.shards")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    run = sub.add_parser("run")
    run.add_argument("family", choices=sorted(registry))
    run.add_argument("shard")
    merge = sub.add_parser("merge")
    merge.add_argument("family", choices=sorted(registry))
    args = parser.parse_args(argv)

    if args.cmd == "list":
        for name, (family, plan) in registry.items():
            print(f"{name}: {family.n_points} points · family {family.family_size} · α_point = {family.alpha_point:.3g}")
            for shard, keys in plan.items():
                print(f"  {shard}: {keys}")
        return 0

    family, plan = registry[args.family]
    if args.cmd == "run":
        if args.shard not in plan:
            parser.error(f"shard not in {args.family}: {args.shard!r} (available: {sorted(plan)})")
        run_shard(family, args.shard, plan[args.shard], root)
        return 0

    _, _, json_path = merge_shards(family, root, out_dir)
    check = json.loads(json_path.read_text(encoding="utf-8"))["guarantee_check"]
    if check["violations"]:
        print(f"🚨 stop check failed {check['violations']} — stop and report, do not interpret")
        return 1
    if check["rows_checked"] == 0:
        print("🚨 stop check inspected no rows (no point with n ≥ n₀) — check the family")
        return 1
    print(f"✅ stop check inspected {check['rows_checked']} rows (n ≥ n₀) · no ε_LB > ε")
    return 0


if __name__ == "__main__":
    use_utf8_stdout()
    sys.exit(main())
