"""experiments = 1 module per question · run with `python -m experiments.<name>` from `code/`

Multi-run grids (`mini_grid`, `full_grid`) define a `GridConfig` locked before the run → `runner.run_grid` (`run_point` per point → `write_summary` into `results/summary/`)
Grids run on several machines / resumable: `Family` → `runner.run_shard` one shard at a time (per-point results in `results/shards/`) → `runner.merge_shards` → `results/summary/`
  · locked families (`full_grid_x10`, `eps_sweep`) = `FAMILY` + `SHARDS` → CLI `python -m experiments.shards run|merge|list`
  · `left_grid` (14 small points) runs the whole family as one shard via its own `main()` (it has no n ≥ n₀ rows for the CLI's stop check)
Non-grid experiments (`scorer_comparison`, `p4n4_mechanism`) define their own config and write via `write_rows`
"""
