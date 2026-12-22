# Artifact: empirical DP audit of HyperLogLog with down-sampling

Code and result files behind the paper's numbers, Figs. 2–3 and Tables I–III. The mechanism under test is HyperLogLog with
the down-sampling of Dickens et al. (Algorithm 1b) under a secret hash seed, audited for pure ε-DP (their Theorem 2.4).

Every ε_LB reported is an **indicative empirical lower bound** from a multi-run audit (Clopper–Pearson, Bonferroni,
family-wise α = 0.01). It is not a proof of privacy. The "true ε" and the "J ceiling" are **computations under an
ideal-hash model**, not audit results.

## Layout

```
code/
  dpsketch/sketches/   mechanism M(D): HLL, down-sampling, keyed hash (a fresh secret seed per trial)
  dpsketch/stats/      ε_LB estimator (Clopper–Pearson + Bonferroni)
  dpsketch/audit/      multi-run audit harness (sample splitting: threshold search set ≠ evaluation set)
  experiments/         one file per experiment → results/summary/<run>.csv + <run>.config.json
  figures/             Figs. 2–3 and Table III, built only from results/summary/
  tests/               unit tests and sanity gates (e.g. randomized response with known ε)
  results/summary/     result tables (CSV) + the configuration that produced each one (JSON)
  results/figures/     Figs. 2–3 (pdf/svg/png) + the generated caption of Fig. 3
```

## Setup

Python 3.14. git is optional (see "Re-running experiments"). From the artifact root:

```bash
cd code
python -m venv .venv
.venv/bin/pip install -r requirements.lock.txt      # Windows: .venv\Scripts\pip
.venv/bin/python -m pytest                          # 486 tests, about 1–3 minutes
```

All commands run from `code/` (`pyproject.toml` puts it on the Python path; no install of the package is needed).

## Reproduce Figs. 2–3 and Table III (seconds, from the shipped CSVs)

```bash
python -m figures.fig_t_sweep    # Fig. 2 → results/figures/fig_t_sweep.{pdf,svg,png}
python -m figures.fig_part_a     # Fig. 3 → results/figures/fig_part_a.{pdf,svg,png} + fig_part_a_caption.md
python -m figures.table_sweep    # prints Table III
```

The figure files are reproducible: regenerating them gives the shipped files again (no timestamps embedded; on Windows
the SVGs and caption are written with CRLF line endings, which is the only difference).

## Re-running experiments

Each experiment writes its CSV together with a config that records the git state of the code, and refuses to run on a
dirty working tree. Outside a git repository (e.g. the downloaded ZIP) it runs anyway, prints a warning and records the
commit and dirty flag as `null`. To record them, put the artifact under git first (`git init && git add -A && git commit
-m artifact` from the artifact root):

```bash
python -m experiments.j_ceiling          # e.g. a cheap computation (seconds)
```

The computations under the ideal-hash model (`j_ceiling`, `j_ceiling_sketch`, `j_privacy_profile`, `lr_ceiling_tsweep`, `pred45`,
`pred_x100`, `exact_eps`, `exact_eps_grid`, `exact_eps_stretch`) take from seconds to over an hour (`lr_ceiling_tsweep`: about
11 minutes and 2 GB of memory). The multi-run audits (`full_grid*`, `left_grid`,
`eps_sweep`, `eps_grid`, `oracle_audit`) take CPU-hours to CPU-days; `full_grid_x10`, `full_grid_x100`, `left_grid` and
`eps_sweep` were run as shards (`python -m experiments.shards --help`) and merged. Seeds are fixed in each experiment's
grid definition, so a re-run audits the same datasets with the same per-trial seeds.

## Where each number in the paper comes from

| Paper | Script (`experiments/` unless noted) | Result file(s) in `results/summary/` |
|---|---|---|
| Table II (runs) | `full_grid`, `full_grid_x10`, `full_grid_x100`, `left_grid`, `left_grid_cause` (follow-up), `eps_sweep`, `eps_grid` (ε = 2), `oracle_audit` | `<run>.config.json` (T, α_point, points) |
| Fig. 2 (running example vs T) | `figures/fig_t_sweep.py` | `full_grid.csv`, `full_grid_x10.csv`, `full_grid_x100.csv` (p = 4, n = 32), `j_ceiling_sketch.csv` |
| Fig. 2: optimal-scorer crosses (0.14 / 0.24 / 0.32), Sec. V | `lr_ceiling_tsweep` | `lr_ceiling_tsweep.csv` |
| Table I (upper bound on δ through J) | `j_privacy_profile` | `j_privacy_profile.csv` (`log10_delta`, rows n/n₀ = 1) |
| Fig. 3: blue ε_LB | `full_grid_x10`, `left_grid` | `full_grid_x10.csv`, `left_grid.csv` |
| Fig. 3: grey J ceiling | `pred45` | `pred45_j_ceiling.csv` (family `x10`), `pred45_left_events.csv` |
| Fig. 3: orange true ε | `exact_eps_grid`, `pred45` | `exact_eps_grid.csv`, `pred45_left_events.csv` |
| Fig. 3 (figure + caption counts) | `figures/fig_part_a.py` | reads the files above |
| Table III | `figures/table_sweep.py` | `eps_sweep.csv`, `full_grid.csv`, `eps2_grid.csv`, `pred45_j_ceiling.csv`, `j_ceiling_sketch.csv` |
| Sec. IV-B: the bound of Proposition 2 is approached (the 30 of 40 rows with n ≥ m; p = 4 enumeration + simulation) | `exact_eps_grid`, `exact_eps`, `exact_eps_stretch` | `exact_eps_grid.csv`, `exact_eps.csv`, `exact_eps_stretch.csv` |
| Sec. IV: J ceiling (0.352 / 0.578 / 0.803) and sketch ceiling | `j_ceiling`, `j_ceiling_sketch`, `pred45`, `pred_x100` | `j_ceiling*.csv`, `pred45_j_ceiling.csv`, `pred_x100_j_ceiling.csv` |
| Sec. V: n ≥ n₀ at T = 10⁵ / 10⁶ / 10⁷ | `full_grid`, `full_grid_x10`, `full_grid_x100` | `full_grid*.csv` |
| Sec. V: LR scorer at p = 4, 6 | `oracle_audit` (`python -m experiments.oracle_audit 6` for p = 6) | `oracle_audit.csv`, `oracle_audit_p6.csv` |
| Sec. V: all 30 points below ceilings fixed before the run | `pred_x100` | T = 10⁶: `pred_x100_j_ceiling.csv` family `x10` (`verdict`) · T = 10⁷: compare `eps_lb` in `full_grid_x100.csv` with `ceiling` of family `x100` in `pred_x100_j_ceiling.csv` (fixed before that run, so its `eps_lb_measured` is empty) |
| Sec. V: p = 4, n = 4 support mismatch (1550 trials with 5 registers; 1562 expected) | `p4n4_mechanism`; expected count = `experiments.pred45.support_mismatch_prob(4, 4, ln 2) · 10⁵` | `full_grid.csv`, `p4n4_mechanism.csv` |
| Sec. V: left extension (6 of 14 points, predicted events) | `left_grid`, `pred45` | `left_grid.csv`, `pred45_left_events.csv` |
| Sec. V: follow-up run on the four left points | `left_grid_cause` | `left_grid_cause.csv` |

## Notes on provenance

- The result files were produced in a private development repository. Each config's `git` block keeps its structure
  (`dirty: false`, and per-shard entries for sharded runs), but the commit and tree ids are replaced by `"omitted"`.
  A re-run here records the ids of your own git repository, or `null` outside git.
- Source comments and text messages were translated to English after the runs. Numerical code was not changed, and the
  text columns of the result files were translated to match the code. `j_ceiling`, `j_ceiling_sketch`, `pred45`,
  `pred_x100` and `exact_eps` were re-run with the translated code: every number matches the shipped files (exactly, or
  within 10⁻¹² relative floating-point rounding in `pred_x100`), and the text matches.
- The ×10 and ×100 grids and the left extension were added after seeing earlier results; their J-ceiling predictions
  (`pred45_*`, `pred_x100_*`) were fixed before the runs.
- This artifact contains what the paper uses. A few modules outside the paper (a nested multi-version release of HLL,
  a one-run auditing estimator) remain only because the package `__init__` files import them; no paper number uses them.
