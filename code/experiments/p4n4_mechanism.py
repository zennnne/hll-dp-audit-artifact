"""Why the p=4, n=4 point of `full_grid` has ct₁ = 0 (ε_LB = 5.01) — confirms the "5 non-empty registers" mechanism

Hypothesis: D₁ has 4 items → at most 4 non-empty registers · D₀ gets 5 when Alg 1b keeps all 5 items (π₀⁵ = 1/32)
and all 5 land in distinct registers (16·15·14·13·12/16⁵) → P ≈ 1.56% · the O chosen by LLR should be almost entirely this event
Rebuilds the search/eval states exactly as `run_point` + `multirun` do, step by step, then checks that ct₀/ct₁ match
`full_grid.csv` → if not (the two code paths drifted apart) it raises and writes nothing
Output: `p4n4_mechanism.csv` = per number of non-empty registers, the count of all eval trials / those in O for each world
→ a table explaining one point, not a claimed ε (this point's ε is in `full_grid.csv`)
"""

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from dpsketch.audit import neighbouring_datasets, read_summary, select_distinguisher
from dpsketch.audit.datasets import draw_distinct_uint64
from dpsketch.audit.grid import HASH_BACKENDS, SCORERS
from dpsketch.audit.summary import git_state, write_rows
from dpsketch.sketches import DownsampledHLL, retention_prob
from experiments.full_grid import GRID
from experiments.runner import OUT_DIR, use_utf8_stdout

NAME = "p4n4_mechanism"
P, N_OVER_N0 = 4, 0.125


@dataclass(frozen=True)
class BreakdownRow:
    """Number of eval trials with `nonzero_registers` non-empty registers · all / those in O, per world"""

    nonzero_registers: int
    n_d0: int
    in_O_d0: int
    n_d1: int
    in_O_d1: int


def register_breakdown(eval0, eval1, in_O0, in_O1) -> list[BreakdownRow]:
    """Split trials by number of non-empty registers, from 0 to the maximum seen in either world"""
    nz0, nz1 = np.count_nonzero(eval0, axis=1), np.count_nonzero(eval1, axis=1)
    return [
        BreakdownRow(
            nonzero_registers=k,
            n_d0=int(np.sum(nz0 == k)), in_O_d0=int(np.sum(in_O0 & (nz0 == k))),
            n_d1=int(np.sum(nz1 == k)), in_O_d1=int(np.sum(in_O1 & (nz1 == k))),
        )
        for k in range(int(max(nz0.max(), nz1.max())) + 1)
    ]


def main():
    use_utf8_stdout()
    git = git_state()  # before the run = the code that actually produces the numbers
    if git["dirty"]:
        print("⚠️ working tree dirty — these numbers cannot be traced back to a commit")
    point = next(pt for pt in GRID.points() if (pt.p, pt.n_over_n0) == (P, N_OVER_N0))
    grid_row = next(r for r in read_summary(OUT_DIR / f"{GRID.name}.csv") if (r["p"], r["n"]) == (point.p, point.n))

    # same steps as run_point → multirun, line by line (per-point seeds, 4-way key split, search before eval)
    rng_data = np.random.default_rng([point.data_seed, point.p, point.n])
    rng_seed = np.random.default_rng([point.key_seed, point.p, point.n])
    hash_fn = HASH_BACKENDS[point.hash_backend]
    d0, d1 = neighbouring_datasets(point.n, rng_data)
    mech0 = DownsampledHLL(d0, point.p, point.eps, hash=hash_fn)
    mech1 = DownsampledHLL(d1, point.p, point.eps, hash=hash_fn)
    search_keys0, eval_keys0, search_keys1, eval_keys1 = np.split(
        draw_distinct_uint64(rng_seed, 2 * (point.T_search + point.T_eval)),
        np.cumsum([point.T_search, point.T_eval, point.T_search]),
    )
    distinguisher = select_distinguisher(
        mech0.sample(search_keys0), mech1.sample(search_keys1),
        [SCORERS[name]() for name in point.scorers], point.alpha_point,
    )
    eval0, eval1 = mech0.sample(eval_keys0), mech1.sample(eval_keys1)
    in_O0, in_O1 = distinguisher.in_O(eval0), distinguisher.in_O(eval1)

    ct = (int(in_O0.sum()), int(in_O1.sum()))
    if ct != (grid_row["ct0"], grid_row["ct1"]) or distinguisher.threshold != grid_row["threshold"]:
        raise RuntimeError(f"rebuild does not match full_grid.csv: ct={ct} vs {(grid_row['ct0'], grid_row['ct1'])}")

    m = 1 << point.p
    p_all_distinct = retention_prob(point.eps) ** (point.n + 1) * float(np.prod([(m - i) / m for i in range(point.n + 1)]))
    rows = register_breakdown(eval0, eval1, in_O0, in_O1)
    nz0 = np.count_nonzero(eval0, axis=1)
    below = eval0[in_O0 & (nz0 <= point.n)]
    config = {
        "point": asdict(point),
        "source": f"results/summary/{GRID.name}.csv",
        "distinguisher": {"scorer": distinguisher.scorer, "direction": distinguisher.direction,
                          "threshold": distinguisher.threshold},
        "ct0": ct[0], "ct1": ct[1],
        "theory_p_nonzero_eq_n_plus_1": p_all_distinct,
        "theory_expected_trials": p_all_distinct * point.T_eval,
        "max_score_d1": float(distinguisher.score_fn(eval1).max()),
        "in_O_d0_with_at_most_n_nonzero": [sorted(s[s > 0].tolist()) for s in below],
        "git": git,
    }
    csv_path, json_path = write_rows(NAME, rows, config, OUT_DIR)

    print(f"point p={point.p} n={point.n} · {distinguisher.scorer} {distinguisher.direction} "
          f"{distinguisher.threshold:.4f} · ct₀, ct₁ = {ct} match full_grid.csv ✅")
    print(f"P({point.n + 1} non-empty registers | D₀) in theory = {p_all_distinct:.5f} "
          f"→ expected {config['theory_expected_trials']:.0f} of {point.T_eval}")
    print("\nnon-empty regs  | D₀: all       in O | D₁: all       in O")
    for r in rows:
        print(f"{r.nonzero_registers:>15} | {r.n_d0:>9} {r.in_O_d0:>6} | {r.n_d1:>9} {r.in_O_d1:>6}")
    print(f"\nO in D₀ with ≤ {point.n} non-empty registers (D₁ can produce these; crossed the threshold by chance): "
          f"{config['in_O_d0_with_at_most_n_nonzero']}")
    print(f"max score of D₁ = {config['max_score_d1']:.4f} (threshold {distinguisher.threshold:.4f})")
    print(f"wrote {csv_path}\n     {json_path}")


if __name__ == "__main__":
    main()
