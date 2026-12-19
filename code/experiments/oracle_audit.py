"""Multi-run audit with the oracle scorer (exact LR) at p = 4 — does the audit gap come from finite T or from a weak scorer?

pure ε · Dickens Thm 2.4 + Alg 1b · ε = ln 2 · p = 4 · n ∈ {32, 64, 128} (n/n₀ = 1, 2, 4)
scorer = `ExactLRScorer` = ln P₀(s)/P₁(s) under the ideal-hash model (the model of `exact_eps`) = the Neyman–Pearson optimal distinguisher
→ the same harness throughout (`multirun`: sample splitting · CP · max with O^C) · T_search = 10⁴, T_eval = 10⁵ · the real mechanism uses `keyed_mix`

**Paired with `full_grid`:** the same seeds (data/key) as `full_grid` → exactly the same search/eval states, only the scorer differs
(checked by re-running the original scorers, which must reproduce ct₀/ct₁ of `full_grid.csv`, otherwise stop) · nothing is tuned on full_grid's eval results
— the oracle scorer is not fitted to data and α_point is fixed before the run
**Bonferroni family:** outside the `full_grid` family · α_point = 0.01/60 = as strict as full_grid → directly comparable

**Ceiling on ε_LB at this T** (approximate): draw `ceiling_N` states per world from the ideal model → oracle scores → fractions above/below
every threshold = P₀(O), P₁(O) of LR-threshold events → expected count = T_eval·P rounded → ε_LB (same α_point)
→ max over thresholds × 2 directions (+O^C inside `eps_lb`) = the ε_LB the best event would give if counts hit their expected values and the threshold is chosen right
⚠️ Not a strict upper bound (real counts fluctuate · P comes from Monte Carlo) — read it as whether this T is "enough" · every ε_LB here is a lower bound, never call it "the true ε"

Stop check: ε_LB (oracle) > true ε at any point = non-zero exit, nothing written · dirty working tree = no run

**p = 6 (stretch):** `python -m experiments.oracle_audit 6` → `oracle_audit_p6.csv` · identical design (paired · α_point)
n = n₀ × {½, 1, 2, 4} = {64, 128, 256, 512} · **no ceiling step** (ceiling_N = 0 → ceiling columns = nan) because it would cost ~4.6 h
→ answers only whether ε_LB (oracle) ≈ ε_LB (full_grid), i.e. whether the gap comes from T or from the scorer
"""

import math
import sys
import time
from dataclasses import asdict, dataclass

import numpy as np

from dpsketch.audit import multirun, neighbouring_datasets, read_summary
from dpsketch.audit.grid import HASH_BACKENDS, run_point
from dpsketch.audit.oracle import ExactLRScorer
from dpsketch.audit.summary import git_state, write_rows
from dpsketch.sketches import DownsampledHLL, n0, retention_prob
from dpsketch.stats import FAMILY_ALPHA, eps_lb
from experiments.exact_eps import eps_true_closed_form
from experiments.full_grid import GRID
from experiments.runner import OUT_DIR, use_utf8_stdout

FAMILY_NOTE = "outside the full_grid family · α_point = 0.01/60 (as strict as full_grid)"
MODEL = "ideal random hash (not keyed_mix), unbounded rank · D₀ = n+1 items, D₁ = n items"


@dataclass(frozen=True)
class OracleAuditConfig:
    name: str = "oracle_audit"  # result file name
    p: int = 4
    ns: tuple[int, ...] = (32, 64, 128)
    eps: float = math.log(2)
    T_search: int = GRID.T_search
    T_eval: int = GRID.T_eval
    alpha_point: float = FAMILY_ALPHA / 60  # set directly, not derived from GRID's family
    data_seed: int = GRID.data_seed  # paired with full_grid
    key_seed: int = GRID.key_seed
    hash_backend: str = "keyed_mix"
    ceiling_N: int = 10**6  # states per world from the ideal model (≫ T_eval) · 0 = skip the ceiling step
    ceiling_seed: int = 20


CONFIG = OracleAuditConfig()
CONFIG_P6 = OracleAuditConfig(name="oracle_audit_p6", p=6, ns=(64, 128, 256, 512), ceiling_N=0)
CONFIGS = {4: CONFIG, 6: CONFIG_P6}


# ---------- ceiling ----------

def ideal_states(n: int, p: int, eps: float, N: int, rng: np.random.Generator, chunk: int = 50_000) -> np.ndarray:
    """N states of HLL + Alg 1b under a perfectly random hash (the model of `exact_eps`) — not through `keyed_mix`

    each item: kept with prob π₀ → uniform register · rank ~ geometric(½) (rank uncapped · clipped at 255 to fit uint8)
    """
    m, pi0 = 1 << p, retention_prob(eps)
    out = np.zeros((N, m), dtype=np.uint8)
    for start in range(0, N, chunk):
        rows = min(chunk, N - start)
        kept = rng.random((rows, n)) < pi0
        reg = rng.integers(0, m, size=(rows, n))
        rank = np.minimum(rng.geometric(0.5, size=(rows, n)), 255) * kept
        block = np.zeros(rows * m, dtype=np.int64)
        np.maximum.at(block, (np.arange(rows)[:, None] * m + reg).ravel(), rank.ravel())
        out[start:start + rows] = block.reshape(rows, m)
    return out


@dataclass(frozen=True)
class CeilingEvent:
    eps_lb: float
    threshold: float
    direction: str
    p0: float  # approximate P(O | D₀) of the best event
    p1: float


def best_expected_event(scores0, scores1, T: int, alpha: float) -> CeilingEvent:
    """The threshold event on scores giving the highest ε_LB when count = expected T·P (rounded) · P = fraction in a large sample"""
    scores0, scores1 = np.sort(scores0), np.sort(scores1)
    candidates = np.unique(np.concatenate([scores0, scores1]))
    below0 = np.searchsorted(scores0, candidates, side="left") / len(scores0)
    below1 = np.searchsorted(scores1, candidates, side="left") / len(scores1)
    best = None
    for direction, q0, q1 in ((">=", 1 - below0, 1 - below1), ("<", below0, below1)):
        eps = eps_lb(np.round(T * q0).astype(np.int64), np.round(T * q1).astype(np.int64), T, alpha)
        i = int(np.argmax(eps))
        if best is None or eps[i] > best.eps_lb:
            best = CeilingEvent(float(eps[i]), float(candidates[i]), direction, float(q0[i]), float(q1[i]))
    return best


def eps_lb_ceiling(scores0, scores1, T: int, alpha: float) -> float:
    return best_expected_event(scores0, scores1, T, alpha).eps_lb


def ceiling_event(cfg: OracleAuditConfig, n: int) -> CeilingEvent:
    """Ceiling for point n · ceiling_N = 0 → not computed (all fields nan)"""
    if cfg.ceiling_N == 0:
        return CeilingEvent(math.nan, math.nan, "", math.nan, math.nan)
    score = ExactLRScorer(n, cfg.p, cfg.eps).fit(None, None)
    s0 = score(ideal_states(n + 1, cfg.p, cfg.eps, cfg.ceiling_N, np.random.default_rng([cfg.ceiling_seed, cfg.p, n, 0])))
    s1 = score(ideal_states(n, cfg.p, cfg.eps, cfg.ceiling_N, np.random.default_rng([cfg.ceiling_seed, cfg.p, n, 1])))
    return best_expected_event(s0, s1, cfg.T_eval, cfg.alpha_point)


# ---------- audit ----------

def _mechanisms(config: OracleAuditConfig, n: int):
    """Data/mechanisms exactly as in `grid.run_point` (seeds tied to (seed, p, n)) → the same states as full_grid"""
    rng_data = np.random.default_rng([config.data_seed, config.p, n])
    d0, d1 = neighbouring_datasets(n, rng_data)
    hash_fn = HASH_BACKENDS[config.hash_backend]
    return (DownsampledHLL(d0, config.p, config.eps, hash=hash_fn),
            DownsampledHLL(d1, config.p, config.eps, hash=hash_fn))


def run_oracle_point(config: OracleAuditConfig, n: int):
    mech0, mech1 = _mechanisms(config, n)
    rng_seed = np.random.default_rng([config.key_seed, config.p, n])
    return multirun(mech0, mech1, [ExactLRScorer(n, config.p, config.eps)],
                    T_search=config.T_search, T_eval=config.T_eval,
                    alpha_point=config.alpha_point, rng_seed=rng_seed)


def reproduce_full_grid_point(config: OracleAuditConfig, n: int):
    """Re-run the original scorers (Ê, LLR) on the same states — must reproduce the full_grid.csv row = evidence of real pairing"""
    point = next(pt for pt in GRID.points() if pt.p == config.p and pt.n == n)
    return run_point(point)


@dataclass(frozen=True)
class OracleRow:
    """One row = one n at p = 4 · ct₀/ct₁ are in the row → ε_LB can be recomputed at another α"""

    claim_under_test: str
    p: int
    n: int
    n0: float
    n_over_n0: float
    eps: float
    eps_true: float  # from `exact_eps` (closed form, sanity-checked against exact ratios)
    hash_backend: str
    T_search: int
    T_eval: int
    alpha_point: float
    oracle_ct0: int
    oracle_ct1: int
    oracle_direction: str
    oracle_threshold: float
    oracle_auc: float
    eps_lb_oracle: float
    full_grid_scorer: str
    full_grid_ct0: int
    full_grid_ct1: int
    eps_lb_full_grid: float
    eps_lb_ceiling: float  # ε_LB of the best LR-threshold event at expected counts (approximate)
    ceiling_direction: str
    ceiling_threshold: float
    ceiling_p0: float
    ceiling_p1: float
    audit_gap_oracle: float  # true ε − ε_LB (oracle) = audit gap
    looseness_ceiling: float  # ln 2 − ε_LB (oracle) = looseness ceiling


def main():
    use_utf8_stdout()
    git = git_state()  # before the run = the code that actually produces the numbers
    if git["dirty"]:
        sys.exit("🚨 working tree dirty — numbers would not trace back to a commit · commit/stash first, or run in a clean worktree")
    cfg = CONFIGS[int(sys.argv[1])] if len(sys.argv) > 1 else CONFIG
    m, n0_value = 1 << cfg.p, n0(cfg.p, cfg.eps)
    grid_rows = {r["n"]: r for r in read_summary(OUT_DIR / "full_grid.csv") if r["p"] == cfg.p}
    print(f"{cfg.name}: p={cfg.p} n={cfg.ns} α_point={cfg.alpha_point:.3g} · {FAMILY_NOTE}")
    rows, failures = [], []
    for n in cfg.ns:
        start = time.perf_counter()
        grid_row = grid_rows[n]
        rerun = reproduce_full_grid_point(cfg, n)
        if (rerun.ct0, rerun.ct1, rerun.scorer) != (grid_row["ct0"], grid_row["ct1"], grid_row["scorer"]):
            failures.append(f"n={n}: re-running the original scorers did not reproduce the full_grid row ({rerun.ct0}, {rerun.ct1}, {rerun.scorer}) "
                            f"vs ({grid_row['ct0']}, {grid_row['ct1']}, {grid_row['scorer']}) — not paired")
        res = run_oracle_point(cfg, n)
        ceiling = ceiling_event(cfg, n)
        eps_true = eps_true_closed_form(n, m, cfg.eps)
        if res.eps_lb > eps_true:
            failures.append(f"n={n}: 🚨 ε_LB (oracle) {res.eps_lb:.4f} > true ε {eps_true:.4f} — stop and report")
        rows.append(OracleRow(
            claim_under_test=DownsampledHLL.claim_under_test,
            p=cfg.p, n=n, n0=n0_value, n_over_n0=n / n0_value, eps=cfg.eps, eps_true=eps_true,
            hash_backend=cfg.hash_backend, T_search=cfg.T_search, T_eval=cfg.T_eval, alpha_point=cfg.alpha_point,
            oracle_ct0=res.ct0, oracle_ct1=res.ct1, oracle_direction=res.direction,
            oracle_threshold=res.threshold, oracle_auc=res.auc, eps_lb_oracle=res.eps_lb,
            full_grid_scorer=grid_row["scorer"], full_grid_ct0=grid_row["ct0"], full_grid_ct1=grid_row["ct1"],
            eps_lb_full_grid=grid_row["eps_lb"],
            eps_lb_ceiling=ceiling.eps_lb, ceiling_direction=ceiling.direction, ceiling_threshold=ceiling.threshold,
            ceiling_p0=ceiling.p0, ceiling_p1=ceiling.p1,
            audit_gap_oracle=eps_true - res.eps_lb, looseness_ceiling=cfg.eps - res.eps_lb,
        ))
        print(f"n={n}: oracle ct₀={res.ct0} ct₁={res.ct1} ({res.direction} {res.threshold:.4f}) ε_LB={res.eps_lb:.4f} "
              f"AUC={res.auc:.4f} · full_grid {grid_row['scorer']} ct₀={grid_row['ct0']} ct₁={grid_row['ct1']} ε_LB={grid_row['eps_lb']:.4f} · "
              f"ceiling≈{ceiling.eps_lb:.4f} (P₀={ceiling.p0:.4g} P₁={ceiling.p1:.4g}) "
              f"({time.perf_counter() - start:.0f}s)", flush=True)

    if failures:
        print("🚨 check failed — stop and report, not writing results:")
        for f in failures:
            print("   " + f)
        sys.exit(1)

    print(f"\n{'n':>4} {'ε_LB oracle':>12} {'ε_LB full_grid':>15} {'ceiling≈':>8} {'true ε':>8} {'ln 2':>7}  ct₀/ct₁ (oracle)")
    for r in rows:
        print(f"{r.n:>4} {r.eps_lb_oracle:>12.4f} {r.eps_lb_full_grid:>15.4f} {r.eps_lb_ceiling:>8.4f} "
              f"{r.eps_true:>8.4f} {r.eps:>7.4f}  {r.oracle_ct0}/{r.oracle_ct1}")
    config = {
        **asdict(cfg),
        "claim_under_test": DownsampledHLL.claim_under_test,
        "scorer": f"{ExactLRScorer.name} — exact ln P₀/P₁ under the model: {MODEL}",
        "family": FAMILY_NOTE,
        "paired_with": "results/summary/full_grid.csv (same seeds · re-running the original scorers reproduced ct₀/ct₁)",
        "eps_true_source": "experiments.exact_eps.eps_true_closed_form",
        "ceiling": "ceiling_N states per world from the ideal model → fractions of LR-threshold events → count = round(T_eval·P) "
                   "→ eps_lb at α_point · max over thresholds × 2 directions · approximate, not a strict upper bound"
                   if cfg.ceiling_N else "skipped (ceiling_N = 0) · ceiling columns = nan",
        "git": git,
    }
    csv_path, json_path = write_rows(cfg.name, rows, config, OUT_DIR)
    print(f"✅ ε_LB (oracle) ≤ true ε at every point · wrote {csv_path}\n     {json_path}")


if __name__ == "__main__":
    main()
