"""Exact true ε of HLL + Dickens Alg 1b at every p of the main grid — pure ε · Dickens Thm 2.4 + Alg 1b

Extends `exact_eps` (p = 4) to p ∈ {4, 6, 8, 10, 12} × n/n₀ ∈ {⅛ … 4} (the 30 points of `full_grid`)
+ points n = n₀ − 1 and n₀ − 2 for every p (checks the threshold of the item-addition privacy loss exactly)
Ideal model: a perfectly random hash (not `keyed_mix`) · rank unbounded · D₀ = n+1 distinct items · D₁ = n items
The exact P₀/P₁ calculator is the one from `exact_eps` (derivation in its docstring — it uses no particular value of m)

## Formula under test
true ε = ∞ if n < m · otherwise max(ε, ln((n+1)/(n+1−m))) · m = 2ᵖ
ln((n+1)/(n+1−m)) = item-addition privacy loss · at ε = ln 2 (n₀ = 2m): ≤ ε ⇔ n ≥ n₀ − 1

## Why witnesses (+ a ladder) suffice for p > 4, without enumerating every state
true ε = formula needs 2 directions:
(≤) every state has P₀/P₁ ∈ [1 − π₀, (n+1)/(n+1−m)) — from writing P_n as an integral over a box (`exact_eps` docstring),
    an argument valid for any m, with no step relying on m = 16 · enumerating every state at p = 4 (`enum_R`) is a numerical
    check of that argument, not part of the proof
(≥) concrete states whose |ln ratio| attains/approaches the formula → checked exactly at every point: the empty sketch (= ln(1 − π₀) exactly) and
    all registers = r (converging to sup as r grows) · n < m: a support-mismatch witness (P₁ = 0, P₀ > 0)
An extra check that scales to every p: the "ladder" = k registers with rank r_L, the rest empty (k ∈ {1, m/4, m/2, 3m/4, m−1, m}) — checks that
every exact ratio lies in [1 − π₀, sup), the bounds of (≤) · inclusion–exclusion collapses to a binomial sum (symmetric registers)
Everything is computed with big ints (large terms cancel at large m — float is unusable)

## Simulation (the real mechanism, `keyed_mix`)
At large m full outputs never repeat → checks use **the first J registers (in order)** = a post-processing of the output
whose exact P comes from the same formula (`register_marginal_prob`) · each world's top-k outputs (select set) → count both worlds
on a separate eval set → exact P₀, P₁ inside two-sided CP intervals (Bonferroni over the whole family) · p = 4 also checks full multisets (as in exact_eps)
Any failure = stop, non-zero exit, nothing written
"""

import math
import sys
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from fractions import Fraction

import numpy as np

from dpsketch.audit import neighbouring_datasets, read_summary
from dpsketch.audit.datasets import draw_distinct_uint64
from dpsketch.audit.summary import git_state, write_rows
from dpsketch.sketches import DownsampledHLL, keyed_mix, n0, retention_prob
from dpsketch.stats import cp_lower, cp_upper
from experiments import exact_eps
from experiments.exact_eps import EPS, MODEL, PI0, eps_true_closed_form, exact_ratio, register_marginal_prob
from experiments.runner import OUT_DIR, use_utf8_stdout

NAME = "exact_eps_grid"
PS = (4, 6, 8, 10, 12)
N_OVER_N0 = (Fraction(1, 8), Fraction(1, 4), Fraction(1, 2), 1, 2, 4)
ALL_EQUAL_RANKS = (1, 2, 4, 8, 16, 32)
LADDER_RANK = 8
ENUM_R = 5  # p = 4 only (as in exact_eps)
TOL = 1e-12  # float error of the log of an exact ratio
CONVERGE_TOL = 1e-6
CLAIM = DownsampledHLL.claim_under_test


def _num_registers(p: int) -> int:
    return 1 << p


def _n0_int(p: int) -> int:
    value = n0(p, EPS)
    if value != 2 * _num_registers(p):
        raise RuntimeError(f"n₀ at ε = ln 2 must be exactly 2m (got {value})")
    return 2 * _num_registers(p)


def grid_points() -> list[tuple[int, int, str]]:
    """(p, n, role) · role = full_grid (30 points) / n0-1 / n0-2"""
    points = []
    for p in PS:
        n0v = _n0_int(p)
        points += [(p, int(n0v * f), "full_grid") for f in N_OVER_N0]
        points += [(p, n0v - 1, "n0-1"), (p, n0v - 2, "n0-2")]
    return points


def ladder_ks(m: int) -> tuple[int, ...]:
    return tuple(sorted({1, m // 4, m // 2, 3 * m // 4, m - 1, m}))


@dataclass(frozen=True)
class GridRow:
    """One row = one (p, n)"""

    claim_under_test: str
    model: str
    p: int
    m: int
    n: int
    role: str
    n0: float
    n_over_n0: float
    eps: float
    eps_true: float  # closed form (checked against exact ratios in every check)
    add_item_loss_sup: float  # sup ln P₀/P₁ = ln((n+1)/(n+1−m)) = item-addition privacy loss (not attained · limit r → ∞) · n < m → inf
    remove_item_loss: float  # |inf ln P₀/P₁| = −ln(1 − π₀), attained exactly at the empty sketch
    eps_witness: float  # max exact |ln ratio| at concrete states (empty / all registers = max r / support mismatch)
    top_all_equal_log_ratio: float  # exact ln P₀/P₁ with every register = max(ALL_EQUAL_RANKS) · n < m → nan
    ladder_max_log_ratio: float  # max exact ln ratio over the ladder (k registers = LADDER_RANK) · n < m → nan
    enum_max_log_ratio: float  # p = 4: max over all states with rank ≤ ENUM_R · others → nan
    eps_lb_full_grid: float  # points n0-1 / n0-2 are not in full_grid → nan
    looseness: float  # looseness ε − true ε, only for n ≥ n₀ (covered by Thm 2.4) · others → nan
    audit_gap: float  # audit gap true ε − ε_LB · no ε_LB → nan
    p0_empty_state: float  # P(empty sketch | D₀) = (1 − π₀)^{n+1}


@dataclass
class PointResult:
    row: GridRow
    failures: list[str]
    all_equal: dict = field(default_factory=dict)  # r → exact ln ratio
    ladder: dict = field(default_factory=dict)  # k → exact ln ratio
    mismatch_witness: dict | None = None


def _log(ratio: Fraction | None) -> float:
    return math.inf if ratio is None else math.log(ratio)


def _ratio_job(args) -> float:
    state, n, m = args
    return _log(exact_ratio(state, n, m, PI0))


def _extremes_job(args):
    n, m, R = args
    return exact_eps.log_ratio_extremes(n, m, PI0, R)


def exact_point(
    p: int,
    n: int,
    eps_lb: float,
    role: str = "full_grid",
    closed_form: Callable[[int, int, float], float] = eps_true_closed_form,
    enum_R: int = ENUM_R,
    map_fn: Callable = map,
) -> PointResult:
    """Check the formula at (p, n) against exact ratios of concrete states → row + list of failed checks (empty = pass)

    `map_fn` = map for the heavy jobs (exact ratios at large m) · pass `executor.map` to run in parallel
    """
    m, n0v = _num_registers(p), _n0_int(p)
    failures = []
    eps_true = closed_form(n, m, EPS)
    empty = (0,) * m
    lower = math.log(1 - PI0)  # ln(1 − π₀) = −ε exactly at ε = ln 2
    empty_ratio = exact_ratio(empty, n, m, PI0)
    if empty_ratio != 1 - PI0:
        failures.append(f"p={p} n={n}: empty sketch P₀/P₁ = {empty_ratio} ≠ 1 − π₀")
    res = PointResult(row=None, failures=failures)  # row filled in at the end
    top_all_equal = ladder_max = enum_max = math.nan

    if n < m:
        mismatch = (1,) * (n + 1) + (0,) * (m - n - 1)  # n+1 non-empty registers: D₁ cannot produce this
        p0 = exact_eps.state_prob(mismatch, n + 1, m, PI0)
        p1 = exact_eps.state_prob(mismatch, n, m, PI0)
        res.mismatch_witness = {"nonempty_registers": n + 1, "P0": float(p0), "P1": float(p1)}
        if not (p1 == 0 < p0):
            failures.append(f"p={p} n={n}: support-mismatch witness is not real (P0={p0}, P1={p1})")
        sup, eps_witness = math.inf, math.inf if p1 == 0 < p0 else abs(lower)
    else:
        sup = math.log((n + 1) / (n + 1 - m))
        ks = ladder_ks(m)
        jobs = [((r,) * m, n, m) for r in ALL_EQUAL_RANKS] + [((LADDER_RANK,) * k + (0,) * (m - k), n, m) for k in ks]
        logs = list(map_fn(_ratio_job, jobs))
        res.all_equal = dict(zip(ALL_EQUAL_RANKS, logs[:len(ALL_EQUAL_RANKS)]))
        res.ladder = dict(zip(ks, logs[len(ALL_EQUAL_RANKS):]))
        series = list(res.all_equal.values())
        top_all_equal = series[-1]
        if not all(a < b for a, b in zip(series, series[1:])):
            failures.append(f"p={p} n={n}: all registers = r does not increase with r ({series})")
        if not (top_all_equal < sup and sup - top_all_equal < CONVERGE_TOL):
            failures.append(f"p={p} n={n}: all registers = {ALL_EQUAL_RANKS[-1]} does not converge to sup ({top_all_equal} vs {sup})")
        ladder_max = max(res.ladder.values())
        for k, v in res.ladder.items():
            if not (lower - TOL <= v < sup):
                failures.append(f"p={p} n={n}: ladder k={k} ln ratio {v} outside [ln(1−π₀), sup={sup})")
        if p == 4:
            extremes = next(iter(map_fn(_extremes_job, [(n, m, enum_R)])))
            enum_max = extremes.max_log_ratio
            if extremes.min_state != empty or abs(extremes.min_log_ratio - lower) > TOL:
                failures.append(f"p={p} n={n}: min is not ln(1−π₀) at the empty sketch ({extremes.min_log_ratio}, {extremes.min_state})")
            if extremes.max_state != (enum_R,) * m or not extremes.max_log_ratio < sup:
                failures.append(f"p={p} n={n}: max contradicts the formula ({extremes.max_log_ratio} @ {extremes.max_state} vs sup {sup})")
        eps_witness = max(abs(lower), top_all_equal)

    if not (eps_true == eps_witness == math.inf or abs(eps_true - eps_witness) <= CONVERGE_TOL):
        failures.append(f"p={p} n={n}: formula {eps_true} does not match ε_witness {eps_witness}")
    if not math.isnan(eps_lb) and eps_witness < eps_lb:
        failures.append(f"p={p} n={n}: ε_witness {eps_witness} < ε_LB {eps_lb}")
    if n >= n0v - 1:
        seen = [abs(lower), top_all_equal, ladder_max] + ([enum_max] if p == 4 else [])
        if max(seen) > EPS + TOL or eps_true > EPS + TOL:
            failures.append(f"p={p} n={n} ≥ n₀ − 1: |ln ratio| > ε (formula {eps_true}, exact {max(seen)})")
    elif n >= m and not eps_witness > EPS:
        failures.append(f"p={p} n={n} < n₀ − 1: ε_witness {eps_witness} does not exceed ε — the threshold is not n₀ − 1")

    res.row = GridRow(
        claim_under_test=CLAIM, model=MODEL, p=p, m=m, n=n, role=role, n0=float(n0v), n_over_n0=n / n0v,
        eps=EPS, eps_true=eps_true, add_item_loss_sup=sup, remove_item_loss=abs(lower), eps_witness=eps_witness,
        top_all_equal_log_ratio=top_all_equal, ladder_max_log_ratio=ladder_max, enum_max_log_ratio=enum_max,
        eps_lb_full_grid=eps_lb, looseness=EPS - eps_true if n >= n0v else math.nan,
        audit_gap=eps_true - eps_lb, p0_empty_state=float((1 - PI0) ** (n + 1)),
    )
    return res


# ---------- simulation (the real mechanism) ----------

@dataclass(frozen=True)
class SimConfig:
    T_select: int = 5_000
    T_eval: int = 20_000
    top_k: int = 5
    J: int = 4  # number of leading registers used as the output (post-processing)
    family_alpha: float = 0.01
    data_seed: int = 20261110
    key_seed: int = 19
    backend: str = "keyed_mix"

    def alpha_per_check(self, n_points: int) -> float:
        """Bonferroni: per point, ≤ 2k outputs × 2 worlds"""
        return self.family_alpha / (n_points * 2 * self.top_k * 2)


SIM = SimConfig()


@dataclass(frozen=True)
class SimCheck:
    p: int
    n: int
    world: str
    registers: tuple
    count: int
    T: int
    p_exact: float
    ci_low: float
    ci_high: float

    @property
    def ok(self) -> bool:
        return self.ci_low <= self.p_exact <= self.ci_high


def register_head_checks(p: int, n: int, alpha: float, sim: SimConfig = SIM) -> list[SimCheck]:
    """Top-k of the first J registers per world (select set) → count both worlds on a separate eval set → is exact P inside two-sided CP?

    `rng_data`/`rng_seed` separate objects · seeds tied to (seed, p, n) · 4 disjoint key sets
    """
    m = _num_registers(p)
    rng_data = np.random.default_rng([sim.data_seed, p, n])
    rng_seed = np.random.default_rng([sim.key_seed, p, n])
    d0, d1 = neighbouring_datasets(n, rng_data)
    worlds = {"D0": (DownsampledHLL(d0, p, EPS, hash=keyed_mix), n + 1),
              "D1": (DownsampledHLL(d1, p, EPS, hash=keyed_mix), n)}
    keys = np.split(draw_distinct_uint64(rng_seed, 2 * (sim.T_select + sim.T_eval)),
                    np.cumsum([sim.T_select, sim.T_select, sim.T_eval]))

    def heads(mech, k):
        return Counter(tuple(int(v) for v in row) for row in mech.sample(k)[:, :sim.J])

    selected = []
    for (mech, _), k in zip(worlds.values(), keys[:2]):
        selected += [s for s, _ in heads(mech, k).most_common(sim.top_k) if s not in selected]
    checks = []
    for (world, (mech, size)), k in zip(worlds.items(), keys[2:]):
        evals = heads(mech, k)
        for regs in selected:
            ct = evals[regs]
            checks.append(SimCheck(
                p=p, n=n, world=world, registers=regs, count=ct, T=sim.T_eval,
                p_exact=float(register_marginal_prob(regs, size, m, PI0)),
                ci_low=float(cp_lower(ct, sim.T_eval, alpha / 2)),
                ci_high=float(cp_upper(ct, sim.T_eval, alpha / 2)),
            ))
    return checks


def _register_head_job(args):
    p, n, alpha = args
    return register_head_checks(p, n, alpha)


def _p4_multiset_job(args):
    n, alpha = args
    return exact_eps.simulation_checks(n, alpha)


# ---------- main ----------

def main():
    use_utf8_stdout()
    git = git_state()  # before the run = the code that actually produces the numbers
    if git["dirty"]:
        sys.exit("🚨 working tree dirty — numbers would not trace back to a commit · commit first, or run in a clean worktree")
    if abs(float(PI0) - retention_prob(EPS)) > 1e-15 or exact_eps.P != 4:
        raise RuntimeError("exact PI0 does not match retention_prob(ε), or exact_eps is not p = 4")
    grid = {(r["p"], r["n"]): r["eps_lb"] for r in read_summary(OUT_DIR / "full_grid.csv")}
    points = grid_points()
    if not all((p, n) in grid for p, n, role in points if role == "full_grid"):
        raise RuntimeError("full_grid.csv does not contain all 30 points")

    alpha = SIM.alpha_per_check(len(points))
    p4_ns = [n for p, n, role in points if p == 4 and role == "full_grid"]
    alpha_p4 = exact_eps.SIM.alpha_per_check(len(p4_ns))
    with ProcessPoolExecutor() as pool:
        sim_futures = [pool.submit(_register_head_job, (p, n, alpha)) for p, n, _ in points]
        p4_futures = [pool.submit(_p4_multiset_job, (n, alpha_p4)) for n in p4_ns]
        results = []
        for p, n, role in points:
            res = exact_point(p, n, grid.get((p, n), math.nan), role=role, map_fn=pool.map)
            results.append(res)
            print(f"p={p:>2} n={n:>5} ({role}) true ε={res.row.eps_true:.6f} ε_wit={res.row.eps_witness:.6f}"
                  f" {'✅' if not res.failures else '🚨'}", flush=True)
        sims = [c for f in sim_futures for c in f.result()]
        p4_sims = [c for f in p4_futures for c in f.result()]

    failures = [f for r in results for f in r.failures]
    failures += [f"sim p={c.p} n={c.n} {c.world} {c.registers}: P exact {c.p_exact:.3g} outside CI "
                 f"[{c.ci_low:.3g}, {c.ci_high:.3g}]" for c in sims if not c.ok]
    failures += [f"sim(multiset) p=4 n={c.n} {c.world} {c.state}: P exact {c.p_exact:.3g} outside CI "
                 f"[{c.ci_low:.3g}, {c.ci_high:.3g}]" for c in p4_sims if not c.ok]

    print(f"\n{'p':>2} {'n':>5} {'role':>9} {'n/n₀':>6} {'true ε':>9} {'ε_wit':>9} {'ε_LB':>7} {'ln 2':>7} {'loose':>7}"
          f" {'add sup':>12} {'ladder max':>10}")
    for res in results:
        r = res.row
        print(f"{r.p:>2} {r.n:>5} {r.role:>9} {r.n_over_n0:>6.4g} {r.eps_true:>9.5f} {r.eps_witness:>9.5f}"
              f" {r.eps_lb_full_grid:>7.4f} {r.eps:>7.4f} {r.looseness:>7.4f} {r.add_item_loss_sup:>12.6f}"
              f" {r.ladder_max_log_ratio:>10.6f}")
    print(f"\nsimulation (J={SIM.J} leading registers): {sum(c.ok for c in sims)}/{len(sims)} inside the CP CI"
          f" (α per check = {alpha:.3g})")
    print(f"simulation (full multiset, p=4): {sum(c.ok for c in p4_sims)}/{len(p4_sims)} inside the CP CI")

    if failures:
        print("🚨 sanity check failed — stop and report, not writing results:")
        for f in failures:
            print("   " + f)
        sys.exit(1)

    config = {
        "claim_under_test": CLAIM, "model": MODEL, "ps": PS, "n_over_n0": [str(f) for f in N_OVER_N0],
        "eps": EPS, "pi0": str(PI0), "points": points,
        "all_equal_ranks": ALL_EQUAL_RANKS, "ladder_rank": LADDER_RANK, "enum_R_p4": ENUM_R,
        "converge_tol": CONVERGE_TOL, "eps_lb_source": "results/summary/full_grid.csv",
        "per_point": [{"p": r.row.p, "n": r.row.n, "all_equal_log_ratio": r.all_equal,
                       "ladder_log_ratio": r.ladder, "support_mismatch_witness": r.mismatch_witness}
                      for r in results],
        "simulation": {**asdict(SIM), "alpha_per_check": alpha,
                       "checks": [{**asdict(c), "registers": list(c.registers)} for c in sims]},
        "simulation_p4_multiset": {**asdict(exact_eps.SIM), "alpha_per_check": alpha_p4,
                                   "checks": [{**asdict(c), "state": list(c.state)} for c in p4_sims]},
        "git": git,
    }
    csv_path, json_path = write_rows(NAME, [r.row for r in results], config, OUT_DIR)
    print(f"✅ all sanity checks passed · wrote {csv_path}\n     {json_path}")


if __name__ == "__main__":
    main()
