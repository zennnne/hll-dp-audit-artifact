"""True ε of the stretch points: p = 14 at ε = ln 2 · ε ∈ {0.5, 2} at p ∈ {4 … 12} — pure ε · Dickens Thm 2.4 + Alg 1b

Same ideal model as `exact_eps` / `exact_eps_grid`: perfectly random hash · rank unbounded · D₀ = n+1 · D₁ = n items
Points = every point of `p14_grid` + `eps_grid` (ε_LB from their CSVs) + n = ⌈n₀⌉ − 1, ⌈n₀⌉ − 2 per (run, p)

## Formula (as in `exact_eps` — the derivation in the `exact_eps` docstring does not use rationality of π₀ or any value of m)
true ε = ∞ if n < m · otherwise max(ε, ln((n+1)/(n+1−m))) · item-addition side ≤ ε ⇔ n+1 ≥ m/π₀ = n₀ ⇔ n ≥ ⌈n₀⌉ − 1
(π₀ = 1 − e^{−ε} is irrational → n₀ is not an integer, so there is no tie case)

## Why not Fraction as in `exact_eps` / `exact_eps_grid`
π₀ is irrational for ε ≠ ln 2 → the exact ratio cannot be rational · high-precision `decimal` is used instead:
every witness is an alternating sum Σ_a (−1)^a C(k,a)(1 − base − a·step)^N (`alt_binomial_sum`) · the precision is set from
an a-priori bound: |error| ≲ (N + k + 4)·10^{1−prec}·2^k (sum of |terms| ≤ 2^k) against a lower bound on the result from the integral form →
relative error ≤ 10^{−REL_DIGITS} · every number is also re-checked against the analytic sandwich (below)

## Witnesses (the ≥ side of the formula) — events, not single states (post-processing → ln P₀(E)/P₁(E) ≤ true ε always)
- item-removal direction: empty sketch P₀/P₁ = 1 − π₀ → |ln| = ε exactly
- n < m: E = {≥ n+1 non-empty registers} · P₁ = 0 (pigeonhole) · P₀ ≥ π₀^{n+1}(m)_{n+1}/m^{n+1} > 0 → ∞
- n ≥ m: C_r = {every register ≥ r} · P_N(C_r) = Σ_a (−1)^a C(m,a)(1 − a·b)^N, b = π₀2^{1−r}/m
 (N)_m b^m E[(1 − bS)^{N−m}] (S ~ Irwin–Hall(m)) → **sandwich**: sup + ln(1 − m b) ≤ ln P₀/P₁(C_r) < sup
  → converges to sup as r grows · p ≤ NUMERIC_MAX_P: computed in Decimal and checked to lie inside the sandwich
  · p > NUMERIC_MAX_P: Decimal is too expensive (p = 12: ~10 min/rank) → the sandwich lower bound is used as the witness (`witness_method`)
## ≤-side check (numerical, not a proof): ladder states (k registers = rank 8, the rest empty) ratio ∈ [1 − π₀, sup) · p ≤ NUMERIC_MAX_P
## Simulation: first J registers of the real `DownsampledHLL` (keyed_mix) versus exact P (Decimal) within CP CIs · grid points with p ≤ SIM_MAX_P
Any failure = stop, non-zero exit, nothing written · dirty working tree = no run
"""

import decimal
from pathlib import Path
import math
import sys
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from decimal import Decimal

import numpy as np

from dpsketch.audit import neighbouring_datasets, read_summary
from dpsketch.audit.datasets import draw_distinct_uint64
from dpsketch.audit.summary import git_state, write_rows
from dpsketch.sketches import DownsampledHLL, keyed_mix, n0, retention_prob
from dpsketch.stats import cp_lower, cp_upper
from experiments.eps_grid import GRIDS as EPS_GRIDS
from experiments.exact_eps import MODEL, eps_true_closed_form
from experiments.p14_grid import GRID as P14_GRID
from experiments.runner import OUT_DIR, use_utf8_stdout

NAME = "exact_eps_stretch"
RUNS = (P14_GRID, *EPS_GRIDS.values())
# the stretch multi-run audit runs only ε = 2 (decided 2026-11-10) · these two runs are intentionally not run → ε_LB = nan
NOT_RUN = {
    "p14_grid": "intentionally not run (~6 CPU-hours · the stretch runs only ε = 2)",
    "eps05_grid": "intentionally not run (~2.3 CPU-hours · the stretch runs only ε = 2)",
}
COVER_RANKS = (2, 8, 16, 24)  # at r = 24: sandwich width ≤ π₀·2^{−23} < CONVERGE_TOL
LADDER_RANK = 8
NUMERIC_MAX_P = 10
SIM_MAX_P = 10  # simulation cost ∝ n · p = 12/14 at T = 5·10⁴ per point ~10–40 min (this machine ~0.35 µs per item·trial)
REL_DIGITS = 30
CONVERGE_TOL = 1e-6
TOL = 1e-12
CLAIM = DownsampledHLL.claim_under_test


# ---------- high precision ----------

def _ctx(prec: int) -> decimal.Context:
    return decimal.Context(prec=prec, Emin=decimal.MIN_EMIN, Emax=decimal.MAX_EMAX)


def _pi0(eps: float, prec: int) -> Decimal:
    """π₀ = 1 − e^{−ε} as a Decimal at precision prec (counterpart of the float `retention_prob`)

    rational π₀ (ε = ln 2 → `retention_prob` = 0.5 exactly) → returns the exact value, matching PI0 = ½ of `exact_eps`
    · otherwise the float ε is converted exactly (the float of ln 2 is not the real ln 2, ~1e−17 apart, hence the separate case)"""
    with decimal.localcontext(_ctx(prec)):
        if retention_prob(eps) == 0.5:
            return Decimal(1) / 2
        return 1 - (-Decimal(eps)).exp()


def alt_binomial_sum(N: int, k: int, base: Decimal, step: Decimal, prec: int) -> Decimal:
    """Σ_{a=0}^{k} (−1)^a C(k,a)·(1 − base − a·step)^N at prec digits"""
    with decimal.localcontext(_ctx(prec)):
        total, coef = Decimal(0), 1
        for a in range(k + 1):
            term = coef * (1 - base - a * step) ** N
            total = total + term if a % 2 == 0 else total - term
            coef = coef * (k - a) // (a + 1)
        return total


def _prec_for(N: int, k: int, log10_lower: float) -> int:
    """Number of digits giving relative error ≤ 10^{−REL_DIGITS} when the true result ≥ 10^{log10_lower} (a-priori bound in the module docstring)"""
    return int(math.ceil(k * math.log10(2) + math.log10(N + k + 4) - log10_lower)) + REL_DIGITS + 5


def _log10_falling(N: int, k: int) -> float:
    return (math.lgamma(N + 1) - math.lgamma(N - k + 1)) / math.log(10)


def _log_ratio_alt(n: int, k: int, base: Decimal, step: Decimal, log10_lower: float) -> float:
    """ln( Σ(N = n+1) / Σ(N = n) ) of `alt_binomial_sum`"""
    prec = _prec_for(n + 1, k, log10_lower)
    p0 = alt_binomial_sum(n + 1, k, base, step, prec)
    p1 = alt_binomial_sum(n, k, base, step, prec)
    with decimal.localcontext(_ctx(prec)):
        return float((p0 / p1).ln())


def coverage_log_ratio(n: int, m: int, eps: float, rank: int) -> float:
    """ln P₀(C_r)/P₁(C_r) · C_r = {every register ≥ rank} · lower bound on the result: (N)_m b^m (1 − m b)^{N−m}"""
    pi0f = retention_prob(eps)
    b_f = pi0f * 2.0 ** (1 - rank) / m
    log10_lower = _log10_falling(n, m) + m * math.log10(b_f) + (n - m) * math.log10(1 - m * b_f)
    prec0 = _prec_for(n + 1, m, log10_lower) + 10
    with decimal.localcontext(_ctx(prec0)):
        b = _pi0(eps, prec0) * Decimal(2) ** (1 - rank) / m
    return _log_ratio_alt(n, m, Decimal(0), b, log10_lower)


def ladder_log_ratio(n: int, m: int, eps: float, k: int, rank: int) -> float:
    """ln P₀/P₁ of the state: k registers = rank, the rest empty · lower bound on the result: (a u)^k (N)_k (1−π₀)^{N−k}"""
    pi0f = retention_prob(eps)
    u_f = 2.0 ** -rank
    log10_lower = k * math.log10(pi0f / m * u_f) + _log10_falling(n, k) + (n - k) * math.log10(1 - pi0f)
    prec0 = _prec_for(n + 1, k, log10_lower) + 10
    with decimal.localcontext(_ctx(prec0)):
        a = _pi0(eps, prec0) / m
        u = Decimal(2) ** -rank
        base, step = a * ((m - k) + k * u), a * u
    return _log_ratio_alt(n, k, base, step, log10_lower)


def register_marginal_prob(registers, n: int, m: int, eps: float, prec: int = 60) -> float:
    """P(registers 0..J−1 = `registers`) under the model for any π₀ · same formula as `exact_eps.register_marginal_prob`

 Σ_{A⊆K} (−1)^{|A|}(1 − a(z + U + Σ_A u_j))^n · a = π₀/m · K = non-empty registers among the first J · small J → 2^|K| terms
    """
    with decimal.localcontext(_ctx(prec)):
        a = _pi0(eps, prec) / m
        u = [Decimal(2) ** -int(s) for s in registers if s]
        z = sum(1 for s in registers if not s)
        base = z + sum(u)
        total = Decimal(0)
        for mask in range(1 << len(u)):
            extra = sum((u[j] for j in range(len(u)) if mask >> j & 1), Decimal(0))
            term = (1 - a * (base + extra)) ** n
            total = total + term if bin(mask).count("1") % 2 == 0 else total - term
        return float(total)


# ---------- points ----------

@dataclass(frozen=True)
class StretchPoint:
    run: str
    p: int
    eps: float
    n: int
    role: str  # grid / n0-1 / n0-2


def stretch_points() -> list[StretchPoint]:
    pts = []
    for grid in RUNS:
        for pt in grid.points():
            pts.append(StretchPoint(grid.name, pt.p, grid.eps, pt.n, "grid"))
        for p in grid.ps:
            c = math.ceil(n0(p, grid.eps))  # threshold n + 1 ≥ n₀ ⇔ n ≥ ⌈n₀⌉ − 1 (also fine for integer n₀ = n₀ − 1, as in exact_eps_grid)
            pts += [StretchPoint(grid.name, p, grid.eps, c - 1, "n0-1"), StretchPoint(grid.name, p, grid.eps, c - 2, "n0-2")]
    return pts


@dataclass(frozen=True)
class StretchRow:
    claim_under_test: str
    model: str
    run: str
    p: int
    m: int
    n: int
    role: str
    n0: float
    n_over_n0: float
    eps: float
    eps_true: float  # closed form
    add_item_loss_sup: float  # ln((n+1)/(n+1−m)) · n < m → inf
    remove_item_loss: float  # = ε (empty sketch)
    eps_witness: float  # max |ln P₀(E)/P₁(E)| over computable events (or the analytic lower bound when p is large)
    witness_method: str
    coverage_top_log_ratio: float  # ln P₀/P₁(C_r) at r = max(COVER_RANKS) · n < m → nan
    ladder_max_log_ratio: float  # only for p ≤ NUMERIC_MAX_P and n ≥ m · others → nan
    log10_p0_mismatch_lower: float  # n < m: lower bound on log10 P₀(E) of the support-mismatch event · others → nan
    eps_lb: float  # from the run's CSV · points n0-1 / n0-2 → nan
    looseness: float  # ε − true ε, only for n ≥ n₀
    audit_gap: float  # true ε − ε_LB


@dataclass
class PointResult:
    row: StretchRow
    failures: list[str]
    coverage: dict = field(default_factory=dict)
    ladder: dict = field(default_factory=dict)


def ladder_ks(m: int) -> tuple[int, ...]:
    return tuple(sorted({1, m // 4, m // 2, 3 * m // 4, m - 1, m}))


def exact_point(
    p: int, eps: float, n: int, eps_lb: float, run: str = "", role: str = "grid",
    closed_form: Callable[[int, int, float], float] = eps_true_closed_form, map_fn: Callable = map,
) -> PointResult:
    m, n0v = 1 << p, n0(p, eps)
    failures: list[str] = []
    eps_true = closed_form(n, m, eps)
    remove = eps  # empty sketch: P₀/P₁ = 1 − π₀ = e^{−ε}
    res = PointResult(row=None, failures=failures)
    cover_top = ladder_max = mismatch = math.nan
    numeric = p <= NUMERIC_MAX_P
    tag = f"{run} p={p} ε={eps:g} n={n}"

    if n < m:
        sup = math.inf
        pi0f = retention_prob(eps)
        mismatch = (n + 1) * math.log10(pi0f) + _log10_falling(m, n + 1) - (n + 1) * math.log10(m)
        if not math.isfinite(mismatch):
            failures.append(f"{tag}: support-mismatch P₀ is not > 0")
        eps_witness, method = math.inf, "support mismatch (pigeonhole)"
    else:
        sup = math.log((n + 1) / (n + 1 - m))
        pi0f = retention_prob(eps)
        sandwich_lo = {r: sup + math.log1p(-pi0f * 2.0 ** (1 - r)) for r in COVER_RANKS}
        if numeric:
            jobs = [("coverage", n, m, eps, r, 0) for r in COVER_RANKS]
            jobs += [("ladder", n, m, eps, LADDER_RANK, k) for k in ladder_ks(m)]
            logs = list(map_fn(_witness_job, *zip(*jobs)))
            res.coverage = dict(zip(COVER_RANKS, logs[:len(COVER_RANKS)]))
            res.ladder = dict(zip(ladder_ks(m), logs[len(COVER_RANKS):]))
            method = "decimal (coverage event C_r)"
            for r, v in res.coverage.items():
                if not (sandwich_lo[r] - TOL <= v < sup + TOL):
                    failures.append(f"{tag}: coverage r={r} ln ratio {v} outside sandwich [{sandwich_lo[r]}, {sup})")
            series = list(res.coverage.values())
            if not all(x < y for x, y in zip(series, series[1:])):
                failures.append(f"{tag}: coverage does not increase with r ({series})")
            ladder_max = max(res.ladder.values())
            for k, v in res.ladder.items():
                if not (-eps - TOL <= v < sup + TOL):
                    failures.append(f"{tag}: ladder k={k} ln ratio {v} outside [−ε, sup={sup})")
            cover_top = series[-1]
        else:
            cover_top = sandwich_lo[COVER_RANKS[-1]]
            method = "analytic lower bound (sandwich of C_r, p > NUMERIC_MAX_P)"
        if not sup - cover_top < CONVERGE_TOL:
            failures.append(f"{tag}: coverage at r = {COVER_RANKS[-1]} does not converge to sup ({cover_top} vs {sup})")
        eps_witness = max(remove, cover_top)

    if not (eps_true == eps_witness == math.inf or abs(eps_true - eps_witness) <= CONVERGE_TOL):
        failures.append(f"{tag}: formula {eps_true} does not match ε_witness {eps_witness}")
    if not math.isnan(eps_lb) and eps_witness < eps_lb:
        failures.append(f"{tag}: ε_witness {eps_witness} < ε_LB {eps_lb}")
    if n + 1 >= n0v:
        if eps_true > eps + TOL or (not math.isnan(cover_top) and cover_top > eps + TOL):
            failures.append(f"{tag} ≥ ⌈n₀⌉ − 1: ln ratio > ε (formula {eps_true})")
    elif n >= m and not eps_witness > eps:
        failures.append(f"{tag} < ⌈n₀⌉ − 1: ε_witness {eps_witness} does not exceed ε — the threshold is not ⌈n₀⌉ − 1")

    res.row = StretchRow(
        claim_under_test=CLAIM, model=MODEL, run=run, p=p, m=m, n=n, role=role, n0=n0v, n_over_n0=n / n0v,
        eps=eps, eps_true=eps_true, add_item_loss_sup=sup, remove_item_loss=remove, eps_witness=eps_witness,
        witness_method=method, coverage_top_log_ratio=cover_top, ladder_max_log_ratio=ladder_max,
        log10_p0_mismatch_lower=mismatch, eps_lb=eps_lb,
        looseness=eps - eps_true if n >= n0v else math.nan, audit_gap=eps_true - eps_lb,
    )
    return res


def _witness_job(kind: str, n: int, m: int, eps: float, rank: int, k: int) -> float:
    """One pool job · kind = "coverage" (C_rank · k unused) or "ladder" (k registers = rank)"""
    if kind == "coverage":
        return coverage_log_ratio(n, m, eps, rank)
    return ladder_log_ratio(n, m, eps, k, rank)


# ---------- simulation (the real mechanism) ----------

@dataclass(frozen=True)
class SimConfig:
    T_select: int = 5_000
    T_eval: int = 20_000
    top_k: int = 5
    J: int = 4
    family_alpha: float = 0.01
    data_seed: int = 20261114
    key_seed: int = 24
    backend: str = "keyed_mix"

    def alpha_per_check(self, n_points: int) -> float:
        return self.family_alpha / (n_points * 2 * self.top_k * 2)


SIM = SimConfig()


@dataclass(frozen=True)
class SimCheck:
    p: int
    eps: float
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


def register_head_checks(p: int, eps: float, n: int, alpha: float, sim: SimConfig = SIM) -> list[SimCheck]:
    """Top-k of the first J registers per world (select set) → count both worlds on a separate eval set → is exact P (Decimal) inside two-sided CP?"""
    m = 1 << p
    rng_data = np.random.default_rng([sim.data_seed, p, n])
    rng_seed = np.random.default_rng([sim.key_seed, p, n])
    d0, d1 = neighbouring_datasets(n, rng_data)
    worlds = {"D0": (DownsampledHLL(d0, p, eps, hash=keyed_mix), n + 1),
              "D1": (DownsampledHLL(d1, p, eps, hash=keyed_mix), n)}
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
                p=p, eps=eps, n=n, world=world, registers=regs, count=ct, T=sim.T_eval,
                p_exact=register_marginal_prob(regs, size, m, eps),
                ci_low=float(cp_lower(ct, sim.T_eval, alpha / 2)),
                ci_high=float(cp_upper(ct, sim.T_eval, alpha / 2)),
            ))
    return checks


def _register_head_job(args):
    p, eps, n, alpha = args
    return register_head_checks(p, eps, n, alpha)


# ---------- main ----------

def eps_lb_pending(present: set[str]) -> dict[str, str]:
    """Runs without an audit CSV → the reason ε_LB = nan (recorded in the config, not a silent nan)"""
    return {g.name: NOT_RUN.get(g.name, "not run yet") for g in RUNS if g.name not in present}


def main():
    use_utf8_stdout()
    git = git_state()
    if git["dirty"]:
        sys.exit("🚨 working tree dirty — numbers would not trace back to a commit · commit first, or run in a clean worktree")
    # true ε does not depend on ε_LB — runs without a CSV get ε_LB = nan (the ε_witness ≥ ε_LB check is skipped only there · recorded in the config)
    eps_lb, sources = {}, []
    for grid in RUNS:
        path = OUT_DIR / f"{grid.name}.csv"
        if not path.exists():
            print(f"⚠️ {path.name} not found yet — ε_LB of run {grid.name} = nan")
            continue
        sources.append(f"results/summary/{path.name}")
        for r in read_summary(path):
            eps_lb[(grid.name, r["p"], r["n"])] = r["eps_lb"]
    points = stretch_points()
    present = {run for run, _, _ in eps_lb}
    missing = [pt for pt in points if pt.role == "grid" and pt.run in present and (pt.run, pt.p, pt.n) not in eps_lb]
    if missing:
        raise RuntimeError(f"stretch run CSV is missing points {missing[:3]} …")

    grid_pts = [pt for pt in points if pt.role == "grid" and pt.p <= SIM_MAX_P]
    alpha = SIM.alpha_per_check(len(grid_pts))
    with ProcessPoolExecutor() as pool:
        sim_futures = [pool.submit(_register_head_job, (pt.p, pt.eps, pt.n, alpha)) for pt in grid_pts]
        results = []
        for pt in points:
            res = exact_point(pt.p, pt.eps, pt.n, eps_lb.get((pt.run, pt.p, pt.n), math.nan),
                              run=pt.run, role=pt.role, map_fn=pool.map)
            results.append(res)
            print(f"{pt.run:>10} p={pt.p:>2} n={pt.n:>6} ({pt.role}) true ε={res.row.eps_true:.6f}"
                  f" ε_wit={res.row.eps_witness:.6f} ε_LB={res.row.eps_lb:.4f} {'✅' if not res.failures else '🚨'}",
                  flush=True)
        sims = [c for f in sim_futures for c in f.result()]

    failures = [f for r in results for f in r.failures]
    failures += [f"sim p={c.p} ε={c.eps:g} n={c.n} {c.world} {c.registers}: P exact {c.p_exact:.3g} outside CI "
                 f"[{c.ci_low:.3g}, {c.ci_high:.3g}]" for c in sims if not c.ok]
    print(f"\nsimulation (J={SIM.J} leading registers): {sum(c.ok for c in sims)}/{len(sims)} inside the CP CI (α per check = {alpha:.3g})")
    if failures:
        print("🚨 sanity check failed — stop and report, not writing results:")
        for f in failures:
            print("   " + f)
        sys.exit(1)

    config = {
        "claim_under_test": CLAIM, "model": MODEL, "runs": [g.name for g in RUNS],
        "points": [asdict(pt) for pt in points], "cover_ranks": COVER_RANKS, "ladder_rank": LADDER_RANK,
        "numeric_max_p": NUMERIC_MAX_P, "sim_max_p": SIM_MAX_P,"rel_digits": REL_DIGITS, "converge_tol": CONVERGE_TOL,
        "eps_lb_source": sources,
        "eps_lb_pending": eps_lb_pending({Path(src).stem for src in sources}),
        "per_point": [{"run": r.row.run, "p": r.row.p, "n": r.row.n, "coverage_log_ratio": r.coverage,
                       "ladder_log_ratio": r.ladder} for r in results],
        "simulation": {**asdict(SIM), "alpha_per_check": alpha,
                       "checks": [{**asdict(c), "registers": list(c.registers)} for c in sims]},
        "git": git,
    }
    csv_path, json_path = write_rows(NAME, [r.row for r in results], config, OUT_DIR)
    print(f"✅ all sanity checks passed · wrote {csv_path}\n     {json_path}")


if __name__ == "__main__":
    main()
