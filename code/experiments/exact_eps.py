"""Exact true ε of HLL + Dickens Alg 1b at p = 4 — pure ε · Dickens Thm 2.4 + Alg 1b

Ideal model: a perfectly random hash (not `keyed_mix`) · rank unbounded · D₀ = n+1 distinct items · D₁ = n items
ε_true(n) = sup_s |ln P₀(s)/P₁(s)| over all register vectors s

## Model
Each item independently: dropped (prob 1−π₀) or lands in register j with rank r (prob π₀/m · 2^{−r}) · s_j = max rank in j
→ P(every register ≤ s) = F(s)^n · F(s) = 1 − a·W(s) · a = π₀/m · W(s) = Σ_j 2^{−s_j}
→ inclusion–exclusion over the non-empty registers K (|K| = k, z = m − k empty registers, u_j = 2^{−s_j}, U = Σ_K u_j):
    P_n(s) = Σ_{A⊆K} (−1)^{|A|} (1 − a(z + U + Σ_{j∈A} u_j))^n          ← `state_prob` computes this exactly

## Why the sup has a closed form (and why truncating ranks does not make the sup wrong)
The k-th order difference above = the integral of the k-th derivative over the box [0,u_1]×…×[0,u_k]:
    P_n(s) = a^k (n)_k ∫ g(y)^{n−k} dy · g(y) = 1 − a(z + U + Σy)   ((n)_k = falling factorial · k > n → 0 = support)
→ P₀/P₁ = (n+1)/(n+1−k) · E[g^{n+1−k}] / E[g^{n−k}]  (y uniform on the box) ∈ (n+1)/(n+1−k) · [g_min, g_max]
- Lower end: g_min ≥ 1 − a(z + k) = 1 − π₀ → P₀/P₁ ≥ 1 − π₀ = e^{−ε} · attained exactly at the empty s (k = 0: P₀/P₁ = (1−π₀)^{n+1}/(1−π₀)^n)
- Upper end: g_max < 1 − a z · (n+1)(1 − a z)/(n+1−k) increases in k → < (n+1)/(n+1−m) · approached as k = m and every rank → ∞
  (g → 1 uniformly) → the upper sup = (n+1)/(n+1−m), attained by no state (stated as a limit, not by truncating ranks)
∴ ε_true = ∞ if n < m (support mismatch) · otherwise = max(ε, ln((n+1)/(n+1−m)))  ← `eps_true_closed_form`
  the term ln((n+1)/(n+1−m)) ≤ ε ⇔ n+1 ≥ m/π₀ = `n0()` (this repo's conservative n₀ · the paper states n₀ inconsistently)

This script does not trust the formula alone — every sanity check compares with exact ratios of concrete states, not with the formula:
(1) enumerate every state with rank ≤ R and compare min/max/argmax with the formula (2) states with every register = r converge to the formula's sup
(3) ε_witness = exact |ln ratio| at concrete states (empty / all registers = max r) ≥ ε_LB of `full_grid`
(4) n ≥ n₀ → every enumerated ratio ≤ ε (5) histograms from the real `DownsampledHLL` (keyed_mix) versus exact P₀ and P₁
of the same outputs within CP CIs · any failure = stop, non-zero exit, nothing written
"""

import math
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from fractions import Fraction
from itertools import combinations_with_replacement, product

import numpy as np

from dpsketch.audit import neighbouring_datasets, read_summary
from dpsketch.audit.datasets import draw_distinct_uint64
from dpsketch.audit.summary import git_state, write_rows
from dpsketch.sketches import DownsampledHLL, keyed_mix, n0, retention_prob
from dpsketch.stats import cp_lower, cp_upper
from experiments.runner import OUT_DIR, use_utf8_stdout

NAME = "exact_eps"
P = 4
EPS = math.log(2)
PI0 = Fraction(1, 2)  # = 1 − e^{−ln 2} exactly
FULL_GRID_NS = (4, 8, 16, 32, 64, 128)  # the n column of p = 4 in `full_grid`
ENUM_R = 5  # maximum rank when enumerating all states (formula check)
ALL_EQUAL_RANKS = (1, 2, 4, 8, 16, 32)
MODEL = "ideal random hash (not keyed_mix), unbounded rank · D₀ = n+1 items, D₁ = n items"
CLAIM = DownsampledHLL.claim_under_test


@dataclass(frozen=True)
class SimConfig:
    """Simulation check: each world's top-k outputs from the select set → both worlds checked on a separate eval set"""

    T_select: int = 50_000
    T_eval: int = 200_000
    top_k: int = 5
    family_alpha: float = 0.01
    data_seed: int = 20261109
    key_seed: int = 15
    backend: str = "keyed_mix"

    def alpha_per_check(self, n_points: int) -> float:
        """Bonferroni: per n, ≤ 2k states × 2 worlds"""
        return self.family_alpha / (n_points * 2 * self.top_k * 2)


SIM = SimConfig()


# ---------- exact (ideal model) ----------

def _scaled_terms(state, m, pi0: Fraction, R: int):
    """Inclusion–exclusion terms: (sign × multiplicity, N_A) · P_n(s) = Σ coef·N_A^n / (Q·m·2^R)^n · requires R ≥ max(state)

    Registers with equal values are grouped → choosing a_v from group v has C(c_v, a_v) ways, instead of enumerating 2^k subsets
    state may be shorter than m = the remaining registers are unconstrained (→ marginal of the leading registers)
    """
    num, den = pi0.numerator, pi0.denominator
    counts = Counter(state)
    zeros = counts.pop(0, 0)
    groups = sorted(counts.items())
    base = zeros << R
    base += sum(c << (R - v) for v, c in groups)
    scaled_one = den * m << R  # 1 in units of 1/(Q·m·2^R)
    for pick in product(*(range(c + 1) for _, c in groups)):
        x = base + sum(a << (R - v) for (v, _), a in zip(groups, pick))
        coef = math.prod(math.comb(c, a) for (_, c), a in zip(groups, pick))
        yield (-1) ** sum(pick) * coef, scaled_one - num * x


def _scaled_sum(state, n, m, pi0: Fraction, R: int) -> int:
    """Σ_A (−1)^{|A|} N_A^n as an integer · P_n(s) = this / (Q·m·2^R)^n · requires R ≥ max(state)"""
    return sum(coef * base**n for coef, base in _scaled_terms(state, m, pi0, R))


def _scaled_sum_pair(state, n, m, pi0: Fraction, R: int) -> tuple[int, int]:
    """(`_scaled_sum` at n, at n+1) in one pass — N^{n+1} = N^n · N, no repeated powering (the main cost at large m)"""
    s_n = s_n1 = 0
    for coef, base in _scaled_terms(state, m, pi0, R):
        term = coef * base**n
        s_n += term
        s_n1 += term * base
    return s_n, s_n1


def state_prob(state, n: int, m: int, pi0: Fraction) -> Fraction:
    """Exact P(register vector = state) under a perfectly random hash · D has n distinct items · independent of order within state"""
    R = max(state)
    return Fraction(_scaled_sum(state, n, m, pi0, R), (pi0.denominator * m << R) ** n)


def _ratio(state, n: int, m: int, pi0: Fraction, R: int) -> Fraction | None:
    """Exact P₀(s)/P₁(s) (D₀ = n+1 items, D₁ = n items) · P₁ = 0 → None · requires R ≥ max(state)"""
    s1, s0 = _scaled_sum_pair(state, n, m, pi0, R)
    if s1 == 0:
        return None
    return Fraction(s0, s1 * (pi0.denominator * m << R))


def exact_ratio(state, n: int, m: int, pi0: Fraction) -> Fraction | None:
    """Exact P₀(s)/P₁(s) under a perfectly random hash (D₀ = n+1 items, D₁ = n items) · P₁ = 0 → None (support mismatch)"""
    return _ratio(state, n, m, pi0, max(state))


def register_marginal_prob(registers, n: int, m: int, pi0: Fraction) -> Fraction:
    """Exact P(registers 0..J−1 = `registers`) under a perfectly random hash, ignoring registers J..m−1 (J ≤ m)

 the output of a mechanism post-processed down to its first J registers (in order) · J = m → `state_prob`
    Same formula as `state_prob`: F = 1 − (π₀/m)·Σ_{j<J} 2^{−s_j} — unconstrained registers do not reduce F
    """
    if not 0 < len(registers) <= m:
        raise ValueError(f"need 1..m registers (got {len(registers)}, m={m})")
    R = max(registers)
    return Fraction(_scaled_sum(registers, n, m, pi0, R), (pi0.denominator * m << R) ** n)


def log_ratio(state, n: int, m: int, pi0: Fraction) -> float:
    """ln P₀(s)/P₁(s) · P₁ = 0 → +inf · exact ratio first, then one log (separate logs of big ints, then subtracting, accumulates error)"""
    ratio = _ratio(state, n, m, pi0, max(state))
    return math.inf if ratio is None else math.log(ratio)


def eps_true_closed_form(n: int, m: int, eps: float) -> float:
    """ε_true = ∞ if n < m · otherwise max(ε, ln((n+1)/(n+1−m))) — derivation in the module docstring"""
    if n < m:
        return math.inf
    return max(eps, math.log((n + 1) / (n + 1 - m)))


@dataclass(frozen=True)
class Extremes:
    min_log_ratio: float
    min_state: tuple
    max_log_ratio: float
    max_state: tuple


def log_ratio_extremes(n: int, m: int, pi0: Fraction, R: int) -> Extremes:
    """Enumerate every register multiset with rank ≤ R exactly → min/max of ln P₀/P₁ + the states attaining them · requires n ≥ m"""
    if n < m:
        raise ValueError(f"n < m → some state has P₁ = 0 (ε = ∞), no need to enumerate (n={n}, m={m})")
    lo = hi = None
    for state in combinations_with_replacement(range(R + 1), m):
        ratio = _ratio(state, n, m, pi0, R)
        lo = (ratio, state) if lo is None or ratio < lo[0] else lo  # exact comparison · one log at the end
        hi = (ratio, state) if hi is None or ratio > hi[0] else hi
    return Extremes(math.log(lo[0]), lo[1], math.log(hi[0]), hi[1])


# ---------- simulation (the real mechanism) ----------

def multiset_counts(states: np.ndarray) -> Counter:
    """Count outputs by the multiset of register values (registers are exchangeable under a random hash)"""
    rows, counts = np.unique(np.sort(states, axis=1), axis=0, return_counts=True)
    return Counter({tuple(int(v) for v in row): int(c) for row, c in zip(rows, counts)})


def _orderings(state) -> int:
    return math.factorial(len(state)) // math.prod(math.factorial(c) for c in Counter(state).values())


@dataclass(frozen=True)
class SimCheck:
    n: int
    world: str
    state: tuple
    count: int
    T: int
    p_exact: float
    ci_low: float
    ci_high: float

    @property
    def ok(self) -> bool:
        return self.ci_low <= self.p_exact <= self.ci_high


def simulation_checks(n: int, alpha: float, sim: SimConfig = SIM) -> list[SimCheck]:
    """Union of each world's top-k outputs (select set) → count both worlds on a separate eval set → are exact P₀, P₁ inside two-sided CP intervals?

    Checking the same state in both worlds = checking that output's P₀/P₁ · separate select/eval sets avoid bias from picking outputs that happened to be frequent
    `rng_data`/`rng_seed` separate objects · seeds tied to (seed, p, n) · 4 disjoint key sets
    ⚠️ This check can only see frequent outputs — the empty state that attains ε (P ≈ 2^{−(n+1)}) is invisible to simulation
    """
    m = 1 << P
    rng_data = np.random.default_rng([sim.data_seed, P, n])
    rng_seed = np.random.default_rng([sim.key_seed, P, n])
    d0, d1 = neighbouring_datasets(n, rng_data)
    worlds = {"D0": (DownsampledHLL(d0, P, EPS, hash=keyed_mix), n + 1),
              "D1": (DownsampledHLL(d1, P, EPS, hash=keyed_mix), n)}
    keys = np.split(draw_distinct_uint64(rng_seed, 2 * (sim.T_select + sim.T_eval)),
                    np.cumsum([sim.T_select, sim.T_select, sim.T_eval]))
    selected = []
    for (mech, _), k in zip(worlds.values(), keys[:2]):
        selected += [s for s, _ in multiset_counts(mech.sample(k)).most_common(sim.top_k) if s not in selected]
    checks = []
    for (world, (mech, size)), k in zip(worlds.items(), keys[2:]):
        evals = multiset_counts(mech.sample(k))
        for state in selected:
            ct = evals[state]
            checks.append(SimCheck(
                n=n, world=world, state=state, count=ct, T=sim.T_eval,
                p_exact=float(_orderings(state) * state_prob(state, size, m, PI0)),
                ci_low=float(cp_lower(ct, sim.T_eval, alpha / 2)),
                ci_high=float(cp_upper(ct, sim.T_eval, alpha / 2)),
            ))
    return checks


# ---------- results ----------

@dataclass(frozen=True)
class ExactRow:
    """One row = one n at p = 4"""

    claim_under_test: str
    model: str
    p: int
    n: int
    n0: float
    n_over_n0: float
    eps: float
    eps_true: float
    log_ratio_inf: float  # inf of ln P₀/P₁ = ln(1−π₀), attained exactly at the empty state
    log_ratio_sup: float  # sup of ln P₀/P₁ = ln((n+1)/(n+1−m)), not attained (limit rank → ∞) · n < m → inf
    eps_witness: float  # max exact |ln ratio| at concrete states (empty / all registers = max r) — does not rely on the formula
    eps_lb_full_grid: float
    looseness: float  # ε − ε_true only for n ≥ n₀ (covered by Thm 2.4) · n < n₀ has no guarantee → nan
    p0_empty_state: float  # P(empty state | D₀) = (1−π₀)^{n+1} — frequency of the output with |ln ratio| = ε exactly
    enum_R: int
    enum_max_log_ratio: float  # actual max over states with rank ≤ ENUM_R (nan if n < m)


def main():
    use_utf8_stdout()
    git = git_state()  # before the run = the code that actually produces the numbers
    if git["dirty"]:
        sys.exit("🚨 working tree dirty — numbers would not trace back to a commit · commit/stash first, or run in a clean worktree")
    if abs(float(PI0) - retention_prob(EPS)) > 1e-15:
        raise RuntimeError("exact PI0 does not match retention_prob(ε)")
    m, n0_value = 1 << P, n0(P, EPS)
    grid = {r["n"]: r["eps_lb"] for r in read_summary(OUT_DIR / "full_grid.csv") if r["p"] == P}
    empty = (0,) * m
    failures, rows, all_equal, witnesses = [], [], {}, {}

    for n in FULL_GRID_NS:
        eps_true = eps_true_closed_form(n, m, EPS)
        if n < m:
            # support-mismatch witness: n+1 non-empty registers — D₁ cannot produce it, D₀ can
            mismatch = (0,) * (m - n - 1) + (1,) * (n + 1)
            p0, p1 = state_prob(mismatch, n + 1, m, PI0), state_prob(mismatch, n, m, PI0)
            witnesses[n] = {"state": mismatch, "P0": float(p0), "P1": float(p1)}
            if not (p1 == 0 < p0):
                failures.append(f"n={n}: support-mismatch witness is not real (P0={p0}, P1={p1})")
            extremes, sup, eps_witness = None, math.inf, log_ratio(mismatch, n, m, PI0)
        else:
            sup = math.log((n + 1) / (n + 1 - m))
            extremes = log_ratio_extremes(n, m, PI0, ENUM_R)
            if extremes.min_state != empty or abs(extremes.min_log_ratio - math.log(1 - float(PI0))) > 1e-12:
                failures.append(f"n={n}: min is not ln(1−π₀) at the empty state "
                                f"({extremes.min_log_ratio}, {extremes.min_state})")
            if extremes.max_state != (ENUM_R,) * m or not extremes.max_log_ratio < sup:
                failures.append(f"n={n}: max contradicts the formula ({extremes.max_log_ratio} @ {extremes.max_state} vs sup {sup})")
            all_equal[n] = {r: log_ratio((r,) * m, n, m, PI0) for r in ALL_EQUAL_RANKS}
            top = all_equal[n][ALL_EQUAL_RANKS[-1]]
            if not (top < sup and sup - top < 1e-6):
                failures.append(f"n={n}: state with all registers = {ALL_EQUAL_RANKS[-1]} does not converge to sup ({top} vs {sup})")
            eps_witness = max(abs(log_ratio(empty, n, m, PI0)), top)
            if abs(eps_true - eps_witness) > 1e-6:
                failures.append(f"n={n}: formula {eps_true} does not match ε_witness {eps_witness}")
            if n >= n0_value and max(extremes.max_log_ratio, *all_equal[n].values(), eps_witness) > EPS + 1e-12:
                failures.append(f"n={n} ≥ n₀: some state has |ln ratio| > ε — contradicts Thm 2.4")
        if eps_witness < grid[n]:
            failures.append(f"n={n}: ε_witness {eps_witness} < ε_LB {grid[n]}")
        rows.append(ExactRow(
            claim_under_test=CLAIM, model=MODEL,
            p=P, n=n, n0=n0_value, n_over_n0=n / n0_value, eps=EPS, eps_true=eps_true,
            log_ratio_inf=math.log(1 - float(PI0)), log_ratio_sup=sup, eps_witness=eps_witness,
            eps_lb_full_grid=grid[n], looseness=EPS - eps_true if n >= n0_value else math.nan,
            p0_empty_state=float((1 - PI0) ** (n + 1)),
            enum_R=ENUM_R, enum_max_log_ratio=extremes.max_log_ratio if extremes else math.nan,
        ))

    alpha = SIM.alpha_per_check(len(FULL_GRID_NS))
    sims = [c for n in FULL_GRID_NS for c in simulation_checks(n, alpha)]
    failures += [f"sim n={c.n} {c.world} {c.state}: P exact {c.p_exact:.3g} outside CI [{c.ci_low:.3g}, {c.ci_high:.3g}]"
                 for c in sims if not c.ok]

    print(f"{'n':>4} {'n/n₀':>6} {'ε_true':>8} {'ε_wit':>8} {'ε_LB':>8} {'ln 2':>7} {'loose':>8}"
          f"  sup ln P₀/P₁   max(R≤{ENUM_R})")
    for r in rows:
        print(f"{r.n:>4} {r.n_over_n0:>6.3g} {r.eps_true:>8.4f} {r.eps_witness:>8.4f} {r.eps_lb_full_grid:>8.4f} "
              f"{r.eps:>7.4f} {r.looseness:>8.4f}  {r.log_ratio_sup:>12.4f}  {r.enum_max_log_ratio:>10.4f}")
    print("\nstate with every register = r → ln P₀/P₁ (converges to sup):")
    for n, series in all_equal.items():
        print(f"  n={n}: " + "  ".join(f"r={r}:{v:.4f}" for r, v in series.items()))
    print(f"\nsimulation: {sum(c.ok for c in sims)}/{len(sims)} (state, world) inside the CP CI (α per check = {alpha:.3g})")

    if failures:
        print("🚨 sanity check failed — stop and report, not writing results:")
        for f in failures:
            print("   " + f)
        sys.exit(1)

    config = {
        "claim_under_test": CLAIM, "model": MODEL,
        "p": P, "eps": EPS, "pi0": str(PI0), "ns": FULL_GRID_NS, "enum_R": ENUM_R,
        "eps_lb_source": "results/summary/full_grid.csv",
        "all_equal_log_ratio": all_equal,
        "support_mismatch_witness": witnesses,
        "simulation": {**asdict(SIM), "alpha_per_check": alpha,
                       "checks": [{**asdict(c), "state": list(c.state)} for c in sims]},
        "git": git,
    }
    csv_path, json_path = write_rows(NAME, rows, config, OUT_DIR)
    print(f"✅ all sanity checks passed · wrote {csv_path}\n     {json_path}")


if __name__ == "__main__":
    main()
