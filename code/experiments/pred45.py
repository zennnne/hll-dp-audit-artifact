"""Predictions locked before the runs — pure ε · Dickens Thm 2.4 + Alg 1b · under the ideal-hash model

⚠️ Every number in the output files = a computation under the ideal-hash model (not `keyed_mix`) · **not an ε_LB** · committed before the new audit results came back

3 output files (new names · do not overwrite `j_ceiling` / `exact_eps*`):
- `pred45_j_ceiling` = the J ceiling at every point to be run, at the T / α_point of its own family (×10 0.01/60 · sweep 0.01/40 ·
  left 0.01/28) + the already measured points (full_grid · eps2_grid) with their measured ε_LB and the verdict per `CRITERION` · families in `MEASURED`
  (sweep ← `eps_sweep`) get their measured ε_LB + verdict the same way
- `pred45_left_events` = the support-mismatch event of the 14 left points + the ε_LB this event gives if count = expected value
- `pred45_exact_eps` = exact true ε at n/n₀ = 1 of the sweep → confirms it equals ε exactly
"""

import math
import sys
from dataclasses import asdict, dataclass
from enum import StrEnum
from fractions import Fraction

import numpy as np
from scipy.stats import binom

from dpsketch.audit import read_summary
from dpsketch.audit.summary import git_state, write_rows
from dpsketch.audit.grid import n_from_ratio
from dpsketch.sketches import n0, retention_prob
from dpsketch.stats import bonferroni_alpha, cp_lower, cp_upper, eps_lb
from experiments import exact_eps
from experiments.full_grid import GRID
from experiments.j_ceiling import CLAIM, MODEL, j_ceiling, j_logpmfs, tails
from experiments.runner import OUT_DIR, use_utf8_stdout

LABEL = "ideal hash · not ε_LB"
EXISTING = ("full_grid", "eps2_grid")  # already measured ε_LB (multi-run · T_eval = 10⁵ · α_point = 0.01/60) → compared with the criterion
MEASURED = {"sweep": "eps_sweep"}  # families whose results are back → measured ε_LB (multi-run) goes into their rows
LN2 = math.log(2)
PS = (4, 6, 8, 10, 12)
LEFT_N_OVER_N0 = (1 / 16, 1 / 32, 1 / 64)
SWEEP_EPS = (0.1, 0.25, 0.5, 1.0)


@dataclass(frozen=True)
class PredFamily:
    """Bonferroni family of one experiment (number of points × 2 directions) + its T_eval"""

    name: str
    experiment: str
    n_points: int
    T: int

    @property
    def alpha_point(self) -> float:
        return bonferroni_alpha(self.n_points)


FAMILIES = {
    "x10": PredFamily("x10", "full_grid ×10 (ε = ln 2 · 30 points)", 30, 10**6),
    "sweep": PredFamily("sweep", "ε sweep ε ∈ {0.1, 0.25, 0.5, 1} × p ∈ {4…12} at n/n₀ = 1", 20, 10**5),
    "left": PredFamily("left", "left extension n/n₀ ∈ {1/16, 1/32, 1/64} (ε = ln 2 · 14 points after removing duplicates)", 14, 10**5),
    "existing": PredFamily("existing", "full_grid (ε = ln 2) / eps2_grid (ε = 2), already measured — 30 points each", 30, 10**5),
}


def support_mismatch_prob(p: int, n: int, eps: float) -> float:
    """P(n+1 non-empty registers | D₀) = π₀^{n+1} · ∏_{i=0}^{n} (m−i)/m · n+1 > m → 0"""
    m = 1 << p
    if n + 1 > m:
        return 0.0
    return math.exp((n + 1) * math.log(retention_prob(eps)) + sum(math.log((m - i) / m) for i in range(n + 1)))


def _n(p: int, n_over_n0: float, eps: float) -> int:
    """The n rounding rule of `PointConfig.n` (n/n₀ ≥ 1 → ⌈·⌉ · < 1 → ordinary rounding), then forced ≥ 1 (left extension)"""
    return max(1, n_from_ratio(n_over_n0, n0(p, eps)))


class Verdict(StrEnum):
    """Verdict per `CRITERION` · the value = the string written to the CSV"""

    PENDING = ""  # no result yet
    WITHIN = "≤ ceiling"
    COUNT_NOISE = "above ceiling within count noise"
    ABNORMAL = "abnormally above"
    VIOLATION = "above ε = guarantee violated (1−α) · stop and check"  # n ≥ n₀ only · same stop check as `runner.guarantee_violations`


@dataclass(frozen=True)
class CeilingRow:
    """J ceiling at one point, at the T / α_point of its own family"""

    label: str
    claim_under_test: str
    model: str
    family: str
    eps: float
    p: int
    n: int
    n0: float
    n_over_n0: float
    T: int
    alpha_point: float
    ceiling: float  # max of 2 directions (count = expected value) = what the harness's `eps_lb` reads
    ceiling_remove: float
    ceiling_add: float
    add_event: str
    abnormal_above: float  # the "abnormally above" threshold locked before the run (see `abnormal_threshold`)
    abnormal_effective: float  # the threshold `verdict` actually uses: n ≥ n₀ → min(abnormal_above, ε) · n < n₀ → abnormal_above (see `CRITERION`)
    predicted_eps_lb_event: float  # the single support-mismatch event · eps_lb(round(T·P), 0) · see `LeftEventRow`
    may_exceed_eps_via_other_events: bool  # n < n₀ · this event ≤ ε but J ceiling > ε → may exceed ε through other events (≤ ceiling) · not abnormal
    eps_lb_measured: float  # family "existing" + `MEASURED` (multi-run · measured ε_LB) · others = nan (no result yet)
    verdict: Verdict  # `verdict` of eps_lb_measured · empty = no result yet


CRITERION = (
    "Criterion for 'abnormally above' (locked before the results came back): per point, the measured ε_LB (multi-run) is compared with "
    "(1) ceiling = the J ceiling at count = round(T·P) (expected value) and "
    "(2) abnormal_above = the same ceiling but with every event's counts pushed to the noise edge: numerator = upper 1−β quantile of Bin(T, P_num), "
    "denominator = lower β quantile of Bin(T, P_den) · β = that family's α_point (same Bonferroni as the audit) · max over all events J ≤ t / J > t "
    "in both directions, like ceiling · ε_LB ≤ ceiling → '≤ ceiling' · ceiling < ε_LB ≤ abnormal_above → 'above ceiling within count noise' "
    "(not abnormal · count = expected value, not an upper edge for every run) · ε_LB > abnormal_above → 'abnormally above' = stop and check "
    "(bug / keyed_mix deviating from the ideal hash) before reporting anything · not a privacy conclusion · "
    "🔒 tightened 2026-12-09 (before any result came back): at n/n₀ ≥ 1 the true ε under an ideal hash = ε exactly → "
    "abnormal_effective = min(abnormal_above, ε) · ε_LB > ε there → 'above ε = guarantee violated (1−α) · stop and check' "
    "(decided before comparing with ceiling, because the add-direction J ceiling can exceed ε at n ≥ n₀ · same stop check as runner · not a privacy conclusion) · n/n₀ < 1 (true ε = ∞) → abnormal_effective = abnormal_above"
)


def abnormal_threshold(n: int, eps: float, T: int, alpha_point: float) -> float:
    """J ceiling with counts pushed to the noise edge (numerator = upper 1−β quantile · denominator = lower β quantile · β = α_point) · see `CRITERION`"""
    beta = alpha_point
    q0, q1 = (np.concatenate(tails(lp)) for lp in j_logpmfs(n, eps))
    best = 0.0
    for q_num, q_den in ((q0, q1), (q1, q0)):
        ct_num = binom.isf(beta, T, q_num)  # P(X > ct) ≤ β
        ct_den = binom.ppf(beta, T, q_den)
        with np.errstate(divide="ignore"):
            e = np.log(cp_lower(ct_num, T, alpha_point / 2)) - np.log(cp_upper(ct_den, T, alpha_point / 2))
        best = max(best, float(np.max(e)))
    return best


def eps_bound(n_over_n0: float, eps: float) -> float:
    """True ε under an ideal hash, as used by the criterion: n/n₀ ≥ 1 → ε · < 1 → ∞"""
    return eps if n_over_n0 >= 1 else math.inf


def verdict(eps_lb: float, ceiling: float, abnormal_above: float, eps_bound: float = math.inf) -> Verdict:
    """Classify a measured ε_LB per `CRITERION` (effective threshold = min(abnormal_above, eps_bound)) · nan (no result yet) → `Verdict.PENDING`"""
    if math.isnan(eps_lb):
        return Verdict.PENDING
    if eps_lb > eps_bound:  # before comparing with the ceiling: the J ceiling can exceed ε at n ≥ n₀ (add direction looser than the sketch · `j_ceiling`)
        return Verdict.VIOLATION
    if eps_lb <= ceiling:
        return Verdict.WITHIN
    return Verdict.COUNT_NOISE if eps_lb <= abnormal_above else Verdict.ABNORMAL


def _event_prediction(p: int, n: int, eps: float, f: PredFamily) -> float:
    """ε_LB the single support-mismatch event gives if count = round(T·P) (a prediction under the ideal hash, not an ε_LB)"""
    return float(eps_lb(round(f.T * support_mismatch_prob(p, n, eps)), 0, f.T, f.alpha_point))


def _point_specs() -> list[tuple[str, float, int, int, float]]:
    """(family, ε, p, n, n/n₀) for every predicted point"""
    specs = [("x10", pt.eps, pt.p, pt.n, pt.n_over_n0) for pt in GRID.points()]
    specs += [("sweep", eps, p, _n(p, 1.0, eps), 1.0) for eps in SWEEP_EPS for p in PS]
    specs += [("left", LN2, p, n, r) for p, n, r in left_points()[0]]
    return specs


def ceiling_rows() -> list[CeilingRow]:
    """Ceilings at every point to be run (×10 · sweep · left) + already measured points (full_grid · eps2_grid) with measured ε_LB · families in `MEASURED` get their measured ε_LB too"""
    measured = {(f, row["eps"], row["p"], row["n"]): row["eps_lb"]
                for f, name in MEASURED.items() for row in read_summary(OUT_DIR / f"{name}.csv")}
    specs = [(f, eps, p, n, r, measured.get((f, eps, p, n), math.nan)) for f, eps, p, n, r in _point_specs()]
    for name in EXISTING:
        specs += [("existing", row["eps"], row["p"], row["n"], row["n_over_n0"], row["eps_lb"])
                  for row in read_summary(OUT_DIR / f"{name}.csv")]
    return [ceiling_row(FAMILIES[fam], eps, p, n, r, measured) for fam, eps, p, n, r, measured in specs]


def ceiling_row(f: PredFamily, eps: float, p: int, n: int, r: float, measured: float = math.nan) -> CeilingRow:
    """J ceiling + `CRITERION` thresholds of one point at the T / α_point of family `f` · `measured` = measured ε_LB (nan = no result yet)"""
    c = j_ceiling(n, eps, f.T, f.alpha_point)
    above = abnormal_threshold(n, eps, f.T, f.alpha_point)
    bound = eps_bound(r, eps)
    pred = _event_prediction(p, n, eps, f)
    return CeilingRow(
        label=LABEL, claim_under_test=CLAIM, model=MODEL, family=f.name, eps=eps, p=p, n=n, n0=n0(p, eps),
        n_over_n0=r, T=f.T, alpha_point=f.alpha_point, ceiling=c.eps_lb, ceiling_remove=c.remove.eps_lb,
        ceiling_add=c.add.eps_lb, add_event=c.add.event, abnormal_above=above,
        abnormal_effective=min(above, bound), predicted_eps_lb_event=pred,
        may_exceed_eps_via_other_events=r < 1 and c.eps_lb > eps and not pred > eps,
        eps_lb_measured=measured, verdict=verdict(measured, c.eps_lb, above, bound),
    )


def left_points() -> tuple[list[tuple[int, int, float]], list[tuple[int, float, int]]]:
    """Left points (p, n, n/n₀) at ε = ln 2 after removing duplicate (p, n) + the list of removed ones (p, n/n₀, n)"""
    pts, dropped, seen = [], [], set()
    for p in PS:
        for r in LEFT_N_OVER_N0:
            n = _n(p, r, LN2)
            if (p, n) in seen:
                dropped.append((p, r, n))
            else:
                seen.add((p, n))
                pts.append((p, n, r))
    return pts, dropped


@dataclass(frozen=True)
class LeftEventRow:
    """One left point: the expected support-mismatch event + the ε_LB this event gives if count = expected value + the J ceiling"""

    label: str
    claim_under_test: str
    model: str
    p: int
    m: int
    n: int
    n_over_n0: float
    eps: float
    T: int
    alpha_point: float
    eps_true: float  # = ∞ at every point (n < m)
    p_event_D0: float  # P(n+1 non-empty registers | D₀) · P(· | D₁) = 0
    expected_count: float  # T · p_event_D0
    count_lo: int  # lower β quantile of Bin(T, P) · β = α_point
    count_hi: int  # upper 1 − β quantile
    predicted_eps_lb_event: float  # prediction under the ideal hash, not an ε_LB: eps_lb(round(T·P), 0) · a single event, not the ceiling
    event_exceeds_ln2: bool
    ceiling: float  # J ceiling (all events · count = expected value)
    abnormal_above: float  # `CRITERION` threshold
    ceiling_exceeds_ln2: bool
    may_exceed_ln2_via_other_events: bool  # this event ≤ ln 2 but J ceiling > ln 2 → may exceed ln 2 through other events (≤ ceiling) · not abnormal


def left_event_rows() -> list[LeftEventRow]:
    f = FAMILIES["left"]
    rows = []
    for p, n, r in left_points()[0]:
        prob = support_mismatch_prob(p, n, LN2)
        c = j_ceiling(n, LN2, f.T, f.alpha_point)
        pred = _event_prediction(p, n, LN2, f)
        rows.append(LeftEventRow(
            label=LABEL, claim_under_test=CLAIM, model=MODEL, p=p, m=1 << p, n=n, n_over_n0=r, eps=LN2, T=f.T,
            alpha_point=f.alpha_point, eps_true=math.inf, p_event_D0=prob, expected_count=f.T * prob,
            count_lo=int(binom.ppf(f.alpha_point, f.T, prob)), count_hi=int(binom.isf(f.alpha_point, f.T, prob)),
            predicted_eps_lb_event=pred, event_exceeds_ln2=pred > LN2,
            ceiling=c.eps_lb, abnormal_above=abnormal_threshold(n, LN2, f.T, f.alpha_point), ceiling_exceeds_ln2=c.eps_lb > LN2,
            may_exceed_ln2_via_other_events=c.eps_lb > LN2 and not pred > LN2,
        ))
    return rows


WITNESS_P = 4  # exact ratios of concrete states for every ε (big ints are heavy at large p · the derivation does not depend on m/ε → the formula suffices)
WITNESS_RANK = 32


@dataclass(frozen=True)
class ExactRow:
    """Exact true ε at the n/n₀ = 1 points of the sweep (+ ε = ln 2 = the original point, for comparison with earlier files)"""

    label: str
    claim_under_test: str
    model: str
    eps: float
    p: int
    m: int
    n: int
    n0: float
    eps_true: float  # closed form max(ε, ln((n+1)/(n+1−m))) · ∞ if n < m
    add_item_loss_sup: float  # ln((n+1)/(n+1−m)) (not attained · limit rank → ∞)
    remove_item_loss: float  # −ln(1 − π₀) = ε, attained exactly at the empty sketch
    eps_true_equals_eps: bool
    witness_empty_log_ratio: float  # p = WITNESS_P: exact ln P₀/P₁ at the empty sketch · others nan
    witness_all_equal_log_ratio: float  # p = WITNESS_P: exact ln P₀/P₁ with every register = WITNESS_RANK · others nan


def exact_rows() -> list[ExactRow]:
    rows = []
    for eps in (LN2, *SWEEP_EPS):
        for p in PS:
            m, n = 1 << p, _n(p, 1.0, eps)
            pi0 = retention_prob(eps)
            eps_true = exact_eps.eps_true_closed_form(n, m, eps)
            w_empty = w_all = math.nan
            if p == WITNESS_P:
                frac = Fraction(pi0)  # exactly the same π₀ (float) the mechanism uses
                w_empty = exact_eps.log_ratio((0,) * m, n, m, frac)
                w_all = exact_eps.log_ratio((WITNESS_RANK,) * m, n, m, frac)
            rows.append(ExactRow(
                label=LABEL, claim_under_test=CLAIM, model=exact_eps.MODEL, eps=eps, p=p, m=m, n=n, n0=n0(p, eps),
                eps_true=eps_true, add_item_loss_sup=math.log((n + 1) / (n + 1 - m)),
                remove_item_loss=-math.log1p(-pi0), eps_true_equals_eps=eps_true == eps,
                witness_empty_log_ratio=w_empty, witness_all_equal_log_ratio=w_all,
            ))
    return rows


# ---------- main ----------

def main():
    use_utf8_stdout()
    git = git_state()  # before the run = the code that actually produces the numbers
    if git["dirty"]:
        sys.exit("🚨 working tree dirty — numbers would not trace back to a commit · commit first")
    ceilings, left, exact = ceiling_rows(), left_event_rows(), exact_rows()
    failures = [f"{r.family} ε={r.eps:.4f} p={r.p} n={r.n}: measured ε_LB {r.eps_lb_measured} {r.verdict}"
                for r in ceilings if r.verdict in (Verdict.ABNORMAL, Verdict.VIOLATION)]
    failures += [f"ε={r.eps} p={r.p} n={r.n}: true ε {r.eps_true} ≠ ε" for r in exact if not r.eps_true_equals_eps]
    if failures:
        print("🚨 check failed — not writing results:")
        for f in failures:
            print("   " + f)
        sys.exit(1)

    print(f"left (ε = ln 2 · T = 10⁵ · α_point = 0.01/28) · {LABEL}")
    print(f"{'p':>3} {'n':>4} {'n/n₀':>7} {'P(event|D₀)':>12} {'expected':>10} {'pred(event)':>12} {'J ceil':>8} {'abnorm >':>9}")
    for r in left:
        print(f"{r.p:>3} {r.n:>4} {r.n_over_n0:>7.4g} {r.p_event_D0:>12.3e} {r.expected_count:>10.4g}"
              f" {r.predicted_eps_lb_event:>12.3f} {r.ceiling:>8.3f} {r.abnormal_above:>9.3f}")
    print(f"\nJ ceiling at n/n₀ = 1 · {LABEL}")
    for r in ceilings:
        if r.n_over_n0 == 1.0 and r.family in ("x10", "sweep"):
            print(f"  {r.family:>5} ε={r.eps:.4f} p={r.p:>2} n={r.n:>5} T={r.T:.0e}: {r.ceiling:.3f}"
                  f" (abnormal > {r.abnormal_above:.3f} · effective > {r.abnormal_effective:.3f})")

    pts, dropped = left_points()
    common = {
        "label": LABEL, "claim_under_test": CLAIM,  #
        "families": {k: {**asdict(f), "alpha_point": f.alpha_point} for k, f in FAMILIES.items()},
        "abnormal_exceedance_criterion": CRITERION,
        "git": git,
    }
    outputs = [
        write_rows("pred45_j_ceiling", ceilings, {
            **common, "model": MODEL, "existing_eps_lb_sources": [f"results/summary/{n}.csv" for n in EXISTING],
            "measured_eps_lb_sources": {f: f"results/summary/{n}.csv" for f, n in MEASURED.items()},
            "ceiling": "J ceiling of `experiments.j_ceiling` at the family's T / α_point · count = expected value",
            "may_exceed_eps_via_other_events": "n/n₀ < 1 · the support-mismatch event predicts ≤ ε but the J ceiling > ε → ε_LB may legitimately read above ε "
                                               "through other events (not above the J ceiling) · not abnormal · true ε = ∞",
            "may_exceed_eps_via_other_events_points": [[r.family, r.eps, r.p, r.n] for r in ceilings
                                                       if r.may_exceed_eps_via_other_events]}, OUT_DIR),
        write_rows("pred45_left_events", left, {
            **common, "model": MODEL, "left_points": pts, "dropped_duplicates": dropped,
            "n_rule": "n = round(n/n₀ · n₀), then forced ≥ 1 · duplicate (p, n) removed",
            "event": "n+1 non-empty registers · P = π₀^{n+1} ∏_{i=0}^{n} (m−i)/m · D₁ cannot produce it",
            "predicted_eps_lb_event": "eps_lb(round(T·P), 0, T, α_point) = what this single event gives if count = expected value",
            "may_exceed_ln2_via_other_events": "the support-mismatch event predicts ≤ ln 2 but the J ceiling > ln 2 → ε_LB may legitimately read above ln 2 through "
                                               "other events (unusually large J), not above the J ceiling · not abnormal · consistent with true ε = ∞",
            "may_exceed_ln2_via_other_events_points": [[r.p, r.n] for r in left if r.may_exceed_ln2_via_other_events]},
            OUT_DIR),
        write_rows("pred45_exact_eps", exact, {
            **common, "model": exact_eps.MODEL, "witness_p": WITNESS_P, "witness_rank": WITNESS_RANK,
            "eps_true": "closed form (`exact_eps.eps_true_closed_form`) · the derivation does not depend on m/ε · checked with exact ratios at p = 4"},
            OUT_DIR),
    ]
    for csv_path, json_path in outputs:
        print(f"✅ wrote {csv_path}\n     {json_path}")


if __name__ == "__main__":
    main()
