"""Audit ceiling through J — pure ε · Dickens Thm 2.4 + Alg 1b · under the ideal-hash model

**Reduction:** under an ideal hash (not `keyed_mix`) + a keep decision per item fixed per key → the Alg 1b sketch
 post-processing of J = the number of sampled items (given J = j the sketch is the HLL of j random items · same law in both worlds)
· D₀ = n+1 items → J ~ Bin(n+1, π₀) · D₁ = n items → J ~ Bin(n, π₀) · LR(j) = P₀/P₁ = (n+1)(1−π₀)/(n+1−j)
→ any event on the sketch yields a pair (P₀(O), P₁(O)) achievable by the binomial pair · LR is monotone in j → threshold events on J
are Neyman–Pearson optimal · independent of p

**2 directions (of privacy loss, not of the threshold):**
- `add` = ln P₀(O)/P₁(O) (item-addition direction) · ⚠️ the J pair is **not ε-DP in this direction** (LR(j) > e^ε for j > (n+1)(1−(1−π₀)²)
  · J = n+1 only occurs under D₀) → this direction's ceiling can exceed ε for large T = J is looser than the sketch (the sketch's true add-direction ε < ε for n ≥ n₀)
  not a violation
- `remove` = ln P₁(O)/P₀(O) (item-removal direction) · LR ≥ 1−π₀ always → ceiling ≤ ε · the event attaining ε is J = 0 (= empty sketch)
  with probability e^{−ε(n+1)} under D₀
The harness's `eps_lb` already reads both directions (its O^C direction = ln P₁/P₀) → overall ceiling = max of the 2 directions (`JCeiling.eps_lb`)

count = round(T·P), as in the ceiling step of `oracle_audit` → CP at level α_point/2 per side like `eps_lb` · events = J ≤ t and J > t for every t
⚠️ A computation under the ideal-hash model, not an ε_LB · not a strict upper bound for every run (counts are set to their expected values)
"""

import math
import sys
from dataclasses import asdict, dataclass

import numpy as np
from scipy.stats import binom

from dpsketch.audit.summary import git_state, write_rows
from dpsketch.sketches import DownsampledHLL, retention_prob
from dpsketch.stats import FAMILY_ALPHA, cp_lower, cp_upper, eps_lb
from experiments.full_grid import GRID
from experiments.runner import OUT_DIR, use_utf8_stdout


def j_logpmfs(n: int, eps: float) -> tuple[np.ndarray, np.ndarray]:
    """ln pmf of J (log to avoid underflow at large n) on j = 0..n+1 · (Bin(n+1, π₀) for D₀, Bin(n, π₀) for D₁, whose ln pmf[n+1] = −inf)"""
    pi0 = retention_prob(eps)
    j = np.arange(n + 2)
    return binom.logpmf(j, n + 1, pi0), binom.logpmf(j, n, pi0)


@dataclass(frozen=True)
class JEvent:
    eps_lb: float  # ceiling (count = expected value), not an ε_LB from an audit
    event: str  # "J <= t" or "J > t" (its O^C is already covered in eps_lb)
    p0: float  # P(event | D₀)
    p1: float  # P(event | D₁)


@dataclass(frozen=True)
class JCeiling:
    add: JEvent  # ln P₀/P₁ = the direction the harness measures · the J pair is not ε-DP in this direction
    remove: JEvent  # ln P₁/P₀ · always ≤ ε

    @property
    def eps_lb(self) -> float:
        """Overall ceiling = what the harness's `eps_lb` can read (max of 2 directions)"""
        return max(self.add.eps_lb, self.remove.eps_lb)


def tails(logpmf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(P(J ≤ t), P(J > t)) for every t = 0..n+1 · the upper tail is accumulated from the right (not 1 − cdf, which loses precision in small tails)"""
    le = np.exp(np.logaddexp.accumulate(logpmf))
    ge = np.exp(np.logaddexp.accumulate(logpmf[::-1])[::-1])  # P(J ≥ t)
    return np.minimum(le, 1.0), np.minimum(np.append(ge[1:], 0.0), 1.0)


def j_ceiling(n: int, eps: float, T: int, alpha_point: float) -> JCeiling:
    """Ceiling on ε_LB at this T through the binomial pair of J, per direction, + the event attaining it (see the module docstring)

    ε must be finite (π₀ < 1) · ε = ∞ → π₀ = 1, nothing is sampled out, the J pair degenerates (J = n+1 vs n, separable 100%) → ValueError
    """
    log0, log1 = j_logpmfs(n, eps)  # ε = ∞ is rejected in retention_prob
    le0, gt0 = tails(log0)
    le1, gt1 = tails(log1)
    t = range(n + 2)
    names = [f"J <= {i}" for i in t] + [f"J > {i}" for i in t]
    q0, q1 = np.concatenate([le0, gt0]), np.concatenate([le1, gt1])
    ct0, ct1 = np.round(T * q0).astype(np.int64), np.round(T * q1).astype(np.int64)
    eps_lb(ct0, ct1, T, alpha_point)  # validate T, α like the estimator

    def best(ct_num, ct_den) -> JEvent:
        # one direction of `eps_lb` (CP at α/2 per side · clipped at 0) · max of 2 directions = exactly `eps_lb` (O^C is already in the event set)
        with np.errstate(divide="ignore"):
            e = np.maximum(np.log(cp_lower(ct_num, T, alpha_point / 2)) - np.log(cp_upper(ct_den, T, alpha_point / 2)), 0.0)
        i = int(np.argmax(e))
        return JEvent(float(e[i]), names[i], float(q0[i]), float(q1[i]))

    return JCeiling(add=best(ct0, ct1), remove=best(ct1, ct0))


# ---------- experiment: ceiling versus T ----------

CLAIM = DownsampledHLL.claim_under_test  # pure ε · Dickens Thm 2.4 + Alg 1b
MODEL = ("ideal random hash (not keyed_mix) · keep decision per item fixed per key · D₀ = n+1 items, D₁ = n items "
         "· computation, not ε_LB")

@dataclass(frozen=True)
class JCeilingConfig:
    name: str = "j_ceiling"
    eps_values: tuple[float, ...] = (float(np.log(2)), 0.5, 2.0)  # ln 2 = main · 0.5, 2 = stretch (same n values)
    Ts: tuple[int, ...] = tuple(10**k for k in range(4, 10))
    alpha_point: float = FAMILY_ALPHA / 60  # same as full_grid / oracle audit → directly comparable


CONFIG = JCeilingConfig()


def grid_ns() -> tuple[int, ...]:
    """Every n in the full_grid grid (p = 4…12 × n/n₀ = ⅛…4) · the ceiling does not depend on p, so only n remains"""
    return tuple(sorted({pt.n for pt in GRID.points()}))


@dataclass(frozen=True)
class JCeilingRow:
    claim_under_test: str
    model: str
    eps: float
    pi0: float
    n: int
    T: int
    alpha_point: float
    pr_empty_D0: float  # Pr(J = 0 | D₀) = e^{−ε(n+1)} (closed form)
    ceiling: float  # max of 2 directions = what the harness's eps_lb reads
    ceiling_remove: float  # item-removal direction ln P₁/P₀ · always ≤ ε
    remove_event: str
    remove_p0: float
    remove_p1: float
    ceiling_add: float  # item-addition direction ln P₀/P₁ · the J pair is not ε-DP here → may exceed ε (J is looser than the sketch)
    add_event: str
    add_p0: float
    add_p1: float


def main():
    use_utf8_stdout()
    git = git_state()  # before the run = the code that actually produces the numbers
    if git["dirty"]:
        sys.exit("🚨 working tree dirty — numbers would not trace back to a commit · commit first")
    cfg, ns = CONFIG, grid_ns()
    rows, failures = [], []
    for eps in cfg.eps_values:
        for n in ns:
            for T in cfg.Ts:
                c = j_ceiling(n, eps, T, cfg.alpha_point)
                if c.remove.eps_lb > eps:
                    failures.append(f"ε={eps:.4f} n={n} T={T}: removal-direction ceiling {c.remove.eps_lb:.4f} > ε")
                rows.append(JCeilingRow(
                    claim_under_test=CLAIM, model=MODEL, eps=eps, pi0=retention_prob(eps), n=n, T=T, alpha_point=cfg.alpha_point,
                    pr_empty_D0=math.exp(-eps * (n + 1)), ceiling=c.eps_lb,
                    ceiling_remove=c.remove.eps_lb, remove_event=c.remove.event, remove_p0=c.remove.p0, remove_p1=c.remove.p1,
                    ceiling_add=c.add.eps_lb, add_event=c.add.event, add_p0=c.add.p0, add_p1=c.add.p1,
                ))
    if failures:
        print("🚨 check failed (a removal-direction ceiling > ε is mathematically impossible = code bug) — not writing results:")
        for f in failures:
            print("   " + f)
        sys.exit(1)

    print(f"J ceiling (removal / addition) · ε = ln 2 · α_point = {cfg.alpha_point:.3g} · under the ideal-hash model, not ε_LB")
    print(f"{'n':>6} " + " ".join(f"{'T=1e' + str(round(math.log10(T))):>15}" for T in cfg.Ts))
    for n in ns:
        cells = [r for r in rows if r.eps == cfg.eps_values[0] and r.n == n]
        print(f"{n:>6} " + " ".join(f"{r.ceiling_remove:>7.4f}/{r.ceiling_add:<7.4f}" for r in cells))
    config = {
        **asdict(cfg),
        "ns": ns,
        "ns_source": "experiments.full_grid.GRID (p = 4…12 × n/n₀ = ⅛…4 at ε = ln 2) · the ε stretch uses the same n values",
        "claim_under_test": CLAIM,
        "model": MODEL,
        "reduction": "sketch = post-processing of J ~ Bin(n+1, π₀) vs Bin(n, π₀) · independent of p",
        "ceiling": "events J ≤ t / J > t for every t · count = round(T·P) · CP at level α_point/2 per side like eps_lb · per direction "
                   "· a computation under the ideal-hash model, not ε_LB · not a strict upper bound for every run (count = expected value)",
        "git": git,
    }
    csv_path, json_path = write_rows(cfg.name, rows, config, OUT_DIR)
    print(f"✅ removal-direction ceiling ≤ ε at every point · wrote {csv_path}\n     {json_path}")


if __name__ == "__main__":
    main()
