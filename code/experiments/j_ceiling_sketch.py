"""Audit ceiling on the sketch = the J ceiling combined with the sketch's true add-direction ε

pure ε · Dickens Thm 2.4 + Alg 1b · under the ideal-hash model (not `keyed_mix`) · **a computation, not an ε_LB**

`j_ceiling` is loose in the item-addition direction because the binomial J pair is not ε-DP there — but the sketch's true add-direction ε is known
(`exact_eps` docstring): sup ln P₀/P₁ = ln((n+1)/(n+1−m)) for n ≥ m (not attained · limit rank → ∞) · n < m → ∞
An add-direction ε_LB at expected counts cannot exceed the event's true ratio ⇒ cannot exceed this sup, hence

    ceiling on the sketch = max( removal direction of J , min( addition direction of J , ln((n+1)/(n+1−m)) ) )

Depends on p (through m = 2ᵖ), unlike `j_ceiling`, which depends on n only · same limitation as `j_ceiling`: count = expected value,
not a strict upper bound for every run
"""

import math
import sys
from dataclasses import asdict, dataclass

import numpy as np

from dpsketch.audit.summary import git_state, write_rows
from dpsketch.sketches import n0, retention_prob
from experiments.j_ceiling import CLAIM, CONFIG as J_CONFIG, j_ceiling
from experiments.runner import OUT_DIR, use_utf8_stdout


def sketch_add_sup(n: int, m: int) -> float:
    """sup of ln P₀/P₁ (item-addition direction) for the HLL + Alg 1b sketch under an ideal hash · independent of ε"""
    return math.inf if n < m else math.log((n + 1) / (n + 1 - m))


@dataclass(frozen=True)
class SketchCeiling:
    remove: float  # removal direction of J (≤ ε)
    add_j: float  # addition direction of J (may exceed ε)
    add_sup: float  # the sketch's true add-direction ε
    ceiling_j: float  # max(remove, add_j) = the value from `j_ceiling`

    @property
    def ceiling(self) -> float:
        return max(self.remove, min(self.add_j, self.add_sup))


def sketch_ceiling(n: int, p: int, eps: float, T: int, alpha_point: float) -> SketchCeiling:
    c = j_ceiling(n, eps, T, alpha_point)
    return SketchCeiling(c.remove.eps_lb, c.add.eps_lb, sketch_add_sup(n, 1 << p), c.eps_lb)


MODEL = ("ideal random hash (not keyed_mix) · keep decision per item fixed per key · D₀ = n+1 items, D₁ = n items "
         "· computation, not ε_LB · count = expected value")


@dataclass(frozen=True)
class SketchCeilingConfig:
    name: str = "j_ceiling_sketch"
    eps_values: tuple[float, ...] = J_CONFIG.eps_values
    Ts: tuple[int, ...] = J_CONFIG.Ts
    alpha_point: float = J_CONFIG.alpha_point
    ps: tuple[int, ...] = (4, 6, 8, 10, 12, 14)
    n_over_n0s: tuple[float, ...] = (1.0, 2.0, 4.0)  # the "cannot see ε" claim is meaningful only for n ≥ n₀


CONFIG = SketchCeilingConfig()


@dataclass(frozen=True)
class SketchCeilingRow:
    claim_under_test: str
    model: str
    eps: float
    p: int
    n: int
    n_over_n0: float
    T: int
    alpha_point: float
    ceiling_remove_j: float
    ceiling_add_j: float
    add_sup_sketch: float  # ln((n+1)/(n+1−m))
    ceiling_j: float  # the value from `j_ceiling` (max of 2 directions of J)
    ceiling_sketch: float  # max(removal J, min(addition J, add_sup))
    below_eps: bool  # ceiling_sketch < ε


def points(cfg: SketchCeilingConfig = CONFIG):
    for eps in cfg.eps_values:
        for p in cfg.ps:
            for r in cfg.n_over_n0s:
                yield eps, p, math.ceil(r * n0(p, eps)), r


def main():
    use_utf8_stdout()
    git = git_state()
    if git["dirty"]:
        sys.exit("🚨 working tree dirty — numbers would not trace back to a commit · commit first")
    cfg = CONFIG
    rows, failures = [], []
    for eps, p, n, r in points(cfg):
        for T in cfg.Ts:
            s = sketch_ceiling(n, p, eps, T, cfg.alpha_point)
            if s.ceiling > s.ceiling_j + 1e-12 or s.remove > eps:
                failures.append(f"ε={eps:.4f} p={p} n={n} T={T}: {s}")
            rows.append(SketchCeilingRow(CLAIM, MODEL, eps, p, n, r, T, cfg.alpha_point, s.remove, s.add_j, s.add_sup,
                                         s.ceiling_j, s.ceiling, s.ceiling < eps))
    if failures:
        print("🚨 check failed — not writing results:")
        print("\n".join("   " + f for f in failures))
        sys.exit(1)

    print(f"ceiling on the sketch (J combined with the add-direction sup) · α_point = {cfg.alpha_point:.3g} · under the ideal-hash model, not ε_LB")
    for eps in cfg.eps_values:
        print(f"ε = {eps:.4f}")
        for p in cfg.ps:
            for r in cfg.n_over_n0s:
                cells = [x for x in rows if x.eps == eps and x.p == p and x.n_over_n0 == r]
                print(f"  p={p:>2} n/n₀={r:<3} n={cells[0].n:>7} " + " ".join(f"{x.ceiling_sketch:.3f}" for x in cells))
    config = {
        **asdict(cfg),
        "claim_under_test": CLAIM,
        "model": MODEL,
        "n": "ceil(n_over_n0 · n₀(p, ε)) · n₀ = 2ᵖ/(1 − e^{−ε}) (`dpsketch.sketches.n0`)",
        "ceiling": "max(removal direction of J, min(addition direction of J, ln((n+1)/(n+1−m)))) · J per experiments.j_ceiling "
                   "· add_sup = true add-direction ε of the sketch · a computation under the ideal-hash model, not ε_LB · count = expected value",
        "git": git,
    }
    csv_path, json_path = write_rows(cfg.name, rows, config, OUT_DIR)
    n_below = sum(x.below_eps for x in rows)
    print(f"✅ {n_below}/{len(rows)} points below ε · wrote {csv_path}\n     {json_path}")


if __name__ == "__main__":
    main()
