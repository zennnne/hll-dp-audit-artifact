"""Multi-run audit grid — config locked before the run → one result row per point · no I/O here (file writing lives in `summary`)

`GridConfig` = everything that determines the numbers (grid, T, α, seeds of `rng_data`/`rng_seed`, hash backend, scorers)
→ `points()` expands it into one `PointConfig` per point, with α_point already Bonferroni-corrected for the grid size
→ `Family` = several grids in one Bonferroni family (hand-declared · a shard uses the full family's α)
→ `run_point` builds the mechanism **pure ε · Dickens Thm 2.4 + Alg 1b** and calls `multirun` → `SummaryRow`
"""

import math
from dataclasses import dataclass, replace

import numpy as np

from dpsketch.audit.datasets import neighbouring_datasets
from dpsketch.audit.multirun import Scorer, multirun
from dpsketch.audit.scorers import HistogramLLRScorer, HLLEstimateScorer
from dpsketch.sketches import DownsampledHLL, blake2b_hash, keyed_mix, n0
from dpsketch.sketches.hll import HashFn
from dpsketch.stats import FAMILY_ALPHA, bonferroni_alpha

HASH_BACKENDS: dict[str, HashFn] = {"keyed_mix": keyed_mix, "blake2b_hash": blake2b_hash}
SCORERS: dict[str, type[Scorer]] = {"hll_estimate": HLLEstimateScorer, "llr_histogram": HistogramLLRScorer}


def n_from_ratio(n_over_n0: float, n0_value: float) -> int:
    """n/n₀ ≥ 1 → ⌈n/n₀ · n₀⌉ (guarantees n ≥ n₀, i.e. covered by Thm 2.4 / Cor 2.7, even for irrational n₀) · n/n₀ < 1 → ordinary rounding
    ε = ln 2: n₀ = 2^{p+1} → n/n₀ · n₀ is an exact integer and both rules agree (full_grid unchanged)
    Can return 0 (far left) — `PointConfig` raises · callers who want ≥ 1 must enforce it before declaring points"""
    target = n_over_n0 * n0_value
    return math.ceil(target) if n_over_n0 >= 1 else int(round(target))


@dataclass(frozen=True)
class PointConfig:
    """One grid point — enough to re-run and get exactly the same numbers · `alpha_point` comes from `GridConfig`, never set by hand"""

    p: int
    n_over_n0: float
    eps: float
    T_search: int
    T_eval: int
    alpha_point: float
    data_seed: int
    key_seed: int
    hash_backend: str
    scorers: tuple[str, ...]
    eval_batch: int | None = None  # evaluate in chunks (bounds RAM) · does not change the numbers

    def __post_init__(self):
        if self.n < 1:  # n = 0 → D₁ empty · multirun would run silently and return meaningless numbers
            raise ValueError(f"n must be ≥ 1 (p={self.p}, n/n₀={self.n_over_n0} → n={self.n})")

    @property
    def n0(self) -> float:
        return n0(self.p, self.eps)

    @property
    def n(self) -> int:
        return n_from_ratio(self.n_over_n0, self.n0)

    @property
    def key(self) -> str:
        """Point name within a family (ε, p, n) — used to select a shard's points and to detect duplicate/missing points when merging"""
        return f"eps={self.eps:.6g},p={self.p},n={self.n}"


@dataclass(frozen=True)
class GridConfig:
    """Grid locked before the run · Bonferroni family = number of grid points × 2 directions"""

    name: str
    ps: tuple[int, ...]
    n_over_n0s: tuple[float, ...]
    eps: float
    T_search: int
    T_eval: int
    data_seed: int
    key_seed: int
    hash_backend: str = "keyed_mix"
    scorers: tuple[str, ...] = ("hll_estimate", "llr_histogram")
    family_alpha: float = FAMILY_ALPHA
    eval_batch: int | None = None  # passed to `multirun` · does not change the numbers, only bounds RAM (p = 14)

    def __post_init__(self):
        if self.hash_backend not in HASH_BACKENDS:
            raise ValueError(f"hash_backend must be one of {sorted(HASH_BACKENDS)} (got {self.hash_backend!r})")
        unknown = set(self.scorers) - set(SCORERS)
        if not self.scorers or unknown:
            raise ValueError(f"scorers must be non-empty and in {sorted(SCORERS)} (got {self.scorers!r})")

    @property
    def n_points(self) -> int:
        return len(self.ps) * len(self.n_over_n0s)

    @property
    def family_size(self) -> int:
        return self.n_points * 2

    @property
    def alpha_point(self) -> float:
        return bonferroni_alpha(self.n_points, self.family_alpha)

    def points(self) -> list[PointConfig]:
        return [
            PointConfig(
                p=p, n_over_n0=r, eps=self.eps, T_search=self.T_search, T_eval=self.T_eval,
                alpha_point=self.alpha_point, data_seed=self.data_seed, key_seed=self.key_seed,
                hash_backend=self.hash_backend, scorers=self.scorers, eval_batch=self.eval_batch,
            )
            for p in self.ps
            for r in self.n_over_n0s
        ]


@dataclass(frozen=True)
class Family:
    """Hand-declared Bonferroni family — several `GridConfig`s (e.g. an ε sweep over several ε) counted as one family

    α_point = family_alpha / (points in the whole family × 2 directions) · a shard runs only some points but α always comes from the full family
    A single-grid family = exactly that grid (same points, same α) · a duplicate point (ε, p, n) = raise (remove it before declaring)
    """

    name: str
    grids: tuple[GridConfig, ...]
    family_alpha: float = FAMILY_ALPHA

    def __post_init__(self):
        keys = [pt.key for grid in self.grids for pt in grid.points()]
        if len(set(keys)) != len(keys):
            raise ValueError(f"family {self.name!r} has duplicate points: {sorted({k for k in keys if keys.count(k) > 1})}")

    @property
    def n_points(self) -> int:
        return sum(grid.n_points for grid in self.grids)

    @property
    def family_size(self) -> int:
        return self.n_points * 2

    @property
    def alpha_point(self) -> float:
        return bonferroni_alpha(self.n_points, self.family_alpha)

    def points(self) -> list[PointConfig]:
        return [replace(pt, alpha_point=self.alpha_point) for grid in self.grids for pt in grid.points()]


@dataclass(frozen=True)
class SummaryRow:
    """One row of a summary CSV · ct₀/ct₁ are in the row → ε_LB can be recomputed at another α without re-running trials"""

    claim_under_test: str
    p: int
    n: int
    n0: float
    n_over_n0: float
    eps: float
    hash_backend: str
    scorer: str
    direction: str
    threshold: float
    ct0: int
    ct1: int
    T_search: int
    T_eval: int
    alpha_point: float
    eps_lb: float
    auc: float


def run_point(config: PointConfig) -> SummaryRow:
    """Audit one point · `rng_data` and `rng_seed` are separate objects per the seed discipline

    Each point's seeds are tied to (seed, p, n) → different points get independent data/keys, and one point can be re-run without the whole grid
    """
    rng_data = np.random.default_rng([config.data_seed, config.p, config.n])
    rng_seed = np.random.default_rng([config.key_seed, config.p, config.n])
    hash_fn = HASH_BACKENDS[config.hash_backend]
    d0, d1 = neighbouring_datasets(config.n, rng_data)
    mech0 = DownsampledHLL(d0, config.p, config.eps, hash=hash_fn)
    mech1 = DownsampledHLL(d1, config.p, config.eps, hash=hash_fn)
    result = multirun(
        mech0, mech1, [SCORERS[name]() for name in config.scorers],
        T_search=config.T_search, T_eval=config.T_eval,
        alpha_point=config.alpha_point, rng_seed=rng_seed, eval_batch=config.eval_batch,
    )
    return SummaryRow(
        claim_under_test=mech0.claim_under_test,
        p=config.p, n=config.n, n0=config.n0, n_over_n0=config.n_over_n0, eps=config.eps,
        hash_backend=config.hash_backend, scorer=result.scorer, direction=result.direction,
        threshold=result.threshold, ct0=result.ct0, ct1=result.ct1,
        T_search=config.T_search, T_eval=result.T_eval, alpha_point=result.alpha_point,
        eps_lb=result.eps_lb, auc=result.auc,
    )
