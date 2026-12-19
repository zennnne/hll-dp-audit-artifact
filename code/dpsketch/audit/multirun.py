"""Multi-run audit per Jagielski Alg 2 + sample splitting (Jagielski §4.1.1) · the ε numbers we report come from here"""

from dataclasses import dataclass
from typing import Callable, Literal, Protocol, Sequence

import numpy as np
from scipy.stats import rankdata

from dpsketch.audit.datasets import draw_distinct_uint64
from dpsketch.sketches import Mechanism
from dpsketch.stats import eps_lb

Direction = Literal[">=", "<"]
ScoreFn = Callable[[np.ndarray], np.ndarray]  # states (T, ...) -> score (T,)


class Scorer(Protocol):
    """A distinguisher that sees only the sketch state — there is no way to pass a key in

    `fit` learns from the search-set states of both worlds and returns a **fitted score function** (a pure function) —
    it must not mutate the scorer, so the returned function depends only on what was learned from the search set; even if it is later
    called on eval-set states it cannot change what was fitted → sample splitting is structural, not a matter of caller discipline
    Higher score = more like D₀ (if reversed, the harness picks direction "<" itself on the search set)
    """

    name: str

    def fit(self, states0: np.ndarray, states1: np.ndarray) -> ScoreFn: ...


@dataclass(frozen=True)
class Distinguisher:
    """(score_fn, threshold, direction) locked on the search set — decides whether a state falls in O"""

    score_fn: ScoreFn
    scorer: str
    threshold: float
    direction: Direction

    def in_O(self, states: np.ndarray) -> np.ndarray:
        """(T,) bool mask — True when the state falls in O = {score <direction> threshold}"""
        return self.in_O_scores(self.score_fn(states))

    def in_O_scores(self, scores: np.ndarray) -> np.ndarray:
        """Like `in_O` but takes precomputed scores (eval set scored in chunks)"""
        return scores >= self.threshold if self.direction == ">=" else scores < self.threshold


@dataclass(frozen=True)
class MultirunResult:
    """ct₀/ct₁ = number of eval trials of world D₀/D₁ that fall in O · `auc` = reported only, never enters ε"""

    ct0: int
    ct1: int
    T_eval: int
    scorer: str
    threshold: float
    direction: Direction
    alpha_point: float
    eps_lb: float
    auc: float


def multirun(
    mech0: Mechanism,
    mech1: Mechanism,
    scorers: Sequence[Scorer],
    T_search: int,
    T_eval: int,
    alpha_point: float,
    rng_seed: np.random.Generator,
    eval_batch: int | None = None,
) -> MultirunResult:
    """Audit one point: fresh key per trial → state → lock the distinguisher on the search set → ε_LB from the eval set

    4 key sets (search/eval × 2 worlds) drawn independently from `rng_seed` and disjoint · scorers get only states
    Everything learned from data (fit, threshold, direction, which scorer in `scorers`) is locked before the eval set is built —
    `select_distinguisher` takes only search-set states as input, so it cannot see the eval set even when called (sample splitting, Jagielski §4.1.1)
    → Thm 2 holds at 1−α_point · `alpha_point` = level per point per direction, already Bonferroni-corrected (`stats.bonferroni_alpha`)

    `auc` in the result is a reported attack-quality number only — computed on the eval set **after** the
    distinguisher is locked; no part of the selection or of ε uses auc
    """
    search_keys0, eval_keys0, search_keys1, eval_keys1 = np.split(
        draw_distinct_uint64(rng_seed, 2 * (T_search + T_eval)),
        np.cumsum([T_search, T_eval, T_search]),
    )

    search0, search1 = mech0.sample(search_keys0), mech1.sample(search_keys1)
    distinguisher = select_distinguisher(search0, search1, scorers, alpha_point)

    scores0 = _eval_scores(mech0, eval_keys0, distinguisher.score_fn, eval_batch)
    scores1 = _eval_scores(mech1, eval_keys1, distinguisher.score_fn, eval_batch)
    ct0 = int(np.count_nonzero(distinguisher.in_O_scores(scores0)))
    ct1 = int(np.count_nonzero(distinguisher.in_O_scores(scores1)))
    auc = _auc(scores0, scores1, distinguisher.direction)
    return MultirunResult(
        ct0=ct0, ct1=ct1, T_eval=T_eval, scorer=distinguisher.scorer,
        threshold=distinguisher.threshold, direction=distinguisher.direction,
        alpha_point=alpha_point, eps_lb=eps_lb(ct0, ct1, T_eval, alpha_point), auc=auc,
    )


def _eval_scores(mech: Mechanism, keys: np.ndarray, score_fn: ScoreFn, eval_batch: int | None) -> np.ndarray:
    """Eval-set scores in chunks of `eval_batch` trials (None = one chunk) — keeps only scores, not all states

    A trial's state depends only on that trial's key and scores are per row → chunking gives exactly the same result
    Exists to bound RAM: p = 14, T_eval = 10⁵ → 1.6 GB of state per world
    """
    if eval_batch is None:
        return score_fn(mech.sample(keys))
    if eval_batch < 1:
        raise ValueError(f"eval_batch must be ≥ 1 (got {eval_batch})")
    return np.concatenate([score_fn(mech.sample(keys[i:i + eval_batch])) for i in range(0, len(keys), eval_batch)])


def select_distinguisher(
    search0: np.ndarray, search1: np.ndarray, scorers: Sequence[Scorer], alpha_point: float
) -> Distinguisher:
    """Lock the distinguisher on **the search set only** — fit every scorer, sweep thresholds × 2 directions, pick the highest ε_LB

    The only selection criterion is ε_LB on the search set (at the same alpha_point used later on the eval set) —
    not the scorer's accuracy or AUC · the signature takes only search-set states, so the eval set cannot be seen even when called
    (multirun builds the eval states only after locking) → sample splitting is structural, not a matter of caller discipline
    """
    if len(scorers) == 0:
        raise ValueError("need at least 1 scorer")
    best_eps, best_distinguisher = -np.inf, None
    for scorer in scorers:
        score_fn = scorer.fit(search0, search1)
        threshold, direction, candidate_eps = _select_threshold(
            score_fn(search0), score_fn(search1), alpha_point
        )
        if candidate_eps > best_eps:
            best_eps = candidate_eps
            best_distinguisher = Distinguisher(score_fn, scorer.name, threshold, direction)
    return best_distinguisher


def _select_threshold(scores0, scores1, alpha_point) -> tuple[float, Direction, float]:
    """Try every threshold × 2 directions on the search set and pick the highest ε_LB (same level as eval)

    "Direction" = orientation of O ({score ≥ t} or {score < t}) — distinct from the O/O^C max inside `eps_lb`:
    Jagielski's O^C does not swap worlds, so direction "<" is needed when D₁ scores higher (pure ε-DP is symmetric in D₀/D₁ → valid)
    """
    candidates = np.unique(np.concatenate([scores0, scores1]))
    sorted0, sorted1 = np.sort(scores0), np.sort(scores1)
    below0 = np.searchsorted(sorted0, candidates, side="left")  # #{score < t}
    below1 = np.searchsorted(sorted1, candidates, side="left")
    T = len(scores0)
    if len(scores1) != T:
        raise ValueError(f"the two worlds' search sets must have equal length ({T} vs {len(scores1)})")

    eps_by_direction = {
        ">=": eps_lb(T - below0, T - below1, T, alpha_point),
        "<": eps_lb(below0, below1, T, alpha_point),
    }
    direction = max(eps_by_direction, key=lambda d: eps_by_direction[d].max())
    best_idx = eps_by_direction[direction].argmax()
    return float(candidates[best_idx]), direction, float(eps_by_direction[direction][best_idx])


def _auc(scores0, scores1, direction: Direction) -> float:
    """Mann–Whitney AUC on the eval set after locking the distinguisher — ties count one half (average rank)

    Oriented by the `direction` already chosen on the search set: `">="` means D₀ should score higher →
    AUC = P(score₀ > score₁) + ½P(score₀ = score₁), so AUC ≥ ½ means the worlds separate in the chosen direction
    This number reports attack quality only; it never enters any selection or ε
    """
    if direction == "<":
        scores0, scores1 = scores1, scores0
    n0, n1 = len(scores0), len(scores1)
    ranks = rankdata(np.concatenate([scores0, scores1]))  # ties get the average rank automatically
    u0 = ranks[:n0].sum() - n0 * (n0 + 1) / 2  # Mann-Whitney U of group 0
    return float(u0 / (n0 * n1))
