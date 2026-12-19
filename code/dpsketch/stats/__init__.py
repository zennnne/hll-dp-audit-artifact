"""estimators — turn (ct₀, ct₁, T) into ε_LB

Clopper-Pearson bounds (load-bearing) · ε_LB = ln(p̂₀/p̂₁)/k
`ora_eps_lb` = W → ε for one-run auditing (Steinke Thm 5.2, δ = 0 · demo only, never a claim) · `log_ratio_ci` = two-sided interval, only for comparing hash backends · multiple-comparison correction for sweeps · root-finder for (ε,δ)

Pure functions that accept scalars or arrays — the harness's search step calls them once on an array of all thresholds.
"""

import numpy as np
from scipy.stats import beta

FAMILY_ALPHA = 0.01


def cp_lower(ct, T, alpha):
    """Clopper–Pearson one-sided lower bound at level α (P[p < bound] ≤ α)"""
    ct = np.asarray(ct)
    with np.errstate(invalid="ignore"):
        bound = beta.ppf(alpha, np.maximum(ct, 1), T - ct + 1)
    return _scalar(np.where(ct == 0, 0.0, bound))


def cp_upper(ct, T, alpha):
    """Clopper–Pearson one-sided upper bound at level α (P[p > bound] ≤ α)"""
    ct = np.asarray(ct)
    with np.errstate(invalid="ignore"):
        bound = beta.ppf(1 - alpha, ct + 1, np.maximum(T - ct, 1))
    return _scalar(np.where(ct == T, 1.0, bound))


def eps_lb(ct0, ct1, T, alpha, k=1):
    """ε_LB for pure ε-DP = max(direction O, direction O^C), after Jagielski Alg 2 + Thm 2

    ct₀ = number of D₀ trials that land in O · ct₁ = the same for D₁ · both worlds have T trials
    α = level per **direction** (α/2 to each of the two CP bounds, then a union bound) · the max over the two
    directions is not corrected here — the caller must pass an α already divided by 2 directions → use `bonferroni_alpha`
    Clipped at 0: ε ≥ 0 always, so 0 is a valid lower bound, and this keeps ln(0) = −inf from leaking out silently.
    """
    return _max_two_directions(ct0, ct1, T, alpha, k, cp_lower, cp_upper)


def log_ratio_ci(ct0, ct1, T, alpha, k=1):
    """Confidence interval for the log-ratio this distinguisher measures = (ε_LB, upper) · for comparing hash backends

    lower = exactly `eps_lb` · upper = max over 2 directions of ln(CPupper(numerator)/CPlower(denominator)) — the lower bound reversed
    ⚠️ The upper end is **not an upper bound on the mechanism's ε** — it only says how well this (locked) O separates the two worlds.
    Never report it as a privacy claim · a denominator count of 0 → upper = inf (interval open above)
    """
    upper = _max_two_directions(ct0, ct1, T, alpha, k, cp_upper, cp_lower)
    return eps_lb(ct0, ct1, T, alpha, k), upper


def ora_eps_lb(W, r, beta):
    """ε lower bound for one-run auditing (ORA) at confidence 1−β · **Steinke** Thm 5.2, ternary form (**Steinke** Cor 5.4 — 💣 not the same as **Keinan v4** Cor 5.4, which shares the number) at δ = 0

    If M is ε-DP then P[W ≥ v] ≤ P[Binomial(r, e^ε/(e^ε+1)) ≥ v] · r = number of guesses (must be fixed: ‖T‖₁ ≤ r always)
    → ε_ORA = sup{ε : tail < β} = logit(CP lower bound of W/r at level β) in closed form, no binary search as in App. D
    Valid because we test pure ε (Alg 1b) — Steinke's 2mδ term vanishes entirely · clipped at 0 like `eps_lb`
    ⚠️ This number is a demonstration; never use it to claim ε
    """
    W = np.asarray(W)
    if not r >= 1:
        raise ValueError(f"r must be ≥ 1 (got {r})")
    if not 0 < beta < 1:
        raise ValueError(f"β must be in (0, 1) (got {beta})")
    if np.any(W < 0) or np.any(W > r):
        raise ValueError(f"W must be in [0, r={r}]")
    q = np.asarray(cp_lower(W, r, beta))
    with np.errstate(divide="ignore"):
        logit = np.log(q) - np.log1p(-q)
    return _scalar(np.maximum(logit, 0.0))


def bonferroni_alpha(n_points, family_alpha=FAMILY_ALPHA):
    """α_point = family_alpha / (number of reported points × 2 directions)"""
    return family_alpha / (n_points * 2)


def _max_two_directions(ct0, ct1, T, alpha, k, num_bound, den_bound):
    """max(direction O, direction O^C) of ln(num_bound(numerator)/den_bound(denominator)) / k, clipped at 0

    ε_LB: lower bound on the numerator, upper bound on the denominator, hence conservative · swapping them = the upper end of `log_ratio_ci`
    """
    ct0, ct1 = np.asarray(ct0), np.asarray(ct1)
    _validate(ct0, ct1, T, alpha, k)
    forward = _log_ratio(ct0, ct1, T, alpha, num_bound, den_bound)          # O:   P₀(O)   ≤ e^ε P₁(O)
    backward = _log_ratio(T - ct1, T - ct0, T, alpha, num_bound, den_bound)  # O^C: P₁(O^C) ≤ e^ε P₀(O^C)
    return _scalar(np.maximum(np.maximum(forward, backward), 0.0) / k)


def _log_ratio(ct_num, ct_den, T, alpha, num_bound, den_bound):
    p_num = num_bound(ct_num, T, alpha / 2)
    p_den = den_bound(ct_den, T, alpha / 2)  # cp_upper > 0 whenever T ≥ 1 · cp_lower can be 0 → inf
    with np.errstate(divide="ignore"):
        return np.log(p_num) - np.log(p_den)


def _validate(ct0, ct1, T, alpha, k):
    if not T >= 1:
        raise ValueError(f"T must be ≥ 1 (got {T})")
    if not 0 < alpha < 1:
        raise ValueError(f"α must be in (0, 1) (got {alpha})")
    if not k >= 1:
        raise ValueError(f"k must be ≥ 1 (got {k})")
    for name, ct in (("ct₀", ct0), ("ct₁", ct1)):
        if np.any(ct < 0) or np.any(ct > T):
            raise ValueError(f"{name} must be in [0, T={T}]")


def _scalar(x):
    x = np.asarray(x, dtype=float)
    return float(x) if x.ndim == 0 else x
