"""Hash backend cross-check — a non-cryptographic mixer must not create spurious ε_LB

Audit the same point twice, differing only in the grid's `hash_backend` (same harness/scorers) → the intervals (ε_LB, upper) must overlap
Each backend picks its own distinguisher (scorer/threshold/direction) on the search set → compares "each backend's best ε_LB",
not the log-ratio of one shared O · the overlap check is the loosest criterion: at T=10⁴ the intervals are wide (~1 at n/n₀=¼) →
it catches only gross spurious ε_LB, it does not confirm the two backends agree
pure ε · Dickens Thm 2.4 + Alg 1b · p=4, 3 small points on the n ≤ n₀ side (where there is signal, so neither interval is clipped at 0)
BLAKE2b loops in Python per element → T smaller than the real grid · never claim numbers from here
"""

import time

import numpy as np
import pytest

from dpsketch.audit import GridConfig, run_point
from dpsketch.stats import log_ratio_ci

LN2 = float(np.log(2))
N_OVER_N0S = (0.25, 0.5, 1.0)


def _audit(hash_backend):
    grid = GridConfig(
        name="hash-crosscheck", ps=(4,), n_over_n0s=N_OVER_N0S, eps=LN2,
        T_search=10**4, T_eval=10**4, data_seed=7, key_seed=8, hash_backend=hash_backend,
    )
    return [run_point(pt) for pt in grid.points()]


@pytest.fixture(scope="module")
def rows():
    start = time.perf_counter()
    blake = _audit("blake2b_hash")
    elapsed = time.perf_counter() - start
    return _audit("keyed_mix"), blake, elapsed


def _ci(row):
    return log_ratio_ci(row.ct0, row.ct1, row.T_eval, row.alpha_point)


@pytest.mark.parametrize("i", range(len(N_OVER_N0S)), ids=[f"n/n0={r}" for r in N_OVER_N0S])
def test_mixer_and_blake2b_eps_lb_agree_within_ci(rows, i):
    mix, blake = rows[0][i], rows[1][i]
    assert (mix.p, mix.n) == (blake.p, blake.n)
    (mix_lo, mix_hi), (blake_lo, blake_hi) = _ci(mix), _ci(blake)
    assert mix_lo <= blake_hi, f"mixer ε_LB={mix_lo:.3f} exceeds BLAKE2b's upper end {blake_hi:.3f}"
    assert blake_lo <= mix_hi, f"BLAKE2b ε_LB={blake_lo:.3f} exceeds the mixer's upper end {mix_hi:.3f}"


def test_crosscheck_has_signal(rows):
    # if ε_LB = 0 everywhere the intervals overlap without comparing anything → some point must read > 0 for both backends
    # with a finite upper end (non-zero denominator), so the intervals are really squeezed from both sides
    both = [(m, b) for m, b in zip(rows[0], rows[1]) if m.eps_lb > 0 and b.eps_lb > 0]
    assert both
    assert any(np.isfinite(_ci(m)[1]) and np.isfinite(_ci(b)[1]) for m, b in both)


def test_blake2b_crosscheck_runs_in_acceptable_time(rows):
    assert rows[2] < 30, f"BLAKE2b, 3 points took {rows[2]:.1f}s"
