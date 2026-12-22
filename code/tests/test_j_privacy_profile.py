"""Privacy profile through J — checks against direct sums and known limits"""

import math

import numpy as np
import pytest
from scipy.stats import binom

from experiments.j_privacy_profile import log_delta_j

LN2 = math.log(2)


def _direct(n, eps_prime, pi0=0.5):
    j = np.arange(n + 2)
    a, b = binom.pmf(j, n + 1, pi0), binom.pmf(j, n, pi0)
    e = math.exp(eps_prime)
    return np.clip(a - e * b, 0, None).sum(), np.clip(b - e * a, 0, None).sum()


@pytest.mark.parametrize("n,eps_prime", [(32, 0.1), (32, 0.3), (64, 0.2), (128, 0.5)])
def test_matches_direct_sum(n, eps_prime):
    add, remove = _direct(n, eps_prime)
    la, lr = log_delta_j(n, LN2, eps_prime)
    assert math.exp(la) == pytest.approx(add, rel=1e-9)
    assert math.exp(lr) == pytest.approx(remove, rel=1e-9)


@pytest.mark.parametrize("n", [32, 64, 128])
def test_remove_direction_is_pure_eps(n):
    # LR(j) ≥ 1 − π₀ = e^{−ε} → the remove direction has δ = 0 at ε' = ε
    assert log_delta_j(n, LN2, LN2)[1] == -math.inf


def test_delta_decreases_in_eps_prime():
    vals = [max(log_delta_j(64, LN2, e)) for e in (0.05, 0.1, 0.2, 0.4)]
    assert all(x > y for x, y in zip(vals, vals[1:]))


def test_large_n_does_not_underflow():
    la, lr = log_delta_j(8192, LN2, 0.1)
    assert math.isfinite(max(la, lr)) and max(la, lr) < math.log(1e-15)
