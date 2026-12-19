"""One-run auditing estimator — W → ε_ORA per Steinke Thm 5.2 (ternary form = Steinke Cor 5.4 · not Keinan v4 Cor 5.4) at δ = 0"""

import math

import numpy as np
import pytest

from dpsketch.stats import ora_eps_lb


def test_matches_steinke_appendix_d_example():
    # Steinke App. D: get_eps_audit(m=100, r=100, v=75, delta=0, p=0.05) → ε ≥ 0.702
    assert ora_eps_lb(75, 100, 0.05) == pytest.approx(0.702, abs=5e-4)


def test_is_the_eps_where_binomial_tail_equals_beta():
    # Steinke's definition: ε_ORA = sup{ε : P[Binomial(r, e^ε/(e^ε+1)) ≥ W] < β}
    from scipy.stats import binom

    W, r, beta = 140, 200, 0.05
    eps = ora_eps_lb(W, r, beta)
    q = 1 / (1 + math.exp(-eps))
    assert binom.sf(W - 1, r, q) == pytest.approx(beta, rel=1e-6)


@pytest.mark.parametrize("W, r", [(0, 10), (5, 10), (3, 10), (4, 4)])
def test_zero_when_guesses_do_not_beat_coin_flip_convincingly(W, r):
    # W ≤ r/2 → no evidence at all · W = r = 4 at β = 0.05 → CP lower = 0.05^(1/4) < ½, still 0
    assert ora_eps_lb(W, r, 0.05) == 0.0


def test_all_correct_has_closed_form_ceiling():
    # W = r → CP lower = β^(1/r) → ε_ORA = logit(β^(1/r)) = the ceiling these r guesses can read
    r, beta = 32, 0.05
    q = beta ** (1 / r)
    assert ora_eps_lb(r, r, beta) == pytest.approx(math.log(q / (1 - q)))


def test_vectorised_over_W():
    out = ora_eps_lb(np.array([50, 75, 100]), 100, 0.05)
    assert out.shape == (3,)
    assert out[0] == 0.0
    assert out[1] == pytest.approx(ora_eps_lb(75, 100, 0.05))


@pytest.mark.parametrize("W, r, beta", [(-1, 10, 0.05), (11, 10, 0.05), (5, 0, 0.05), (5, 10, 0.0), (5, 10, 1.0)])
def test_rejects_invalid_input(W, r, beta):
    with pytest.raises(ValueError):
        ora_eps_lb(W, r, beta)
