"""ε_LB estimator — Clopper–Pearson + max with O^C + Bonferroni"""

import math

import pytest
from scipy.stats import beta

from dpsketch.stats import bonferroni_alpha, cp_lower, cp_upper, eps_lb, log_ratio_ci


# --- Clopper–Pearson: textbook / closed-form values ---------------------------

def test_cp_matches_textbook_exact_interval():
    # exact binomial 95% CI of 5/20 = (0.0866, 0.4910) — standard table
    assert cp_lower(5, 20, 0.025) == pytest.approx(0.0866, abs=5e-5)
    assert cp_upper(5, 20, 0.025) == pytest.approx(0.4910, abs=5e-5)


@pytest.mark.parametrize("ct, T, alpha", [(37, 100, 0.005), (1, 1000, 0.025), (999, 1000, 0.1)])
def test_cp_matches_scipy_beta_quantile(ct, T, alpha):
    # CP definition: lower = Beta(ct, T−ct+1).ppf(α) · upper = Beta(ct+1, T−ct).ppf(1−α)
    assert cp_lower(ct, T, alpha) == pytest.approx(beta.ppf(alpha, ct, T - ct + 1))
    assert cp_upper(ct, T, alpha) == pytest.approx(beta.ppf(1 - alpha, ct + 1, T - ct))


def test_cp_closed_form_at_edges():
    # ct=0 → upper = 1 − α^(1/T) · ct=T → lower = α^(1/T)
    assert cp_upper(0, 10, 0.025) == pytest.approx(1 - 0.025 ** (1 / 10))
    assert cp_lower(10, 10, 0.025) == pytest.approx(0.025 ** (1 / 10))


def test_cp_degenerate_sides_are_exact_not_nan():
    assert cp_lower(0, 100, 0.005) == 0.0
    assert cp_upper(100, 100, 0.005) == 1.0


# --- ε_LB -------------------------------------------------------------------

def test_eps_lb_known_value():
    # ct₀=900, ct₁=100, T=1000, α=0.01 → direction O: ln(CPlo(900,.005)/CPup(100,.005))
    # numbers from scipy beta quantiles: Beta(900,101).ppf(.005), Beta(101,900).ppf(.995)
    expected = math.log(0.873120 / 0.126880)
    assert eps_lb(900, 100, 1000, 0.01) == pytest.approx(expected, abs=1e-3)


def test_eps_lb_takes_complement_when_larger():
    # Jagielski Appendix A example: p₀=0.8, p₁=0.4 → direction O = ln 2 · direction O^C = ln(0.6/0.2) = ln 3
    value = eps_lb(800_000, 400_000, 1_000_000, 0.01)
    assert math.log(2) < value < math.log(3)
    assert value == pytest.approx(math.log(3), abs=0.02)


def test_eps_lb_does_not_swap_worlds():
    # O^C is the complementary output set, not swapped D₀/D₁ — if D₁ lands in O more often, flip O yourself (multirun does)
    assert eps_lb(100, 900, 1000, 0.01) == 0.0


@pytest.mark.parametrize("ct0, ct1", [(0, 0), (1000, 1000), (0, 1000), (1000, 0), (500, 500)])
def test_eps_lb_edges_are_finite_and_nonnegative(ct0, ct1):
    value = eps_lb(ct0, ct1, 1000, 0.01)
    assert math.isfinite(value)
    assert value >= 0


def test_eps_lb_no_signal_is_zero():
    assert eps_lb(0, 0, 1000, 0.01) == 0.0
    assert eps_lb(500, 500, 1000, 0.01) == 0.0


def test_eps_lb_group_privacy_divides_by_k():
    assert eps_lb(900, 100, 1000, 0.01, k=2) == pytest.approx(eps_lb(900, 100, 1000, 0.01) / 2)


@pytest.mark.parametrize(
    "ct0, ct1, T, alpha",
    [(-1, 0, 10, 0.01), (0, 11, 10, 0.01), (0, 0, 0, 0.01), (0, 0, 10, 0.0), (0, 0, 10, 1.0)],
)
def test_eps_lb_rejects_invalid_input(ct0, ct1, T, alpha):
    with pytest.raises(ValueError):
        eps_lb(ct0, ct1, T, alpha)


# --- log-ratio interval (backend cross-check) -----------------------------------

@pytest.mark.parametrize("ct0, ct1", [(900, 100), (100, 900), (500, 500), (0, 0), (1000, 1000), (300, 250)])
def test_log_ratio_ci_lower_end_is_eps_lb(ct0, ct1):
    lower, upper = log_ratio_ci(ct0, ct1, 1000, 0.01)
    assert lower == eps_lb(ct0, ct1, 1000, 0.01)
    assert upper >= lower


def test_log_ratio_ci_upper_end_known_value():
    # direction O: ln(CPup(ct₀=900)/CPlo(ct₁=100)) · direction O^C: ln(CPup(T−ct₁=900)/CPlo(T−ct₀=100)) — same value here
    expected = math.log(beta.ppf(0.995, 901, 100) / beta.ppf(0.005, 100, 901))
    assert log_ratio_ci(900, 100, 1000, 0.01)[1] == pytest.approx(expected, rel=1e-9)


def test_log_ratio_ci_covers_true_value():
    # RR with known p₀/p₁: the interval must cover max(ln p₀/p₁, ln (1−p₁)/(1−p₀)) = ln 3 (Jagielski App. A)
    lower, upper = log_ratio_ci(8000, 4000, 10000, 0.01)
    assert lower < math.log(3) < upper


def test_log_ratio_ci_upper_is_infinite_when_denominator_count_is_zero():
    assert log_ratio_ci(150, 0, 1000, 0.01)[1] == math.inf


# --- Bonferroni --------------------------------------------------------

def test_bonferroni_counts_two_directions_per_point():
    assert bonferroni_alpha(30) == pytest.approx(0.01 / 60)
    assert bonferroni_alpha(1) == pytest.approx(0.005)
