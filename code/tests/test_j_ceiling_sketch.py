"""Ceiling on the sketch = J ceiling combined with the sketch's true add-direction ε · under an ideal hash · not ε_LB"""

import math

import pytest

from dpsketch.sketches import n0
from experiments.exact_eps import eps_true_closed_form
from experiments.j_ceiling_sketch import sketch_add_sup, sketch_ceiling

LN2 = math.log(2)
ALPHA = 0.01 / 60


@pytest.mark.parametrize("p", [4, 6, 10])
@pytest.mark.parametrize("n_off", [-2, -1, 0, 5, 100])
def test_add_sup_matches_exact_eps_closed_form(p, n_off):
    # every true ε = max(ε, add_sup) per exact_eps · n < m → ∞
    m, n = 1 << p, int(n0(p, LN2)) + n_off
    assert eps_true_closed_form(n, m, LN2) == pytest.approx(max(LN2, sketch_add_sup(n, m)))
    assert sketch_add_sup(m - 1, m) == math.inf


@pytest.mark.parametrize("eps", [0.5, LN2, 2.0])
@pytest.mark.parametrize("p", [4, 8, 14])
@pytest.mark.parametrize("r", [1.0, 2.0, 4.0])
@pytest.mark.parametrize("T", [10**5, 10**9, 10**12])
def test_sketch_ceiling_below_j_and_below_eps_above_n0(eps, p, r, T):
    n = math.ceil(r * n0(p, eps))
    s = sketch_ceiling(n, p, eps, T, ALPHA)
    assert s.ceiling <= s.ceiling_j + 1e-12  # combining with the add-direction sup can only tighten
    # n ≥ n₀ ⇒ removal direction ≤ ε and add_sup ≤ ε (add direction ≤ ε ⇔ n ≥ ⌈n₀⌉ − 1) ⇒ never above ε for any T
    assert s.add_sup <= eps + 1e-12
    assert s.ceiling <= eps + 1e-12


def test_below_m_falls_back_to_j_ceiling():
    s = sketch_ceiling(8, 4, LN2, 10**6, ALPHA)  # n < m = 16 → add_sup = ∞
    assert s.add_sup == math.inf and s.ceiling == s.ceiling_j


def test_report_numbers_p4():
    # table 8.2 of the 2026-12-03 report (p = 4 · ε = ln 2)
    got = {(n, T): round(sketch_ceiling(n, 4, LN2, T, ALPHA).ceiling, 3) for n in (32, 64, 128) for T in (10**5, 10**7, 10**9)}
    assert got == {(32, 10**5): 0.352, (32, 10**7): 0.663, (32, 10**9): 0.663,
                   (64, 10**5): 0.184, (64, 10**7): 0.283, (64, 10**9): 0.376,
                   (128, 10**5): 0.094, (128, 10**7): 0.196, (128, 10**9): 0.276}
