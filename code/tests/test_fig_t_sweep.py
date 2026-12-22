"""Running-example figure · tests the data the figure reads from results/summary/"""

import math

from figures.fig_t_sweep import load


def test_three_audit_points_match_the_paper_running_example():
    audit = dict(load()["audit"])
    assert sorted(audit) == [10**5, 10**6, 10**7]
    assert [round(audit[T], 3) for T in (10**5, 10**6, 10**7)] == [0.104, 0.209, 0.218]


def test_ceilings_cover_T_1e4_to_1e9_and_match_the_paper():
    ceil = {T: (j, s) for T, j, s in load()["ceil"]}
    assert sorted(ceil) == [10**k for k in range(4, 10)]
    assert [round(ceil[10**k][0], 3) for k in (5, 6, 7)] == [0.352, 0.578, 0.803]
    assert round(ceil[10**7][1], 3) == 0.663


def test_every_audit_point_is_below_both_ceilings_and_sketch_ceiling_stays_below_eps():
    data = load()
    ceil = {T: (j, s) for T, j, s in data["ceil"]}
    for T, lb in data["audit"]:
        assert lb <= ceil[T][1] <= ceil[T][0]
    assert all(s < data["eps"] for _, _, s in data["ceil"])
    assert math.isclose(data["eps"], math.log(2))


def test_lr_ceiling_lies_between_audit_and_sketch_ceiling():
    # LR = optimal scorer at expected counts (Monte Carlo) · not an ε_LB
    data = load()
    lr, audit = dict(data["lr"]), dict(data["audit"])
    ceil = {T: s for T, _, s in data["ceil"]}
    assert sorted(lr) == [10**5, 10**6, 10**7]
    assert [round(lr[T], 2) for T in sorted(lr)] == [0.14, 0.24, 0.32]
    for T in lr:
        assert audit[T] <= lr[T] <= ceil[T]
