"""Splitting O by number of non-empty registers"""

import numpy as np

from experiments.p4n4_mechanism import BreakdownRow, register_breakdown


def test_register_breakdown_counts_per_world_and_per_O():
    eval0 = np.array([[0, 0, 0], [1, 0, 0], [1, 2, 0], [1, 2, 3]], dtype=np.uint8)
    eval1 = np.array([[0, 0, 0], [0, 4, 0]], dtype=np.uint8)
    in_O0 = np.array([False, False, True, True])
    in_O1 = np.array([False, True])

    assert register_breakdown(eval0, eval1, in_O0, in_O1) == [
        BreakdownRow(nonzero_registers=0, n_d0=1, in_O_d0=0, n_d1=1, in_O_d1=0),
        BreakdownRow(nonzero_registers=1, n_d0=1, in_O_d0=0, n_d1=1, in_O_d1=1),
        BreakdownRow(nonzero_registers=2, n_d0=1, in_O_d0=1, n_d1=0, in_O_d1=0),
        BreakdownRow(nonzero_registers=3, n_d0=1, in_O_d0=1, n_d1=0, in_O_d1=0),
    ]
