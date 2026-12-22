"""Table III of the paper (ε_LB at n = ⌈n₀⌉ for six ε) is rebuilt from `results/summary/` only"""
from figures.table_sweep import build_rows, format_table

PAPER = [  # (ε label, p = 4, 6, 8, "10, 12", ceiling) exactly as printed in the paper
    ("0.1 (sweep)", "0", "0", "0", "0", "0"),
    ("0.25 (sweep)", "0", "0", "0", "0", "0.048"),
    ("0.5 (sweep)", "0.067", "0", "0", "0", "0.195"),
    ("ln 2 (main grid)", "0.104", "0", "0", "0", "0.352"),
    ("1 (sweep)", "0.197", "0.048", "0", "0", "0.707"),
    ("2 (ε = 2 grid)", "0.412", "0.109", "0", "0", "1.609†"),
]


def test_rows_match_the_paper():
    assert [r.cells() for r in build_rows()] == PAPER


def test_dagger_footnote_is_the_add_direction_J_ceiling():
    assert "6.315" in format_table(build_rows())
