"""Table III of the paper — ε_LB at n = ⌈n₀⌉, T_eval = 10⁵, for six ε · reads only `results/summary/`

- ε_LB (multi-run audit): `eps_sweep.csv` (ε = 0.1, 0.25, 0.5, 1) · `full_grid.csv` (ln 2) · `eps2_grid.csv` (ε = 2)
- ceiling at p = 4 (a computation under the ideal-hash model, not ε_LB): J ceiling from `pred45_j_ceiling.csv`
  (family `sweep` / `existing`) · at ε = 2 the sketch ceiling from `j_ceiling_sketch.csv` (the add-direction J ceiling is looser)

Run: `python -m figures.table_sweep` from `code/`
"""

import csv
import math
from dataclasses import dataclass

from experiments.runner import use_utf8_stdout
from figures.fig_part_a import SUMMARY

PS = (4, 6, 8, 10, 12)
T_EVAL = 100_000


def _rows(name):
    with open(SUMMARY / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _fmt(v):
    return "0" if v == 0 else f"{v:.3f}"


@dataclass(frozen=True)
class Row:
    label: str
    eps: float
    eps_lb: dict  # p → ε_LB (at n = ⌈n₀⌉, T_eval = 10⁵ — checked in `_at_n0`)
    ceiling: float
    dagger: bool  # ceiling = sketch ceiling (the J ceiling of the add direction is given in the footnote)

    def cells(self):
        hi = {_fmt(self.eps_lb[10]), _fmt(self.eps_lb[12])}
        return (self.label, *(_fmt(self.eps_lb[p]) for p in (4, 6, 8)), " / ".join(sorted(hi)),
                _fmt(self.ceiling) + ("†" if self.dagger else ""))


def _at_n0(rows, eps):
    """{p: row} at n = ⌈n₀⌉ for one ε · exactly one row per p, all at T_eval = 10⁵"""
    pts = [r for r in rows if math.isclose(float(r["eps"]), eps) and int(r["n"]) == math.ceil(float(r["n0"]))]
    by_p = {int(r["p"]): r for r in pts}
    assert sorted(by_p) == list(PS) and len(pts) == len(PS), (eps, sorted(by_p))
    assert {int(r["T_eval"]) for r in pts} == {T_EVAL}, eps
    return by_p


def _sketch_ceiling_eps2():
    """p = 4, n/n₀ = 1, T = 10⁵, ε = 2 row of `j_ceiling_sketch.csv`"""
    return next(r for r in _rows("j_ceiling_sketch.csv") if r["p"] == "4" and float(r["eps"]) == 2.0
                and float(r["n_over_n0"]) == 1.0 and int(r["T"]) == T_EVAL)


def build_rows():
    sweep, full, eps2 = _rows("eps_sweep.csv"), _rows("full_grid.csv"), _rows("eps2_grid.csv")
    ceil_j = {(r["family"], float(r["eps"])): float(r["ceiling"])
              for r in _rows("pred45_j_ceiling.csv") if r["p"] == "4" and float(r["n_over_n0"]) == 1.0}
    specs = [(f"{e:g} (sweep)", sweep, e, ceil_j[("sweep", e)], False) for e in {float(r["eps"]) for r in sweep}]
    specs.append(("ln 2 (main grid)", full, math.log(2), ceil_j[("existing", math.log(2))], False))
    specs.append(("2 (ε = 2 grid)", eps2, 2.0, float(_sketch_ceiling_eps2()["ceiling_sketch"]), True))
    rows = [Row(label, eps, {p: float(r["eps_lb"]) for p, r in _at_n0(src, eps).items()}, ceiling, dagger)
            for label, src, eps, ceiling, dagger in specs]
    return sorted(rows, key=lambda r: r.eps)


def format_table(rows):
    head = ("ε (run)", "p = 4", "6", "8", "10, 12", "ceiling")
    lines = [" | ".join(head)] + [" | ".join(r.cells()) for r in rows]
    add_j = float(_sketch_ceiling_eps2()["ceiling_add_j"])
    return "\n".join(lines) + f"\n† sketch ceiling; the add-direction J ceiling ({add_j:.3f}) is higher."


def main():
    use_utf8_stdout()  # ε / † on a cp1252 Windows console
    print(format_table(build_rows()))


if __name__ == "__main__":
    main()
