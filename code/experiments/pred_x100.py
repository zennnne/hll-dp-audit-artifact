"""Predictions locked before running `full_grid_x100` — the J ceiling at T = 10⁷ · pure ε · Dickens Thm 2.4 + Alg 1b

⚠️ Every number in the output file = a computation under the ideal-hash model (not `keyed_mix`) · **not an ε_LB** · committed before the ×100 results came back
Output file `pred_x100_j_ceiling` (new name · does not overwrite `pred45_*`):
- family "x100" = the 30 points to be run (T = 10⁷ · α_point = 0.01/60) · no results yet
- family "x10" = the same 30 points at T = 10⁶ with the measured ε_LB of `full_grid_x10` + the verdict per `pred45.CRITERION`
The "abnormally above" criterion = the same `pred45.CRITERION` (not redefined after seeing the ×10 results; its text was later translated to English without changing its content)
"""

import sys
from dataclasses import asdict

from dpsketch.audit import read_summary
from dpsketch.audit.summary import git_state, write_rows
from experiments.full_grid_x100 import FAMILY as X100_FAMILY
from experiments.j_ceiling import MODEL
from experiments.pred45 import CLAIM, CRITERION, FAMILIES, LABEL, PredFamily, Verdict, ceiling_row
from experiments.runner import OUT_DIR, use_utf8_stdout

X100 = PredFamily("x100", "full_grid ×100 (ε = ln 2 · 30 points · T_eval = 10⁷)", 30, 10**7)
X10 = FAMILIES["x10"]
MEASURED_X10 = "full_grid_x10"


def ceiling_rows() -> list:
    """Ceilings of the 30 ×100 points (no results yet) + the 30 measured ×10 points (measured ε_LB + verdict)"""
    rows = [ceiling_row(X100, pt.eps, pt.p, pt.n, pt.n_over_n0) for pt in X100_FAMILY.points()]
    rows += [ceiling_row(X10, rec["eps"], rec["p"], rec["n"], rec["n_over_n0"], rec["eps_lb"])
             for rec in read_summary(OUT_DIR / f"{MEASURED_X10}.csv")]
    return rows


def main():
    use_utf8_stdout()
    git = git_state()  # before the run = the code that actually produces the numbers
    if git["dirty"]:
        sys.exit("🚨 working tree dirty — numbers would not trace back to a commit · commit first")
    rows = ceiling_rows()
    bad = [r for r in rows if r.verdict in (Verdict.ABNORMAL, Verdict.VIOLATION)]
    if bad:
        sys.exit(f"🚨 ×10 results fail the criterion: {[(r.p, r.n, r.verdict) for r in bad]} — not writing results")
    print(f"{'p':>3} {'n':>6} {'n/n₀':>6} {'×10 ε_LB':>9} {'ceil 10⁶':>10} {'ceil 10⁷':>10}  ({LABEL})")
    x10 = {(r.p, r.n): r for r in rows if r.family == "x10"}
    for r in (r for r in rows if r.family == "x100"):
        o = x10[(r.p, r.n)]
        print(f"{r.p:>3} {r.n:>6} {r.n_over_n0:>6g} {o.eps_lb_measured:>9.4f} {o.ceiling:>10.4f} {r.ceiling:>10.4f}")
    csv_path, json_path = write_rows("pred_x100_j_ceiling", rows, {
        "label": LABEL, "claim_under_test": CLAIM, "model": MODEL,
        "families": {f.name: {**asdict(f), "alpha_point": f.alpha_point} for f in (X100, X10)},
        "measured_eps_lb_source": f"results/summary/{MEASURED_X10}.csv",
        "abnormal_exceedance_criterion": CRITERION,
        "post_hoc": "full_grid_x100 was added after seeing the full_grid_x10 results (2026-12-11) · these predictions were committed before the run",
        "git": git,
    }, OUT_DIR)
    print(f"✅ wrote {csv_path}\n     {json_path}")


if __name__ == "__main__":
    main()
