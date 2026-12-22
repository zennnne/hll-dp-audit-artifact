"""Running-example figure — ε_LB and the computed ceilings versus T

One point only: the paper's running example (p = 4, m = 16, ε = ln 2, n = n₀ = 32).
Reads only from `results/summary/`:
- ε_LB (multi-run · audit numbers): `full_grid.csv` (T_eval = 10⁵) · `full_grid_x10.csv` (10⁶) · `full_grid_x100.csv` (10⁷)
- J ceiling and sketch ceiling (computations under the ideal-hash model, expected counts · not ε_LB):
  `j_ceiling_sketch.csv` columns `ceiling_j`, `ceiling_sketch`
- LR-scorer ceiling (Monte Carlo, expected counts · computation, not ε_LB): `lr_ceiling_tsweep.csv` column `ceiling_lr`
- true ε = ε at n ≥ n₀ → drawn as the ε = ln 2 line

Run: `python -m figures.fig_t_sweep` from `code/` → `results/figures/fig_t_sweep.{pdf,svg,png}`
"""

import csv
import math
from pathlib import Path

SUMMARY = Path(__file__).resolve().parent.parent / "results" / "summary"
P, N = "4", "32"
AUDIT_RUNS = ("full_grid", "full_grid_x10", "full_grid_x100")


def _rows(name, summary):
    with open(summary / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _single(values):
    (v,) = set(values)
    return v


def load(summary=SUMMARY):
    audit = []
    for run in AUDIT_RUNS:
        (r,) = [r for r in _rows(f"{run}.csv", summary) if r["p"] == P and r["n"] == N]
        audit.append((int(r["T_eval"]), float(r["eps_lb"]), float(r["eps"]), float(r["alpha_point"])))
    eps = _single(a[2] for a in audit)
    alpha = _single(a[3] for a in audit)
    ceil = sorted(
        (int(r["T"]), float(r["ceiling_j"]), float(r["ceiling_sketch"]))
        for r in _rows("j_ceiling_sketch.csv", summary)
        if r["p"] == P and r["n"] == N and math.isclose(float(r["eps"]), eps)
        and math.isclose(float(r["alpha_point"]), alpha)
    )
    assert len({T for T, *_ in ceil}) == len(ceil), "one ceiling row per T"
    lr = sorted(
        (int(r["T"]), float(r["ceiling_lr"]))
        for r in _rows("lr_ceiling_tsweep.csv", summary)
        if r["p"] == P and r["n"] == N and math.isclose(float(r["eps"]), eps)
        and math.isclose(float(r["alpha_point"]), alpha)
    )
    return {"audit": [(T, lb) for T, lb, *_ in audit], "ceil": ceil, "lr": lr, "eps": eps}


BLUE, GREY = "#0072B2", "#7f7f7f"


def render(data, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "pdf.fonttype": 42, "svg.hashsalt": "fig_t_sweep"})
    fig, ax = plt.subplots(figsize=(3.4, 1.75))
    Ts = [T for T, *_ in data["ceil"]]
    ax.set_xscale("log")
    ax.axhline(data["eps"], color="black", ls="--", lw=0.8, label=r"guaranteed $\varepsilon$ = ln 2 = true $\varepsilon$ (ideal hash)")
    ax.plot(Ts, [c for _, c, _ in data["ceil"]], color=GREY, ls=":", lw=1.0, marker="_", ms=6,
            label=r"$J$ ceiling (computed)")
    ax.plot(Ts, [s for *_, s in data["ceil"]], color=GREY, lw=1.0, marker="_", ms=6,
            label="sketch ceiling (computed)")
    ax.plot([T for T, _ in data["lr"]], [c for _, c in data["lr"]], color=GREY, ls="--", lw=0.8, marker="x", ms=3,
            label="optimal-scorer ceiling (simulated)")
    ax.plot([T for T, _ in data["audit"]], [lb for _, lb in data["audit"]], ls="", marker="o", ms=4,
            color=BLUE, label=r"audit $\varepsilon_{\mathrm{LB}}$")
    for T, lb in data["audit"]:
        ax.annotate(f"{lb:.3f}", (T, lb), xytext=(5, -2), textcoords="offset points", ha="left", va="top", fontsize=6,
                    color=BLUE)
    ax.set_xlim(Ts[0] / 2, Ts[-1] * 2)
    ax.set_ylim(-0.1, 1.85)  # room for the legend above ln 2 and for the lowest label
    ax.set_yticks([0, 0.5, 1.0, 1.5])
    ax.set_xlabel(r"trials per dataset $T$ (log scale)")
    ax.set_ylabel(r"$\varepsilon$", labelpad=2)
    ax.legend(loc="upper left", frameon=False, fontsize=6, handlelength=1.8, borderaxespad=0.2)
    fig.subplots_adjust(left=0.14, right=0.98, top=0.97, bottom=0.22)
    out_dir.mkdir(parents=True, exist_ok=True)
    no_date = {"pdf": {"CreationDate": None}, "svg": {"Date": None}, "png": None}
    for ext in ("pdf", "svg", "png"):
        fig.savefig(out_dir / f"fig_t_sweep.{ext}", dpi=300 if ext == "png" else None, metadata=no_date[ext])
    plt.close(fig)


def main():
    data = load()
    render(data, SUMMARY.parent / "figures")
    print("audit", data["audit"])
    print("ceil", data["ceil"])
    print("lr", data["lr"])


if __name__ == "__main__":
    main()
