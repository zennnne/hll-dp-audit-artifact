"""Main Part A figure — ε_LB versus n/n₀, one panel per p · log y axis + an "= 0" strip

Reads only from `results/summary/`:
- ε_LB (multi-run · audit numbers): `full_grid_x10.csv` (T_eval = 10⁶) · `left_grid.csv` (T_eval = 10⁵)
- J ceiling (a computation under the ideal-hash model · not ε_LB): `pred45_j_ceiling.csv` family x10 · `pred45_left_events.csv`
- true ε (exact under the ideal-hash model): `exact_eps_grid.csv` role full_grid · `pred45_left_events.csv` (eps_true)

Run: `python -m figures.fig_part_a` from `code/` → `results/figures/fig_part_a.{pdf,svg,png}`
"""

import csv
import json
import math
from fractions import Fraction
from dataclasses import dataclass
from pathlib import Path

SUMMARY = Path(__file__).resolve().parent.parent / "results" / "summary"


@dataclass(frozen=True)
class Point:
    family: str  # "x10" | "left"
    p: int
    n: int
    n_over_n0: float
    eps: float  # the claimed ε (ln 2)
    eps_lb: float
    T_eval: int
    J: float  # J ceiling · a computation under the ideal-hash model · not ε_LB
    eps_true: float  # exact true ε under the ideal-hash model · not an audit result
    family_alpha: float  # α of the whole (Bonferroni) family, from `<run>.config.json`

    @property
    def in_zero_band(self):
        return self.eps_lb <= 0  # ε_LB = 0 cannot be drawn on a log axis → "= 0" strip

    @property
    def eps_true_class(self):
        """ln2 (n ≥ n₀) · ln(m+1) (n/n₀ = ½) · inf (n < m = 2^p · support mismatch)"""
        if math.isinf(self.eps_true):
            return "inf"
        if math.isclose(self.eps_true, self.eps):
            return "ln2"
        if math.isclose(self.eps_true, math.log(2 ** self.p + 1)):
            return "ln(m+1)"
        raise ValueError(f"true ε fits no group: {self}")

    @property
    def J_in_zero_band(self):
        return self.J <= 0


def _rows(name, summary):
    with open(summary / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _by_point(family, name, column, summary, keep=lambda row: True):
    """{(family, p, n): float(column)} from one CSV file (p, n are str as in the CSV)"""
    return {(family, r["p"], r["n"]): float(r[column]) for r in _rows(name, summary) if keep(r)}


def assemble_points(summary=SUMMARY):
    J = (_by_point("x10", "pred45_j_ceiling.csv", "ceiling", summary, lambda r: r["family"] == "x10")
         | _by_point("left", "pred45_left_events.csv", "ceiling", summary))
    eps_true = (_by_point("x10", "exact_eps_grid.csv", "eps_true", summary, lambda r: r["role"] == "full_grid")
                | _by_point("left", "pred45_left_events.csv", "eps_true", summary))
    pts = []
    for family, run in (("x10", "full_grid_x10"), ("left", "left_grid")):
        config = json.loads((summary / f"{run}.config.json").read_text(encoding="utf-8"))
        for r in _rows(f"{run}.csv", summary):
            pts.append(Point(family, int(r["p"]), int(r["n"]), float(r["n_over_n0"]), float(r["eps"]),
                             float(r["eps_lb"]), int(r["T_eval"]), J[family, r["p"], r["n"]],
                             eps_true[family, r["p"], r["n"]], config["family"]["family_alpha"]))
    return pts


def _single_value(values):
    (v,) = set(values)
    return v


def _pow10(T):
    k = round(math.log10(T))
    assert 10 ** k == T, T
    return k


def _tex_T(T):
    return "10" + str(_pow10(T)).translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹"))


def summarize(pts):
    """Numbers used by the legend/caption — counted from the data, not hardcoded"""
    zero = [pt for pt in pts if pt.in_zero_band]
    return {
        "n_points": len(pts),
        "n_x10": sum(pt.family == "x10" for pt in pts),
        "n_left": sum(pt.family == "left" for pt in pts),
        "T_x10": _single_value(pt.T_eval for pt in pts if pt.family == "x10"),
        "T_left": _single_value(pt.T_eval for pt in pts if pt.family == "left"),
        "eps": _single_value(pt.eps for pt in pts),
        "family_alpha": _single_value(pt.family_alpha for pt in pts),
        "ps": sorted({pt.p for pt in pts}),
        "left_max_x": str(Fraction(max(pt.n_over_n0 for pt in pts if pt.family == "left"))),
        "n_zero": len(zero),
        "zero_by_class": {c: sum(pt.eps_true_class == c for pt in zero) for c in ("ln2", "inf", "ln(m+1)")},
        "J_zero": sorted((pt.p, pt.n_over_n0) for pt in pts if pt.J_in_zero_band),
    }


BLUE, ORANGE, GREY = "#0072B2", "#D55E00", "#7f7f7f"  # Okabe–Ito (colour-blind safe)
RUNNING_EXAMPLE = ("x10", 4, 1.0)  # (family, p, n/n₀): the paper's running example (m = 16, n = n₀ = 32)


def render(pts, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.transforms import blended_transform_factory

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "pdf.fonttype": 42, "svg.hashsalt": "fig_part_a"})
    stats = summarize(pts)
    ps = stats["ps"]
    pos = [v for pt in pts for v in (pt.eps_lb, pt.J, pt.eps_true) if 0 < v < math.inf]
    ylo = 10 ** math.floor(math.log10(min(pos)))
    yhi = 10 ** (math.ceil(math.log10(max(pos))) + 0.6)  # headroom for the ∞ labels at the top
    xs = sorted({pt.n_over_n0 for pt in pts})
    xlo, xhi = xs[0] / 1.6, xs[-1] * 1.6

    fig, axes = plt.subplots(2, len(ps), figsize=(7.16, 2.55), sharex=True, sharey="row",
                             gridspec_kw={"height_ratios": [9, 1.4], "hspace": 0.06, "wspace": 0.08})
    for k, p in enumerate(ps):
        ax, band = axes[0, k], axes[1, k]
        panel_pts = [pt for pt in pts if pt.p == p]
        for a in (ax, band):
            a.set_xscale("log", base=2)
            a.set_xlim(xlo, xhi)
            a.axvline(1, color="#d0d0d0", lw=0.6, zorder=0)  # n = n₀ (edge of the guarantee)
        ax.set_yscale("log")
        ax.set_ylim(ylo, yhi)
        ax.axhline(stats["eps"], color="black", ls="--", lw=0.8, zorder=1)
        ax.set_title(f"p = {p}", fontsize=8, pad=3)
        top = blended_transform_factory(ax.transData, ax.transAxes)
        for pt in panel_pts:
            x = pt.n_over_n0
            # J ceiling (a computation · not ε_LB)
            (band if pt.J_in_zero_band else ax).plot(x, 0.25 if pt.J_in_zero_band else pt.J, marker="_", ms=7,
                                                     mew=1.4, color=GREY, zorder=2)
            # true ε (exact under an ideal hash) · ln 2 = the dashed line, so no duplicate marker
            if pt.eps_true_class == "inf":
                ax.text(x, 0.955, "∞", transform=top, ha="center", va="center", color=ORANGE, fontsize=8)
            elif pt.eps_true_class == "ln(m+1)":
                ax.plot(x, pt.eps_true, marker="^", ms=4.5, mfc="none", mec=ORANGE, mew=1, zorder=3)
            # ε_LB (multi-run)
            filled = pt.family == "x10"
            (band if pt.in_zero_band else ax).plot(x, 0.62 if pt.in_zero_band else pt.eps_lb, marker="o", ms=3.6,
                                                   mfc=BLUE if filled else "white", mec=BLUE, mew=0.9, zorder=4)
            if (pt.family, pt.p, pt.n_over_n0) == RUNNING_EXAMPLE:  # ring + label: the paper's running example
                ax.plot(x, pt.eps_lb, marker="o", ms=8, mfc="none", mec="black", mew=0.7, zorder=5)
                ax.annotate("running\nexample", (x, pt.eps_lb), xytext=(-4, -14), textcoords="offset points",
                            ha="right", va="top", fontsize=5.5, linespacing=0.9)
        band.set_ylim(0, 1)
        band.set_yticks([])
        band.set_facecolor("#f2f2f2")
        band.set_xticks([2.0 ** e for e in range(-6, 3, 2)])
        band.set_xticklabels(["1/64", "1/16", "1/4", "1", "4"])
        band.tick_params(axis="x", which="minor", length=2)
        ax.tick_params(axis="x", which="both", length=0)
        if k == 0:
            ax.set_ylabel("ε (log scale)")
            band.set_ylabel("$\\varepsilon_{\\mathrm{LB}}$ = 0\n(not evidence\nof privacy)", rotation=0, ha="right",
                            va="center", fontsize=6, linespacing=0.95)
    axes[1, len(ps) // 2].set_xlabel("n / n₀ (log₂)")

    handles = [
        Line2D([], [], ls="", marker="o", ms=3.6, mfc=BLUE, mec=BLUE, label=f"$\\varepsilon_{{\\mathrm{{LB}}}}$, T = {_tex_T(stats['T_x10'])}"),
        Line2D([], [], ls="", marker="o", ms=3.6, mfc="white", mec=BLUE, label=f"$\\varepsilon_{{\\mathrm{{LB}}}}$, T = {_tex_T(stats['T_left'])}"),
        Line2D([], [], ls="", marker="_", ms=7, mew=1.4, color=GREY, label="J ceiling (computed, not an audit result)"),
        Line2D([], [], ls="--", lw=0.8, color="black", label="ε = ln 2"),
        Line2D([], [], ls="", marker="^", ms=4.5, mfc="none", mec=ORANGE, label="true ε = ln(m+1)"),
        Line2D([], [], ls="", marker=r"$\infty$", ms=7, mew=0, color=ORANGE, label="true ε = ∞"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=6.5,
               handletextpad=0.3, columnspacing=1.0, bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(left=0.095, right=0.995, top=0.92, bottom=0.25)
    out_dir.mkdir(parents=True, exist_ok=True)
    no_date = {"pdf": {"CreationDate": None}, "svg": {"Date": None}, "png": None}  # reproducible files, no diff on every run
    for ext in ("pdf", "svg", "png"):
        fig.savefig(out_dir / f"fig_part_a.{ext}", dpi=300 if ext == "png" else None, metadata=no_date[ext])
    plt.close(fig)


def caption(stats):
    """English caption (reused by the paper) — numbers counted from the data · α from each run's config"""
    zero_by_class = stats["zero_by_class"]
    J_zero_xs = ", ".join(f"n/n₀ = {x:g}" for _, x in stats["J_zero"])
    J_zero_p = _single_value(p for p, _ in stats["J_zero"])
    return (
        f"Part A: audit lower bound ε_LB versus n/n₀ for HLL with down-sampling (pure ε-DP, Dickens Thm 2.4 + "
        f"Alg. 1b, ε = ln 2), one panel per precision p ∈ {{{', '.join(map(str, stats['ps']))}}}; both axes logarithmic "
        f"(x base 2). Blue markers are ε_LB from the classical (multi-run) audit, {stats['n_points']} points: filled = the ×10 grid "
        f"({stats['n_x10']} points, T = {_tex_T(stats['T_x10'])} trials per world for evaluation), open = the extension to "
        f"n/n₀ ≤ {stats['left_max_x']} ({stats['n_left']} points, T = {_tex_T(stats['T_left'])}). The two sets use different T and are not "
        f"directly comparable. Each ε_LB is an indicative empirical lower bound (Clopper–Pearson, family-wise "
        f"α = {stats['family_alpha']:g} with Bonferroni correction), not a proof of privacy. The {stats['n_zero']} points with ε_LB = 0 — "
        f"where the audit cannot distinguish D₀ from D₁ at this T — are drawn in the grey “= 0” strip below each "
        f"panel because 0 has no position on a log axis. Grey ticks are the J ceiling: the largest ε_LB a black-box "
        f"audit could read at that T under the ideal-hash model (expected counts); it is a computation, not an "
        f"audit result, and not an ε_LB. Where the ceiling is 0 (p = {J_zero_p}, {J_zero_xs}) its tick is also in the strip. "
        f"The dashed line is the claimed ε = ln 2. Orange marks the true ε computed exactly under the ideal-"
        f"hash model (not the keyed hash used in the audit): true ε = ln 2 (on the dashed line) for "
        f"n ≥ n₀, ln(m+1) (△) at n/n₀ = 1/2, and ∞ for n < m = 2ᵖ (support mismatch). Of the points in the "
        f"“= 0” strip, true ε is ln 2 for {zero_by_class['ln2']}, ∞ for {zero_by_class['inf']}, and ln(m+1) for {zero_by_class['ln(m+1)']}; "
        f"ε_LB = 0 therefore reflects a gap of the audit at this T, not privacy. The vertical grey line marks "
        f"n = n₀."
    )


def main():
    pts = assemble_points()
    out = SUMMARY.parent / "figures"
    render(pts, out)
    (out / "fig_part_a_caption.md").write_text(
        "<!-- generated by code/figures/fig_part_a.py from code/results/summary/*.csv — do not edit by hand -->\n"
        "# Figure: Part A main result\n\n" + caption(summarize(pts)) + "\n",
        encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
