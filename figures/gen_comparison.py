"""The Sec. V comparison figure (Fig. 6): one operating point per scheme, error rate per
delivered magic state against space-time volume per magic state V_T (qubit*rounds, log-log).

Wide two-panel figure: (a) megaquop regime, (b) gigaquop regime, at p = 1e-3 uniform
depolarizing noise.

The plotted values are the pinned Table IV entries. Their
derivations, sources and recount conventions are documented entry by entry in
overhead_comparison/README.md and reproduced by its scripts; in short:

  This work      215   4.31e-7   route 1 end-of-sweep operating point (figures/gen_route1_cost.py --report:
                           V_T = 215.01, 1-F = 4.3108e-7; stage-1 live-qubit rounds 13/14/15/15)
  Gidney 2024   6575   2.65e-6   last curve point (x2 surrogate scale), recounted with live qubits from
                           the published cumulative count 8071 (overhead_comparison/scripts/gidney_live_volume.py)
  Chen 2025      897   2.1e-6    last MSC-3 point, 1.06e-6 x2, minus the dropped noise-free readout round
                           (97 qubits; published 994)
  Claes 2025     654   1.3e-6    recounted from its Fig. 1 cells (no measurement-free round, "Escaped" cell
                           dropped, cumulative qubits hence an upper bound; Fig. 2 star kept at 0.343
                           retention; its own table lists 900 at 1e-6)
  Sahay 2025    646.8  9.6e-7    recomputed from the open data (exact T, not doubled): live-round sample
                           Vbar = 260.69, retention 0.40304 (overhead_comparison/README.md Sec. 2.6)
  Xu 2025       1077   5e-5      860 + stage-1 input cultivation 217 (overhead_comparison/scripts/xu_volume.py)
  Menon 2026   215 / 431  1.2e-5  per |T>-equivalent state: CCZ usage /4, T usage /2 (same operating point,
                           the two markers joined by a line)

  gigaquop block:
  This work     2453   5.91e-10  route 2, K = 10 end-of-sweep operating point
                           (figures/gen_route2_cost.py --report; V_T accounted round by round in
                           figures/route2_volume.py)
  Gidney 2024 102685   7.9e-10   d1 = 5 curve end point (x2 scale, 4 failures), live-qubit recount of
                           the published 127164
  Chen 2025     7467   6.4e-10   last MSC-5 point, 3.22e-10 x2, minus the readout round (241 qubits)
  Claes 2025   14126   1.5e-9    recounted from its Fig. 1; Fig. 2 star retention 0.014, Vbar = 197.77
  Sahay 2025    4182   1.06e-9   f = 5 has only a |Y> surrogate, not doubled (T/S ~ 0.72 per Hartweg);
                           live-qubit eleven rounds Vbar = 422.5, retention 0.10104
  Menon 2026  3111 / 6222  1.6e-8  f = 5 direct count: code length 3x f = 3, 2268 qubit*rounds per
                           attempt, Fig. 1(c) acceptance 45% per pair -> per CCZ /4, per T /2
  Xu 2025 has no scheme in this regime and is not drawn.

Usage: python figures/gen_comparison.py  ->  figures/out/comparison_volumes.{pdf,svg,png}
"""
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
STYLE = HERE / "paper.mplstyle"
OUTDIR = HERE / "out"
FS = 7.2

# (label, V_T, error, color, marker, label offset in points, ha)
SCHEMES = [
    ("This work", 215, 4.31e-7, "#000000", "*", (8, 0), "left"),
    ("Gidney et al.", 6575, 2.65e-6, "#56B4E9", "o", (0, 7), "center"),
    ("Chen et al.", 897, 2.1e-6, "#009E73", "^", (6, 3), "left"),
    ("Claes", 654, 1.3e-6, "#E69F00", "s", (6, -1), "left"),
    ("Sahay et al.", 646.8, 9.6e-7, "#CC79A7", "D", (0, -9), "center"),
    ("Xu et al.", 1077, 5.0e-5, "#0072B2", "v", (6, 0), "left"),
]
MENON = ("Menon et al.", (215, 431), 1.2e-5, "#D55E00")
MENON_GIGA = ("Menon et al.", (3111, 6222), 1.6e-8, "#D55E00")
GIGA = [
    ("This work", 2453, 5.91e-10, "#000000", "*", (0, -11), "center"),
    ("Gidney et al.", 102685, 7.9e-10, "#56B4E9", "o", (0, 8), "center"),
    ("Chen et al.", 7467, 6.4e-10, "#009E73", "^", (6, 0), "left"),
    ("Claes", 14126, 1.5e-9, "#E69F00", "s", (0, 8), "center"),
    ("Sahay et al.", 4182, 1.06e-9, "#CC79A7", "D", (6, -4), "left"),
]


def style():
    plt.style.use(STYLE)
    mpl.rcParams.update({"pdf.fonttype": 42, "svg.fonttype": "none", "font.family": "sans-serif",
                         "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7.5,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.labelsize": 7.5,
                         "axes.spines.right": True, "axes.spines.top": True})


def axes_common(ax, xlim, ylim, ylabel=True):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel(r"space-time volume per magic state $V_T$ (qubit$\cdot$rounds)")
    if ylabel:  # the right panel shares the left panel's ordinate title
        ax.set_ylabel("error rate per magic state", labelpad=1)


def draw_points(ax, rows):
    for lab, v, e, c, m, off, ha in rows:
        big = lab == "This work"
        ax.plot([v], [e], ls="none", marker=m, ms=9 if big else 5.5, color=c, mec="black" if not big else c,
                mew=0.5, zorder=4)
        ax.annotate(lab, (v, e), xytext=off, textcoords="offset points", fontsize=FS, ha=ha, va="center",
                    color="black", fontweight="bold" if big else "normal")


def draw_menon(ax, menon):
    """Two markers at the same operating point: the CCZ-usage volume and the T-usage volume
    (per |T>-equivalent state), joined by a line."""
    lab, (vc, vt), e, c = menon
    ax.plot([vc, vt], [e, e], color=c, lw=0.8, zorder=3)
    ax.plot([vc], [e], ls="none", marker="h", ms=6, color=c, mec="black", mew=0.5, zorder=4)
    ax.plot([vt], [e], ls="none", marker="h", ms=6, mfc="white", mec=c, mew=1.0, zorder=4)
    ax.annotate(lab, (vt, e), xytext=(7, 0), textcoords="offset points", fontsize=FS, ha="left", va="center")
    ax.annotate("CCZ", (vc, e), xytext=(0, -9), textcoords="offset points", fontsize=FS - 1, ha="center",
                va="center", color=c)
    ax.annotate("T", (vt, e), xytext=(0, -9), textcoords="offset points", fontsize=FS - 1, ha="center",
                va="center", color=c)


def draw_megaquop(ax):
    axes_common(ax, (1e2, 2e4), (2e-7, 2e-4))
    draw_points(ax, SCHEMES)
    draw_menon(ax, MENON)


def draw_gigaquop(ax):
    axes_common(ax, (1e3, 3e5), (3e-10, 4e-8), ylabel=False)
    ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())   # integer powers only on the ordinate, no minor labels
    draw_points(ax, GIGA)
    draw_menon(ax, MENON_GIGA)


def main():
    style()
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.0, 2.6), layout="constrained")
    draw_megaquop(ax0)
    draw_gigaquop(ax1)
    for ax, lab in ((ax0, "(a) megaquop regime"), (ax1, "(b) gigaquop regime")):
        ax.text(0.0, 1.03, lab, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")
    out = OUTDIR / "comparison_volumes"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".svg"))
    fig.savefig(out.with_suffix(".png"), dpi=600)
    print(out.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
