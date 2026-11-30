"""Fig. 4: the two-panel combined figure - error rates against the mean cultivation
attempts per magic state A_T = 1/(eta*kappa), two stacked panels in one column.

(a) megaquop (BC(3,7)): gen_route1_cost.py's uniform_T model (data, plotting rule and the
    end-of-sweep operating point all come from that script; nothing is recomputed here);
(b) gigaquop (BC(5,13)): gen_route2_cost.py (the 5e10 campaign's curated package; the
    operating point is the pooled unweighted K = 10 crossing, the end of the sweep).
This script only does the layout: each panel calls the two scripts' load/draw functions, so
the numbers are bitwise identical to the standalone figures (--report prints both readings).
Usage: python figures/gen_route_cost.py [--report]   -> figures/out/route_cost.{pdf,svg,png}
The standalone outputs route1_cost.* and route2_cost.* are produced by their own scripts and
kept for comparison.
"""
import argparse, sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_route1_cost as r1   # noqa: E402
import gen_route2_cost as r2   # noqa: E402

OUT = r1.OUTDIR / "route_cost"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=r2.DATA)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    d1 = r1.load("uniform_T")
    with np.errstate(divide="ignore", invalid="ignore"):
        d2 = r2.load(a.data)
    r1.report(d1, r1.volume_model(d1))
    r2.report(d2)
    if a.report:
        return
    r1.style()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.375, 5.0), layout="constrained")
    for ax in (ax1, ax2):
        ax.set_yscale("log")
        ax.set_ylabel("error rate", labelpad=1)
    ax1.set_ylim(*d1["cfg"]["ylim"])
    r1.draw_zoom(ax1, d1)
    ax1.set_xlabel(r"cultivation attempts per magic state $A_T = 1/(\eta\kappa)$")
    r1.kappa_axis(ax1, d1)
    ax2.set_ylim(*r2.YLIM)
    r2.draw(ax2, d2)
    ax2.set_xlabel(r"cultivation attempts per magic state $A_T = 1/(\eta\kappa)$")
    r2.kappa_axis(ax2, d2)
    for ax, lab in ((ax1, "(a)"), (ax2, "(b)")):
        ax.text(-0.17, 1.13, lab, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")
    fig.canvas.draw()
    r1.save(fig, OUT)
    plt.close(fig)


if __name__ == "__main__":
    main()
