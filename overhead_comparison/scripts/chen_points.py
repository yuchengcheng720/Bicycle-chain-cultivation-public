"""Read the MSC-3, MSC-5 and Gidney-MSC points of Chen et al. (arXiv:2503.18657) from the vector PDF of its
figure 'MSC results', panel (b). Input file: LER_results_MSC_comparison.pdf from the v1 arXiv
source of 2503.18657 (md5 758d59af632c33996575603e9ba3a91c); download the arXiv source and
pass the path to this script.
Calibration: major grid lines x = 529.13 / 673.32 / 817.51 <-> 1e3 / 1e4 / 1e5; y = 12.17 <-> 1e-2 and
255.97 <-> 1e-11 (log-linear). Check: the x of its Gidney d=3 points equal the v of Gidney's csv point by point
(3467, 3861, 4291, 4949, ...), and their y are exactly half of Gidney's errors/kept, i.e. the figure shows
undoubled surrogate error rates. The two legend markers (x ~ 896/899) are dropped.
Table IV uses the last MSC-3 point (994, 1.060e-6) and the last MSC-5 point (7708, 3.222e-10), both doubled.
Output: data/chen_points_p1e-3.csv.
Usage: python -I chen_points.py <LER_results_MSC_comparison.pdf> > ../data/chen_points_p1e-3.csv
"""
import sys
import pymupdf
if len(sys.argv) < 2:
    sys.exit("usage: python -I chen_points.py <LER_results_MSC_comparison.pdf>")
PDF = sys.argv[1]
pg = pymupdf.open(PDF)[0]
X = lambda x: 10 ** (3 + (x - 529.13) / 144.19)
Y = lambda y: 10 ** (-2 - (y - 12.17) / ((255.97 - 12.17) / 9))
SAL, NAVY = (1.0, 0.502, 0.439), (0.02, 0.212, 0.569)
rows = []
for p in pg.get_drawings():
    f = p.get("fill")
    if not f:
        continue
    f = tuple(round(c, 3) for c in f)
    r = p["rect"]; cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
    if cx < 495 or not 12 < cy < 279 or (880 < X(cx) < 910 and Y(cy) < 3e-8):   # panel (b) only; drop the legend markers
        continue
    if f == SAL and len(p["items"]) == 3:
        ys = sorted(it[1].y for it in p["items"])
        rows.append(("MSC-3" if abs(ys[1] - ys[2]) < 0.3 else "MSC-5", X(cx), Y(cy)))
    elif f == NAVY:
        rows.append(("Gidney-MSC", X(cx), Y(cy)))
print("protocol,volume_qubit_rounds,ler_chen_scale")
for k, x, y in sorted(rows):
    print(f"{k},{x:.0f},{y:.3e}")
