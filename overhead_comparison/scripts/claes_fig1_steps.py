"""Step curves of SpacetimeVolume.pdf (Claes 2509.05232 v2 source, Fig. 1 bottom): horizontal segments of the
blue (surviving shots) and orange (qubits activated) polylines, x in units of the panel's x-tick spacing.
y: 244.085 <-> 0 and 24.521 <-> 1 (extent of the filled areas)."""
import sys, pymupdf
if len(sys.argv) < 2:
    sys.exit("usage: python -I claes_fig1_steps.py <SpacetimeVolume.pdf>")
pg = pymupdf.open(sys.argv[1])[0]
D = pg.get_drawings()
Y = lambda y: (244.08499 - y) / (244.08499 - 24.52063)
# x tick positions = text label centres are rotated; use the vertical grid lines instead
grid = sorted({round(it[1].x, 2) for p in D if p.get("color") and tuple(round(c, 2) for c in p["color"]) == (0.69, 0.69, 0.69)
               for it in p["items"] if it[0] == "l" and abs(it[1].x - it[2].x) < 1e-6})
print("grid x:", grid)
for name, ib, io in (("d3", 48, 49), ("d4", 112, 113), ("d5", 175, 176)):
    print(name)
    for key, i in (("surv", ib), ("act", io)):
        p = D[i]
        hs = [(round(min(a.x, b.x), 2), round(max(a.x, b.x), 2), round(Y(a.y), 4)) for _, a, b in
              [it for it in p["items"] if it[0] == "l"] if abs(a.y - b.y) < 1e-6 and abs(a.x - b.x) > 1e-3]
        print(" ", key, hs)
