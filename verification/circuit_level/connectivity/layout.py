"""Geometric quantities of the cat-qubit spatial-placement draft (companion of the layout figure).

Layout as geometry.py: data (beta,i,j) at 5x13 torus cells, R half shifted along j by shiftR.
A "pair site" = the torus midpoint of an (f,g) pair; each of the three cat states places one cat
qubit at the same pair site (A, B, C). Computed:
  (1) the d(f,g) distribution per shiftR (cat-data gate stretch = d(f,g)/2);
  (2) connectivity of the neighbor graph of the 35 pair sites (L1 <= threshold) and its minimum
      radius = minimum depth of a nearest-neighbor spanning tree;
  (3) the L1 length distribution of the current trees' (plan.trees) edges under this placement;
  (4) per-cell occupancy (data, BC13 ancillas, cats).
Usage: python layout.py OUT_JSON [SHIFT_R, default 6]
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from graph_bits import Graph, is_connected, radius as graph_radius  # noqa: E402
from geometry import pos13, d, mid, L, M13, catm3z_context  # noqa: E402

out = Path(sys.argv[1])
if out.exists():
    raise SystemExit(f"{out} already exists, refusing to overwrite")
ctx = catm3z_context(L)
cols, plan, c13 = ctx["cols"], ctx["plan"], ctx["c13"]

cat_pair = {}
for X, fl in plan.feeds.items():
    for w, q, _ in fl:
        cat_pair.setdefault(w, []).append(int(cols[q]))
pairs = [(int(cols[f]), int(cols[g])) for f, g in plan.pairs]
assert len(pairs) == 35 and len(cat_pair) == 105

res = {"script": "layout.py", "by_shift": []}
for s in range(M13):
    sites = [mid(pos13(f, s), pos13(g, s)) for f, g in pairs]
    fg = Counter(sum(d(pos13(f, s), pos13(g, s))) for f, g in pairs)
    row = {"shiftR": s, "fg_L1": {str(k): v for k, v in sorted(fg.items())},
           "distinct_sites": len(set(sites))}
    for thr in (1.0, 1.5, 2.0):
        G = Graph()
        G.add_nodes_from(range(35))
        for a in range(35):
            for b in range(a + 1, 35):
                if sum(d(sites[a], sites[b])) <= thr + 1e-9:
                    G.add_edge(a, b)
        row[f"site_graph_L1<={thr}"] = {
            "connected": is_connected(G), "max_deg": max(G.degrees().values()),
            "radius": graph_radius(G) if is_connected(G) else None}
    res["by_shift"].append(row)

S = int(sys.argv[2]) if len(sys.argv) > 2 else 6
res["chosen_shiftR"] = S
site_of = {w: mid(pos13(v[0], S), pos13(v[1], S)) for w, v in cat_pair.items()}
res["chosen_sites"] = sorted({(round(x, 2), round(y, 2)) for x, y in site_of.values()})
tl = defaultdict(Counter)
for X, tr in plan.trees.items():
    for kind, key in (("split", "split"), ("merge", "mcx")):
        for es in tr[key].values():
            for a, b in es:
                tl[kind][round(sum(d(site_of[a], site_of[b])), 2)] += 1
res["current_tree_edge_L1_at_chosen"] = {k: {str(x): n for x, n in sorted(v.items())} for k, v in tl.items()}
occ = Counter()
for q in range(c13.n):
    occ[pos13(q, S)] += 1
res["data_per_cell"] = dict(Counter(occ.values()))
out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
for r in res["by_shift"]:
    print(r)
print("sites", res["chosen_sites"])
print("tree L1", res["current_tree_edge_L1_at_chosen"])
print("data per cell", res["data_per_cell"])
