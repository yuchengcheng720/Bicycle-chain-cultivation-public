"""Geometry view: on the natural torus layout of BC(5,13), the distances the two-qubit gates of
each section have to span.

Layout: data (beta,i,j) at the 5x13 torus cell (i,j), the beta=0/1 halves sharing cells (the L/R
layout of Bravyi et al for BB codes; the R half may be shifted as a whole along j by shiftR).
Continuous coordinates, torus shortest distance; unit = cell. Ancilla and cat positions are free:
  - a check ancilla must touch its 8 data qubits; the required "stretch" is the diameter of the
    support (largest pairwise torus distance, in both L1 and L-infinity);
  - a cat qubit must touch its f and g; stretch = d(f,g);
  - cat-tree edges (preparation split, merge mcx) join two cat qubits: placing each cat qubit at
    the torus midpoint of its (f,g) pair, we measure the tree-edge lengths (one placement choice).
Usage: python geometry.py OUT_JSON
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "switching"))
sys.path.insert(0, str(ROOT / "bc_algebra"))

from routes.route2 import catm3z_context  # noqa: E402
from core.codes import M7, M13  # noqa: E402

L = 5


def pos13(q13: int, shiftR: int):
    b, rem = divmod(q13, L * M13)
    i, j = divmod(rem, M13)
    return (float(i), float((j + (shiftR if b else 0)) % M13))


def d(a, b):
    di = abs(a[0] - b[0]) % L
    dj = abs(a[1] - b[1]) % M13
    di, dj = min(di, L - di), min(dj, M13 - dj)
    return di, dj


def mid(a, b):
    """Midpoint on a torus shortest geodesic."""
    out = []
    for x, y, P in ((a[0], b[0], L), (a[1], b[1], M13)):
        dx = (y - x) % P
        if dx > P / 2:
            dx -= P
        out.append((x + dx / 2) % P)
    return tuple(out)


def diam(pts):
    ds = [d(a, b) for a, b in combinations(pts, 2)]
    return max(x + y for x, y in ds), max(max(x, y) for x, y in ds)


def main(out: Path):
    if out.exists():
        raise SystemExit(f"{out} already exists, refusing to overwrite")
    ctx = catm3z_context(L)
    c7, c13, cols, plan = ctx["c7"], ctx["c13"], ctx["cols"], ctx["plan"]
    res = {"script": "geometry.py", "layout": "BC(5,13) torus of 5x13 cells, both beta halves sharing cells, R half shifted along j by shiftR", "by_shift": []}
    for s in range(M13):
        h13 = [diam([pos13(q, s) for q in c13.check_support(r)]) for r in range(c13.nchk)]
        h7 = [diam([pos13(int(cols[q]), s) for q in c7.check_support(r)]) for r in range(c7.nchk)]
        # (f, g) code-internal numbers are BC7 numbers
        fg = [d(pos13(int(cols[f]), s), pos13(int(cols[g]), s)) for f, g in plan.pairs]
        # cat qubit -> its pair (worker numbers see feeds: tree -> [(worker, code-internal data number, step)])
        cat_sup = {}
        for X, fl in plan.feeds.items():
            for w, q, _ in fl:
                cat_sup.setdefault(w, []).append(int(cols[q]))
        cpos = {w: mid(pos13(v[0], s), pos13(v[1], s)) for w, v in cat_sup.items() if len(v) == 2}
        assert len(cpos) == 105
        tree_len = {}
        for X, tr in plan.trees.items():
            for kind, key in (("split", "split"), ("merge", "mcx")):
                for es in tr[key].values():
                    for a, b in es:
                        x, y = d(cpos[a], cpos[b])
                        tree_len.setdefault(kind, []).append(x + y)
        res["by_shift"].append({
            "shiftR": s,
            "bc13_check_support_diam_L1_max": max(h[0] for h in h13), "bc13_check_support_diam_Linf_max": max(h[1] for h in h13),
            "bc7_check_support_diam_L1_max": max(h[0] for h in h7), "bc7_check_support_diam_Linf_max": max(h[1] for h in h7),
            "cat_fg_L1": dict(Counter(x + y for x, y in fg)),
            "tree_edge_L1_max": {k: max(v) for k, v in tree_len.items()},
            "tree_edge_L1_mean": {k: round(sum(v) / len(v), 2) for k, v in tree_len.items()},
        })
    res["torus_diameter_L1"] = L // 2 + M13 // 2
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    for r in res["by_shift"]:
        print(r)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
