"""L1 cell spans of every CX class under the natural BC(5,7) placement: data (beta,i,j) at cell
(i,j), two per cell; the ancilla of BC7 check (i0,j0) at (i0,j0); cat qubit w at (k//7, k%7).
Columns counted once modulo 7 (the 5x7 torus) and once modulo 13.
Usage: python -I bc7_layout.py [OUT, default out/bc7_layout.txt next to this script]

This is the current (reference) tree -- no geometric patch is applied; the tree-eval variants are
covered by tree_eval.py. stdout is mirrored to OUT.
"""
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "switching"), str(HERE)]
from routes.route2 import build_route2, catm3z_context, catm3z_roles  # noqa: E402
from geometry import pos13, L, M13  # noqa: E402
from core.codes import M7  # noqa: E402
import geo_tree  # noqa: E402


class Tee:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise SystemExit(f"{path} already exists, refusing to overwrite")
        self.f = open(path, "w", encoding="utf-8", newline="\n")

    def write(self, s):
        sys.__stdout__.write(s)
        self.f.write(s)

    def flush(self):
        sys.__stdout__.flush()
        self.f.flush()


if len(sys.argv) > 1:
    sys.stdout = Tee(Path(sys.argv[1]))
else:
    sys.stdout = Tee(HERE / "out" / "bc7_layout.txt")
ctx = catm3z_context(L); c7, cols = ctx["c7"], ctx["cols"]
n7 = c7.n; print("n7", n7, "nchk7", c7.nchk)
P = {}
cnt = Counter()
for q, c in enumerate(cols):
    b, rem = divmod(q, L * M7); i, j = divmod(rem, M7)
    cellp = pos13(int(c), 7)
    cnt[(int(cellp[0]) == i and int(cellp[1]) == j)] += 1
    P[int(c)] = cellp
print("BC7 data (b,i,j) at cell (i,j):", cnt)
print("cells occupied", Counter(Counter((int(a), int(b)) for a, b in P.values()).values()), "cols range", sorted({int(b) for a, b in P.values()}))
n13, k13, k7 = ctx["c13"].n, ctx["c13"].nchk, c7.nchk
for c in range(k7):
    P[n13 + c] = P[n13 + k13 + c] = divmod(c, M7)
for w in ctx["plan"].cat:
    P[w] = geo_tree.cell(w)
def d(a, b, mj):
    di = abs(P[a][0] - P[b][0]) % L; dj = abs(P[a][1] - P[b][1]) % mj
    return int(min(di, L - di) + min(dj, mj - dj))
roles = catm3z_roles(ctx)
sc = build_route2(p=1e-3, rounds13=2, version="stim", coords=False)
tick = 0; st = {}
for ins in sc.circuit.flattened():
    if ins.name == "TICK": tick += 1; continue
    if ins.name != "CX": continue
    ts = ins.targets_copy()
    for x, y in zip(ts[::2], ts[1::2]):
        a, b = x.value, y.value
        ca, cb = a >= 260, b >= 260
        if 1 <= tick <= 10 and not ca and not cb: k = "bc7"
        elif ca and cb: k = "catcat"
        elif ca or cb: k = "catdata"
        else: continue
        for mj in (7, 13):
            st.setdefault((k, mj), Counter())[d(a, b, mj)] += 1
for k, v in sorted(st.items()): print(k, sum(v.values()), "max", max(v), dict(sorted(v.items())))
