"""Generate the appendix E.6 schematic (Fig. 10) of the BC(5,7) cat-state
three-tree double check (CATM3_Z).

  python verification/circuit_figures/gen_double_check_circuit.py            # writes out/double_check_circuit.tex next to the script
  python verification/circuit_figures/gen_double_check_circuit.py --report   # print the structural facts read off

Data is read (read-only) from the formal code's schedule table
switching/routes/route2.py::catm3z_context(5) (plan_cat; the generated circuit is
byte-identical to the CATM3_Z circuit, pinned by md5 in tests/test_route2_catm3z.py).
The figure reads from abstract to concrete:
  (a) top: the abstract circuit -- one 35-qubit cat state = two layers of transversal
      CX (one f layer, one g layer) reading X^{⊗70}; the three cat states are read in
      turn (three readouts), sandwiched between T and T-dagger.
      bottom: the actual schedule of one (f, g) pair, with the three classes
      k mod 3 = 0, 1, 2 side by side (representatives for k = 6, 7, 8); rows are the
      roles P/Q/R, labelled with the serving cat state (read from the schedule table
      plan.feeds and asserted to equal (x + k) mod 3), cat colours matching the top
      half; gates on the BC7 measurement step, the 4 check steps and the BC13 reset
      step.
  (b) data layer: 10 rings (beta, i), coloured two ways according to whether the X
      feed-forward touches them; the 35 (f, g) pairs are 5 ring pairs x the same
      position j, and the y translation j -> j+1 maps pairs to pairs.
  (c) the cat-state size over time for one tree (tree 0 = A): preparation (doubling
      on demand), feeding the data, merging (CX + Z measurements of sub-qubits), and
      the root X measurement.
The program asserts every one of the structural facts above; if an assertion fails,
it exits without writing the figure.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "switching"))
from routes.route2 import catm3z_context  # noqa: E402
from core.double_check import CAT_SPREAD0, CAT_TREES  # noqa: E402

OUT = Path(__file__).resolve().parent / "out" / "double_check_circuit.tex"


def facts():
    ctx = catm3z_context(5)
    c7, P = ctx["c7"], ctx["plan"]
    l, m = c7.l, c7.m
    assert (l, m, c7.n) == (5, 7, 70)
    pos = {q: (q // (l * m), (q // m) % l, q % m) for q in range(c7.n)}       # in-code index -> (beta, i, j)
    F = set(ctx["ff_free"])
    ringsF = sorted({pos[q][:2] for q in F})
    ringsG = sorted({pos[q][:2] for q in range(c7.n) if q not in F})
    assert len(ringsF) == len(ringsG) == 5
    for r in ringsF + ringsG:                                                # the feed-forward partitions whole rings
        assert all((q in F) == (r in ringsF) for q in range(c7.n) if pos[q][:2] == r)
    ring_pairs = sorted({(pos[f][:2], pos[g][:2]) for f, g in P.pairs})
    assert len(ring_pairs) == 5 and len(P.pairs) == 35
    for f, g in P.pairs:                                                     # same position j
        assert pos[f][2] == pos[g][2]
    for f, g in P.pairs:                                                     # the y translation maps pairs to pairs
        sh = lambda q: q - q % m + (q % m + 1) % m  # noqa: E731
        assert (sh(f), sh(g)) in set(P.pairs)
    # roles: pair i takes (x+i) mod 3 on tree x; the three trees take each role exactly once on every pair
    roles = {}
    for i, (f, g) in enumerate(P.pairs):
        rs = [(x + i) % 3 for x in range(3)]
        assert sorted(rs) == [0, 1, 2]
        roles[(f, g)] = rs
    # feeding: at most one CX per data qubit per step; each tree feeds every data qubit exactly once
    data = {d: q for q, d in enumerate(ctx["lay7"].data)}
    cat = set(P.cat)
    for t in range(1, P.B + 1):
        tg = [b for a, b in P.ops[t].get("CX", []) if a in cat and b in data]
        assert len(tg) == len(set(tg))
    for X in CAT_TREES:
        fed = sorted(q for _, q, _ in P.feeds[X])
        assert fed == sorted(range(c7.n))
    # timing: data T at t=0 (F) and t=1 (G), T-dagger at t=B+1
    assert P.B == 4
    assert sorted(data[d] for d in P.ops[0]["T"]) == sorted(F)
    assert sorted(data[d] for d in P.ops[1]["T"]) == sorted(set(range(c7.n)) - F)
    assert len(P.ops[P.B + 1]["Tdag"]) == 70
    # cat-state size (tree 0)
    trees = {}
    for X in CAT_TREES:
        tr = P.trees[X]
        size = {}
        for t in range(tr["t_root"], tr["mx"] + 1):
            size[t] = sum(1 for _, j in tr["join"].items() if j <= t) - sum(1 for _, k in tr["mz"].items() if k <= t)
        trees[X] = dict(size=size, t_root=tr["t_root"], mx=tr["mx"], split=sorted(tr["split"]),
                        merge=sorted(tr["mcx"]), n=len(tr["join"]))
        assert tr["mx"] == P.B + 6 == P.last_t                               # root MX = 5th CX layer of BC13
        assert len(tr["join"]) == 35 and max(size.values()) == 35
        # joining the cat only has an upper bound (the step before the first feed); it can
        # actually be earlier; those joining during the check steps are Q/R (first feed at
        # step 3); P all join before the BC7 measurement step
        assert all(j <= tr["first"][w] - 1 for w, j in tr["join"].items() if w in tr["first"])
        assert all(tr["first"][w] == 3 for w, j in tr["join"].items() if j >= 1)
        assert sum(1 for w, j in tr["join"].items() if j <= 0) > sum(1 for w in tr["first"] if tr["first"][w] == 1)
    return dict(ringsF=ringsF, ringsG=ringsG, ring_pairs=ring_pairs, trees=trees, B=P.B,
                first_t=P.first_t, last_t=P.last_t, pairs=P.pairs, pos=pos,
                feeds={X: list(P.feeds[X]) for X in CAT_TREES})                     # (cat qubit, in-code data index, step)


TGL = {"f": (r"$T$", r"$T^{\dagger}$"), "g": (r"$T^{\pm}$", r"$T^{\mp}$")}       # g: T/T-dagger swapped on the X feed-forward frame


def f(x):
    return f"{x:.3f}".rstrip("0").rstrip(".")


def col_label(t, B):
    """Absolute step t -> within-round notation: k-th CX layer of BC7 (t = k - 9),
    M (the BC7 measurement step), check 1..B, R (the BC13 reset step), k-th CX layer
    of BC13."""
    if t < 0:
        return str(t + 9)
    if t == 0:
        return "M"
    if t <= B:
        return str(t)
    if t == B + 1:
        return "R"
    return str(t - B - 1)


CAT_COL = {"A": "catA", "B": "catB", "C": "catC"}                           # cat-state colours, consistent between (a) and (c)


def panel_abs(F, w, x0, y0):
    """(a) abstract circuit: each cat state = split into a 35-qubit GHZ -> one layer of
    transversal CX onto the 35 f's and one onto the 35 g's -> merge -> root X measurement.
    Colours as in (d): split blue (joining the cat), merge grey (merging); the
    feeding-area shading is the orange of (d)."""
    assert len(F["ring_pairs"]) == 5 and len(CAT_TREES) == 3
    ry = {"f": y0 + 2.0, "g": y0 + 1.6, 0: y0 + 1.1, 1: y0 + 0.7, 2: y0 + 0.3}
    W = 3.2                                                                 # one section per cat state
    sec = {k: x0 + 1.45 + W * k for k in range(3)}
    xT, xTd = x0 + 1.05, sec[2] + W + 0.15
    xs, xe = x0 + 0.35, xTd + 0.35
    w(rf"\node[plab] at ({f(x0 - 0.05)},{f(y0 + 2.75)}) {{(a)}};")
    def bundle(x, y, col):
        w(rf"\draw[draw={col},line width=0.45pt] ({f(x - 0.05)},{f(y - 0.08)}) -- ({f(x + 0.05)},{f(y + 0.08)});")
        w(rf"\node[barnum,anchor=south] at ({f(x + 0.03)},{f(y + 0.1)}) {{35}};")
    for k, name in enumerate("ABC"):                                         # feeding-area shading (two CX layers per cat state)
        s0 = sec[k]
        w(rf"\fill[feedband] ({f(s0 + 1.0)},{f(ry[k] - 0.2)}) rectangle ({f(s0 + 1.6)},{f(ry['f'] + 0.22)});")
    for k, lab in (("f", r"$f$"), ("g", r"$g$")):
        w(rf"\draw[wire] ({f(xs)},{f(ry[k])}) -- ({f(xe)},{f(ry[k])});")
        w(rf"\node[rlabD] at ({f(xs - 0.05)},{f(ry[k])}) {{{lab}}};")
        bundle(xs + 0.18, ry[k], "cellEdge")
        sty = "tbox" if k == "f" else "tboxG"                              # g: T/T-dagger swapped on the X feed-forward frame
        w(rf"\node[{sty}] at ({f(xT)},{f(ry[k])}) {{{TGL[k][0]}}};")
        w(rf"\node[{sty}] at ({f(xTd)},{f(ry[k])}) {{{TGL[k][1]}}};")
    for k, name in enumerate("ABC"):
        s0, y = sec[k], ry[k]
        w(rf"\node[catlab,text={CAT_COL[name]}] at ({f(s0 - 0.42)},{f(y)}) {{{name}}};")
        w(rf"\draw[wireC,draw={CAT_COL[name]}] ({f(s0 - 0.37)},{f(y)}) -- ({f(s0 + 2.65)},{f(y)});")
        bundle(s0 - 0.08, y, CAT_COL[name])
        w(rf"\node[splitbox] at ({f(s0 + 0.55)},{f(y)}) {{split}};")
        for xx, tg in ((s0 + 1.15, "f"), (s0 + 1.45, "g")):
            w(rf"\draw[cx] ({f(xx)},{f(y)}) -- ({f(xx)},{f(ry[tg])});")
            w(rf"\fill[ctl] ({f(xx)},{f(y)}) circle (0.045);")
            w(rf"\node[tgt] at ({f(xx)},{f(ry[tg])}) {{}};")
        w(rf"\node[mergebox] at ({f(s0 + 2.1)},{f(y)}) {{merge}};")
        w(rf"\node[tbox,minimum width=0.38cm] at ({f(s0 + 2.82)},{f(y)}) {{$M_X$}};")
        w(rf"\node[ann] at ({f(s0 + 3.04)},{f(y)}) {{$r_{name}$}};")
    # labelled in (a) only: one failure example -- the input carries a
    # single-ring Z-bar (bad state) plus two Z's on the same f data qubit (one before and
    # one after all cat-state CX's); each of the three root outcomes flips twice and
    # returns to +1, so the bad state passes (nu = 2); structural basis: each cat state
    # acts on each f exactly once (asserted in facts).
    xz1, xz2 = (xT + sec[0] + 1.0) / 2, (sec[2] + 1.6 + xTd) / 2           # between T and the first CX layer, and between the last CX layer and T-dagger
    for xz in (xz1, xz2):
        w(rf"\node[zerr] at ({f(xz)},{f(ry['f'])}) {{$Z$}};")
    xin = xs + 0.37
    w(rf"\draw[draw=hlCol,line width=0.45pt,-{{Stealth[length=1.3mm]}}] ({f(xin)},{f(y0 + 2.52)}) -- ({f(xin)},{f(ry['f'] + 0.07)});")
    w(rf"\node[anchor=west,font=\scriptsize,text=hlCol,inner sep=0.5pt] at ({f(xin - 0.05)},{f(y0 + 2.7)}) {{wrong input: $\bar Z$ on one ring}};")
    yb = y0 + 2.42
    w(rf"\draw[segline] ({f(xT + 0.2)},{f(yb - 0.06)}) -- ({f(xT + 0.2)},{f(yb)}) -- ({f(xTd - 0.2)},{f(yb)}) -- ({f(xTd - 0.2)},{f(yb - 0.06)});")
    w(rf"\node[seglab] at ({f((xT + xTd) / 2)},{f(yb)}) {{$\mathcal{{A}}$ measured three times}};")


def legend_a(w, x, y):
    """Legend of (a): two rows, three columns, placed below the schedule."""
    cx = (x, x + 4.7, x + 9.25)
    dy = 0.4
    w(rf"\node[ann] at ({f(cx[0])},{f(y)}) {{$f$, $g$: the $35$ pairs of data qubits (b)}};")
    w(rf"\node[splitbox,minimum width=0.75cm] at ({f(cx[1] + 0.4)},{f(y)}) {{split}};")
    w(rf"\node[ann] at ({f(cx[1] + 0.9)},{f(y)}) {{$\ket{{+}} \to (\ket{{0}}^{{\otimes 35}} + \ket{{1}}^{{\otimes 35}})/\sqrt{{2}}$}};")
    w(rf"\node[mergebox,minimum width=0.75cm] at ({f(cx[2] + 0.4)},{f(y)}) {{merge}};")
    w(rf"\node[ann] at ({f(cx[2] + 0.9)},{f(y)}) {{inverse map}};")
    w(rf"\node[jn] at ({f(cx[0] + 0.1)},{f(y - dy)}) {{}};")
    w(rf"\node[ann] at ({f(cx[0] + 0.25)},{f(y - dy)}) {{latest join / earliest merge}};")
    w(rf"\fill[feedband] ({f(cx[1] + 0.02)},{f(y - dy - 0.13)}) rectangle ({f(cx[1] + 0.78)},{f(y - dy + 0.13)});")
    w(rf"\node[ann] at ({f(cx[1] + 0.9)},{f(y - dy)}) {{transversal CX layers}};")
    w(rf"\node[tboxG] at ({f(cx[0] + 0.25)},{f(y - 2 * dy)}) {{$T^{{\pm}}$}};")
    w(rf"\node[tboxG] at ({f(cx[0] + 0.8)},{f(y - 2 * dy)}) {{$T^{{\mp}}$}};")
    w(rf"\node[ann] at ({f(cx[0] + 1.1)},{f(y - 2 * dy)}) {{$T$ and $T^{{\dagger}}$, swapped on the qubits flipped by the $X$ correction}};")


def panel_a(F, w, x0, y0, xsh=0.0):
    """(b) the 10 rings; beta = 0 in one row, beta = 1 in the other, i = 0..4."""
    dx, R = 1.06, 0.34
    yr = {0: y0 + 1.55, 1: y0 + 0.35}
    cx = {i: x0 + 0.45 + xsh + i * dx for i in range(5)}                  # xsh: centres the rings in the column
    xm = (cx[0] + cx[4]) / 2
    w(rf"\node[plab] at ({f(x0 - 0.05)},{f(y0 + 2.75)}) {{(b)}};")                 # label close to the rings (rings shifted up)
    # pairing lines (drawn first, underneath the rings)
    for (rf_, rg) in F["ring_pairs"]:
        (b1, i1), (b2, i2) = rf_, rg
        if i1 == i2:
            w(rf"\draw[pairln] ({f(cx[i1])},{f(yr[b1] + R)}) -- ({f(cx[i2])},{f(yr[b2] - R)});"
              if yr[b1] < yr[b2] else
              rf"\draw[pairln] ({f(cx[i1])},{f(yr[b1] - R)}) -- ({f(cx[i2])},{f(yr[b2] + R)});")
        else:
            assert b1 == b2
            up = b1 == 0
            ya = yr[b1] + (R if up else -R)
            yc = yr[b1] + (0.95 if up else -0.95)
            w(rf"\draw[pairln] ({f(cx[i1])},{f(ya)}) .. controls ({f(cx[i1])},{f(yc)}) and "
              rf"({f(cx[i2])},{f(yc)}) .. ({f(cx[i2])},{f(ya)});")
    for b in (0, 1):
        for i in range(5):
            isF = (b, i) in F["ringsF"]
            w(rf"\draw[{'ringF' if isF else 'ringG'}] ({f(cx[i])},{f(yr[b])}) circle ({R});")
            w(rf"\node[rlab] at ({f(cx[i])},{f(yr[b])}) {{${b},{i}$}};")
            for j in range(7):
                import math
                ang = math.radians(90 - j * 360 / 7)
                hx, hy = cx[i] + R * math.cos(ang), yr[b] + R * math.sin(ang)
                hl = (b, i) in ((1, 1), (0, 1)) and j == 0
                w(rf"\fill[{'dotH' if hl else ('dotF' if isF else 'dotG')}] ({f(hx)},{f(hy)}) circle ({0.06 if hl else 0.042});")
    # highlight one pair: the f on (1,1) and the g on (0,1), at position j = 0 (top of the ring)
    w(rf"\node[hlab,anchor=west] at ({f(cx[1] + 0.06)},{f(yr[1] + R + 0.1)}) {{$f$}};")
    w(rf"\node[hlab,anchor=west] at ({f(cx[1] + 0.06)},{f(yr[0] + R + 0.1)}) {{$g$}};")
    # legend: one row below the rings, centred with them
    ly, lx = y0 - 0.85, xm - 3.7
    w(rf"\draw[ringF] ({f(lx + 0.12)},{f(ly)}) circle (0.12);")
    w(rf"\node[ann] at ({f(lx + 0.3)},{f(ly)}) {{$T$ in step M}};")
    w(rf"\draw[ringG] ({f(lx + 2.15)},{f(ly)}) circle (0.12);")
    w(rf"\node[ann] at ({f(lx + 2.33)},{f(ly)}) {{$X$ correction, $T$ in step 1}};")
    w(rf"\draw[pairln] ({f(lx + 5.6)},{f(ly)}) -- ({f(lx + 5.9)},{f(ly)});")
    w(rf"\node[ann] at ({f(lx + 5.93)},{f(ly)}) {{paired rings}};")


PAIRS_C = (6, 7, 8)                                                         # representative pairs of the three classes in the lower half of (a): k mod 3 = 0, 1, 2


def panel_b(F, w, x0, y0):
    """(c) three pairs k = 6, 7, 8 side by side: each pair's f, g and the three cat
    qubits feeding it (one row per role P/Q/R; which cat state serves varies per pair).
    The serving relation is read directly from the schedule table P.feeds and asserted
    to equal (x + k) mod 3."""
    B = F["B"]
    assert [k % 3 for k in PAIRS_C] == [0, 1, 2] and CAT_TREES == "ABC"
    pos = F["pos"]
    assert pos[F["pairs"][7][0]] == (1, 1, 0) and pos[F["pairs"][7][1]] == (0, 1, 0)     # k = 7 is the red pair of (b)
    first = {r: min(t for _, t in CAT_SPREAD0[r]) for r in range(3)}
    last = {r: max(t for _, t in CAT_SPREAD0[r]) for r in range(3)}
    dx, SW = 0.52, 3.7
    ry = {"f": y0 + 2.0, "g": y0 + 1.55, 0: y0 + 0.95, 1: y0 + 0.5, 2: y0 + 0.05}
    for r, name in enumerate("PQR"):
        w(rf"\node[rlabA] at ({f(x0 + 0.22)},{f(ry[r])}) {{{name}}};")
    for s_, k in enumerate(PAIRS_C):
        sx = x0 + 0.45 + s_ * SW
        xc = {t: sx + 0.3 + t * dx for t in range(B + 2)}
        fq, gq = F["pairs"][k]
        # read from the schedule table: cat state X's two CX's on pair k (step, f/g) -> role
        who = {}
        for x, X in enumerate(CAT_TREES):
            fd = sorted((t, 0 if q == fq else 1) for _, q, t in F["feeds"][X] if q in (fq, gq))
            assert len(fd) == 2
            r = [r for r in range(3) if sorted((t, d) for d, t in CAT_SPREAD0[r]) == fd]
            assert r == [(x + k) % 3]
            who[r[0]] = X
        for t in range(B + 2):
            if t % 2 == 1:
                w(rf"\fill[bandA] ({f(xc[t] - dx / 2)},{f(y0 - 0.25)}) rectangle ({f(xc[t] + dx / 2)},{f(y0 + 2.25)});")
            w(rf"\node[stepnum] at ({f(xc[t])},{f(y0 + 2.38)}) {{{col_label(t, B)}}};")
        yb = y0 + 2.58
        w(rf"\draw[segline] ({f(xc[1] - 0.2)},{f(yb - 0.06)}) -- ({f(xc[1] - 0.2)},{f(yb)}) -- ({f(xc[B] + 0.2)},{f(yb)}) -- ({f(xc[B] + 0.2)},{f(yb - 0.06)});")
        w(rf"\node[seglab] at ({f((xc[1] + xc[B]) / 2)},{f(yb)}) {{check}};")
        w(rf"\node[ann,anchor=base] at ({f((xc[0] + xc[B + 1]) / 2)},{f(y0 + 2.8)}) {{$k \bmod 3 = {k % 3}$}};")
        xl, xr = sx, xc[B + 1] + 0.3
        for kk, lab in (("f", r"$f$"), ("g", r"$g$")):
            w(rf"\draw[wire] ({f(xl)},{f(ry[kk])}) -- ({f(xr)},{f(ry[kk])});")
            w(rf"\node[rlabD] at ({f(xl - 0.03)},{f(ry[kk])}) {{{lab}}};")
        for r in range(3):
            X = who[r]
            xa, xb = xc[first[r] - 1], xc[last[r] + 1]
            w(rf"\draw[wireC,draw={CAT_COL[X]}] ({f(xa)},{f(ry[r])}) -- ({f(xb)},{f(ry[r])});")
            w(rf"\node[jn] at ({f(xa)},{f(ry[r])}) {{}};")
            w(rf"\node[jn] at ({f(xb)},{f(ry[r])}) {{}};")
            w(rf"\node[catlab,text={CAT_COL[X]}] at ({f(xa - 0.08)},{f(ry[r])}) {{{X}}};")
        w(rf"\node[tbox] at ({f(xc[0])},{f(ry['f'])}) {{$T$}};")
        w(rf"\node[tboxG] at ({f(xc[1] - 0.11)},{f(ry['g'])}) {{{TGL['g'][0]}}};")      # shifted left to dodge the CX vertical line in the same column
        w(rf"\node[tbox] at ({f(xc[B + 1])},{f(ry['f'])}) {{{TGL['f'][1]}}};")
        w(rf"\node[tboxG] at ({f(xc[B + 1])},{f(ry['g'])}) {{{TGL['g'][1]}}};")
        by_t = {}
        for r in range(3):
            for d, t in CAT_SPREAD0[r]:
                by_t.setdefault(t, []).append((r, "f" if d == 0 else "g"))
        for t, items in by_t.items():
            assert len({kk for _, kk in items}) == len(items)                # at most one CX per data qubit per step
            offs = [0.0] if len(items) == 1 else [-0.12, 0.12]
            if t == 1:
                offs = [0.15]                                                # dodge the T on g in the same column
            for (r, kk), o in zip(sorted(items), offs):
                x = xc[t] + o
                w(rf"\draw[cx] ({f(x)},{f(ry[r])}) -- ({f(x)},{f(ry[kk])});")
                w(rf"\fill[ctl] ({f(x)},{f(ry[r])}) circle (0.045);")
                w(rf"\node[tgt] at ({f(x)},{f(ry[kk])}) {{}};")


def panel_c(F, w, x0, y0):
    """(d) the cat-state size of tree 0 (qubits in the cat at the end of each step)."""
    B = F["B"]
    tr = F["trees"][CAT_TREES[0]]
    ts = sorted(tr["size"])
    dx, H = 0.34, 2.0
    xc = {t: x0 + 0.55 + (t - ts[0]) * dx for t in ts}
    sy = H / 35
    w(rf"\node[plab] at ({f(x0 - 0.05)},{f(y0 + 2.7)}) {{(d)}};")
    w(rf"\fill[feedband] ({f(xc[1] - dx / 2)},{f(y0)}) rectangle ({f(xc[B] + dx / 2)},{f(y0 + H + 0.18)});")
    # roles feeding data, labelled above the shading: P in steps 1-2, Q and R in steps 3-4 (feeding simultaneously)
    w(rf"\node[ann,anchor=base] at ({f((xc[1] + xc[2]) / 2)},{f(y0 + H + 0.26)}) {{P}};")
    w(rf"\node[ann,anchor=base] at ({f((xc[3] + xc[4]) / 2)},{f(y0 + H + 0.26)}) {{Q \& R}};")
    xm = (xc[ts[0]] + xc[ts[-1]]) / 2
    w(rf"\node[ann,anchor=base] at ({f(xm)},{f(y0 + 2.62)}) {{qubits in cat state \textcolor{{catA}}{{\textbf{{A}}}}, by step}};")
    for t in ts:
        s = tr["size"][t]
        sty = "barP" if t <= 2 else "barM"
        w(rf"\fill[{sty}] ({f(xc[t] - 0.13)},{f(y0)}) rectangle ({f(xc[t] + 0.13)},{f(y0 + s * sy)});")
        w(rf"\node[barnum] at ({f(xc[t])},{f(y0 + s * sy + 0.09)}) {{{s}}};")
        w(rf"\node[stepnum] at ({f(xc[t])},{f(y0 - 0.14)}) {{{col_label(t, B)}}};")
    w(rf"\draw[axis] ({f(xc[ts[0]] - dx / 2)},{f(y0)}) -- ({f(xc[ts[-1]] + dx / 2)},{f(y0)});")
    def bracket(xa, xb, y, lab):
        w(rf"\draw[segline] ({f(xa)},{f(y + 0.06)}) -- ({f(xa)},{f(y)}) -- ({f(xb)},{f(y)}) -- ({f(xb)},{f(y + 0.06)});")
        w(rf"\node[seglab] at ({f((xa + xb) / 2)},{f(y)}) {{{lab}}};")
    yb = y0 - 0.42
    bracket(xc[ts[0]] - 0.15, xc[0] + 0.15, yb, r"$\mathrm{BC}(5,7)$ round")
    bracket(xc[1] - 0.15, xc[B] + 0.15, yb, "check")
    bracket(xc[B + 1] - 0.15, xc[ts[-1]] + 0.15, yb, r"$\mathrm{BC}(5,13)$ round")
    t0, t1 = tr["t_root"], tr["mx"]
    w(rf"\draw[note,-{{Stealth[length=1.6mm]}}] ({f(xc[t0] - 0.05)},{f(y0 + 1.05)}) -- ({f(xc[t0])},{f(y0 + 0.3)});")
    w(rf"\node[ann,anchor=south] at ({f(xc[t0] + 0.25)},{f(y0 + 1.05)}) {{root in $\ket{{+}}$}};")
    w(rf"\draw[note,-{{Stealth[length=1.6mm]}}] ({f(xc[t1] + 0.05)},{f(y0 + 1.05)}) -- ({f(xc[t1])},{f(y0 + 0.3)});")
    w(rf"\node[ann,anchor=south] at ({f(xc[t1] - 0.25)},{f(y0 + 1.05)}) {{root in $X$}};")
    ly = y0 - 0.85                                                          # one legend row
    for k, (sty, lab) in enumerate((("barP", "preparation"), ("barM", "merging"), ("feedband", "CX onto the data"))):
        xx = x0 + 0.55 + (0.0, 2.0, 3.6)[k]
        w(rf"\fill[{sty}] ({f(xx)},{f(ly - 0.07)}) rectangle ({f(xx + 0.2)},{f(ly + 0.07)});")
        w(rf"\node[ann] at ({f(xx + 0.28)},{f(ly)}) {{{lab}}};")


PREAMBLE = r"""%% Double-check circuit on BC(5,7) (standalone TikZ) -- appendix figure Fig. 10 (App. E.6).
%% GENERATED by verification/circuit_figures/gen_double_check_circuit.py -- do not edit by hand.
%% Source: switching/routes/route2.py::catm3z_context(5) (plan_cat; circuit = CATM3_Z).
%% Column labels: BC(5,7) CX layers 4-8 and its measurement step M; check steps 1-4; BC(5,13) reset step R and CX layers 1-5.
\documentclass[tikz,border=4pt]{standalone}
\usepackage{amsmath,amssymb}
\usetikzlibrary{arrows.meta}
\providecommand{\ket}[1]{\left|#1\right\rangle}

\definecolor{mqDark}{RGB}{43,123,232}
\definecolor{mqLight}{RGB}{214,233,254}
\definecolor{tqDark}{RGB}{0,166,147}
\definecolor{tqLight}{RGB}{206,244,237}
\definecolor{dcCol}{RGB}{240,150,40}
\definecolor{hlCol}{RGB}{200,40,40}
\definecolor{edgeGray}{RGB}{95,95,95}
\definecolor{noteGray}{RGB}{70,70,70}
\definecolor{cellEdge}{RGB}{40,40,40}
\definecolor{catA}{RGB}{117,112,179}
\definecolor{catB}{RGB}{231,41,138}
\definecolor{catC}{RGB}{166,118,29}

\begin{document}
\begin{tikzpicture}[
  font=\scriptsize,
  plab/.style={font=\small\bfseries,anchor=north west,inner sep=0pt},
  bandA/.style={fill=black!5},
  feedband/.style={fill=dcCol!14},
  stepnum/.style={font=\fontsize{5.5}{6}\selectfont,text=noteGray,inner sep=0pt},
  barnum/.style={font=\fontsize{5}{5}\selectfont,text=noteGray,inner sep=0pt},
  segline/.style={draw=edgeGray,line width=0.4pt},
  seglab/.style={font=\fontsize{6}{6}\selectfont,text=cellEdge,fill=white,inner sep=1pt},
  axis/.style={draw=cellEdge,line width=0.45pt},
  note/.style={draw=noteGray,line width=0.4pt},
  ringF/.style={draw=tqDark,fill=tqLight,line width=0.6pt},
  ringG/.style={draw=mqDark,fill=mqLight,line width=0.6pt},
  dotF/.style={fill=tqDark},
  dotG/.style={fill=mqDark},
  dotH/.style={fill=hlCol},
  pairln/.style={draw=edgeGray,line width=1.1pt},
  rlab/.style={font=\fontsize{5}{5}\selectfont,text=cellEdge,inner sep=0pt},
  hlab/.style={font=\scriptsize,text=hlCol,inner sep=0.5pt},
  rlabD/.style={anchor=east,font=\scriptsize\bfseries,text=cellEdge,inner sep=0.5pt},
  rlabA/.style={anchor=east,font=\scriptsize,text=edgeGray,inner sep=0.5pt},
  catlab/.style={anchor=east,font=\scriptsize\bfseries,inner sep=0.5pt},
  wire/.style={draw=cellEdge,line width=0.45pt},
  wireC/.style={draw=edgeGray,line width=0.45pt},
  jn/.style={circle,draw=edgeGray,fill=white,line width=0.45pt,inner sep=0pt,minimum size=0.11cm},
  cx/.style={draw=cellEdge,line width=0.5pt},
  ctl/.style={fill=cellEdge},
  tgt/.style={circle,draw=cellEdge,fill=white,line width=0.5pt,inner sep=0pt,minimum size=0.19cm,
    path picture={\draw[cellEdge,line width=0.5pt] (path picture bounding box.north) -- (path picture bounding box.south)
      (path picture bounding box.west) -- (path picture bounding box.east);}},
  tbox/.style={draw=cellEdge,fill=white,line width=0.45pt,inner sep=0pt,minimum width=0.3cm,minimum height=0.3cm,
    font=\fontsize{6}{6}\selectfont},
  tboxG/.style={tbox,minimum width=0.42cm,inner sep=0.5pt},
  barP/.style={fill=mqDark!45},
  barM/.style={fill=edgeGray!45},
  zerr/.style={draw=hlCol,fill=white,text=hlCol,line width=0.5pt,inner sep=0pt,minimum width=0.26cm,minimum height=0.26cm,
    font=\fontsize{6}{6}\selectfont},
  ann/.style={font=\scriptsize,text=noteGray,inner sep=1pt,anchor=west},
  splitbox/.style={draw=mqDark,fill=mqLight,line width=0.45pt,inner sep=1.5pt,minimum height=0.3cm,minimum width=0.55cm,
    font=\fontsize{6}{6}\selectfont,text=cellEdge},
  mergebox/.style={draw=edgeGray,fill=edgeGray!18,line width=0.45pt,inner sep=1.5pt,minimum height=0.3cm,minimum width=0.55cm,
    font=\fontsize{6}{6}\selectfont,text=cellEdge},
]
"""


def main():
    F = facts()
    if "--report" in sys.argv:
        print("F rings (T at t=0):", F["ringsF"])
        print("G rings (feed-forward, T at t=1):", F["ringsG"])
        print("ring pairs (F, G):", F["ring_pairs"])
        for X, tr in F["trees"].items():
            print(f"tree {X}: root RX t={tr['t_root']}, splits at {tr['split']}, merge CX at {tr['merge']}, "
                  f"root MX t={tr['mx']}, size {[tr['size'][t] for t in sorted(tr['size'])]}")
        return
    out = []
    w = out.append
    # left column (a): the abstract circuit (equivalent form) on top, an arrow pointing
    # down, then the actual schedule of one (f, g) pair (three classes by k mod 3), then
    # the legend
    Y_SCH, Y_ABS = 0.0, 3.9
    panel_abs(F, w, 0.0, Y_ABS)
    panel_b(F, w, 0.35, Y_SCH)
    w(rf"\node[plab] at (-0.05,{f(Y_SCH + 3.05)}) {{(c)}};")
    xa = 6.0
    w(rf"\draw[note,-{{Stealth[length=1.8mm]}}] ({f(xa)},{f(Y_ABS + 0.08)}) -- ({f(xa)},{f(Y_SCH + 3.02)});")
    w(rf"\node[ann] at ({f(xa + 0.12)},{f((Y_ABS + Y_SCH + 3.1) / 2)}) {{schedule on one pair $(f, g)$}};")
    legend_a(w, 0.3, Y_SCH - 0.7)
    # right column: (b) the rings on top, the cat-state-A size plot below
    XR = 12.3
    panel_a(F, w, XR, Y_ABS, xsh=1.1)                                      # (b) label at the same height as (a); rings centred in the column
    panel_c(F, w, XR, -0.2)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(PREAMBLE + "\n".join(out) + "\n\\end{tikzpicture}\n\\end{document}\n", encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
