"""Placement-aware cat-state preparation / merge trees (replacing core.double_check._cat_prep /
_cat_merge in-process; identical return format). Only this process is patched (module attribute
monkeypatching); the pairing, the roles (the P/Q/R timing), and the data-feeding steps are untouched.

Cat qubit -> cell: physical number w = PB + 3k + s (PB = 260, k = pair number = 7r + j,
s = tree number), cell = (r, j) with r = ring-pair number (row, 0..4, torus-wrapped: rows 4 and 0
adjacent) and j = position (column, 0..6, not wrapped). Basis: with the R half shifted by 7 cells,
the (f,g) of ring pair r all sit in row r or in a wrap-adjacent row (layout.py -> the s=7 layout;
asserted by cell_check() below).

Adjacency ADJ:
  "l1"   : L1 = 1 (four neighbors);
  "king" : L-infinity = 1 (including diagonals).

Preparation (reverse greedy, same timing semantics as _cat_prep): stepping backwards from the
latest step, the members that may enter the cat at step t are those with first-feed step minus one
>= t; a new member must be adjacent to some non-feeding member already in the cat; after removing
the new member the remaining set must stay connected under ADJ (so it can always be gathered to a
root); members far from the center with late first feeds are taken first (enter on demand, less
idling).
Merge (forward greedy, same timing semantics and hook-cut scoring as _cat_merge): at each step
only adjacent pairs among the mergeable holders are paired, first by the hook-cut score (same rule
as _cat_merge), then requiring the survivor set to stay connected after removing the child, then
preferring children far from the merge center; parent = the earlier-ready one (same rule as
_cat_merge; reversed when that direction breaks connectivity).
"""
from __future__ import annotations

from collections import defaultdict

from graph_bits import Graph, is_connected, eccentricity, shortest_path_lengths

PB = 260
NR, NJ = 5, 7
MODE = {"adj": "l1", "prep_center": None, "merge_center": None}


def cell(w: int) -> tuple[int, int]:
    k = (w - PB) // 3
    assert 0 <= k < NR * NJ, w
    return divmod(k, NJ)


def dcell(a, b) -> tuple[int, int]:
    (r1, j1), (r2, j2) = cell(a), cell(b)
    dr = abs(r1 - r2) % NR
    return min(dr, NR - dr), abs(j1 - j2)


def adjacent(a, b) -> bool:
    dr, dj = dcell(a, b)
    if MODE["adj"] == "l1":
        return dr + dj == 1
    return max(dr, dj) == 1


def graph(nodes) -> Graph:
    G = Graph()
    G.add_nodes_from(nodes)
    ns = sorted(nodes)
    for i, a in enumerate(ns):
        for b in ns[i + 1:]:
            if adjacent(a, b):
                G.add_edge(a, b)
    return G


def connected(nodes) -> bool:
    return len(nodes) <= 1 or is_connected(graph(nodes))


def center_of(nodes, prefer):
    G = graph(nodes)
    ecc = eccentricity(G)
    want = prefer(nodes)
    return min(nodes, key=lambda w: (ecc[w], abs(cell(w)[0] - want[0]) + abs(cell(w)[1] - want[1]), w))


def geo_prep(workers: list, first: dict, busy: dict, t_min: int):
    present = set(workers)
    pc = MODE["prep_center"] or (2, 3)
    c = center_of(workers, lambda _: pc)
    dist = shortest_path_lengths(graph(workers), c)
    join, split = {}, {}
    t = max(first[w] - 1 for w in workers)
    while len(present) > 1:
        if t <= t_min:
            raise ValueError(f"geometric preparation does not fit into t >= {t_min} ({len(present)} remaining)")
        N = {w for w in present if t not in busy[w]}
        R = sorted((w for w in present if first[w] - 1 >= t and w != c), key=lambda w: (-dist[w], -first[w], w))
        used, out_ = set(), set()
        for v in R:
            if v in used:
                continue
            cands = sorted((u for u in N if u not in used and u != v and u not in out_ and adjacent(u, v)),
                           key=lambda u: (dist[u], u))
            for u in cands:
                if connected(present - out_ - {v}):
                    split.setdefault(t, []).append((u, v))
                    join[v] = t
                    used |= {u, v}
                    out_.add(v)
                    break
        present -= out_
        t -= 1
    root = next(iter(present))
    join[root] = t
    return split, join, root, t


def geo_merge(avail: dict, hooks: list):
    ready = dict(avail)
    alive = set(ready)
    cut = {i: 0 for i in range(len(hooks))}
    mem = [S for S, _ in hooks]
    mc = MODE["merge_center"] or (2, 3)
    c = center_of(list(alive), lambda _: mc)
    dist = shortest_path_lengths(graph(list(alive)), c)
    cx, mz = {}, {}
    k = min(avail.values()) + 1
    while len(alive) > 1:
        pool = {q for q in alive if ready[q] < k}
        pairs = []
        gone = set()
        while True:
            best, bs = None, None
            pl = sorted(pool)
            for i in range(len(pl)):
                for j in range(i + 1, len(pl)):
                    x, y = pl[i], pl[j]
                    if not adjacent(x, y):
                        continue
                    sc = 0
                    for h, S in enumerate(mem):
                        if (x in S) != (y in S):
                            c_ = cut[h]
                            sc += 1e6 if c_ == 0 else 1e3 if c_ == 1 else 1 if c_ == 2 else 0
                    par, ch = (x, y) if (ready[x], x) <= (ready[y], y) else (y, x)
                    if ch == c or not connected(alive - gone - {ch}):
                        par, ch = ch, par
                        if ch == c or not connected(alive - gone - {ch}):
                            continue
                    key = (sc, dist[ch], -abs(ready[x] - ready[y]), -x, -y)
                    if bs is None or key > bs:
                        best, bs = (par, ch), key
            if best is None:
                break
            par, ch = best
            pool -= {par, ch}
            gone.add(ch)
            pairs.append((par, ch))
            for h, S in enumerate(mem):
                if (par in S) != (ch in S):
                    cut[h] += 1
        for par, ch in pairs:
            cx.setdefault(k, []).append((par, ch))
            ready[par] = k
            alive.discard(ch)
            mz[ch] = k + 1
        k += 1
        if k >= 60:
            raise ValueError("geometric merge tree does not schedule")
    root = next(iter(alive))
    return cx, mz, root, ready[root]


def patch(adj: str, prep_center=None, merge_center=None) -> None:
    """adj in {"ref" (no patch), "l1", "king"}."""
    if adj == "ref":
        return
    import core.double_check as dc
    MODE.update(adj=adj, prep_center=prep_center, merge_center=merge_center)
    dc._cat_prep = geo_prep
    dc._cat_merge = geo_merge


def cell_check(ctx) -> None:
    """Assert: worker number -> pair number -> the row of its (f,g) matches cell() (R half shifted by 7)."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from geometry import pos13
    plan, cols = ctx["plan"], ctx["cols"]
    for X, fl in plan.feeds.items():
        for w, q, _ in fl:
            r, j = cell(w)
            pi, pj = pos13(int(cols[q]), 7)
            assert pj == j and (pi == r or {pi, r} == {0, 4}), (w, q, r, j, pi, pj)


# ---------------- merge: fixed tree shape + earliest scheduling ----------------
def comb_parent(nodes, orient: str, rc: int, jc: int) -> dict:
    """Comb tree: orient="king" steps row and column toward (rc, jc) simultaneously (L-inf neighbor);
    "col" first gathers each column to row rc, then along that row to (rc, jc); "row" first gathers
    each row to column jc, then along that column. Rows take the torus shortest path (wrapping),
    columns do not wrap. Returns {child: parent}."""
    at = {cell(w): w for w in nodes}
    par = {}

    def step_r(r):          # row number steps toward rc (torus shortest)
        d = (rc - r) % NR
        return (r + 1) % NR if 0 < d <= NR // 2 else (r - 1) % NR

    def step_j(j):
        return j + 1 if j < jc else j - 1
    for (r, j), w in at.items():
        if (r, j) == (rc, jc):
            continue
        if orient == "king":           # Chebyshev-shortest: row and column step toward the center together
            nxt = (step_r(r) if r != rc else r, step_j(j) if j != jc else j)
        elif orient == "col":
            nxt = (step_r(r), j) if r != rc else (rc, step_j(j))
        else:
            nxt = (r, step_j(j)) if j != jc else (step_r(r), jc)
        par[w] = at[nxt]
    return par


def schedule_tree(par: dict, ready: dict, kmax: int = 60):
    """Gather along the tree: at step k, every surviving parent absorbs at most one child that has
    no children left and is ready (CX parent->child, child MZ the next step). Child choice: deeper
    subtree first (critical path), then earlier ready. Returns (cx, mz, root, the step the root was
    last used)."""
    ready = dict(ready)
    kids = defaultdict(set)
    for c, p in par.items():
        kids[p].add(c)
    alive = set(ready)

    def height(v):
        return 0 if not kids_all[v] else 1 + max(height(c) for c in kids_all[v])
    kids_all = {v: set(kids[v]) for v in alive}
    hgt = {v: height(v) for v in alive}
    cx, mz = {}, {}
    k = min(ready.values()) + 1
    while len(alive) > 1:
        busy = set()
        moves = []
        for p in sorted(alive, key=lambda v: -hgt[v]):
            if ready[p] >= k or p in busy:
                continue
            cand = [c for c in kids[p] if not kids[c] and ready[c] < k and c not in busy]
            if not cand:
                continue
            c = max(cand, key=lambda c: (hgt[c], -ready[c], -c))
            moves.append((p, c))
            busy |= {p, c}
        for p, c in moves:
            cx.setdefault(k, []).append((p, c))
            ready[p] = k
            kids[p].discard(c)
            alive.discard(c)
            mz[c] = k + 1
        k += 1
        if k >= kmax:
            raise ValueError("tree gathering does not schedule")
    root = next(iter(alive))
    return cx, mz, root, ready[root]


def comb_merge(avail: dict, hooks: list):
    spec = MODE["merge_spec"]
    par = comb_parent(list(avail), *spec)
    return schedule_tree(par, avail)


def patch_comb(adj: str, orient: str, rc: int, jc: int, prep_center=None) -> None:
    import core.double_check as dc
    MODE.update(adj=adj, prep_center=prep_center, merge_spec=(orient, rc, jc))
    dc._cat_prep = geo_prep
    dc._cat_merge = comb_merge


def apply_spec(spec: str) -> None:
    """spec: ref | l1 | king | comb:<orient>:<rc>:<jc>[:<prep adjacency>] (orient in col/row/king)."""
    import core.double_check as dc
    if spec.startswith("comb"):
        _, o_, rc_, jc_, *pa = spec.split(":")
        patch_comb(pa[0] if pa else "l1", o_, int(rc_), int(jc_))
    else:
        patch(spec)
    assert (dc._cat_prep is not geo_prep) == (spec == "ref")
